"""Amendment 19 (notebook N12): job list, arms, the always-on baseline, tuning rule, and the whole
resumable session on the real queue with tiny budgets."""
import json
from collections import Counter

import numpy as np
import pytest
import torch

from test_methods import ROOT, need_pools, pool, sig_norm, trainer_for
from test_stage2 import C1_ROOT, CFG
from cgrl.cl.memory import action_probs, sel_to_bits
from cgrl.stage2 import extra as X

TINY = dict(n_envs=16, rollout_len=16, budget=512, limit=300, eval_limit=8, calibration=256, device="cpu")
need_c1 = pytest.mark.skipif(not (C1_ROOT / "eval").exists(), reason="C1 pools not built")


def test_job_list_matches_the_amendments():
    js = X.all_jobs(1.0, "out", ["x"])
    c = Counter((j["method"], j["protocol"], j["seed"] > 4) for j in js if not j["id"].startswith("x12_repeat"))
    want = {("M1-LR", "P1"), ("M1-LR", "C1"), ("M7-W", "C1"), ("M9-W", "C1"), ("M15", "P1"), ("M15", "P3"), ("M15", "P4"),
            ("M15", "C1"), ("M15-W", "C1"), ("M11-C", "P1"), ("M11-C", "P4"), ("M11-C", "C1")}
    want = {(m, p, new) for m, p in want for new in (False, True)}                              # Amendment 19, then 20
    want |= {(m, p, True) for m in ("M11", "M7", "M9") for p in ("P1", "P2", "P3", "P4", "C1")}   # Amendment 20, item 1
    want |= {(m, p, False) for m in ("M1-LR", "M7", "M11", "M15") for p in ("LC1", "XC1")}
    want |= {(m, "D1", False) for m in ("M1-LR", "M7", "M9", "M11", "M15")}                         # item 3
    assert c == {k: 15 for k in want}
    assert len(js) == 180 + 180 + 225 + 120 + 75 + 2 == 782
    assert not [j for j in X.all_jobs(0.01, "out", ["x"]) if j["method"] == "M15-W"]
    assert all(j["lam15"] == 1.0 for j in js if j["method"] == "M15")
    assert all(("data" in j) == (j["protocol"] in ("XC1", "D1")) for j in js)
    # seeds 0-4 come before seeds 5-9, and the short runs before LC1 and XC1
    gs = X.groups(1.0, "out", ["x"])
    assert [q for q, _ in gs] == ["short", "LC1", "XC1"]
    new = [j["seed"] > 4 for j in gs[0][1]]
    assert new == sorted(new)


def test_five_parts_cover_every_run_once():
    ids = lambda js: [j["id"] for j in js]
    for lam in (1.0, 0.01):
        parts = {p: X.all_jobs(lam, "o", ["x"], p) for p in X.PARTS}
        assert sorted(sum((ids(v) for v in parts.values()), [])) == sorted(ids(X.all_jobs(lam, "o", ["x"])))
        for p in set(X.PARTS) - set(X.TUNING_PARTS):                            # these need no tuning
            assert not [j for j in parts[p] if j["method"].startswith("M15")]
            assert ids(parts[p]) == ids(X.all_jobs(None, "o", ["x"], p))
    h = [sum(map(X.cost, X.all_jobs(1.0, "o", ["x"], p))) / 14400 for p in X.PARTS]
    assert len(h) == 5 and max(h) - min(h) < 0.6 and max(h) < 10


def test_dominating_set_environment_and_optimum():
    """Against brute force and plain loops: legal actions, features, end of the episode, exact optimum."""
    from itertools import combinations
    from cgrl.env.mvc_batched import BatchedMVCEnv
    from cgrl.env.streams import GraphPool
    from cgrl.graphs.mdspools import exact_mds, greedy_mds, is_dominating
    from cgrl.rl.evaluate import evaluate_pool
    rng = np.random.default_rng(1)
    for _ in range(15):
        n = int(rng.integers(3, 11)); a = np.triu(rng.random((n, n)) < 0.3, 1); a |= a.T
        opt, ok, best = exact_mds(a)
        brute = next(k for k in range(1, n + 1) for c in combinations(range(n), k) if is_dominating(a, np.isin(np.arange(n), c)))
        assert ok and opt == brute == best.sum() and is_dominating(a, best) and is_dominating(a, greedy_mds(a))
        A = torch.zeros(1, 12, 12, dtype=torch.bool); A[0, :n, :n] = torch.from_numpy(a)
        env = BatchedMVCEnv(1, 12); env.load(A, torch.tensor([n]), None, "mds")
        S = np.zeros(n, dtype=bool)
        while bool(env.active.any()):
            x, R, valid, mask = env.observe()
            und = ~(S | (a & S[None]).any(1))
            u = np.array([und[v] + (a[v] & und).sum() for v in range(n)])
            assert np.array_equal(mask[0, :n].numpy(), u > 0) and not mask[0, n:].any() and not is_dominating(a, S)
            assert np.allclose(x[0, :n, 1].numpy() * 16, u) and np.array_equal(x[0, :n, 0].numpy() > 0, ~und)
            assert np.array_equal(R[0, :n, :n].numpy(), a & (und[:, None] | und[None]))
            v = int(rng.choice(np.nonzero(u > 0)[0])); S[v] = True
            env.step(torch.tensor([v]))
        assert is_dominating(a, S)                                              # isolated nodes included
        pool1 = GraphPool("t", A, torch.tensor([n]), torch.zeros(1, 110), opt=torch.tensor([opt]), problem="mds")
        greedy_policy = lambda x, R, v, m: x[..., 1].masked_fill(~m, -1.0)
        assert evaluate_pool(None, pool1, score_fn=greedy_policy)["p"] == pytest.approx(opt / greedy_mds(a).sum())


def test_states_of_larger_graphs_round_trip():
    from cgrl.cl.memory import Reservoir, bits_to_sel
    for N in (60, 63, 64, 120, 126, 127):
        sel = torch.rand(200, N) < 0.4
        b = sel_to_bits(sel)
        assert b.shape == ((200,) if N <= 63 else (200, -(-N // 63))) and torch.equal(bits_to_sel(b, N), sel)
        res = Reservoir(50, seed=0)
        for k in range(4):
            res.add(torch.arange(50) + 50 * k, b[50 * k:50 * (k + 1)], k)
        gid, bits, _, _ = res.items()
        assert len(gid) == 50 and torch.equal(bits_to_sel(bits, N), sel[gid])
        r2 = Reservoir(50, seed=1); r2.load_state_dict(res.state_dict())
        assert torch.equal(r2.items()[1], bits)


def test_integer_program_equals_cp_sat():
    from cgrl.env.costs import exact_weighted
    from cgrl.graphs.xlpools import milp_weighted
    rng = np.random.default_rng(0)
    for _ in range(12):
        n = int(rng.integers(10, 40)); a = np.triu(rng.random((n, n)) < 4 / n, 1); a |= a.T
        w = np.round(rng.lognormal(0, 1, n) * 1000).clip(1) / 1000
        (c1, ok1, _), (c2, ok2, cov) = exact_weighted(a, w), milp_weighted(a, w)
        assert ok1 and ok2 and abs(c1 - c2) < 1e-9 and not (a & ~cov[:, None] & ~cov[None]).any()


def test_arms_change_only_what_the_amendment_says():
    sn = {"mean": np.zeros(110), "std": np.ones(110)}
    tuned = CFG["tuned"]
    m, _, ov = X.build("M1-LR", CFG, 0, sn); assert ov["lr"] == 3e-4 and tuned["M1"]["ppo.lr"] == 3e-3
    m, _, ov = X.build("M7-W", CFG, 0, sn); assert (m.lam0, m.c, ov["lr"], m.uses_boundaries) == (0.01, 10.0, 3e-4, "oracle")
    m, _, _ = X.build("M9-W", CFG, 0, sn); ref, _, _ = X.make_method("M9", CFG, 0)
    assert m.lam0 == 0.01 and ref.lam0 == 1.0
    m, _, _ = X.build("M11", CFG, 0, sn); assert m.sig_mean is not None and m.sig_floor == 0 and m.lam0 == 0.01
    m, _, _ = X.build("M11-C", CFG, 0, sn); assert m.sig_mean is None and m.sig_floor == 1 / 60 and m.lam0 == 0.01
    m, _, _ = X.build("M15", CFG, 0, sn, lam15=10.0); assert (m.lam0, m.c, m.cap, m.uses_boundaries) == (10.0, 10.0, 10_000, "none")
    m, _, _ = X.build("M15-W", CFG, 0, sn, lam15=10.0); assert m.lam0 == 0.01
    with pytest.raises(AssertionError):
        X.build("M15", CFG, 0, sn)


def test_lc1_is_the_c1_order_three_times():
    from cgrl.cl.runner import build_schedule
    import copy
    cfg = X.with_lc1(copy.deepcopy(CFG))
    for o in range(3):
        st = build_schedule("LC1", o, cfg, 2)
        names = [s.label for s in st[::2]]
        assert len(st) == 30 and names == X.eval_names("C1", o, CFG) * 3
        assert [s.regime for s in st[::2]] == list(range(15)) and sum(s.true_change for s in st) == 14


def test_tuning_rule_is_that_of_phase7():
    roots = ["x"]
    ids = lambda v: [X.tune_job(v, s, roots)["id"] for s in (100, 101)]
    kind, js = X.tuning_step({}, CFG, roots)
    assert kind == "jobs" and len(js) == 6
    for best, ext in ((0.1, 0.01), (10.0, 100.0)):
        done = {i: (0.9 if v == best else 0.8) for v in X.GRID for i in ids(v)}
        kind, js = X.tuning_step(done, CFG, roots)
        assert kind == "jobs" and {j["value"] for j in js} == {ext} and len(js) == 2
        assert X.tuning_step({**done, **{i: 0.95 for i in ids(ext)}}, CFG, roots)[1] == ext
        assert X.tuning_step({**done, **{i: 0.1 for i in ids(ext)}}, CFG, roots)[1] == best
    done = {**{i: 0.9 for i in ids(1.0)}, **{i: 0.8 for i in ids(0.1)}, **{i: 0.7 for i in ids(10.0)}}
    assert {j["value"] for j in X.tuning_step(done, CFG, roots)[1]} == {0.01}


@need_pools
def test_always_on_cloning_stores_decision_time_policy_and_pulls_back():
    m = X.AlwaysBC(lambda0=1.0, c=10.0, capacity=64, minibatch=64, seed=0)
    tr = trainer_for(m, [pool("ER")])
    assert m.extra_loss({}) is None
    env, st = tr.env, tr.env.stream
    x, R, v, mk = env.observe()
    with torch.no_grad():
        logits, _, _ = tr.policy(x, R, v, mk)
    m.on_rollout_step({"gid": env.graph_id, "sel": env.sel, "t": 0, "logits": logits})
    gid, bits, _, P = m.res.items()
    assert torch.allclose(P.float(), action_probs(tr.policy, st, gid, bits).float(), atol=2e-3)
    assert abs(float(m.extra_loss({}).detach())) < 1e-4                # policy unchanged: no penalty
    with torch.no_grad():
        for p in tr.policy.parameters():
            p.add_(0.1 * torch.randn_like(p))
    L = m.extra_loss({}); L.backward()
    assert float(L.detach()) > 1e-3 and any(p.grad is not None and p.grad.abs().sum() > 0 for p in tr.policy.parameters())
    tr2 = trainer_for(X.AlwaysBC(capacity=500), [pool("ER"), pool("BA")]); tr2.train_updates(3)
    assert len(tr2.method.res) == min(500, 3 * 4 * 16)


def test_sigma_floor_is_off_by_default():
    from cgrl.cl.sgbc import SGBC
    assert SGBC().sig_floor == 0.0


@need_pools
@need_c1
@pytest.mark.parametrize("arm,proto", [("M11-C", "C1"), ("M15", "P3"), ("M9-W", "C1"), ("M1-LR", "P1"), ("M11", "LC1"),
                                       ("M11", "XC1"), ("M7", "XC1"), ("M15", "XC1"), ("M11", "D1"), ("M15", "D1"), ("M9", "D1")])
def test_one_short_run_of_an_arm(arm, proto, tmp_path):
    j = X._run(arm, proto, 1, 0, tmp_path, [str(ROOT), str(C1_ROOT)])
    if proto in ("XC1", "D1"):
        j["data"] = X.data_root(proto)
    r = X.x_run({**j, **TINY, "lam15": 1.0}, torch.device("cpu"))
    n = 15 if proto == "LC1" else (4 if proto == "P3" else 5)
    assert r["finite"] and len(r["rows"]) == n and r["lr"] == 3e-4 and (tmp_path / "ckpts" / f"{j['id']}.pt").exists()
    assert r["lambda0"] == {"M11-C": 0.01, "M11": 0.01, "M9-W": 0.01, "M15": 1.0, "M1-LR": None, "M7": 1.0, "M9": 1.0}[arm]
    assert r["sig_floor"] == {"M11-C": 1 / 60, "M11": 0.0}.get(arm)


@need_pools
@need_c1
def test_every_input_file_is_there():
    pre = X.preflight(CFG, [str(ROOT), str(C1_ROOT)])
    assert pre["ok"], pre


@need_pools
@need_c1
def test_same_run_as_phase8_code_path(tmp_path):
    """The repeated Phase 8 runs go through x_run: bit-identical to runs.s2 on the same machine."""
    from cgrl.stage2.runs import s2
    j = dict(X._run("M11", "C1", 0, 0, tmp_path, [str(ROOT), str(C1_ROOT)]), **TINY)
    a, b = X.x_run(j, torch.device("cpu")), s2(j, torch.device("cpu"))
    assert a["rows"] == b["rows"] and a["detections"] == b["detections"] and a["tau"] == b["tau"]


@need_pools
@need_c1
@pytest.mark.parametrize("part", ["A", "C", "E"])
def test_whole_session_stops_and_resumes(part, tmp_path, monkeypatch):
    """Real queue and workers, tiny budgets, one order and one old and one new seed of a few arms."""
    roots = [str(ROOT), str(C1_ROOT)]
    full = X.groups

    def few(lam15, out, rts):
        keep = lambda j: j["order"] == 0 and j["seed"] in (0, 5) and (j["protocol"] in ("XC1", "D1") or j["protocol"] == "C1" and j["method"] in ("M7", "M11-C", "M9-W", "M15"))
        return [(q, [j for j in js if keep(j)]) for q, js in full(lam15, out, rts)]
    monkeypatch.setattr(X, "groups", few)
    monkeypatch.setattr(X, "PARTS", "ACE")                                      # three parts share the few runs
    kw = dict(job_extra=TINY, gpus=[None], per_gpu=4, poll=0.2, commit="t", log=lambda *a: None, part=part)
    a = X.session(CFG, tmp_path / "s1", roots, deadline_s=1, **kw)
    assert not a["complete"]
    n1 = len(list((tmp_path / "s1" / "done").glob("*.json"))); assert 0 < n1
    b = X.session(CFG, tmp_path / "s2", roots, previous=[tmp_path / "s1"], **kw)
    assert b["complete"] and not b["failed"] and (b["lam15"] in (0.01, 0.1, 1.0, 10.0, 100.0) if part in "AE" else b["lam15"] is None), b
    recs, jobs = X.pack(CFG, tmp_path / "s2", roots, tmp_path / "r.json.gz", part)
    assert {j["id"] for j in jobs} == set(recs) == {p.stem for p in (tmp_path / "s2" / "done").glob("*.json")}
    assert all(r["ok"] and r["result"]["finite"] for r in recs.values())
    assert not {"roots", "ckpt", "data"} & {k for r in recs.values() for k in r["job"]}
    planned = {j["id"] for p in "ACE" for j in X.all_jobs(b["lam15"] or 1.0, tmp_path / "s2", roots, p)}
    mine = {i for i, r in recs.items() if r["job"]["kind"] == "x_run"}
    assert mine == {j["id"] for j in X.all_jobs(b["lam15"], tmp_path / "s2", roots, part)} and mine <= planned
    assert {i.rsplit("__s", 1)[1] for i in planned} == {"0", "5"}               # old and new seeds, over the three parts
    assert {"XC1", "D1"} & {r["job"]["protocol"] for r in recs.values()}
    assert any(r["job"]["method"] == "M15" for r in recs.values()) == (part in "AE")


@need_pools
@need_c1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_arms_on_the_gpu(tmp_path):
    """Full width (512 environments), 2 updates per regime: every new arm trains and stays finite."""
    opt = dict(budget=16384, limit=2000, eval_limit=20, calibration=16384)
    for arm, proto in (("M15", "C1"), ("M11-C", "P1"), ("M7-W", "C1"), ("M9-W", "C1"), ("M11", "LC1"),
                       ("M11", "XC1"), ("M15", "XC1"), ("M11", "D1"), ("M15", "D1")):
        data = {"data": X.data_root(proto)} if proto in ("XC1", "D1") else {}
        r = X.x_run({**X._run(arm, proto, 0, 0, tmp_path, [str(ROOT), str(C1_ROOT)]), **opt, **data, "lam15": 1.0},
                    torch.device("cuda"))
        assert r["finite"] and all(0 < v <= 1 for row in r["rows"].values() for v in row.values()), arm
