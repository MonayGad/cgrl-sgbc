"""Positive-control track C1 (pre-registration Amendment 3): node costs.

* the main track is unchanged (5 features, reward exactly -1, same parameter counts);
* C1 costs equal the conflict test's costs (same formulas and seeds);
* reward = -cost of the chosen node, return = -cost of the cover; feature 5 = cost / mean cost;
* buffered C1 states rebuild with their costs; evaluation uses the weighted optimum;
* C1 runs keep the exact budget and resume identically from a checkpoint.
"""
import copy
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from test_methods import ROOT, need_pools, sig_norm, small_cfg
from cgrl.cl.memory import rebuild_obs, sel_to_bits
from cgrl.cl.methods import make_method
from cgrl.cl.runner import ProtocolRun, build_schedule
from cgrl.config import load_configs
from cgrl.env.costs import local_ratio_2approx, parse_c1, pool_costs, weighted_greedy
from cgrl.env.mvc_batched import BatchedMVCEnv
from cgrl.env.streams import GraphPool, GraphStream
from cgrl.graphs.pools import load_pool, unpack
from cgrl.models.encoders import n_params
from cgrl.models.policy import ActorCritic
from cgrl.pilot.jobs import Pools
from cgrl.rl.evaluate import evaluate_pool, rollout_covers

C1_ROOT = Path(os.environ.get("CGRL_C1_POOLS") or Path(__file__).resolve().parents[1] / "data" / "c1-pools")
if os.environ.get("CGRL_REQUIRE_POOLS") == "1":
    assert (C1_ROOT / "manifest_c1.json").exists(), f"C1 pools required but not found at {C1_ROOT}"
need_c1 = pytest.mark.skipif(not (C1_ROOT / "manifest_c1.json").exists(), reason="C1 pools not built")
CFG = load_configs()
C1 = list(CFG["protocols"]["C1"]["map"].values())


def pools():
    return Pools([ROOT, C1_ROOT], "cpu")


def test_main_track_unchanged():
    assert n_params(ActorCritic("gin_dense")) == 34_053 and n_params(ActorCritic("mlp_node")) == 34_306   # as before C1
    g = [__import__("networkx").gnm_random_graph(20, 40, seed=s) for s in range(4)]
    pool = GraphPool.from_graphs("g", g, 60)
    env = BatchedMVCEnv(4, 60, stream=GraphStream([pool], seed=0))
    assert not env.costs
    x, R, v, m = env.observe()
    assert x.shape[-1] == 5
    r, *_ = env.step((torch.rand(4, 60) + m.float()).argmax(-1))
    assert torch.equal(r, -torch.ones(4))


def test_c1_schedule_maps_p1_orders_by_topology():
    for k in range(3):
        p1 = [s.label for s in build_schedule("P1", k, CFG, 2)][::2]
        c1 = [s.label for s in build_schedule("C1", k, CFG, 2)][::2]
        assert [parse_c1(c)[0] for c in c1] == p1
    assert sorted(C1) == sorted(["C1_ER_community", "C1_BA_heavy", "C1_WS_random", "C1_SBM_heavy",
                                 "C1_GRID_hub_expensive"])


@need_pools
def test_costs_equal_the_conflict_test():
    spec = importlib.util.spec_from_file_location(
        "ct", Path(__file__).resolve().parents[1] / "results" / "diagnosis" / "conflict_test.py")
    ct = importlib.util.module_from_spec(spec); spec.loader.exec_module(ct)
    for topo, pattern in [parse_c1(c) for c in C1]:
        for split in ("train", "eval"):
            arr = load_pool(ROOT / split / f"{topo}.npz")
            A, n = unpack(arr["adj"][:20], 60), arr["n"][:20]
            ours = pool_costs(A, n, topo, pattern, split)
            theirs = ct.weights(A, n, topo, pattern, split)
            assert np.allclose(ours, theirs, atol=1e-6), (topo, pattern, split)


@need_pools
@need_c1
def test_reward_is_minus_cost_and_feature_is_relative_cost():
    P = pools()
    tr = P("C1_BA_heavy", limit=200)
    assert tr.w is not None and (tr.w[tr.A.any(-1)] > 0).all()
    env = BatchedMVCEnv(32, 60, stream=GraphStream([tr], seed=0))
    assert env.costs
    gen = torch.Generator().manual_seed(0)
    total = torch.zeros(32); finished = []
    for _ in range(200):
        x, R, v, m = env.observe()
        assert x.shape[-1] == 6
        vf = v.float()
        mean = (env.cost * vf).sum(-1) / vf.sum(-1)
        assert torch.allclose(x[..., 5], env.cost / mean[:, None] * vf, atol=1e-5)
        sel_before, cost_before = env.sel.clone(), env.cost.clone()
        a = (torch.rand(32, 60, generator=gen) + m.float()).argmax(-1)
        r, done, ids, lens = env.step(a)
        assert torch.allclose(r, -cost_before[torch.arange(32), a])
        total += r
        for i in torch.nonzero(done).flatten().tolist():
            finished.append((float(-total[i]), int(ids[i]))); total[i] = 0
    assert finished
    for cost, gid in finished[:10]:                 # a finished episode cost = a valid cover's cost >= OPT
        assert cost > 0


@need_pools
@need_c1
def test_rebuilt_c1_state_equals_env_observation():
    P = pools()
    st = GraphStream([P("C1_ER_community", limit=200), P("C1_GRID_hub_expensive", limit=200)], seed=0, weights=[.5, .5])
    env = BatchedMVCEnv(32, 60, stream=st)
    gen = torch.Generator().manual_seed(1)
    for _ in range(6):
        x, R, v, m = env.observe()
        env.step((torch.rand(32, 60, generator=gen) + m.float()).argmax(-1))
    for a, b in zip(env.observe(), rebuild_obs(st, env.graph_id, sel_to_bits(env.sel))):
        assert torch.equal(a, b)


@need_pools
@need_c1
@pytest.mark.parametrize("name", C1)
def test_c1_eval_pool_references(name):
    ev = pools()(name, "eval")
    assert len(ev) == 100 and ev.w is not None
    topo, pattern = parse_c1(name)
    arr = load_pool(ROOT / "eval" / f"{topo}.npz")
    assert torch.allclose(ev.w, torch.from_numpy(pool_costs(unpack(arr["adj"], 60), arr["n"], topo, pattern, "eval")))
    A = ev.A.numpy(); n = ev.n.numpy(); W = ev.w.numpy().astype(np.float64)
    for g in range(0, 100, 17):
        a, w = A[g, :n[g], :n[g]], W[g, :n[g]]
        assert weighted_greedy(a, w) == pytest.approx(float(ev.greedy[g]), rel=1e-5)
        assert local_ratio_2approx(a, w) >= float(ev.opt[g]) * (1 - 1e-6)
    # the weighted-greedy rule run through the evaluation code reproduces the stored greedy score
    def score(x, R, valid, mask):
        s = R.sum(-1).double() / ev.w.double().clamp(min=1e-6)   # float64: float32 ratios can tie
        return torch.where(mask, s, torch.full_like(s, -1e9))
    costs = rollout_covers(None, ev.A, ev.n, score_fn=score, w=ev.w)
    assert torch.allclose(costs, ev.greedy, rtol=1e-4)
    torch.manual_seed(0)
    r = evaluate_pool(ActorCritic("gin_dense", costs=True), ev)
    assert 0 < r["p"] <= 1


def _c1_run(mid):
    cfg = small_cfg()
    m, enc, ov = make_method(mid, cfg, 0, sig_norm=sig_norm())
    if hasattr(m, "cal_draws"):
        m.cal_draws, m.W = 50, 64
    P = pools()
    ev = {n: P(n, "eval", limit=10) for n in C1}
    return ProtocolRun(m, enc, "C1", 0, cfg, 0, lambda n: P(n, limit=300), ev, n_envs=16, rollout_len=16,
                       budget=4 * 256, ppo_overrides=ov, eval_every=2048, dense_every=1024, dense_window=2048)


@need_pools
@need_c1
@pytest.mark.parametrize("mid", ["M1", "M2", "M7", "M11", "M13", "A5"])
def test_c1_runs_with_exact_budget(mid):
    run = _c1_run(mid).run()
    assert run.policy.costs and run.trainer.env.costs
    res = run.result()
    assert res["per_regime_transitions"] == [1024] * 5
    P = np.array(run.p_matrix(res["sequence"]))
    assert np.isfinite(P).all() and (P > 0).all() and (P <= 1).all()


@need_pools
@need_c1
@pytest.mark.parametrize("mid", ["M1", "M11", "A5"])
def test_c1_checkpoint_resume_identical(mid):
    full = _c1_run(mid).run()
    a = _c1_run(mid).run(until_update=4)
    b = _c1_run(mid)
    b.load_state_dict(copy.deepcopy(a.state_dict()))
    b.run()
    for p, q in zip(full.policy.parameters(), b.policy.parameters()):
        assert torch.equal(p, q)
    assert full.result()["rows"] == b.result()["rows"]


@need_pools
def test_a5_descriptor_and_m11_unchanged():
    cfg = small_cfg()
    m11, *_ = make_method("M11", cfg, 0, sig_norm=sig_norm())
    a5, *_ = make_method("A5", cfg, 0, sig_norm=sig_norm())
    assert not m11.cost_desc and a5.cost_desc and a5.name == "SGBC-cost-desc"
    # A5 refuses unit-cost streams (it is a C1-only ablation)
    tr = type("T", (), {})()
    tr.dev, tr.T, tr.policy = torch.device("cpu"), 16, ActorCritic()
    tr.env = type("E", (), {"B": 8, "N": 60, "stream": GraphStream([GraphPool.load(ROOT, "train", "ER", limit=50)], 0)})()
    with pytest.raises(AssertionError):
        a5.bind(tr)
    m11.bind(tr)
    assert m11.win.shape[1] == 110
