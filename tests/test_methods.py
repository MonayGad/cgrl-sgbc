"""Phase 3 validation (plan, Phase 3 table) plus checkpoint/reuse equivalence and LLR-BC/UPGD checks.

Detector tests use the real Phase 1 pools: $CGRL_POOLS, else data/cgrl-pools. Without them they are
skipped, unless CGRL_REQUIRE_POOLS=1 (set on Kaggle), where a missing pool directory is an error.
"""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from cgrl.cl.bc_methods import BCOracle, LLRBC, PageHinkley
from cgrl.cl.memory import (BCBank, Reservoir, action_probs, bits_to_sel, caew_weights, kl_terms,
                            rebuild_obs, sel_to_bits)
from cgrl.cl.methods import EWC, AdaptiveUPGD, make_method
from cgrl.cl.runner import ProtocolRun, build_schedule
from cgrl.cl.sgbc import SGBC
from cgrl.config import load_configs
from cgrl.env.mvc_batched import BatchedMVCEnv
from cgrl.env.streams import GraphPool, GraphStream
from cgrl.models.policy import ActorCritic
from cgrl.rl.ppo import PPOTrainer

import os

ROOT = Path(os.environ.get("CGRL_POOLS") or Path(__file__).resolve().parents[1] / "data" / "cgrl-pools")
if os.environ.get("CGRL_REQUIRE_POOLS") == "1":
    assert (ROOT / "manifest.json").exists(), f"pools required but not found at {ROOT}"
need_pools = pytest.mark.skipif(not (ROOT / "manifest.json").exists(), reason="Phase 1 pools not present")
CFG = load_configs()
PPO = dict(CFG["ppo"]["ppo"], rollout_len=4)
_POOLS = {}


def pool(name, split="train", limit=1500):
    key = (name, split, limit)
    if key not in _POOLS:
        _POOLS[key] = GraphPool.load(ROOT, split, name, limit=limit)
    return _POOLS[key]


def sig_norm():
    z = np.load(ROOT / "sig_norm.npz")
    return {"mean": z["mean"], "std": z["std"]}


def trainer_for(method, pools, B=16, seed=0, encoder="gin_dense"):
    torch.manual_seed(seed)
    stream = GraphStream(pools, seed=seed)
    return PPOTrainer(ActorCritic(encoder), BatchedMVCEnv(B, 60, stream=stream), PPO, method, seed=seed)


# ------------------------------------------------------------------ storage
def test_bits_roundtrip_and_reservoir_uniform():
    sel = torch.rand(100, 60) < 0.3
    assert torch.equal(bits_to_sel(sel_to_bits(sel), 60), sel)
    r = Reservoir(1000, seed=0)
    for t in range(100):                                   # 100 x 100 items, keep 1000
        r.add(torch.arange(100) + 100 * t, torch.zeros(100, dtype=torch.long), t)
    gid, _, stamp, _ = r.items()
    assert len(gid) == 1000 and len(set(gid.tolist())) == 1000
    counts = np.bincount(stamp.numpy(), minlength=100)    # uniform over time: ~10 per stamp
    assert counts.std() < 5 and abs(counts.mean() - 10) < 1e-9
    early, _, s2, _ = r.items(before=50)
    assert (s2 < 50).all() and 400 < len(early) < 600


@need_pools
def test_rebuild_obs_matches_env_observation():
    st = GraphStream([pool("ER"), pool("BA")], seed=0, weights=[0.5, 0.5])
    env = BatchedMVCEnv(32, 60, stream=st)
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        x, R, v, m = env.observe()
        env.step((torch.rand(32, 60, generator=gen) + m.float()).argmax(-1))
    obs = env.observe()
    rb = rebuild_obs(st, env.graph_id, sel_to_bits(env.sel))
    for a, b in zip(obs, rb):
        assert torch.equal(a, b)


# ------------------------------------------------------------------ BC
@need_pools
def test_bc_zero_when_policy_equals_snapshot_and_cache_equals_frozen_copy():
    tr = trainer_for(None, [pool("ER")])
    tr.train_updates(2)
    m = BCOracle(seed=0); m.bind(tr)
    st = tr.env.stream
    gid, bits = tr.env.graph_id.repeat(4), sel_to_bits(tr.env.sel).repeat(4)
    bank = BCBank(st)
    bank.store(0, tr.policy, gid, bits)
    loss = bank.loss(tr.policy, {0: 1.0}, 64, torch.Generator().manual_seed(0))
    assert abs(float(loss.detach())) < 1e-6
    frozen = copy.deepcopy(tr.policy)
    tr.train_updates(2)                                    # the live policy moves on
    x, R, v, mk = rebuild_obs(st, gid, bits)
    with torch.no_grad():
        ref = torch.softmax(frozen(x, R, v, mk)[0], -1)
    assert torch.allclose(bank.regimes[0]["target"].float(), ref, atol=2e-3)   # float16 storage
    assert float(bank.loss(tr.policy, {0: 1.0}, 64, torch.Generator().manual_seed(0))) > 1e-4


def test_kl_directions_and_caew():
    mask = torch.tensor([[True, True, True, False]])
    p = torch.tensor([[0.7, 0.2, 0.1, 0.0]])
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.2, 1.0]]))
    fwd = float(kl_terms(logits, p, mask, "forward")); rev = float(kl_terms(logits, p, mask, "reverse"))
    q = torch.tensor([0.5, 0.3, 0.2]); pp = torch.tensor([0.7, 0.2, 0.1])
    assert fwd == pytest.approx(float((pp * (pp / q).log()).sum()), rel=1e-5)
    assert rev == pytest.approx(float((q * (q / pp).log()).sum()), rel=1e-5)
    # CaEW: one-hot (most confident) -> weight 0, uniform (least confident) -> highest weight
    T = torch.tensor([[1.0, 0, 0, 0], [1 / 3, 1 / 3, 1 / 3, 0], [0.6, 0.3, 0.1, 0]])
    M = torch.tensor([[True, True, True, False]] * 3)
    w = caew_weights(T, M)
    assert float(w[0]) < 1e-6 and w[1] == w.max() and float(w.sum()) == pytest.approx(1.0)


# ------------------------------------------------------------------ EWC
@need_pools
def test_ewc_penalty_zero_at_anchor_and_gradient_points_back():
    m = EWC(lam=10.0, fisher_states=64)
    tr = trainer_for(m, [pool("ER")])
    tr.train_updates(2)
    m.on_regime_start(1, {})
    assert float(m.penalty()) == pytest.approx(0.0, abs=1e-12)
    assert sum(float(f.sum()) for f in m.F.values()) > 0
    with torch.no_grad():
        for p in tr.policy.parameters():
            p.add_(0.01 * torch.randn_like(p))
    pen = m.penalty(); pen.backward()
    dot = sum(float((p.grad * (p.detach() - m.anchor[n])).sum()) for n, p in tr.policy.named_parameters() if n in m.anchor)
    assert float(pen) > 0 and dot > 0                      # descent direction -grad moves back to the anchor


# ------------------------------------------------------------------ detectors
class FakeTrainer:
    """Feeds finished graphs straight into a detector: ~370 graphs per PPO update (8,192
    transitions / ~22 steps per episode), no policy training. Enough for the detection logic."""

    def __init__(self, pools, seed=0):
        self.dev = torch.device("cpu")
        self.T, self.policy = 16, ActorCritic()
        self.env = type("E", (), {})()
        self.env.B, self.env.N = 512, 60
        self.env.stream = GraphStream(pools, seed=seed)
        self.transitions = 0

    def feed(self, method, updates, per_update=370):
        st = self.env.stream
        for _ in range(updates):
            ids = st.sample(per_update)[3]
            done = torch.ones(per_update, dtype=torch.bool)
            self.transitions += self.T * self.env.B
            method.on_episode_end(done, ids, torch.full((per_update,), 22), self.transitions)
            method.on_update_end({})


def sgbc_on(pools, seed=0):
    m = SGBC(sig_mean=sig_norm()["mean"], sig_std=sig_norm()["std"], seed=seed, cal_draws=300)
    tr = FakeTrainer(pools, seed)
    m.bind(tr)
    return m, tr


@need_pools
def test_sgbc_stationary_false_alarms():
    m, tr = sgbc_on([pool("ER", limit=None)])
    tr.feed(m, 2 * 123)                                    # ~2M transitions of one regime
    assert m.tau is not None
    rate = len(m.detections) / (tr.transitions / 1e6)
    assert rate <= 1.0, (m.detections, m.tau)


@need_pools
def test_sgbc_switch_and_no_trigger_on_same_family_new_seed():
    m, tr = sgbc_on([pool("ER", limit=None)])
    tr.feed(m, 30)
    t_change = tr.transitions
    tr.env.stream.set_pools([pool("BA", limit=None)])
    tr.feed(m, 10)
    assert len(m.detections) == 1, m.detections              # exactly one trigger per change
    checks_after = (m.detections[0] - t_change) // (16 * 512)
    assert checks_after <= 3, checks_after
    # ER -> ER drawn from a different set of graphs (different seed): no trigger
    m2, tr2 = sgbc_on([pool("ER", limit=5000)], seed=1)
    tr2.feed(m2, 30)
    other = GraphPool.from_arrays("ER2", {k: v[5000:10000] for k, v in np.load(ROOT / "train" / "ER.npz").items()}, 60)
    tr2.env.stream.set_pools([other])
    tr2.feed(m2, 30)
    assert not m2.detections


@need_pools
def test_sgbc_recurrence_reactivates_old_regime():
    m, tr = sgbc_on([pool("ER", limit=None)])
    tr.feed(m, 30)
    tr.env.stream.set_pools([pool("BA", limit=None)]); tr.feed(m, 30)
    assert m.cur == 1
    tr.env.stream.set_pools([pool("ER", limit=None)]); tr.feed(m, 30)
    assert len(m.detections) == 2 and m.cur == 0 and sorted(m.protos) == [0, 1], (m.detections, m.cur, sorted(m.protos))
    assert set(m.res) == {0, 1}                            # (the fake trainer buffers no states, so the bank stays empty)


def test_page_hinkley_detects_20pct_drop_and_false_alarm_rate():
    """Normalized return ~ -0.45 with per-update noise 0.01. Stationary false alarms per 10^6
    transitions (8,192 per update) must meet SGBC's standard (<= 1) at k = 3 and 4; a 20% drop is
    detected within 3 updates for every k in the grid."""
    rng = np.random.default_rng(0)
    for k in (2.0, 3.0, 4.0):
        alarms, updates = 0, 0
        for rep in range(20):
            ph = PageHinkley(k)
            ph.calibrate(-0.45 + 0.01 * rng.standard_normal(12))
            for i in range(1000):
                if ph.update(-0.45 + 0.01 * rng.standard_normal(), i) is not None:
                    alarms += 1; ph.reset()
            updates += 1000
            ph.reset()
            xs = np.r_[-0.45 + 0.01 * rng.standard_normal(30), -0.54 + 0.01 * rng.standard_normal(30)]
            hits = [i for i, x in enumerate(xs) if ph.update(x, i) is not None and i >= 30]
            assert hits and hits[0] <= 33, (k, rep, hits[:3])
        rate = alarms / (updates * 8192) * 1e6
        if k >= 3.0:
            assert rate <= 1.0, (k, rate)


# ------------------------------------------------------------------ all methods: budget + smoke
ALL = [f"M{i}" for i in range(1, 15)] + ["A1", "A2", "A3", "A4"]


def small_cfg():
    cfg = copy.deepcopy(CFG)
    cfg["ppo"]["sgbc"]["calibration_transitions"] = 2048
    cfg["ppo"]["bc"]["candidate_reservoir"] = 512
    cfg["ppo"]["bc"]["buffer_per_regime"] = 64
    cfg["ppo"]["bc"]["minibatch"] = 32
    cfg["ppo"]["bc"]["end_of_regime_window"] = 1024
    cfg["methods"]["methods"]["M3"]["fisher_states"] = 32
    return cfg


def small_run(mid, protocol="P1", order=0, seed=0, U_budget=4 * 16 * 16, cfg=None):
    cfg = cfg or small_cfg()
    m, enc, ov = make_method(mid, cfg, seed, sig_norm=sig_norm())
    if isinstance(m, SGBC):
        m.cal_draws, m.W = 50, 64
    ev = {n: pool(n, "eval", limit=10) for n in ("ER", "BA", "WS", "SBM", "GRID")}
    return ProtocolRun(m, enc, protocol, order, cfg, seed, lambda n: pool(n, limit=300), ev,
                       n_envs=16, rollout_len=16, budget=U_budget, ppo_overrides=ov,
                       eval_every=2048, dense_every=1024, dense_window=2048)


@need_pools
@pytest.mark.parametrize("mid", ALL)
def test_budget_every_method_exact_transitions_per_regime(mid):
    run = small_run(mid).run()
    res = run.result()
    assert res["per_regime_transitions"] == [4 * 16 * 16] * 5, res["per_regime_transitions"]
    assert res["transitions"] == 5 * 4 * 16 * 16
    assert len(run.rows) == 5
    P = run.p_matrix(["ER", "BA", "WS", "SBM", "GRID"])
    assert np.all(np.isfinite(P)) and np.all((np.array(P) > 0) & (np.array(P) <= 1))
    for p in run.policy.parameters():
        assert torch.isfinite(p).all()


@need_pools
@pytest.mark.parametrize("mid", ["M1", "M7", "M9", "M11", "M13", "M14", "M6", "M10", "M3", "M5"])
def test_checkpoint_resume_is_identical_on_cpu(mid):
    full = small_run(mid).run()
    a = small_run(mid).run(until_update=4)                 # end of regime 1
    st = a.state_dict()
    b = small_run(mid)
    b.load_state_dict(copy.deepcopy(st))
    b.run()
    for p, q in zip(full.policy.parameters(), b.policy.parameters()):
        assert torch.equal(p, q), mid
    assert full.result()["rows"] == b.result()["rows"]


def test_p3_schedule_has_49_distributions_and_anchor_boundaries():
    for order in range(3):
        s = build_schedule("P3", order, CFG, 61)
        assert len(s) == 305
        assert len({(x.pools, x.weights) for x in s}) == 49
        assert [i for i, x in enumerate(s) if x.boundary] == [0, 77, 153, 229]
        assert not any(x.true_change for x in s)


def test_upgd_matches_reference_update_on_one_step():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(5))
    g = torch.Generator().manual_seed(3)
    opt = AdaptiveUPGD([w], lr=0.1, weight_decay=0.01, beta_utility=0.9, sigma=0.0, generator=g)
    w0 = w.detach().clone()
    loss = (w ** 2).sum(); loss.backward()
    grad = w.grad.clone()
    opt.step()
    u = (0.1 * (-grad * w0)) / (1 - 0.9)
    s = torch.sigmoid(u / (0.1 * (-grad * w0)).max())
    m = grad * 0.1 / (1 - 0.9); v = grad ** 2 * 0.001 / (1 - 0.999)
    ref = w0 * (1 - 0.1 * 0.01) - 2 * 0.1 * (m * (1 - s)) / (v.sqrt() + 1e-5)
    assert torch.allclose(w.detach(), ref, atol=1e-6)


def test_frozen_encoder_has_no_stale_gradient_in_clipping():
    """FROG freezing (M6/M14): the encoder's last pre-freeze gradients must not enter the
    gradient-norm clip of the heads (found on torch 2.11 by the resume test, N02 G1)."""
    from cgrl.cl.bc_methods import freeze_encoder
    tr = type("T", (), {})()
    tr.policy = ActorCritic()
    for p in tr.policy.parameters():
        p.grad = torch.ones_like(p)
    tr.set_optimizer = lambda params, lr: None
    freeze_encoder(tr, 3e-4)
    assert all(p.grad is None and not p.requires_grad for p in tr.policy.encoder.parameters())
    src = (Path(__file__).resolve().parents[1] / "cgrl" / "rl" / "ppo.py").read_text()
    assert "if p.requires_grad], c[\"max_grad_norm\"]" in src
