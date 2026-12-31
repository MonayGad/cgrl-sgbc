"""CPU <-> CUDA equivalence (pilot, Phase 4 task 2). Skipped without CUDA; on Kaggle they must run.

CUDA kernels may add in a different order than the CPU, so floating-point results are compared with
a tolerance and discrete results (rewards, done flags, covers) must agree exactly or almost exactly.
"""
import copy

import numpy as np
import pytest
import torch

from test_methods import ROOT, need_pools, pool, sig_norm, small_cfg
from cgrl.cl.methods import make_method
from cgrl.cl.runner import ProtocolRun
from cgrl.env.mvc_batched import BatchedMVCEnv
from cgrl.env.streams import GraphPool, GraphStream
from cgrl.models.policy import ActorCritic
from cgrl.rl.evaluate import rollout_covers

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
DEV = torch.device("cuda")


def same(a, b):
    """Discrete tensors (bool / integer) must match exactly; float features (local clustering,
    computed by float matrix products that CUDA sums in a different order) within 1e-6."""
    a, b = a.cpu(), b.cpu()
    if a.is_floating_point():
        assert torch.allclose(a, b, atol=1e-6, rtol=0), float((a - b).abs().max())
    else:
        assert torch.equal(a, b)


@cuda
@need_pools
def test_env_cpu_and_cuda_agree_step_by_step():
    """Same graphs on both devices, same actions: identical dynamics. The CPU and CUDA random
    generators give different sequences for one seed (each run stays on one device, so this does
    not affect reproducibility), so the CUDA stream takes the graph indices the CPU draws from a
    twin CPU stream, and indexes its own (CUDA) pool with them: A, n and clustering stay CUDA's."""
    pools = {dev: GraphPool.load(ROOT, "train", "ER", limit=300, device=dev) for dev in ("cpu", DEV)}
    st_cpu = GraphStream([pools["cpu"]], seed=0, device="cpu")
    twin = GraphStream([pools["cpu"]], seed=0, device="cpu")
    st_gpu = GraphStream([pools[DEV]], seed=0, device=DEV)
    pg = pools[DEV]

    def mirrored(k):
        ids = twin.sample(k)[3].to(DEV)
        return pg.A[ids], pg.n[ids], pg.clust[ids], ids

    st_gpu.sample = mirrored
    envs = [BatchedMVCEnv(64, 60, "cpu", st_cpu), BatchedMVCEnv(64, 60, DEV, st_gpu)]
    assert torch.equal(envs[0].graph_id, envs[1].graph_id.cpu())
    gen = torch.Generator().manual_seed(0)
    for _ in range(40):
        assert torch.equal(envs[0].graph_id, envs[1].graph_id.cpu())
        obs = [e.observe() for e in envs]
        for a, b in zip(*obs):
            same(a, b)
        noise = torch.rand(64, 60, generator=gen)
        act = (noise + obs[0][3].float()).argmax(-1)
        outs = [e.step(act.to(e.sel.device)) for e in envs]
        for a, b in zip(*outs):
            same(a, b)


@cuda
@need_pools
@pytest.mark.parametrize("encoder", ["gin_dense", "mlp_node"])
def test_policy_forward_and_greedy_covers_agree(encoder):
    ev = GraphPool.load(ROOT, "eval", "GRID")
    torch.manual_seed(0)
    pol = ActorCritic(encoder)
    pol_gpu = copy.deepcopy(pol).to(DEV)
    env = BatchedMVCEnv(len(ev), 60)
    env.load(ev.A, ev.n)
    x, R, v, m = env.observe()
    with torch.no_grad():
        lc, vc, _ = pol(x, R, v, m)
        lg, vg, _ = pol_gpu(x.to(DEV), R.to(DEV), v.to(DEV), m.to(DEV))
    legal = m
    assert torch.allclose(lc[legal], lg.cpu()[legal], atol=1e-4, rtol=1e-4)
    assert torch.allclose(vc, vg.cpu(), atol=1e-4, rtol=1e-4)
    cpu_cov = rollout_covers(pol, ev.A, ev.n)
    gpu_cov = rollout_covers(pol_gpu, ev.A.to(DEV), ev.n.to(DEV), DEV).cpu()
    # argmax ties broken by rounding can flip a step on a few graphs; the cover sizes must agree almost always
    assert (cpu_cov == gpu_cov).float().mean() >= 0.97


def _gpu_run(mid):
    cfg = small_cfg()
    m, enc, ov = make_method(mid, cfg, 0, sig_norm=sig_norm())
    if hasattr(m, "cal_draws"):
        m.cal_draws, m.W = 50, 64
    ev = {n: GraphPool.load(ROOT, "eval", n, limit=10, device=DEV) for n in ("ER", "BA", "WS", "SBM", "GRID")}
    cache = {}
    tp = lambda n: cache.setdefault(n, GraphPool.load(ROOT, "train", n, limit=300, device=DEV))
    return ProtocolRun(m, enc, "P1", 0, cfg, 0, tp, ev, device=DEV, n_envs=16, rollout_len=16,
                       budget=4 * 256, ppo_overrides=ov, eval_every=2048, dense_every=1024, dense_window=2048)


@cuda
@need_pools
@pytest.mark.parametrize("mid", ["M1", "M2", "M3", "M5", "M6", "M7", "M9", "M10", "M11", "M13", "M14"])
def test_every_method_type_runs_on_cuda_with_exact_budget(mid):
    run = _gpu_run(mid).run()
    res = run.result()
    assert res["per_regime_transitions"] == [1024] * 5
    P = np.array(run.p_matrix(["ER", "BA", "WS", "SBM", "GRID"]))
    assert np.isfinite(P).all() and (P > 0).all() and (P <= 1).all()
    assert all(torch.isfinite(p).all() for p in run.policy.parameters())
    assert all(np.isfinite(r.get("pg", 0.0)) and np.isfinite(r.get("extra", 0.0)) for r in res["train_log"])


@cuda
@need_pools
@pytest.mark.parametrize("mid", ["M1", "M7", "M11"])
def test_checkpoint_resume_on_cuda(mid):
    full = _gpu_run(mid).run()
    a = _gpu_run(mid).run(until_update=4)
    b = _gpu_run(mid)
    b.load_state_dict(copy.deepcopy(a.state_dict()))
    b.run()
    diff = max(float((p - q).abs().max()) for p, q in zip(full.policy.parameters(), b.policy.parameters()))
    assert diff <= 1e-4, diff
    for k in full.rows:
        for c in full.rows[k]["p"]:
            assert abs(full.rows[k]["p"][c] - b.rows[k]["p"][c]) <= 0.02


@cuda
@need_pools
@pytest.mark.parametrize("mid", ["M1", "M7", "M11", "A5"])
def test_c1_cost_track_runs_on_cuda(mid):
    from test_costs import C1, C1_ROOT, need_c1
    if not (C1_ROOT / "manifest_c1.json").exists():
        pytest.skip("C1 pools not built")
    from cgrl.pilot.jobs import Pools
    P = Pools([ROOT, C1_ROOT], DEV)
    cfg = small_cfg()
    m, enc, ov = make_method(mid, cfg, 0, sig_norm=sig_norm())
    if hasattr(m, "cal_draws"):
        m.cal_draws, m.W = 50, 64
    run = ProtocolRun(m, enc, "C1", 0, cfg, 0, lambda n: P(n, limit=300), {n: P(n, "eval", limit=10) for n in C1},
                      device=DEV, n_envs=16, rollout_len=16, budget=1024, ppo_overrides=ov,
                      eval_every=2048, dense_every=1024, dense_window=2048).run()
    assert run.trainer.env.costs and run.result()["per_regime_transitions"] == [1024] * 5
    P_ = np.array(run.p_matrix(run.result()["sequence"]))
    assert np.isfinite(P_).all() and (P_ > 0).all() and (P_ <= 1).all()


@cuda
@need_pools
@pytest.mark.parametrize("frozen", [False, True])
def test_stage1_expert_and_pair_on_cuda(tmp_path, frozen):
    from cgrl.stage1 import runs
    small = dict(device="cuda", n_envs=16, rollout_len=16, budget=1024, limit=300, eval_limit=10, threads=1)
    ej = dict(small, kind="s1_expert", regime="ER", encoder="gin_dense", seed=0, roots=[str(ROOT)],
              artifact=str(tmp_path / "e.pt"))
    er = runs.expert(ej, DEV)
    pj = dict(small, kind="s1_pair", A="ER", B="SBM", encoder="gin_dense", frozen=frozen, seed=0,
              roots=[str(ROOT)], expert_artifact=ej["artifact"])
    pr = runs.pair(pj, DEV)
    assert er["finite"] and pr["finite"] and pr["start_minus_expert"] == 0.0
    assert pr["transitions_B"] == pr["U"] * 256 and 0 < pr["p_B_final"] <= 1
