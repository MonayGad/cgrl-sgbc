"""Jobs of the pilot (N02, Phase 4) and of the feasibility check (pre-registration Amendments 1-2).

Every job is a plain dict (JSON) and returns a plain dict, so it can run in a separate process on
one GPU (cgrl.pilot.worker). Kinds:
  throughput  end-to-end transitions/s of one method (rollouts, PPO, BC, evaluation, logging)
  budget      scratch FT-GNN on one tuning family, greedy p at 250k / 500k / 1M / 2M transitions
  cscale      BC and PPO loss magnitudes at the start of regime 2 (fixes the BC loss scale c)
  check       one run of the feasibility check (P1 order 1, seed 900)
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..cl.bc_methods import BCOracle
from ..cl.methods import make_method
from ..cl.runner import ProtocolRun, updates_per_regime
from ..config import load_configs
from ..env.mvc_batched import BatchedMVCEnv
from ..env.costs import parse_c1, pool_costs
from ..env.streams import GraphPool, GraphStream
from ..graphs.pools import load_pool, unpack
from ..models.policy import ActorCritic
from ..rl.evaluate import evaluate_pool
from ..rl.ppo import PPOTrainer

MAIN = ["ER", "BA", "WS", "SBM", "GRID"]
TUNING = ["RGG", "PLC", "RoC"]
BUDGETS = [250_000, 500_000, 1_000_000, 2_000_000]


class Pools:
    """Loads pools by name from the first root that has them (frozen pools first, then extras)."""

    def __init__(self, roots, device):
        self.roots = [Path(r) for r in roots]
        self.dev = device
        self.cache = {}

    def path(self, split, name):
        for r in self.roots:
            p = r / split / f"{name}.npz"
            if p.exists():
                return p
        raise FileNotFoundError(f"{split}/{name}.npz in {self.roots}")

    def __call__(self, name, split="train", limit=None):
        key = (name, split, limit)
        if key not in self.cache:
            c1 = parse_c1(name)
            if c1 is not None and split == "train":
                # C1 training graphs: the frozen topology pool, costs computed from the graph ids
                topo, pattern = c1
                arr = dict(load_pool(self.path("train", topo)))
                k = len(arr["n"]) if limit is None else min(limit, len(arr["n"]))
                A = unpack(arr["adj"][:k], 60)
                arr = {key2: v[:k] for key2, v in arr.items()}
                arr["w"] = pool_costs(A, arr["n"], topo, pattern, "train")
                self.cache[key] = GraphPool.from_arrays(name, arr, 60, device=self.dev)
            else:
                p = self.path(split, name)
                self.cache[key] = GraphPool.load(p.parent.parent, split, name, device=self.dev, limit=limit)
        return self.cache[key]

    def sig_norm(self):
        z = np.load(self.roots[0] / "sig_norm.npz")
        return {"mean": z["mean"], "std": z["std"]}


def _cfg(job):
    cfg = copy.deepcopy(load_configs())
    if job.get("c") is not None:
        cfg["ppo"]["bc"]["loss_scale_c"] = float(job["c"])
    # smoke-test overrides only (local CPU); N02 never sets them, so the config values are used
    if job.get("n_envs"):
        cfg["ppo"]["env"]["n_envs"] = int(job["n_envs"])
    if job.get("rollout_len"):
        cfg["ppo"]["ppo"]["rollout_len"] = int(job["rollout_len"])
    if job.get("calibration"):
        cfg["ppo"]["sgbc"]["calibration_transitions"] = int(job["calibration"])
    if job.get("p1_order"):                       # run 3: P1 order 1 with the G2 fallback substitutions
        cfg["protocols"]["P1"]["orders"][0] = list(job["p1_order"])
    return cfg


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ---------------------------------------------------------------------------------- throughput
def throughput(job, dev):
    """P1 order 1, 16 updates per regime, first 3 regimes (48 updates = 393,216 transitions) with the
    real evaluation schedule, so BC is active for BC-type methods in regimes 2-3. The first update
    (CUDA start-up, allocator warm-up) is timed separately and excluded from the rate."""
    cfg = _cfg(job)
    pools = Pools(job["roots"], dev)
    m, enc, ov = make_method(job["method"], cfg, job.get("seed", 0), sig_norm=pools.sig_norm())
    ev = {n: pools(n, "eval") for n in MAIN}
    B, T = cfg["ppo"]["env"]["n_envs"], cfg["ppo"]["ppo"]["rollout_len"]
    run = ProtocolRun(m, enc, "P1", 0, cfg, job.get("seed", 0), pools, ev, device=dev,
                      budget=16 * B * T, ppo_overrides=ov)
    t0 = time.time()
    run.run(until_update=1); _sync(dev)
    t1 = time.time()
    run.run(until_update=job.get("updates", 48)); _sync(dev)
    t2 = time.time()
    trans = run.trainer.transitions - B * T
    return {"method": job["method"], "n_envs": B, "rollout_len": T, "transitions_timed": trans,
            "seconds_timed": t2 - t1, "warmup_seconds": t1 - t0, "tps": trans / (t2 - t1),
            "evaluations": len(run.evals), "bc_states": _bc_states(m),
            "max_mem_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None}


def _bc_states(m):
    bank = getattr(m, "bank", None)
    if bank is None:
        return None
    return int(sum(len(r["gid"]) for r in bank.regimes.values()))


# ---------------------------------------------------------------------------------- budget
def budget(job, dev):
    """Decision rule 1. Scratch FT-GNN (default values) on one tuning family, tuning seed; greedy
    p on that family's 100 evaluation graphs after round(b / 8192) updates for b in BUDGETS."""
    cfg = _cfg(job)
    pools = Pools(job["roots"], dev)
    seed = job["seed"]
    ppo = dict(cfg["ppo"]["ppo"])
    B, T = cfg["ppo"]["env"]["n_envs"], ppo["rollout_len"]
    torch.manual_seed(seed)
    m = cfg["ppo"]["model"]
    pol = ActorCritic("gin_dense", m["hidden"], m["layers"]).to(dev)
    stream = GraphStream([pools(job["family"])], seed=seed, device=dev)
    tr = PPOTrainer(pol, BatchedMVCEnv(B, stream.n_max, dev, stream), ppo, None, seed=seed, device=dev)
    ev = pools(job["family"], "eval")
    marks = {b: updates_per_regime(b, T, B) for b in job.get("budgets", BUDGETS)}
    out, t0 = {"family": job["family"], "seed": seed, "updates": marks, "p": {}, "transitions": {}}, time.time()
    p0 = evaluate_pool(pol, ev, dev)
    out["p_start"] = p0["p"]
    for b in marks:
        tr.train_updates(marks[b] - tr.updates)
        r = evaluate_pool(pol, ev, dev)
        out["p"][b], out["transitions"][b] = r["p"], tr.transitions
    out["p_greedy_heuristic"] = float((ev.opt.float() / ev.greedy.float()).mean())
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------------- c
def cscale(job, dev):
    """Decision rule 5, on tuning families only. BC-Oracle (M7, middle grid lambda0, c = 1) trains
    regime 1 (RGG) for the per-regime budget; at the boundary it stores its 2,000 states and their
    targets; then the first `probe` updates of regime 2 (PLC) log the PPO loss and the BC loss.
    c = 10 ** round(log10(median |PPO loss| / median BC loss)), so that c * BC and PPO have the same
    order of magnitude at the start of BC (the BC loss is exactly 0 before the policy moves)."""
    cfg = _cfg(job)
    cfg["ppo"]["bc"]["loss_scale_c"] = 1.0
    pools = Pools(job["roots"], dev)
    seed = job["seed"]
    m, enc, ov = make_method("M7", cfg, seed)
    assert isinstance(m, BCOracle) and m.c == 1.0
    ppo = dict(cfg["ppo"]["ppo"])
    B, T = cfg["ppo"]["env"]["n_envs"], ppo["rollout_len"]
    U = updates_per_regime(job["budget"], T, B)
    torch.manual_seed(seed)
    mc = cfg["ppo"]["model"]
    pol = ActorCritic(enc, mc["hidden"], mc["layers"]).to(dev)
    stream = GraphStream([pools(job["regimes"][0])], seed=seed, device=dev)
    tr = PPOTrainer(pol, BatchedMVCEnv(B, stream.n_max, dev, stream), ppo, m, seed=seed, device=dev)
    m.on_regime_start(0, {"name": job["regimes"][0], "updates": U, "n_regimes": 2, "transitions": 0})
    tr.train_updates(U)
    m.on_regime_start(1, {"name": job["regimes"][1], "updates": U, "n_regimes": 2, "transitions": tr.transitions})
    stream.set_pools([pools(job["regimes"][1])])
    log = tr.train_updates(job.get("probe", 10))
    vc, ec = ppo["value_coef"], ppo["entropy_coef"]
    ppo_loss = [abs(s["pg"] + vc * s["vf"] - ec * s["ent"]) for s in log]
    bc_loss = [s.get("extra", 0.0) for s in log]
    ratio = float(np.median(ppo_loss) / max(np.median(bc_loss), 1e-12))
    return {"regimes": job["regimes"], "seed": seed, "updates_regime1": U, "probe_updates": len(log),
            "ppo_loss": ppo_loss, "bc_loss": bc_loss, "pg": [s["pg"] for s in log],
            "vf": [s["vf"] for s in log], "ent": [s["ent"] for s in log],
            "ratio_ppo_over_bc": ratio, "c": float(10 ** round(math.log10(ratio))),
            "bc_states": _bc_states(m)}


# ---------------------------------------------------------------------------------- check
def check(job, dev):
    """One run of the feasibility check: P1 order 1 (or its G2 substitution), seed 900, the pilot's
    budget and c, full environment count and evaluation schedule. Saves per-graph scores at the end
    of every regime, the training log and SGBC's detections."""
    cfg = _cfg(job)
    pools = Pools(job["roots"], dev)
    # Amendment 1: the feasibility check always uses g = 1, whatever Phase 6 later decides
    m, enc, ov = make_method(job["method"], cfg, job["seed"], values={"sgbc.g": "one"}, sig_norm=pools.sig_norm())
    proto = job.get("protocol", "P1")
    from ..cl.runner import build_schedule
    order = list(dict.fromkeys(s.label for s in build_schedule(proto, 0, cfg, 1)))
    ev = {n: pools(n, "eval") for n in order}
    run = ProtocolRun(m, enc, proto, 0, cfg, job["seed"], pools, ev, device=dev,
                      budget=job["budget"], ppo_overrides=ov)
    t0 = time.time()
    run.run(); _sync(dev)
    res = run.result()
    res.update(method_id=job["method"], encoder=enc, seconds=time.time() - t0, budget=job["budget"],
               c=getattr(m, "c", None), order_names=order,
               params_finite=bool(all(torch.isfinite(p).all() for p in run.policy.parameters())))
    for k in ("detections", "tau", "bw"):
        if hasattr(m, k):
            v = getattr(m, k)
            res[k] = list(v) if isinstance(v, list) else (None if v is None else float(v))
    if hasattr(m, "g_mode"):
        res["g"] = m.g_mode                       # Amendment 1: must be "one" (g = 1) in the check
        assert job["method"] not in ("M11", "A5") or m.g_mode == "one"
    return res


KINDS = {"throughput": throughput, "budget": budget, "cscale": cscale, "check": check}


def run_job(job, device="cuda"):
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(job.get("threads", 1))
    return KINDS[job["kind"]](job, dev)
