"""Phase 8 runs (PREREGISTRATION Amendments 6-8).

s2       one method through one protocol (P1-P4, C1) from scratch: every regime trained, 500k
         transitions each (Amendment 8: no regime-1 reuse). Also the ablations A1-A5 and the
         exploratory M11-L1 (Amendment 7: M11 with lambda0 = 1).
joint    the joint multi-task reference: uniform mixture of the union of the protocol's regimes,
         n_segments x 500k transitions (Amendment 8, item 3).
sup      the supervised GNN reference, sequential or joint (Amendment 8, item 4).

Every run saves its policy weights at the end of every regime (Phase 9) to job["ckpt"].
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch

from ..cl.methods import make_method
from ..cl.runner import ProtocolRun
from ..config import load_configs
from ..stage1.runs import _finite, _pools, _sync

L1_VALUES = {"bc.lambda0": 1.0}               # Amendment 7


def eval_names(protocol: str, order: int, cfg: dict) -> list[str]:
    """The regimes a run is evaluated on, in order of first appearance."""
    pc = cfg["protocols"][protocol]
    if "base" in pc:                                   # C1: the base protocol's order, renamed
        base = cfg["protocols"][pc["base"]]
        return [pc["map"][x] for x in base["orders"][order]]
    o = pc["orders"][order]
    if "pattern" in pc:                                # P2: A, B, A, C, B -> A, B, C
        return list(dict.fromkeys(o[x] for x in pc["pattern"]))
    return list(o)


def union_names(protocol: str, cfg: dict) -> list[str]:
    """Joint references: every regime that appears in any order of the protocol."""
    out = []
    for o in range(len(cfg["protocols"][protocol]["orders"])):
        out += eval_names(protocol, o, cfg)
    return list(dict.fromkeys(out))


def _base_cfg(job):
    cfg = copy.deepcopy(load_configs())
    assert "tuned" in cfg, "Phase 8 needs the frozen Phase 7 values (configs/frozen/tuned.yaml)"
    if job.get("calibration"):                         # CPU tests only: shorter SGBC / M9 calibration
        cfg["ppo"]["sgbc"]["calibration_transitions"] = int(job["calibration"])
    return cfg


def _save_ckpts(run, job, extra):
    path = Path(job["ckpt"]); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"ckpts": run.ckpts, "meta": extra}, tmp)
    tmp.replace(path)
    return path.name


def _method(job, cfg, P):
    mid = job["method"]
    if mid == "M11-L1":
        return make_method("M11", cfg, job["seed"], values=dict(L1_VALUES), sig_norm=P.sig_norm())
    return make_method(mid, cfg, job["seed"], sig_norm=P.sig_norm())


def s2(job, dev):
    """job: method, protocol, order, seed, roots, ckpt, [n_envs, rollout_len, budget, limit, eval_limit, calibration]."""
    t0 = time.time()
    cfg = _base_cfg(job)
    P = _pools(job, dev)
    m, enc, ov = _method(job, cfg, P)
    names = eval_names(job["protocol"], job["order"], cfg)
    evs = {n: P(n, "eval", limit=job.get("eval_limit")) for n in names}
    TP = lambda n: P(n, limit=job.get("limit"))
    run = ProtocolRun(m, enc, job["protocol"], job["order"], cfg, job["seed"], TP, evs, device=dev,
                      ppo_overrides=ov, n_envs=job.get("n_envs"), rollout_len=job.get("rollout_len"),
                      budget=job.get("budget"))
    run.run(); _sync(dev)
    res = run.result()
    meta = {"method_id": job["method"], "protocol": job["protocol"], "order": job["order"], "seed": job["seed"],
            "encoder": enc, "eval_names": names}
    res.update(meta, lr=ov.get("lr"), c=getattr(m, "c", None), lambda0=getattr(m, "lam0", None),
               g=getattr(m, "g_mode", None), finite=_finite(run.policy), U=run.U,
               ckpt=_save_ckpts(run, job, meta), seconds=time.time() - t0, torch=torch.__version__)
    for k in ("tau", "bw"):
        if hasattr(m, k):
            v = getattr(m, k)
            res[k] = None if v is None else float(v)
    return res


def joint(job, dev):
    """job: protocol, seed, roots, ckpt, [test options]."""
    t0 = time.time()
    cfg = _base_cfg(job)
    P = _pools(job, dev)
    names = union_names(job["protocol"], cfg)
    from ..jobs import _segments
    key = f"JOINT_{job['protocol']}"
    cfg["protocols"][key] = {"type": "mixture", "regimes": names, "segments": _segments(job["protocol"], cfg["protocols"])}
    from ..cl.base import Method
    m = Method()
    m.name = "Joint"
    evs = {n: P(n, "eval", limit=job.get("eval_limit")) for n in names}
    TP = lambda n: P(n, limit=job.get("limit"))
    run = ProtocolRun(m, "gin_dense", key, 0, cfg, job["seed"], TP, evs, device=dev,
                      n_envs=job.get("n_envs"), rollout_len=job.get("rollout_len"), budget=job.get("budget"))
    run.run(); _sync(dev)
    res = run.result()
    meta = {"method_id": "Joint", "protocol": job["protocol"], "order": None, "seed": job["seed"],
            "encoder": "gin_dense", "eval_names": names}
    res.update(meta, finite=_finite(run.policy), U=run.U, ckpt=_save_ckpts(run, job, meta),
               seconds=time.time() - t0, torch=torch.__version__)
    return res


SUP_EPOCHS, SUP_BATCH, SUP_LR = 10, 128, 1e-3      # Amendment 8, item 4 (code defaults, untuned)


def _sup_eval(model, pool, dev):
    from ..supervised.sup_gnn import decode_covers
    sizes = decode_covers(model, pool.A, pool.n, device=dev).float()
    p = pool.opt.float().to(sizes.device) / sizes
    assert bool((p <= 1.0 + 1e-6).all()), "cover smaller than OPT: evaluation bug"
    return {"p": float(p.mean()), "p_graphs": [round(float(x), 6) for x in p.cpu()]}


def sup(job, dev):
    """job: variant (seq | joint), protocol, order (seq only), seed, roots, ckpt, [sup_limit, epochs, eval_limit]."""
    from ..supervised.sup_gnn import SupGNN, train_epochs
    t0 = time.time()
    cfg = _base_cfg(job)
    P = _pools(job, dev)
    seq = job["variant"] == "seq"
    names = eval_names(job["protocol"], job["order"], cfg) if seq else union_names(job["protocol"], cfg)
    evs = {n: P(n, "eval", limit=job.get("eval_limit")) for n in names}
    tr = {n: P(n, "supervised", limit=job.get("sup_limit")) for n in names}
    epochs = job.get("epochs", SUP_EPOCHS)
    torch.manual_seed(job["seed"])
    m = cfg["ppo"]["model"]
    model = SupGNN(m["hidden"], m["layers"]).to(dev)
    rows, ckpts, opt, losses = {}, {}, None, []
    stages = [[n] for n in names] if seq else [names]
    for i, stage in enumerate(stages):
        opt, ls = train_epochs(model, [tr[n] for n in stage], epochs if seq else epochs * len(names) / len(stage),
                               batch=SUP_BATCH, lr=SUP_LR, seed=job["seed"] * 100 + i, device=dev, opt=opt)
        losses.append(float(np.mean(ls[-20:])))
        out = {n: _sup_eval(model, evs[n], dev) for n in names}
        rows[i] = {"p": {n: o["p"] for n, o in out.items()}, "p_graphs": {n: o["p_graphs"] for n, o in out.items()}}
        ckpts[i] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    _sync(dev)
    path = Path(job["ckpt"]); path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"method_id": f"SupGNN-{job['variant']}", "protocol": job["protocol"], "order": job.get("order"),
            "seed": job["seed"], "eval_names": names}
    torch.save({"ckpts": ckpts, "meta": meta}, path.with_suffix(".tmp")); path.with_suffix(".tmp").replace(path)
    return {**meta, "rows": {k: v["p"] for k, v in rows.items()}, "row_graphs": {k: v["p_graphs"] for k, v in rows.items()},
            "final_loss": losses, "epochs": epochs, "finite": _finite(model), "ckpt": path.name,
            "seconds": time.time() - t0, "torch": torch.__version__}


def _test_sleep(job, dev):
    """Tests of the queue only (hung job, dead worker); never in a Phase 8 job list."""
    import os
    if job.get("die"):
        os._exit(3)
    time.sleep(float(job["seconds"]))
    return {"finite": True, "slept": job["seconds"], "torch": torch.__version__}


KINDS = {"s2": s2, "joint": joint, "sup": sup, "_test_sleep": _test_sleep}


# ------------------------------------------------------------------ preflight (before any queue starts)
def required_files(job, cfg) -> set[tuple[str, str]]:
    """(split, name) of every pool file a job reads."""
    from ..env.costs import parse_c1
    p = job["protocol"]
    if job["kind"] == "joint" or job.get("variant") == "joint":
        names = union_names(p, cfg)
    else:
        names = eval_names(p, job["order"], cfg)
    need = {("eval", n) for n in names}
    for n in names:
        if job["kind"] == "sup":
            need.add(("supervised", n))
        else:
            c1 = parse_c1(n)
            need.add(("train", c1[0] if c1 else n))
    return need


def preflight(jobs, cfg, roots) -> dict:
    """Every pool file every job needs exists in `roots`, and sig_norm is there: checked in seconds,
    before hours of queue time."""
    from ..pilot.jobs import Pools
    P = Pools(roots, "cpu")
    need = set()
    for j in jobs:
        need |= required_files(j, cfg)
    missing = []
    for split, name in sorted(need):
        try:
            P.path(split, name)
        except FileNotFoundError:
            missing.append(f"{split}/{name}.npz")
    if not (Path(roots[0]) / "sig_norm.npz").exists():
        missing.append("sig_norm.npz")
    return {"files_needed": len(need), "missing": missing, "ok": not missing}


C1_DIGEST_KEYS = ("adj", "n", "w", "opt")


def pool_digest(path) -> str:
    """Content hash of a pool file (arrays, not zip bytes): adj, n, costs and optimum."""
    import hashlib
    z = np.load(path)
    h = hashlib.sha256()
    for k in C1_DIGEST_KEYS:
        if k in z.files:
            a = np.ascontiguousarray(z[k])
            h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def c1_digests(root) -> dict:
    return {p.stem: pool_digest(p) for p in sorted((Path(root) / "eval").glob("C1_*.npz"))}


# C1 evaluation pools as built from cgrl-pools v1 by cgrl.pilot.c1pools (local build; costs are a
# fixed function of the graph and its index, optima proven by CP-SAT). Every N08 session checks them.
C1_EXPECTED = {
    "C1_BA_heavy": "6b1263977d236da8c4f0a74b824554efbd62226457d5046c25188898a6f518c0",
    "C1_ER_community": "f7f4f053b9c9a3914d64559ec7d10c1b38fe80ae9dba402233e45e7b94f10fa1",
    "C1_GRID_hub_expensive": "79faa268dad3b3d6f899e45644f468b2ca0760f5cb26b38019f83c2c90a4b655",
    "C1_SBM_heavy": "cbe64c167e20d9b39c705d17248ddef57af36d9570497e80dfcbb5a6b5ee4129",
    "C1_WS_random": "682002382c92071b0ad76348568b2cf2cca8c0173c35bc8cdf9b5170f091bd90",
}
