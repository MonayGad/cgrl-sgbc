"""Phase 9: robustness and generalization of the Phase 8 checkpoints, evaluation only (Amendment 14).

One job per Phase 8 run. It loads the run's end-of-regime checkpoints, checks each one by reproducing a
p value recorded during training, then evaluates it with greedy decoding on every test set.

p is OPT / |cover| per graph. Where CP-SAT did not prove optimality (n > 60 only), `opt` is the best
solution found and `lb` its lower bound, so the true p lies in [lb/|cover|, opt/|cover|]; both ends are
reported ("p" and "p_lb"). C1 policies, which read a node-cost feature, are given unit costs on these
unweighted test sets.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..config import load_configs
from ..env.streams import GraphPool
from ..graphs.pools import load_pool
from ..rl.evaluate import rollout_covers

TEST_SETS = ["ER_n80", "ER_n160", "BA_n80", "BA_n160", "RR4", "TZOO_in", "TZOO_large",
             "NOISE_ER", "NOISE_BA", "NOISE_WS", "NOISE_SBM", "NOISE_GRID"]
REPRO_TOL = 1e-6          # N03: repeat difference 0.0 on the same GPU type

# content digests of the Phase 9 pools built locally by cgrl.stage2.p9pools (Amendment 14)
P9_EXPECTED: dict[str, str] = {
    "TZOO_in": "a07580adbce356e181d417a4310a072b227fad69221ad7950c6a6090b2f5b174",
    "TZOO_large": "0f6231bc494cd45032460b58e8a732ceff7a04772924a725da71c57db427a3b5",
    "NOISE_ER": "def0c1eea6cf82b9eb75241a88c43db04441672eea7f5827fdd7ce0ef8e1368c",
    "NOISE_BA": "e30428b5a587e5f2ecd62bd1496ac167c48ad387770cb650f1dfc1087c0e0ae3",
    "NOISE_WS": "2cdab54e1998c2832d7677ac981051c38e1e84653194cec9caec6dd76865d849",
    "NOISE_SBM": "b9129834a538f10081d57e60e0afdbc3afb9911c5a16154df97a6612f85ed3de",
    "NOISE_GRID": "d5e94fbb9c242845cb8bc475e89f801d8e4605b2b083de49ebc543f4fbc5fded",
}


def find_pool(roots, name) -> Path:
    for r in roots:
        p = Path(r) / "eval" / f"{name}.npz"
        if p.exists():
            return p
    raise FileNotFoundError(f"eval/{name}.npz in {roots}")


def load_test_pool(roots, name, dev, limit=None) -> GraphPool:
    arr = load_pool(find_pool(roots, name))
    if limit is not None:                              # tests only
        arr = {k: v[:limit] for k, v in arr.items()}
    n_max = int(round(math.sqrt(arr["adj"].shape[1] * 8)))
    pool = GraphPool.from_arrays(name, arr, n_max, device=dev)
    pool.lb = torch.from_numpy(arr["lb"].astype(np.int64)).to(pool.A.device)
    pool.proven = torch.from_numpy(arr["optimal"].astype(bool)).to(pool.A.device)
    return pool


def pool_digest(path) -> str:
    import hashlib
    z = load_pool(Path(path))
    h = hashlib.sha256()
    for k in ("adj", "n", "opt", "lb", "optimal"):
        h.update(k.encode()); h.update(np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


def p9_digests(roots) -> dict:
    return {n: pool_digest(find_pool(roots, n)) for n in TEST_SETS if n.startswith(("TZOO", "NOISE"))}


# ---------------------------------------------------------------- models
def build_model(res: dict, cfg: dict, dev):
    m = cfg["ppo"]["model"]
    if str(res["method_id"]).startswith("SupGNN"):
        from ..supervised.sup_gnn import SupGNN
        return SupGNN(m["hidden"], m["layers"]).to(dev)
    from ..models.policy import ActorCritic
    return ActorCritic(res.get("encoder", "gin_dense"), m["hidden"], m["layers"],
                       costs=res["protocol"] == "C1").to(dev)


@torch.no_grad()
def covers(model, res, pool: GraphPool, dev, unit_costs: bool):
    """Cover size per graph (C1 policies: cost with unit costs = size)."""
    if str(res["method_id"]).startswith("SupGNN"):
        from ..supervised.sup_gnn import decode_covers
        return decode_covers(model, pool.A, pool.n, device=dev).float()
    w = pool.w
    if w is None and unit_costs:
        w = torch.ones(pool.A.shape[:2], dtype=torch.float32, device=pool.A.device)
    return rollout_covers(model, pool.A, pool.n, dev, None, w).float()


def score(sizes: torch.Tensor, pool: GraphPool) -> dict:
    p = pool.opt.float().to(sizes.device) / sizes
    p_lb = pool.lb.float().to(sizes.device) / sizes
    proven = pool.proven.to(sizes.device)
    # below a proven optimum is impossible: it would mean an evaluation bug
    assert bool((p[proven] <= 1.0 + 1e-6).all()), "cover smaller than a proven OPT: evaluation bug"
    return {"p": float(p.mean()), "p_lb": float(p_lb.mean()),
            "p_proven_only": float(p[proven].mean()) if bool(proven.any()) else None,
            "beats_best_known": int((p > 1.0 + 1e-6).sum()), "graphs": int(len(p))}


# ---------------------------------------------------------------- the job
def p9(job, dev):
    """job: id, phase8_id, record (done-marker json of the Phase 8 run), ckpt (its .pt), roots, [sets]."""
    t0 = time.time()
    cfg = load_configs()
    rec = json.loads(Path(job["record"]).read_text())
    res = rec["result"]
    assert rec["job"]["id"] == job["phase8_id"], (rec["job"]["id"], job["phase8_id"])
    blob = torch.load(job["ckpt"], map_location="cpu", weights_only=True)
    ckpts = blob["ckpts"]
    assert sorted(int(k) for k in ckpts) == sorted(int(k) for k in res["rows"]), "checkpoints != recorded rows"
    from ..stage1.runs import _pools
    P = _pools(job, dev)
    sets = job.get("sets", TEST_SETS)
    pools = {s: load_test_pool(job["roots"], s, dev, job.get("test_limit")) for s in sets}
    model = build_model(res, cfg, dev)
    check_name = res["eval_names"][0]
    check_pool = P(check_name, "eval", limit=job.get("eval_limit"))   # tests only: eval_limit
    out, repro = {}, {}
    for k in sorted(ckpts, key=int):
        model.load_state_dict({kk: v.to(dev) for kk, v in ckpts[k].items()}, strict=True)
        model.eval()
        sizes = covers(model, res, check_pool, dev, unit_costs=False)
        p_check = float((check_pool.opt.float().to(sizes.device) / sizes).mean())   # C1: weighted opt / cost
        recorded = float(res["rows"][str(k)][check_name])
        repro[str(k)] = {"set": check_name, "recorded": recorded, "now": p_check, "diff": abs(p_check - recorded)}
        out[str(k)] = {s: score(covers(model, res, pools[s], dev, unit_costs=res["protocol"] == "C1"), pools[s])
                       for s in sets}
    max_diff = max(v["diff"] for v in repro.values())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {"phase8_id": job["phase8_id"], "method_id": res["method_id"], "protocol": res["protocol"],
            "order": res.get("order"), "seed": res["seed"], "checkpoints": out, "repro": repro,
            "repro_max_diff": max_diff, "repro_ok": max_diff <= job.get("repro_tol", REPRO_TOL),
            "seconds": time.time() - t0, "torch": torch.__version__}


KINDS = {"p9": p9}


# ---------------------------------------------------------------- job list
def p9_jobs(phase8_jobs: list[dict], src_dirs: list, out, roots, shard_ids=None) -> list[dict]:
    """One p9 job per Phase 8 run found in src_dirs (each a Phase 8 output folder with done/ and ckpts/).
    Raises if a run of the shard has no record or no checkpoint."""
    want = [j for j in phase8_jobs if shard_ids is None or j["id"] in shard_ids]
    jobs, missing = [], []
    for j in want:
        rec = ck = None
        for d in src_dirs:
            d = Path(d)
            if rec is None and (d / "done" / f"{j['id']}.json").exists():
                rec = d / "done" / f"{j['id']}.json"
            if ck is None and (d / "ckpts" / f"{j['id']}.pt").exists():
                ck = d / "ckpts" / f"{j['id']}.pt"
        if rec is None or ck is None:
            missing.append(j["id"])
            continue
        jobs.append({"id": f"p9__{j['id']}", "kind": "p9", "phase8_id": j["id"], "record": str(rec),
                     "ckpt": str(ck), "roots": list(roots), "seed": j.get("seed", 0), "block": "p9",
                     "deps": []})
    if missing:
        raise FileNotFoundError(f"{len(missing)} Phase 8 runs without a record or checkpoint, e.g. {missing[:5]}")
    return jobs
