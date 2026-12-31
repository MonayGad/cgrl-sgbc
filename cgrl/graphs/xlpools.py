"""Pools of larger graphs with C1 costs (pre-registration Amendment 20): 80-120 nodes, n_max = 120.

train/<topology>.npz           10,000 graphs per family: adjacency, n, signature (costs are computed when loaded)
eval/C1_<topology>_<cost>.npz  100 graphs per family, costs, exact minimum-weight cover (integer program,
                               proven optimal for every graph), weighted greedy

    python -m cgrl.graphs.xlpools --out data/xl-pools [--workers 6] [--train 10000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..config import load_configs
from ..env.costs import parse_c1, pool_costs, weighted_greedy
from .build import CHUNK, _collect, _work
from .exact import is_cover
from .pools import unpack

N_RANGE, N_MAX = (80, 120), 120
TRAIN, EVAL = 10_000, 100
TIME_LIMIT = 300.0


def milp_weighted(a: np.ndarray, w: np.ndarray, time_limit: float = TIME_LIMIT):
    """Exact minimum-weight vertex cover as an integer program (HiGHS), costs x 1000 as integers.
    Returns (cost, proven optimal, cover bool[n])."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    u, v = np.nonzero(np.triu(a, 1))
    m, wi = len(u), np.round(w * 1000)
    M = coo_matrix((np.ones(2 * m), (np.r_[np.arange(m), np.arange(m)], np.r_[u, v])), shape=(m, len(a)))
    r = milp(wi, constraints=LinearConstraint(M, lb=1), integrality=np.ones(len(a)), bounds=Bounds(0, 1),
             options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if r.x is None:
        raise RuntimeError(f"no cover found: {r.message}")
    cover = r.x > 0.5
    return float(wi[cover].sum()) / 1000.0, r.status == 0, cover


def _solve(args):
    a, w = args
    opt, proven, cover = milp_weighted(a, w)
    return opt, proven, cover, weighted_greedy(a, w)


def digest(arr) -> str:
    h = hashlib.sha256()
    for k in ("adj", "n", "w", "opt"):
        if k in arr:
            x = np.ascontiguousarray(arr[k])
            h.update(f"{k}{x.dtype}{x.shape}".encode()); h.update(x.tobytes())
    return h.hexdigest()


def digests(root) -> dict:
    out = {}
    for p in sorted(Path(root).glob("*/*.npz")):
        with np.load(p) as z:
            out[f"{p.parent.name}/{p.stem}"] = digest({k: z[k] for k in z.files})
    return out


def build(out, workers=1, train=TRAIN, evaluation=EVAL):
    t0, out = time.time(), Path(out)
    cfg = load_configs()
    main, c1 = cfg["families"]["main"], cfg["protocols"]["C1"]["map"]
    # "train" is build.py's name for a pool without the unit-cost optimum; the regime names keep the seeds apart
    units = [("train", f"{tag}_{f}", dict(main[f], n_range=list(N_RANGE)), N_MAX, N_RANGE, a, min(k, a + CHUNK))
             for f in main for tag, k in (("XLTRAIN", train), ("XLEVAL", evaluation)) for a in range(0, k, CHUNK)]
    checks = {}
    for sub in ("train", "eval"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        got, _ = _collect(pool.map(_work, units, chunksize=1), "train")
        print(f"[{time.time() - t0:.0f}s] graphs", flush=True)
        for f in main:
            tr, ev = got[f"XLTRAIN_{f}"], got[f"XLEVAL_{f}"]
            np.savez_compressed(out / "train" / f"{f}.npz", adj=tr["adj"], n=tr["n"], sig=tr["sig"])
            topo, pattern = parse_c1(c1[f]); assert topo == f
            A, n = unpack(ev["adj"], N_MAX), ev["n"].astype(int)
            W = pool_costs(A, n, topo, pattern, "xl-eval")
            res = pool.map(_solve, [(A[g, :n[g], :n[g]], W[g, :n[g]].astype(np.float64)) for g in range(len(n))])
            covers = np.zeros((len(n), N_MAX), dtype=bool)
            for g, r in enumerate(res):
                covers[g, :n[g]] = r[2]
            opt, greedy = np.array([r[0] for r in res]), np.array([r[3] for r in res])
            np.savez_compressed(out / "eval" / f"{c1[f]}.npz", adj=ev["adj"], n=ev["n"], sig=ev["sig"], w=W,
                                opt=opt.astype(np.float32), greedy=greedy.astype(np.float32), cover=np.packbits(covers, axis=-1))
            checks[f] = {"train": len(tr["n"]), "eval": len(n), "n_min": int(min(tr["n"].min(), n.min())),
                         "n_max": int(max(tr["n"].max(), n.max())),
                         "mean_degree": round(float(unpack(tr["adj"][:2000], N_MAX).sum((1, 2)).sum() / tr["n"][:2000].astype(int).sum()), 3),
                         "proven_optimal": int(sum(r[1] for r in res)),
                         "valid_covers": int(sum(is_cover(A[g, :n[g], :n[g]], covers[g, :n[g]]) for g in range(len(n)))),
                         "eval_graphs_in_train": int(np.isin(ev["wl_hash"], tr["wl_hash"]).sum()),
                         "greedy_p": round(float((opt / greedy).mean()), 4)}
            print(f"[{time.time() - t0:.0f}s] {f}: {checks[f]}", flush=True)
    bad = [f for f, c in checks.items() if c["proven_optimal"] != c["eval"] or c["valid_covers"] != c["eval"] or c["eval_graphs_in_train"]]
    man = {"what": "larger graphs with C1 costs, Amendment 20", "n_range": list(N_RANGE), "n_max": N_MAX, "checks": checks,
           "hard_failures": bad, "digests": digests(out)}
    (out / "manifest_xl.json").write_text(json.dumps(man, indent=1))
    assert not bad, bad
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--train", type=int, default=TRAIN); ap.add_argument("--eval", type=int, default=EVAL)
    a = ap.parse_args()
    build(a.out, a.workers, a.train, a.eval)
