"""Evaluation pools for the second problem, Minimum Dominating Set (pre-registration Amendment 20).

The 100 frozen evaluation graphs of the five main families with the exact minimum dominating set (integer
program, proven optimal) and the greedy solution. Training uses the frozen training pools as they are.

    python -m cgrl.graphs.mdspools --pools data/cgrl-pools --out data/mds-pools
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .pools import load_pool, unpack
from .xlpools import digests


def is_dominating(a: np.ndarray, s: np.ndarray) -> bool:
    return bool((s | (a & s[None]).any(1)).all())


def exact_mds(a: np.ndarray, time_limit: float = 300.0):
    """(size, proven optimal, set bool[n]) of a minimum dominating set."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    n = len(a)
    r = milp(np.ones(n), constraints=LinearConstraint((a | np.eye(n, dtype=bool)).astype(float), lb=1),
             integrality=np.ones(n), bounds=Bounds(0, 1), options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if r.x is None:
        raise RuntimeError(r.message)
    s = r.x > 0.5
    return int(s.sum()), r.status == 0, s


def greedy_mds(a: np.ndarray) -> np.ndarray:
    """Always the node that dominates the most undominated nodes (lowest index on ties)."""
    n = len(a)
    c, und, s = (a | np.eye(n, dtype=bool)), np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    while und.any():
        v = int((c & und[None]).sum(1).argmax())
        s[v] = True; und &= ~c[v]
    return s


def _one(a):
    opt, proven, s = exact_mds(a)
    g = greedy_mds(a)
    return opt, proven, s, int(g.sum()), is_dominating(a, s) and is_dominating(a, g)


def build(pools, out, workers=1, families=("ER", "BA", "WS", "SBM", "GRID")):
    out, checks = Path(out), {}
    (out / "eval").mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for f in families:
            arr = load_pool(Path(pools) / "eval" / f"{f}.npz")
            A, n = unpack(arr["adj"], 60), arr["n"].astype(int)
            res = pool.map(_one, [A[g, :n[g], :n[g]] for g in range(len(n))])
            S = np.zeros((len(n), 60), dtype=bool)
            for g, r in enumerate(res):
                S[g, :n[g]] = r[2]
            opt, greedy = np.array([r[0] for r in res]), np.array([r[3] for r in res])
            np.savez_compressed(out / "eval" / f"{f}.npz", adj=arr["adj"], n=arr["n"], sig=arr["sig"], opt=opt, greedy=greedy,
                                cover=np.packbits(S, axis=-1))
            checks[f] = {"graphs": len(n), "proven_optimal": int(sum(r[1] for r in res)), "valid": int(sum(r[4] for r in res)),
                         "mean_opt": float(opt.mean()), "greedy_p": round(float((opt / greedy).mean()), 4)}
            print(f, checks[f], flush=True)
    assert all(c["proven_optimal"] == c["valid"] == c["graphs"] for c in checks.values())
    man = {"what": "minimum dominating sets of the frozen evaluation graphs, Amendment 20", "checks": checks, "digests": digests(out)}
    (out / "manifest_mds.json").write_text(json.dumps(man, indent=1))
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build(a.pools, a.out, a.workers)
