"""Evaluation pools of the positive-control track C1 (pre-registration Amendment 3).

For each C1 regime: the 100 frozen evaluation graphs of its topology, their node costs
(cgrl/env/costs.py, split "eval"), the exact minimum-weight cover (CP-SAT, must be proven
optimal), the weighted-greedy cost and the local-ratio 2-approximation cost. Written as
eval/C1_<topology>_<pattern>.npz next to the frozen pools' layout, plus manifest_c1.json.

    python -m cgrl.pilot.c1pools --pools DIR --out DIR [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..config import load_configs
from ..env.costs import exact_weighted, local_ratio_2approx, parse_c1, pool_costs, weighted_greedy
from ..graphs.exact import is_cover
from ..graphs.pools import load_pool, save_npz, sha256_file, unpack


def _solve(args):
    a, w = args
    opt, proven, cover = exact_weighted(a, w)
    return opt, proven, cover, weighted_greedy(a, w), local_ratio_2approx(a, w)


def c1_regimes(cfg=None):
    cfg = cfg or load_configs()
    return list(cfg["protocols"]["C1"]["map"].values())


def build(pools_root, out, workers=1, limit=None):
    t0 = time.time()
    out = Path(out)
    files, checks = {}, {}
    with Pool(workers) as pool:
        for name in c1_regimes():
            topo, pattern = parse_c1(name)
            arr = load_pool(Path(pools_root) / "eval" / f"{topo}.npz")
            if limit:
                arr = {k: v[:limit] for k, v in arr.items()}
            N = 60
            A = unpack(arr["adj"], N)
            n = arr["n"].astype(int)
            W = pool_costs(A, n, topo, pattern, "eval")
            res = pool.map(_solve, [(A[g, :n[g], :n[g]], W[g, :n[g]].astype(np.float64)) for g in range(len(n))])
            opt = np.array([r[0] for r in res]); proven = np.array([r[1] for r in res])
            greedy = np.array([r[3] for r in res]); approx2 = np.array([r[4] for r in res])
            covers = np.zeros((len(n), N), dtype=bool)
            valid = np.zeros(len(n), dtype=bool)
            for g, r in enumerate(res):
                covers[g, :n[g]] = r[2]
                valid[g] = is_cover(A[g, :n[g], :n[g]], r[2]) and opt[g] <= greedy[g] * (1 + 1e-6) and opt[g] <= approx2[g] * (1 + 1e-6)   # float32 costs
            new = dict(arr)
            new.update(w=W, opt=opt.astype(np.float32), greedy=greedy.astype(np.float32),
                       approx2=approx2.astype(np.float32), optimal=proven, valid=valid,
                       cover=np.packbits(covers, axis=-1), lb=opt.astype(np.float32))
            new.pop("matching", None)
            path = out / "eval" / f"{name}.npz"
            save_npz(path, **new)
            files[f"eval/{name}.npz"] = sha256_file(path)
            checks[name] = {"graphs": int(len(n)), "all_proven_optimal": bool(proven.all()),
                            "all_valid": bool(valid.all()), "mean_opt_over_greedy": float((opt / greedy).mean()),
                            "mean_opt_over_2approx": float((opt / approx2).mean())}
            print(f"[{time.time() - t0:5.0f}s] {name}: {checks[name]}", flush=True)
    hard = [k for k, c in checks.items() if not (c["all_proven_optimal"] and c["all_valid"])]
    man = {"what": "C1 evaluation pools, pre-registration Amendment 3", "checks": checks, "files": files,
           "hard_failures": hard, "seconds": round(time.time() - t0, 1)}
    (out / "manifest_c1.json").write_text(json.dumps(man, indent=2))
    if hard:
        raise RuntimeError(f"C1 hard failures: {hard}")
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    build(a.pools, a.out, a.workers, a.limit)


if __name__ == "__main__":
    main()


def cost_norm_reference(pools_root, per=2000):
    """Fixed standardization of A5's cost statistics (Amendment 4): mean and std over the first
    `per` training graphs of the 5 main topologies x the 6 cost patterns."""
    import torch
    from ..env.costs import PATTERNS, cost_signature
    rows = []
    for topo in ("ER", "BA", "WS", "SBM", "GRID"):
        arr = load_pool(Path(pools_root) / "train" / f"{topo}.npz")
        A = unpack(arr["adj"][:per], 60); n = arr["n"][:per]
        for pat in PATTERNS:
            W = pool_costs(A, n, topo, pat, "train")
            rows.append(cost_signature(torch.from_numpy(A), torch.from_numpy(n.astype(np.int64)), torch.from_numpy(W)))
    S = torch.cat(rows)
    return {"mean": [round(float(x), 6) for x in S.mean(0)], "std": [round(float(x), 6) for x in S.std(0)]}
