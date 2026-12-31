"""GRID (0% deletion) for run 3 of the feasibility check (pre-registration Amendment 2).

Same generator as GRID with delete_frac = 0.0, same build code and seed rule as Phase 1:
20,000 training graphs and 100 evaluation graphs with exact OPT, redrawn up to 200 times to be
disjoint from training; graphs that stay in training are flagged (`in_train`), as for WS_b0.0.

    python -m cgrl.pilot.grid0 --out DIR [--workers 4] [--scale 1.0]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ..config import load_configs
from ..graphs.build import _code_commit, _collect, _run, _units
from ..graphs.pools import save_npz, sha256_file, unpack

NAME = "GRID_d0.0"
SPEC = {"generator": "grid_deleted", "params": {"delete_frac": 0.0}}


def build(out, workers=1, scale=1.0):
    t0 = time.time()
    cfg = load_configs()
    sizes = cfg["families"]["pools"]
    n_train, n_eval = max(1, int(sizes["train_main"] * scale)), max(1, int(sizes["eval"] * scale))
    out = Path(out)
    train, _ = _collect(_run(_units("train", {NAME: (SPEC, n_train)}, cfg), workers), "train")
    exclude = {int(h) for h in train[NAME]["wl_hash"]}
    ev, skipped = _collect(_run(_units("eval", {NAME: (SPEC, n_eval)}, cfg), workers, exclude), "eval")
    files = {}
    for kind, t in (("train", train), ("eval", ev)):
        path = out / kind / f"{NAME}.npz"
        save_npz(path, **t[NAME])
        files[f"{kind}/{NAME}.npz"] = sha256_file(path)
    e, tr = ev[NAME], train[NAME]
    A = unpack(tr["adj"], cfg["families"]["defaults"]["n_max"])
    deg = A.sum(-1).sum(-1) / tr["n"]
    checks = {
        "train_count": int(len(tr["n"])), "train_distinct": int(len(np.unique(tr["wl_hash"]))),
        "eval_count": int(len(e["n"])), "eval_distinct": int(len(np.unique(e["wl_hash"]))),
        "eval_in_train": int(e["in_train"].sum()), "eval_redraws": int(skipped.get(NAME, 0)),
        "eval_all_valid": bool(e["valid"].all()), "eval_all_proven_optimal": bool(e["optimal"].all()),
        "eval_mean_opt_over_greedy": float((e["opt"] / e["greedy"]).mean()),
        "train_mean_degree": float(deg.mean()), "n_min": int(tr["n"].min()), "n_max": int(tr["n"].max()),
    }
    hard = [k for k in ("eval_all_valid", "eval_all_proven_optimal") if not checks[k]]
    man = {"what": "GRID (0% deletion) for feasibility-check run 3, pre-registration Amendment 2",
           "regime": NAME, "spec": SPEC, "code_commit": _code_commit(), "scale": scale,
           "seed_scheme": "as Phase 1: blake2b(f'{regime}|{split}|{index}|{salt}') & (2**63-1)",
           "checks": checks, "hard_failures": hard, "files": files,
           "build_seconds": round(time.time() - t0, 1)}
    (out / "manifest_grid0.json").write_text(json.dumps(man, indent=2))
    if hard:
        raise RuntimeError(f"GRID_d0.0 hard failures: {hard}")
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.out, a.workers, a.scale), indent=2))


if __name__ == "__main__":
    main()
