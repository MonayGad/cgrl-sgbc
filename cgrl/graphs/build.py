"""Phase 1 builder: graph pools, signatures, exact MVC solutions, heuristic baselines, checks.

Usage (Kaggle N01, CPU):
    python -m cgrl.graphs.build --out /kaggle/working/cgrl-pools --workers 4
Local smoke run (1% of the pool sizes):
    python -m cgrl.graphs.build --out data/pools-smoke --workers 4 --scale 0.01

Output layout:
    train/<regime>.npz       adj (packed), n, sig, wl_hash
    supervised/<regime>.npz  + opt, lb, optimal, cover (packed), greedy, matching, approx2
    eval/<regime>.npz        same as supervised; graphs never seen in train/ or supervised/
    sig_norm.npz             per-dimension mean / std of signatures over the main training pools
    checks.json              validation results (the build fails if a hard check fails)
    manifest.json            file hashes, counts, config hash, code commit, versions, seed scheme
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..config import config_hash, load_configs
from ..heuristics import greedy_max_degree, two_approx_matching
from .exact import exact_mvc, is_cover
from .generators import generate
from .pools import graph_seed, pack, save_npz, sha256_file, to_adjacency
from .signatures import DIM, SLICES, signature, wl_graph_hash

CHUNK = 500
EXACT_TIME_LIMIT_SMALL = 120.0   # n <= 60: must reach proven optimality well inside this
EXACT_TIME_LIMIT_LARGE = 10.0    # n > 60 (robustness): best solution + lower bound
MAX_DISJOINT_TRIES = 200         # redraws of an evaluation graph that duplicates a training graph


# --------------------------------------------------------------------------- regime lists
def drift_regimes(cfg) -> dict[str, dict]:
    """WS beta pools for the parametric P3 segments (mixture segments reuse the anchor pools)."""
    p3 = cfg["protocols"]["P3"]
    k_pts = p3["points_per_segment"]
    ws = cfg["families"]["main"]["WS"]
    out = {}
    for seg in p3["parametric_segments"]:
        lo, hi = sorted((seg["start"], seg["end"]))
        for k in range(1, k_pts + 1):
            beta = round(lo + (hi - lo) * k / k_pts, 6)
            params = dict(ws["params"], beta=beta)
            out[f"WSdrift_b{beta:.4f}"] = {"generator": ws["generator"], "params": params}
    return out


def build_lists(cfg, scale: float):
    fam = cfg["families"]
    sizes = fam["pools"]
    s = lambda k: max(2, int(math.ceil(sizes[k] * scale)))
    graded = {}
    for g in fam["graded"].values():
        graded.update(g["variants"])

    train = {}
    for sec in ("main", "p4", "tuning"):
        for r, spec in fam[sec].items():
            train[r] = (spec, s("train_main"))
    for r, spec in {**graded, **fam["size_base"]}.items():
        train[r] = (spec, s("train_graded"))
    for r, spec in drift_regimes(cfg).items():
        train[r] = (spec, s("train_drift_point"))

    supervised = {r: (spec, s("supervised")) for sec in ("main", "p4") for r, spec in fam[sec].items()}

    evaluation = {}
    for sec in ("main", "p4", "tuning", "size_base"):
        for r, spec in fam[sec].items():
            evaluation[r] = (spec, s("eval"))
    for r, spec in graded.items():
        evaluation[r] = (spec, s("eval"))
    for r, spec in fam["robustness"].items():
        if spec["generator"] != "topology_zoo":          # TZOO: separate dataset before Phase 9
            evaluation[r] = (spec, s("eval"))
    return train, supervised, evaluation


# --------------------------------------------------------------------------- worker
_EXCLUDE: set[int] = set()


def _init(exclude):
    global _EXCLUDE
    _EXCLUDE = exclude
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _work(unit):
    kind, regime, spec, n_max, n_range, start, end = unit
    rec = {k: [] for k in ("adj", "n", "sig", "wl_hash", "opt", "lb", "optimal", "cover",
                           "greedy", "matching", "approx2", "valid", "in_train")}
    skipped = 0
    for i in range(start, end):
        salt = 0
        while True:
            rng = np.random.default_rng(graph_seed(regime, kind, i, salt))
            G = generate(spec, rng, n_range)
            n = G.number_of_nodes()
            A_full = to_adjacency(G, n_max)
            A = A_full[:n, :n]
            h = wl_graph_hash(A)
            if kind == "eval" and h in _EXCLUDE and salt < MAX_DISJOINT_TRIES:
                salt += 1; skipped += 1
                continue
            break
        # True only for regimes with too few distinct graphs (e.g. the WS beta=0 ring lattice has
        # one graph per n); these are reported in checks.json and not counted as leakage.
        rec["in_train"].append(kind == "eval" and h in _EXCLUDE)
        rec["adj"].append(pack(A_full)); rec["n"].append(n)
        rec["sig"].append(signature(A)); rec["wl_hash"].append(h)
        if kind in ("eval", "supervised"):
            tl = EXACT_TIME_LIMIT_SMALL if n <= 60 else EXACT_TIME_LIMIT_LARGE
            gcov = greedy_max_degree(A)
            cover, obj, lb, optimal = exact_mvc(A, time_limit=tl, seed=0, hint=gcov)
            g = int(gcov.sum())
            mcov, msize = two_approx_matching(A, np.random.default_rng(graph_seed(regime, kind + "-match", i)))
            cpad = np.zeros(n_max, dtype=bool); cpad[:n] = cover
            rec["opt"].append(obj); rec["lb"].append(lb); rec["optimal"].append(optimal)
            rec["cover"].append(np.packbits(cpad)); rec["greedy"].append(g)
            rec["matching"].append(msize); rec["approx2"].append(int(mcov.sum()))
            rec["valid"].append(is_cover(A, cover) and obj <= g and obj >= msize)
    return kind, regime, start, rec, skipped


def _run(units, workers, exclude=frozenset()):
    if workers <= 1:
        _init(set(exclude))
        return [_work(u) for u in units]
    with Pool(workers, initializer=_init, initargs=(set(exclude),)) as p:
        return p.map(_work, units, chunksize=1)


def _units(kind, table, cfg):
    d = cfg["families"]["defaults"]
    out = []
    for r, (spec, count) in table.items():
        n_max = spec.get("n_max", d["n_max"])
        for a in range(0, count, CHUNK):
            out.append((kind, r, spec, n_max, tuple(d["n_range"]), a, min(count, a + CHUNK)))
    return out


def _collect(results, kind):
    by = {}
    skipped = {}
    for k, r, start, rec, sk in results:
        if k != kind:
            continue
        by.setdefault(r, []).append((start, rec))
        skipped[r] = skipped.get(r, 0) + sk
    merged = {}
    for r, parts in by.items():
        parts.sort(key=lambda t: t[0])
        keys = ["adj", "n", "sig", "wl_hash"] + (
            ["opt", "lb", "optimal", "cover", "greedy", "matching", "approx2", "valid"] if kind != "train" else []) + (
            ["in_train"] if kind == "eval" else [])
        merged[r] = {key: np.array([x for _, rec in parts for x in rec[key]],
                                   dtype=np.uint64 if key == "wl_hash" else None) for key in keys}
        merged[r]["n"] = merged[r]["n"].astype(np.int16)
        merged[r]["sig"] = merged[r]["sig"].astype(np.float32)
        merged[r]["wl_hash"] = merged[r]["wl_hash"].astype(np.uint64)
    return merged, skipped


# --------------------------------------------------------------------------- checks
def _mean_degree(pool) -> float:
    from .pools import unpack
    n_max = int(round(math.sqrt(pool["adj"].shape[1] * 8)))
    A = unpack(pool["adj"], n_max)
    return float((A.sum(axis=(1, 2)) / pool["n"]).mean())


def run_checks(cfg, train, sup, ev, skipped, ev_spec=None) -> dict:
    ev_spec = ev_spec or {}
    fam = cfg["families"]
    checks = {"hard_failures": [], "regimes": {}}
    target = fam["defaults"]["mean_degree"]
    for r, pool in {**train}.items():
        md = _mean_degree(pool)
        checks["regimes"][r] = {"train_count": int(len(pool["n"])), "mean_degree": round(md, 3),
                                "n_min": int(pool["n"].min()), "n_max": int(pool["n"].max())}
    # mean degree of the main families (GRID is exempt: a planar lattice with deletions has mean degree ~3)
    for r in fam["main"]:
        md = checks["regimes"][r]["mean_degree"]
        ok = abs(md - target) <= 0.3
        checks["regimes"][r]["mean_degree_check"] = "pass" if ok else ("exempt (lattice)" if r == "GRID" else "FAIL")
        if not ok and r != "GRID":
            checks["hard_failures"].append(f"{r}: mean degree {md} not within {target}±0.3")
    # exact solutions
    for kind, table in (("supervised", sup), ("eval", ev)):
        for r, pool in table.items():
            n = pool["n"]
            small = n <= 60
            c = {"count": int(len(n)), "all_valid": bool(pool["valid"].all()),
                 "all_optimal_n_le_60": bool(pool["optimal"][small].all()) if small.any() else None,
                 "non_optimal_large": int((~pool["optimal"][~small]).sum()),
                 "mean_opt": round(float(pool["opt"].mean()), 3),
                 "mean_greedy_ratio": round(float((pool["opt"] / pool["greedy"]).mean()), 4)}
            if kind == "eval":
                c["salts_skipped_for_disjointness"] = int(skipped.get(r, 0))
                c["distinct_graphs_in_eval"] = int(len(np.unique(pool["wl_hash"])))
                c["unavoidable_overlap_with_training"] = int(pool["in_train"].sum())
            checks["regimes"].setdefault(r, {})[kind] = c
            if not c["all_valid"]:
                checks["hard_failures"].append(f"{kind}/{r}: invalid cover or bound violation")
            if c["all_optimal_n_le_60"] is False:
                checks["hard_failures"].append(f"{kind}/{r}: CP-SAT did not prove optimality for some n<=60 graph")
    # disjointness: no evaluation graph (WL hash) appears in any training or supervised pool
    seen = set()
    for t in (train, sup):
        for pool in t.values():
            seen.update(int(h) for h in pool["wl_hash"])
    # an overlap is leakage unless the worker could not find a fresh graph in MAX_DISJOINT_TRIES draws
    overlap = sum(int(h) in seen and not flag for pool in ev.values()
                  for h, flag in zip(pool["wl_hash"], pool["in_train"]))
    checks["eval_overlap_with_training"] = overlap
    checks["regimes_with_unavoidable_overlap"] = {
        r: int(p["in_train"].sum()) for r, p in ev.items() if p["in_train"].any()}
    if overlap:
        checks["hard_failures"].append(f"{overlap} evaluation graphs also appear in training/supervised pools")
    for r, k in checks["regimes_with_unavoidable_overlap"].items():
        spec = ev_spec.get(r, {})
        deterministic = spec.get("generator") == "watts_strogatz" and spec.get("params", {}).get("beta") == 0.0
        if not deterministic:
            checks["hard_failures"].append(f"eval/{r}: {k} graphs could not be made disjoint from training")
    return checks


# --------------------------------------------------------------------------- main
def _code_commit() -> str:
    for p in (Path(__file__).resolve().parents[2] / "COMMIT",):
        if p.exists():
            return p.read_text().strip()
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[2]).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of the configured pool sizes (smoke tests)")
    args = ap.parse_args(argv)

    t0 = time.time()
    cfg = load_configs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_t, sup_t, ev_t = build_lists(cfg, args.scale)

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    log(f"train: {len(train_t)} regimes, {sum(c for _, c in train_t.values())} graphs")
    train, _ = _collect(_run(_units("train", train_t, cfg), args.workers), "train")
    log(f"supervised: {len(sup_t)} regimes, {sum(c for _, c in sup_t.values())} graphs (exact MVC)")
    sup, _ = _collect(_run(_units("supervised", sup_t, cfg), args.workers), "supervised")

    exclude = set()
    for t in (train, sup):
        for pool in t.values():
            exclude.update(int(h) for h in pool["wl_hash"])
    log(f"eval: {len(ev_t)} regimes, {sum(c for _, c in ev_t.values())} graphs (exact MVC, disjoint)")
    ev, skipped = _collect(_run(_units("eval", ev_t, cfg), args.workers, exclude), "eval")

    log("checks")
    checks = run_checks(cfg, train, sup, ev, skipped, {r: spec for r, (spec, _) in ev_t.items()})

    log("writing files")
    files = {}
    for kind, table in (("train", train), ("supervised", sup), ("eval", ev)):
        for r, pool in table.items():
            path = out / kind / f"{r}.npz"
            save_npz(path, **pool)
            files[str(path.relative_to(out)).replace("\\", "/")] = None
    main_sig = np.concatenate([train[r]["sig"] for r in cfg["families"]["main"]])
    save_npz(out / "sig_norm.npz", mean=main_sig.mean(0), std=main_sig.std(0) + 1e-6)
    files["sig_norm.npz"] = None
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    files["checks.json"] = None
    for f in files:
        files[f] = sha256_file(out / f)

    manifest = {
        "phase": 1,
        "code_commit": _code_commit(),
        "config_hash": config_hash(cfg),
        "scale": args.scale,
        "seed_scheme": "blake2b(f'{regime}|{split}|{index}|{salt}') & (2**63-1); split in {train, supervised, eval}",
        "signature_layout": {k: [v.start, v.stop] for k, v in SLICES.items()},
        "signature_dim": DIM,
        "drift_regimes": list(drift_regimes(cfg)),
        "counts": {k: {r: int(len(p["n"])) for r, p in t.items()}
                   for k, t in (("train", train), ("supervised", sup), ("eval", ev))},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "networkx": __import__("networkx").__version__,
                     "ortools": __import__("ortools").__version__, "platform": platform.platform()},
        "build_seconds": round(time.time() - t0, 1),
        "hard_failures": checks["hard_failures"],
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"done: {len(files)} files, hard failures: {len(checks['hard_failures'])}")
    if checks["hard_failures"]:
        for f in checks["hard_failures"]:
            print("HARD FAILURE:", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
