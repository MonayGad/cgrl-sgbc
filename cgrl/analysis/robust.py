"""Phase 9 analysis (Amendment 14, item 6): long table of every checkpoint x test set, and the summary of the
final checkpoints (IQM with the stratified bootstrap CI of Amendment 12, mean +- std). Exploratory, no tests.

Added after the results were seen (disclosed in the report): on ER_n160 CP-SAT proved only 2 of 100 optima
in 10 s, so p (vs the best known solution) and p_lb (vs the lower bound) are both weak references there.
The greedy max-degree cover of the same graph is therefore also given as a reference for every set.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..graphs.pools import load_pool
from ..stage2.robust import TEST_SETS, find_pool
from .stage2 import iqm_ci, load_shards


def long_table(recs: dict) -> pd.DataFrame:
    rows = []
    for r in recs.values():
        res = r["result"]
        last = max(res["checkpoints"], key=int)
        for k, scores in res["checkpoints"].items():
            for s, v in scores.items():
                rows.append({"phase8_id": res["phase8_id"], "method": res["method_id"], "protocol": res["protocol"],
                             "order": res["order"], "seed": res["seed"], "checkpoint": int(k), "final": k == last,
                             "set": s, "p": v["p"], "p_lb": v["p_lb"], "p_proven_only": v["p_proven_only"],
                             "beats_best_known": v["beats_best_known"], "graphs": v["graphs"],
                             "repro_diff": res["repro"][k]["diff"]})
    return pd.DataFrame(rows)


def greedy_reference(roots) -> dict:
    out = {}
    for s in TEST_SETS:
        z = load_pool(find_pool(roots, s))
        out[s] = {"p": float((z["opt"] / z["greedy"]).mean()), "p_lb": float((z["lb"] / z["greedy"]).mean()),
                  "proven": int(z["optimal"].sum()), "graphs": int(len(z["n"]))}
    return out


def summary(df: pd.DataFrame) -> dict:
    out = {}
    fin = df[df["final"]]
    for (m, proto, s), g in fin.groupby(["method", "protocol", "set"]):
        keys = [(-1 if pd.isna(o) else int(o), int(sd)) for o, sd in zip(g["order"], g["seed"])]
        d = {"n": len(g)}
        for col in ("p", "p_lb"):
            x = g[col].to_numpy(float)
            v, lo, hi = iqm_ci(x, keys)
            d[col] = {"iqm": v, "ci": [lo, hi], "mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0}
        out[f"{m}|{proto}|{s}"] = d
    return out


def run(paths, roots, out_dir) -> dict:
    recs = load_shards(paths)
    df = long_table(recs)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "robustness.parquet", index=False)
    res = {"integrity": {"runs": len(recs), "not_ok": [k for k, r in recs.items() if not r.get("ok")],
                         "checkpoints": int(df.groupby("phase8_id")["checkpoint"].nunique().sum()),
                         "not_reproduced": int((df.drop_duplicates(["phase8_id", "checkpoint"])["repro_diff"] > 1e-6).sum()),
                         "max_repro_diff": float(df["repro_diff"].max()),
                         "commits": sorted({r["job"].get("commit") for r in recs.values()})},
           "beats_best_known_by_set": df.groupby("set")["beats_best_known"].sum().astype(int).to_dict(),
           "greedy_reference": greedy_reference(roots), "final_summary": summary(df)}
    (out_dir / "phase9_summary.json").write_text(json.dumps(res, indent=1))
    return res
