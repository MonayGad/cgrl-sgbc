"""Collect what the paper figures need into one folder (built locally, shipped as `cgrl-figures`).

    python -m cgrl.analysis.paper_data <folder with the 6 phase8_shard*_results.json.gz> <out folder>

runs.json keeps, for every sequential Phase 8 run, only the fields the figures read.
"""
from __future__ import annotations

import glob
import json
import shutil
import sys
from pathlib import Path

from .stage2 import load_shards

ROOT = Path(__file__).resolve().parents[2]
FILES = {"results/phase8/final_analysis.json": "final_analysis.json",
         "results/phase9/phase9_summary.json": "phase9_summary.json",
         "results/phase10/secondary_metrics.json": "secondary_metrics.json",
         "results/stage1/pairs.csv": "stage1_pairs.csv",
         "results/stage1/analysis/pair_table.csv": "stage1_pair_table.csv",
         "results/stage1/analysis/verdicts.json": "stage1_verdicts.json"}
FAMILIES = ("ER", "BA", "WS", "SBM", "GRID")
KEEP = ("method_id", "protocol", "order", "seed", "rows", "eval_names", "sequence", "change_times",
        "per_regime_transitions", "transitions", "detections", "tau", "bw", "lr", "lambda0", "torch")


def compact(recs: dict) -> dict:
    out = {}
    for jid, r in recs.items():
        if r["job"]["kind"] != "s2":
            continue
        x = r["result"]
        d = {k: x[k] for k in KEEP if k in x}
        d["evals"] = [{"t": e["transitions"], "p": e["p"]} for e in x["evals"]]
        out[jid] = d
    return out


def main(shards, out):
    out = Path(out); (out / "eval").mkdir(parents=True, exist_ok=True)
    paths = sorted(glob.glob(str(Path(shards) / "phase8_shard*_results.json.gz")))
    assert len(paths) == 6, paths
    recs = load_shards(paths)
    assert len(recs) == 1290, len(recs)
    runs = compact(recs)
    (out / "runs.json").write_text(json.dumps({"runs": runs}, separators=(",", ":")), encoding="utf-8")
    for a, b in FILES.items():
        shutil.copy(ROOT / a, out / b)
    for f in FAMILIES:
        shutil.copy(ROOT / f"data/cgrl-pools/eval/{f}.npz", out / "eval" / f"{f}.npz")
    print(len(runs), "runs;", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
