"""Phase 7 session driver (results/tuning/TUNING_SPEC.md, Section 6).

Within one session: ask the planner what to run, run it on the Stage 1 queue, repeat until the
planner says done or the deadline passes. A later session imports the earlier done-markers and
recomputes the same rounds from them.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..stage1 import queue as Q
from .plan import Planner, write_tuned


def finished(out: Path) -> dict:
    """job id -> AP for every finished tuning job (failed jobs have no AP)."""
    res = {}
    for p in (Path(out) / "done").glob("tuning__*.json"):
        r = json.loads(p.read_text())
        if r.get("ok") and r["result"].get("finite", True):
            res[r["job"]["id"]] = float(r["result"]["AP"])
    return res


def run_session(cfg, out, roots, previous=None, deadline_s=5 * 3600, commit=None, extra=None, log=print, **qkw):
    out = Path(out)
    (out / "done").mkdir(parents=True, exist_ok=True)
    Q.import_previous(out, previous)
    pl = Planner(cfg, roots)
    t0 = time.time()
    while True:
        st = pl.step(finished(out))
        if st["stage"] == "done":
            return {"done": True, "plan": st}
        failed = {p.stem for p in (out / "failed").glob("*.json")} if (out / "failed").exists() else set()
        jobs = st["jobs"]
        if all(j["id"] in failed for j in jobs):
            raise RuntimeError(f"{st['stage']}: jobs failed twice, tuning cannot continue: {sorted(failed)[:5]}")
        jobs = [j for j in jobs if j["id"] not in failed]
        for j in jobs:
            j.update(commit=commit, threads=1, **(extra or {}))
        left = deadline_s - (time.time() - t0)
        if left <= 0:
            return {"done": False, "stage": st["stage"], "remaining": len(jobs)}
        log(f"== {st['stage']}: {len(jobs)} jobs")
        s = Q.run_queue(jobs, out, deadline_s=left, log=log, **qkw)
        if not s["all_done"]:
            have = {q.stem for q in (out / "done").glob("*.json")}
            left_ids = {j["id"] for j in jobs} - have
            if left_ids <= set(s["failed"]):
                continue                                   # only twice-failed jobs left: the check above stops
            return {"done": False, "stage": st["stage"], "remaining": len(left_ids)}


def write_outputs(cfg, out, plan, tuned_path, commit=None):
    """results/tuning/: per-run table, selection, G3 record; configs/frozen/tuned.yaml."""
    out = Path(out)
    rows = []
    for p in sorted((out / "done").glob("tuning__*.json")):
        r = json.loads(p.read_text())
        x = r["result"]
        rows.append({"job": r["job"]["id"], "method": x["method"], "values": x["values"], "seed": x["seed"],
                     "AP": x["AP"], "AF": x["AF"], "P": x["P"], "transitions": x["transitions"],
                     "seconds": r.get("wall_seconds"), "attempt": r.get("attempt"), "torch": x.get("torch"),
                     "commit": r["job"].get("commit")})
    (out / "tuning_runs.json").write_text(json.dumps(rows, indent=1, default=float))
    (out / "tuning_selection.json").write_text(json.dumps(plan, indent=1, default=float))
    write_tuned(plan, tuned_path, commit)
    return rows
