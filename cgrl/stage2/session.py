"""Phase 8 sessions and the N08 pilot (PREREGISTRATION Amendments 6-8).

shard session   runs one shard's jobs (configs/frozen/phase8_shards.json) on the Stage 1 queue:
                job-level resume from the previous session's output, retry once at the end of the
                queue, no new job after 10 h. Packs every finished record into one small file.
pilot           seed 900, never part of any result: (b) every job kind on every protocol it runs
                in, short budget; (c) one full-budget job per cost class (measured seconds -> the
                shard split); (d) a resume test; (e) disk and output size.
"""
from __future__ import annotations

import gzip
import json
import shutil
import time
from pathlib import Path

from ..stage1 import queue as Q
from . import jobs as J

SHARDS_FILE = Path("configs") / "frozen" / "phase8_shards.json"
DEADLINE_S = 10 * 3600                   # Amendment 8, item 6
JOB_TIMEOUT_S = 3600                     # Amendment 10: a job running 1 h (about 6x the longest) is hung
HARD_STOP_S = 11 * 3600                  # Amendment 10: stop the queue so the session saves before 12 h
PILOT_SEED = 900


# ------------------------------------------------------------------ shard sessions
def shard_jobs(cfg, shard: int, out, roots, shards_file=SHARDS_FILE):
    doc = json.loads(Path(shards_file).read_text())
    ids = doc["shards"][shard]["jobs"]
    by = {j["id"]: j for j in J.phase8_jobs(cfg, out, roots)}
    return [by[i] for i in ids], doc


def pack(out, jobs, path):
    """All finished records of these jobs in one gzip file (small: no checkpoints)."""
    out = Path(out)
    recs = {}
    for j in jobs:
        p = out / "done" / f"{j['id']}.json"
        if p.exists():
            recs[j["id"]] = json.loads(p.read_text())
    with gzip.open(path, "wt", encoding="utf-8") as g:
        json.dump({"records": recs}, g)
    return len(recs)


def check_complete(out, jobs, commit, torch_version):
    C = Q.collect(out, jobs)
    missing_ckpt = [j["id"] for j in jobs if not (Path(out) / "ckpts" / f"{j['id']}.pt").exists()]
    return {"complete": C["complete"], "failed": C["failed"], "commits": C["commits"],
            "torch_versions": C["torch_versions"], "non_finite": C["non_finite"], "missing_ckpts": missing_ckpt,
            "ok": C["complete"] and not C["failed"] and C["commits"] == [commit]
                  and C["torch_versions"] == [torch_version] and not C["non_finite"] and not missing_ckpt}


# ------------------------------------------------------------------ pilot
SHORT = {"budget": 65536, "calibration": 32768}       # 8 PPO updates per regime at 512 x 16
COST_REPS = {                                         # cost class -> (method, protocol)
    "ft_abrupt": ("M1", "P1"), "other_abrupt": ("M5", "P1"), "bc_abrupt": ("M7", "P1"), "sgbc_abrupt": ("M11", "P1"),
    "ft_P3": ("M1", "P3"), "other_P3": ("M5", "P3"), "bc_P3": ("M7", "P3"), "sgbc_P3": ("M11", "P3"),
    "ft_C1": ("M1", "C1"), "other_C1": ("M5", "C1"), "bc_C1": ("M7", "C1"), "sgbc_C1": ("M11", "C1"),
}
EXTRA_TIMING = [("other_abrupt", "M10", "P2"), ("joint", "Joint", "P4"), ("sup", "SupGNN-seq", "P1")]


def _pilot_variant(j, out, tag):
    j = dict(j, seed=PILOT_SEED)
    j["id"] = f"pilot_{tag}__{j['id'].replace('__s0__', '__s900__')}"
    j["ckpt"] = str(Path(out) / "ckpts" / f"{j['id']}.pt")
    return j


def pilot_jobs(cfg, out, roots):
    """(b) the 90 method x protocol combinations, short; (c) the timing jobs, full budget."""
    out = Path(out)
    jobs = J.phase8_jobs(cfg, out, roots)
    seen, short = set(), []
    for j in jobs:
        key = (j["method"], j["protocol"])
        if key in seen or j["seed"] != 0 or j["order"] not in (0, None):
            continue
        seen.add(key)
        short.append(_pilot_variant(dict(j, **SHORT), out, "short"))
    assert len(short) == 90, len(short)
    first = {}
    for j in jobs:
        first.setdefault((j["method"], j["protocol"]), j)
    timing = [_pilot_variant(first[mp], out, f"time_{key}") | {"cost_key": key} for key, mp in COST_REPS.items()]
    timing += [_pilot_variant(first[(m, p)], out, f"time_{key}_{m}") | {"cost_key": key} for key, m, p in EXTRA_TIMING]
    return short, timing


def measured_costs(out, timing):
    """cost class -> wall seconds of its full-budget job (largest when a class has two)."""
    costs, missing = {}, []
    for j in timing:
        p = Path(out) / "done" / f"{j['id']}.json"
        if not p.exists():
            missing.append(j["id"]); continue
        r = json.loads(p.read_text())
        costs[j["cost_key"]] = max(costs.get(j["cost_key"], 0.0), float(r["wall_seconds"]))
    return costs, missing


def resume_test(cfg, out, roots, commit, log=print, job_extra=None, **qkw):
    """(d) a queue stopped after its first jobs, then restarted from its output, finishes the rest
    without rerunning finished jobs."""
    out = Path(out)
    short, _ = pilot_jobs(cfg, out / "r1", roots)
    js = [dict(j, commit=commit, threads=1, id=j["id"].replace("pilot_short", "pilot_resume"), **(job_extra or {}))
          for j in short[:6]]
    for j in js:
        j["ckpt"] = j["ckpt"].replace("pilot_short", "pilot_resume")
    a = Q.run_queue(js, out / "r1", deadline_s=1, log=log, **qkw)              # starts one wave, then stops
    first = {p.stem for p in (out / "r1" / "done").glob("*.json")}
    b = Q.run_queue(js, out / "r2", previous=[out / "r1"], log=log, **qkw)
    return {"first_session_done": len(first), "first_all_done": a["all_done"], "second_all_done": b["all_done"],
            "second_finished_this_session": b["finished_this_session"],
            "ok": 0 < len(first) < len(js) and b["all_done"] and b["finished_this_session"] == len(js) - len(first)}


def disk_report(out):
    u = shutil.disk_usage(str(out))
    size = sum(p.stat().st_size for p in Path(out).rglob("*") if p.is_file())
    return {"free_gb": round(u.free / 1e9, 1), "output_mb": round(size / 1e6, 1)}
