"""Stage 1 job list and session queue (pre-registration Amendment 5, item 4).

Jobs are exactly the Stage 1 jobs of cgrl.jobs.enumerate_jobs (or the pilot's list). A session:
  1. copies the finished jobs (done/<id>.json) and expert artifacts of earlier sessions' outputs
     into its own output folder, so the latest output is always complete on its own;
  2. runs every job without a done marker on long-lived workers (`per_gpu` per GPU), a pair only
     once its expert's artifact exists, experts and P4 references first;
  3. starts no new job after `deadline_s` seconds, waits for the running ones and returns.
A job is retried once if it fails or produces non-finite parameters (Section 6); a second failure
is recorded in failed/<id>.json and reported. Interrupted jobs have no marker and restart from
their beginning with the same seed (no resume inside a job).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..jobs import Job, enumerate_jobs


def job_dict(j: Job, out: Path, roots, tag: str = "") -> dict:
    jid = j.id + tag
    if j.block in ("stage1_expert", "stage1_p4ref"):
        return {"id": jid, "kind": "s1_expert", "block": j.block, "regime": j.extra[0], "encoder": j.method,
                "seed": j.seed, "roots": [str(r) for r in roots],
                "artifact": str(out / "artifacts" / f"{j.id}.pt"), "deps": []}
    assert j.block == "stage1_pair", j.block
    enc = j.method.replace("-frozen", "")
    a, b = j.extra
    eid = Job("stage1_expert", enc, None, None, j.seed, j.transitions, (a,)).id
    return {"id": jid, "kind": "s1_pair", "block": j.block, "A": a, "B": b, "encoder": enc,
            "frozen": j.method.endswith("-frozen"), "seed": j.seed, "roots": [str(r) for r in roots],
            "expert_artifact": str(out / "artifacts" / f"{eid}.pt"), "deps": [eid]}


def n03_jobs(cfg, out, roots):
    """The 910 pre-registered Stage 1 jobs, seeds 0-4."""
    js = [j for j in enumerate_jobs(cfg) if j.block.startswith("stage1_")]
    assert len(js) == 910, len(js)
    return [job_dict(j, Path(out), roots) for j in js]


def pilot_jobs(cfg, out, roots, pilot_pairs, seed=900):
    """Amendment 5, item 2: experts ER, WS x {GNN, MLP}; P4 INTACT GNN; 3 pairs x 4 conditions; one
    repeat of the largest-d pair, GNN trainable."""
    B = cfg["ppo"]["budget_per_regime"]
    js = [Job("stage1_expert", enc, None, None, seed, B, (r,)) for r in ("ER", "WS") for enc in ("gin_dense", "mlp_node")]
    js.append(Job("stage1_p4ref", "gin_dense", None, None, seed, B, ("INTACT",)))
    for a, b in pilot_pairs:
        for c in cfg["methods"]["stage1"]["conditions"]:
            tag = f"{c['encoder']}{'-frozen' if c['frozen_after_A'] else ''}"
            js.append(Job("stage1_pair", tag, None, None, seed, B, (a, b)))
    out = Path(out)
    jobs = [job_dict(j, out, roots) for j in js]
    a, b = pilot_pairs[-1]
    jobs.append(job_dict(Job("stage1_pair", "gin_dense", None, None, seed, B, (a, b)), out, roots, tag="__repeat"))
    return jobs


def import_previous(out: Path, previous) -> int:
    n = 0
    for prev in previous or []:
        prev = Path(prev)
        for sub in ("done", "artifacts", "ckpts"):
            for f in (prev / sub).glob("*") if (prev / sub).exists() else []:
                if f.suffix in (".json", ".pt") and not (out / sub / f.name).exists():
                    (out / sub).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, out / sub / f.name)
                    n += 1
    return n


class _Slot:
    def __init__(self, i, gpu, root, extra_env):
        self.i, self.gpu, self.gen = i, gpu, 0
        self.root, self.extra_env = root, extra_env
        self.start()

    def start(self):
        self.dir = self.root / f"slot{self.i}_{self.gen}"
        if self.dir.exists():                 # never read answers left by an earlier session's worker
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        env = dict(os.environ, **self.extra_env)
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        self.log = open(self.dir / "worker.log", "w")
        self.proc = subprocess.Popen([sys.executable, "-m", "cgrl.stage1.worker", str(self.dir)], env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT)
        self.n, self.job, self.t0 = 0, None, None

    def submit(self, job):
        tmp = self.dir / f"job_{self.n}.tmp"
        tmp.write_text(json.dumps(job))
        tmp.replace(self.dir / f"job_{self.n}.json")
        self.job, self.t0 = job, time.time()

    def poll(self, timeout=None):
        """None while running, else the worker's answer (a crashed or hung worker is restarted)."""
        rp = self.dir / f"res_{self.n}.json"
        if rp.exists():
            res = json.loads(rp.read_text())
            self.n += 1
            return res
        if self.proc.poll() is not None:                       # the worker died (e.g. out of memory)
            self.log.close()
            err = (self.dir / "worker.log").read_text()[-3000:]
            wall, job = time.time() - self.t0, self.job
            self.gen += 1
            self.start()
            self.job = job                                     # the caller still needs to know which job it was
            return {"ok": False, "error": "worker died:\n" + err, "wall_seconds": wall}
        if timeout and self.t0 is not None and time.time() - self.t0 > timeout:   # hung: kill and restart
            self.proc.kill()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            self.log.close()
            wall, job = time.time() - self.t0, self.job
            self.gen += 1
            self.start()
            self.job = job
            return {"ok": False, "error": f"job timed out after {wall:.0f}s (limit {timeout:.0f}s): worker killed",
                    "wall_seconds": wall}
        return None

    def stop(self):
        (self.dir / "stop").write_text("")
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def run_queue(jobs, out, previous=None, deadline_s=5 * 3600, gpus=None, per_gpu=2, log=print,
              poll=2.0, extra_env=None, job_timeout_s=None, hard_stop_s=None):
    """job_timeout_s: a job running longer is killed and counts as a failed attempt (retried once at
    the end). hard_stop_s: the queue stops (running jobs are abandoned, finished ones are kept) so the
    session can save its output before the platform's limit."""
    import torch
    out = Path(out)
    (out / "done").mkdir(parents=True, exist_ok=True)
    (out / "failed").mkdir(parents=True, exist_ok=True)
    copied = import_previous(out, previous)
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    done = {p.stem for p in (out / "done").glob("*.json")}
    have_art = lambda d: (out / "artifacts" / f"{d}.pt").exists()
    todo = [j for j in jobs if j["id"] not in done]
    todo.sort(key=lambda j: j["kind"] != "s1_expert")          # experts and P4 references first
    log(f"session start: {len(jobs)} jobs, {len(jobs) - len(todo)} already done "
        f"({copied} files imported from earlier sessions), {len(todo)} to run")
    if gpus is None:
        gpus = list(range(torch.cuda.device_count())) or [None]
    work = out / "work" / time.strftime("session_%Y%m%d_%H%M%S")
    slots = [_Slot(k, g, work, extra_env or {}) for k, g in enumerate(g for g in gpus for _ in range(per_gpu))]
    attempts: dict[str, int] = {}
    t0 = time.time()
    finished = 0
    try:
        while True:
            # collect
            for s in slots:
                if s.job is None:
                    continue
                res = s.poll(job_timeout_s)
                if res is None:
                    continue
                job, s.job = s.job, None
                ok = res["ok"] and res["result"].get("finite", True)
                attempts[job["id"]] = attempts.get(job["id"], 0) + 1
                rec = {"job": job, **res, "attempt": attempts[job["id"]]}
                if ok or attempts[job["id"]] >= 2:
                    dest = out / ("done" if res["ok"] else "failed") / f"{job['id']}.json"
                    tmp = dest.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, default=float)); tmp.replace(dest)
                    finished += 1
                    log(f"[{time.time() - t0:7.0f}s] {'done  ' if res['ok'] else 'FAILED'} {job['id']} "
                        f"({res.get('wall_seconds', 0):.0f}s{', non-finite' if res['ok'] and not ok else ''}"
                        f"{', 2nd attempt' if attempts[job['id']] > 1 else ''})")
                else:
                    log(f"[{time.time() - t0:7.0f}s] retry  {job['id']}: "
                        f"{'non-finite parameters' if res['ok'] else res['error'][-400:]}")
                    todo.append(job)                      # Amendment 8, item 5: retried at the end of the queue
            if hard_stop_s is not None and time.time() - t0 > hard_stop_s:
                log(f"[{time.time() - t0:7.0f}s] hard stop: {sum(s.job is not None for s in slots)} running jobs "
                    "abandoned (they stay in the queue for the next session)")
                break
            # dispatch
            late = time.time() - t0 > deadline_s
            for s in slots:
                if s.job is not None or late:
                    continue
                k = next((i for i, j in enumerate(todo) if all(have_art(d) for d in j["deps"])), None)
                if k is None:
                    break
                job = todo.pop(k)
                s.submit(job)
            running = [s for s in slots if s.job is not None]
            if not running and (late or not todo or all(not all(have_art(d) for d in j["deps"]) for j in todo)):
                break
            time.sleep(poll)
    finally:
        for s in slots:
            s.stop()
    done = {p.stem for p in (out / "done").glob("*.json")}
    remaining = [j["id"] for j in jobs if j["id"] not in done]
    summary = {"jobs": len(jobs), "done": len(jobs) - len(remaining), "remaining": len(remaining),
               "failed": sorted(p.stem for p in (out / "failed").glob("*.json")),
               "session_seconds": round(time.time() - t0, 1), "finished_this_session": finished,
               "all_done": not remaining}
    (out / "queue_summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary, indent=1))
    return summary


def collect(out, jobs):
    """Amendment 5 completion checks: every job exactly once, one commit and torch version, finite."""
    out = Path(out)
    recs = {}
    for j in jobs:
        p = out / "done" / f"{j['id']}.json"
        if p.exists():
            recs[j["id"]] = json.loads(p.read_text())
    torch_v = {r["result"].get("torch") for r in recs.values() if r.get("ok")}
    commits = {r["job"].get("commit") for r in recs.values()}
    return {"records": recs, "complete": len(recs) == len(jobs), "torch_versions": sorted(map(str, torch_v)),
            "commits": sorted(map(str, commits)),
            "non_finite": [k for k, r in recs.items() if r.get("ok") and not r["result"].get("finite", True)],
            "failed": sorted(p.stem for p in (out / "failed").glob("*.json"))}
