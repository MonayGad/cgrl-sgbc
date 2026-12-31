"""Run pilot jobs in parallel worker processes, `per_gpu` at a time on each GPU."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_parallel(jobs, workdir, gpus=None, per_gpu=1, log=print, poll=5.0):
    """jobs: list of dicts. Returns the list of worker outputs in the same order; a failed job
    raises after every job has finished, with the error of each failed job."""
    import torch
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    if gpus is None:
        gpus = list(range(torch.cuda.device_count())) or [None]
    slots = [g for g in gpus for _ in range(per_gpu)]
    pending = list(enumerate(jobs))
    running, done = {}, {}
    t0 = time.time()
    while pending or running:
        free = [s for s in range(len(slots)) if s not in running]
        while free and pending:
            s = free.pop(0)
            i, job = pending.pop(0)
            jp, op = workdir / f"job{i}.json", workdir / f"out{i}.json"
            jp.write_text(json.dumps(job))
            env = dict(os.environ)
            if slots[s] is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(slots[s])
            errf = open(workdir / f"err{i}.txt", "w")
            p = subprocess.Popen([sys.executable, "-m", "cgrl.pilot.worker", str(jp), str(op)],
                                 env=env, stdout=errf, stderr=subprocess.STDOUT)
            running[s] = (i, p, errf, time.time())
            log(f"[{time.time() - t0:7.0f}s] start job {i} ({job['kind']} {job.get('method') or job.get('family') or ''}) on GPU {slots[s]}")
        time.sleep(poll)
        for s, (i, p, errf, ts) in list(running.items()):
            if p.poll() is not None:
                errf.close()
                op = workdir / f"out{i}.json"
                done[i] = json.loads(op.read_text()) if op.exists() else {
                    "ok": False, "error": (workdir / f"err{i}.txt").read_text()[-3000:]}
                log(f"[{time.time() - t0:7.0f}s] end   job {i}: {'ok' if done[i]['ok'] else 'FAILED'} "
                    f"({time.time() - ts:.0f}s)")
                del running[s]
    outs = [done[i] for i in range(len(jobs))]
    bad = [(i, o.get("error", "")[-2000:]) for i, o in enumerate(outs) if not o["ok"]]
    if bad:
        raise RuntimeError("\n\n".join(f"job {i} failed:\n{e}" for i, e in bad))
    return outs
