"""CUDA MPS trial (PREREGISTRATION Amendment 10).

MPS lets the worker processes on one GPU run their kernels at the same time instead of taking
turns. The kernels and their order inside each process are unchanged, so results should not change.
The pilot checks that, and Phase 8 uses MPS only if all of these hold, measured in the pilot:

* the daemon starts and a CUDA process works on every GPU;
* every trial job finishes, with MPS and without;
* every job's results (p matrices, per-graph p, end-of-regime weights) are bit-identical with and
  without MPS;
* the trial runs at least SPEEDUP_MIN times faster with MPS.

Otherwise Phase 8 runs as before. A shard session whose daemon does not start also runs as before.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from ..stage1 import queue as Q

EXE = "nvidia-cuda-mps-control"
SPEEDUP_MIN = 1.15
ENV_KEYS = ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY")


def start(base) -> dict:
    exe = shutil.which(EXE)
    if not exe:
        return {"started": False, "why": f"{EXE} not found"}
    if not torch.cuda.is_available():
        return {"started": False, "why": "no CUDA device"}
    base = Path(base)
    env = {"CUDA_MPS_PIPE_DIRECTORY": str(base / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(base / "log")}
    for d in env.values():
        Path(d).mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run([exe, "-d"], env={**os.environ, **env}, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return {"started": False, "why": f"daemon exit {r.returncode}: {r.stdout}{r.stderr}"[-500:]}
        os.environ.update(env)
        for g in range(torch.cuda.device_count()):
            s = subprocess.run([sys.executable, "-c", "import torch; print(float(torch.ones(1024, device='cuda').sum()))"],
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}, capture_output=True, text=True,
                               timeout=180)
            if s.returncode != 0 or "1024.0" not in s.stdout:
                stop()
                return {"started": False, "why": f"CUDA client on GPU {g} failed: {s.stdout}{s.stderr}"[-500:]}
    except Exception as e:                       # timeouts included: never block the session
        stop()
        return {"started": False, "why": repr(e)[-500:]}
    return {"started": True, **env}


def stop():
    exe = shutil.which(EXE)
    if exe and "CUDA_MPS_PIPE_DIRECTORY" in os.environ:
        try:
            subprocess.run([exe], input="quit\n", text=True, capture_output=True, timeout=60, env=dict(os.environ))
        except Exception:
            pass
    for k in ENV_KEYS:
        os.environ.pop(k, None)


def _same_results(dir_a, dir_b, ids) -> bool:
    for i in ids:
        pa, pb = Path(dir_a) / "done" / f"{i}.json", Path(dir_b) / "done" / f"{i}.json"
        if not (pa.exists() and pb.exists()):
            return False
        ra, rb = json.loads(pa.read_text())["result"], json.loads(pb.read_text())["result"]
        if ra.get("rows") != rb.get("rows"):
            return False
        ca = torch.load(Path(dir_a) / "ckpts" / f"{i}.pt", weights_only=False)["ckpts"]
        cb = torch.load(Path(dir_b) / "ckpts" / f"{i}.pt", weights_only=False)["ckpts"]
        if ca.keys() != cb.keys() or any(ca[k].keys() != cb[k].keys() or
                                         any(not torch.equal(ca[k][n], cb[k][n]) for n in ca[k]) for k in ca):
            return False
    return True


def decide(configs: dict, identical: dict) -> dict:
    """configs: tag -> {seconds, all_done}; identical: tag -> bool (vs no_mps_2). The fixed rule above."""
    base = configs.get("no_mps_2")
    cands = [(tag, pg) for tag, pg in (("mps_2", 2), ("mps_3", 3))
             if tag in configs and configs[tag]["all_done"] and identical.get(tag)]
    if not base or not base["all_done"] or not cands:
        return {"use": False, "per_gpu": 2, "speedup": None}
    tag, pg = min(cands, key=lambda c: (configs[c[0]]["seconds"], c[1]))
    speed = base["seconds"] / configs[tag]["seconds"]
    use = speed >= SPEEDUP_MIN
    return {"use": use, "per_gpu": pg if use else 2, "speedup": round(speed, 3), "best": tag}


def trial(jobs, out, log=print) -> dict:
    """The same jobs without MPS (2 per GPU), then with MPS (2 and 3 per GPU). Hangs are bounded by
    the queue's per-job time limit and hard stop."""
    out = Path(out)
    configs, ids = {}, [j["id"] for j in jobs]

    def go(tag, per_gpu):
        js = [dict(j, ckpt=str(out / tag / "ckpts" / f"{j['id']}.pt")) for j in jobs]
        t = time.time()
        S = Q.run_queue(js, out / tag, per_gpu=per_gpu, deadline_s=1800, job_timeout_s=900, hard_stop_s=2400, log=log)
        configs[tag] = {"seconds": round(time.time() - t, 1), "all_done": S["all_done"], "failed": S["failed"]}

    go("no_mps_2", 2)
    st = start(out / "daemon")
    if st["started"]:
        try:
            go("mps_2", 2)
            go("mps_3", 3)
        finally:
            stop()
    identical = {tag: _same_results(out / "no_mps_2", out / tag, ids) for tag in configs if tag != "no_mps_2"}
    return {"start": st, "configs": configs, "identical": identical, **decide(configs, identical)}
