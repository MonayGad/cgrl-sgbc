"""Run one pilot job in its own process: python -m cgrl.pilot.worker job.json out.json

The parent chooses the GPU with CUDA_VISIBLE_DEVICES, so inside the worker the device is cuda:0."""
from __future__ import annotations

import json
import sys
import time
import traceback

from .jobs import run_job


def main(argv=None):
    job_path, out_path = (argv or sys.argv[1:])[:2]
    job = json.loads(open(job_path).read())
    t0 = time.time()
    try:
        res = {"ok": True, "job": job, "result": run_job(job, job.get("device", "cuda"))}
    except Exception:
        res = {"ok": False, "job": job, "error": traceback.format_exc()}
    res["wall_seconds"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(res, f, default=float)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
