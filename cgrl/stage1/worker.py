"""Long-lived Stage 1 worker: python -m cgrl.stage1.worker SLOT_DIR

Runs jobs handed over as SLOT_DIR/job_<n>.json one after another in the same process (no CUDA
start-up or pool loading per job) and answers each with SLOT_DIR/res_<n>.json. Stops when
SLOT_DIR/stop exists. The parent picks the GPU with CUDA_VISIBLE_DEVICES (inside: cuda:0)."""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import torch


def main(argv=None):
    slot = Path((argv or sys.argv[1:])[0])
    from .runs import KINDS as S1
    from ..tuning.runs import KINDS as TUNE
    from ..stage2.runs import KINDS as S2
    from ..stage2.robust import KINDS as P9
    from ..stage2.extra import KINDS as X12
    KINDS = {**S1, **TUNE, **S2, **P9, **X12}
    n = 0
    while True:
        jp = slot / f"job_{n}.json"
        if not jp.exists():
            if (slot / "stop").exists():
                return 0
            time.sleep(0.5)
            continue
        job = json.loads(jp.read_text())
        dev = torch.device(job.get("device", "cuda") if (job.get("device", "cuda") != "cuda" or torch.cuda.is_available()) else "cpu")
        torch.set_num_threads(job.get("threads", 1))
        t0 = time.time()
        try:
            res = {"ok": True, "result": KINDS[job["kind"]](job, dev)}
        except Exception:
            res = {"ok": False, "error": traceback.format_exc()}
        res["wall_seconds"] = time.time() - t0
        tmp = slot / f"res_{n}.tmp"
        tmp.write_text(json.dumps(res, default=float))
        tmp.replace(slot / f"res_{n}.json")
        n += 1


if __name__ == "__main__":
    sys.exit(main())
