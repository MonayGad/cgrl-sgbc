"""Amendment 16: repeat one Phase 8 SGBC run and save the shift score of every check.

    python -m cgrl.analysis.trace_run --protocol P1 --order 0 --seed 0 --pools DIR --record runs.json --out out.json

The training path is cgrl.stage2.runs.s2, unchanged. SGBC already keeps (transitions, score) in
memory (SGBC.scores); this module only keeps a reference to the method object and writes the list.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from ..stage2 import runs as R


def trace(job, dev) -> dict:
    box, original = {}, R._method

    def keep(job_, cfg, P):
        out = original(job_, cfg, P)
        box["m"] = out[0]
        return out

    R._method = keep
    try:
        res = R.s2(job, dev)
    finally:
        R._method = original
    m = box["m"]
    return {"protocol": job["protocol"], "order": job["order"], "seed": job["seed"],
            "scores": [[int(t), float(s)] for t, s in m.scores], "tau": res["tau"], "bw": res["bw"],
            "detections": [int(t) for t in res["detections"]], "change_times": [int(t) for t in res["change_times"]],
            "transitions": int(res["transitions"]), "sequence": res["sequence"], "rows": res["rows"],
            "seconds": res["seconds"], "torch": res["torch"]}


def compare(new: dict, old: dict) -> dict:
    """The repeat against its Phase 8 record (Amendment 16, item 3)."""
    p_new = [new["rows"][k] for k in sorted(new["rows"], key=int)]
    p_old = [old["rows"][k] for k in sorted(old["rows"], key=int)]
    same_shape = len(p_new) == len(p_old) and all(set(a) == set(b) for a, b in zip(p_new, p_old))
    diff = max(abs(a[n] - b[n]) for a, b in zip(p_new, p_old) for n in a) if same_shape else None
    det = list(new["detections"]) == list(old["detections"])
    dtau = abs(new["tau"] - old["tau"])
    return {"same_detections": det, "tau_difference": dtau, "largest_p_difference": diff,
            "reproduced": bool(det and dtau < 1e-9 and diff is not None and diff < 1e-6),
            "detections_record": list(old["detections"]), "torch_record": old.get("torch"), "torch_repeat": new["torch"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True); ap.add_argument("--order", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pools", required=True)
    ap.add_argument("--record", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--test", action="store_true", help="tiny CPU settings, for checking the code only")
    a = ap.parse_args()
    torch.set_num_threads(1)                                    # as in the Phase 8 workers
    dev = torch.device(a.device)
    with tempfile.TemporaryDirectory() as tmp:
        job = {"kind": "s2", "method": "M11", "protocol": a.protocol, "order": a.order, "seed": a.seed,
               "roots": [a.pools], "ckpt": str(Path(tmp) / "x.pt"), "threads": 1}
        if a.test:
            job.update(n_envs=64, rollout_len=16, budget=16_000, limit=400, eval_limit=10, calibration=6_000)
        new = trace(job, dev)
    rec = json.loads(Path(a.record).read_text(encoding="utf-8"))["runs"][f"stage2__M11__{a.protocol}__{a.order}__s{a.seed}"]
    new["check"] = compare(new, rec) if not a.test else {"reproduced": False, "test_settings": True}
    assert np.isfinite([s for _, s in new["scores"]]).all() and new["scores"], "no shift scores recorded"
    Path(a.out).write_text(json.dumps(new), encoding="utf-8")
    print(a.protocol, "checks:", len(new["scores"]), "| seconds:", round(new["seconds"]), "|", json.dumps(new["check"]))


if __name__ == "__main__":
    main()
