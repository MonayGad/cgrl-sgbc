"""One Phase 7 tuning run: a method with given values on the TUNING sequence, from scratch."""
from __future__ import annotations

import copy
import time

import torch

from ..analysis.metrics import average_forgetting, average_performance
from ..cl.methods import make_method
from ..cl.runner import ProtocolRun
from ..config import load_configs
from ..stage1.runs import _finite, _pools, _sync


def tune(job, dev):
    """job: method, values, seed, roots, [n_envs, rollout_len, budget, limit, eval_limit] (tests only)."""
    t0 = time.time()
    cfg = copy.deepcopy(load_configs())
    cfg.pop("tuned", None)                        # a tuning run never uses the frozen Phase 7 values
    if job.get("calibration"):                    # CPU tests only: shorter SGBC / M9 calibration
        cfg["ppo"]["sgbc"]["calibration_transitions"] = int(job["calibration"])
    P = _pools(job, dev)
    order = cfg["protocols"]["TUNING"]["orders"][0]
    m, enc, ov = make_method(job["method"], cfg, job["seed"], values=job["values"], sig_norm=P.sig_norm())
    evs = {n: P(n, "eval", limit=job.get("eval_limit")) for n in dict.fromkeys(order)}
    TP = lambda n: P(n, limit=job.get("limit"))
    run = ProtocolRun(m, enc, "TUNING", 0, cfg, job["seed"], TP, evs, device=dev, ppo_overrides=ov,
                      n_envs=job.get("n_envs"), rollout_len=job.get("rollout_len"), budget=job.get("budget"))
    run.run(); _sync(dev)
    Pm = run.p_matrix(order)
    return {"method": job["method"], "values": job["values"], "seed": job["seed"], "encoder": enc,
            "AP": average_performance(Pm), "AF": average_forgetting(Pm), "P": Pm, "sequence": order,
            "transitions": run.trainer.transitions, "U": run.U, "c": getattr(m, "c", None),
            "g": getattr(m, "g_mode", None), "detections": list(getattr(m, "detections", [])),
            "finite": _finite(run.policy), "seconds": time.time() - t0, "torch": torch.__version__}


KINDS = {"tune": tune}
