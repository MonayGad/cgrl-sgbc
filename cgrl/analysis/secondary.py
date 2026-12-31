"""Phase 10 secondary metrics (plan 10.2; operational choices in Amendment 15). Exploratory, no tests.

Per sequential Phase 8 run: AMF, APl, AG, online average, FT and adaptation speed (P1, P2, P4 only: they
need a scratch reference), detection quality (M9, M11, M12, A1 on P1, P2, P4) and wall-clock per 1e6
transitions. Aggregated per method and protocol with the IQM and bootstrap CI of Amendment 12.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from .metrics import (adaptation_speed, auc, average_max_forgetting, detection_quality, online_average,
                      plasticity, zero_shot_transfer)
from .stage2 import iqm_ci, p_matrix

MLP_METHODS = {"M2", "M12"}
DETECTORS = {"M9", "M11", "M12", "A1"}
FT_PROTOCOLS = {"P1", "P2", "P4"}
DET_PROTOCOLS = {"P1", "P2", "P4"}


def load_experts(path) -> dict:
    """{(regime, encoder, seed): {"t": [...], "p": [...], "final": p}} from the Stage 1 records."""
    recs = json.load(gzip.open(path))["records"]
    out = {}
    for r in recs.values():
        if r["job"]["kind"] != "s1_expert" or not r.get("ok", True):
            continue
        res, reg = r["result"], r["job"]["regime"]
        ev = sorted(res["evals"], key=lambda e: e["transitions"])
        out[(reg, r["job"]["encoder"], r["job"]["seed"])] = {
            "t": np.array([e["transitions"] for e in ev], float), "p": np.array([e["p"][reg] for e in ev], float),
            "final": float(res["p"])}
    return out


def _segments(res):
    """[(start, end, column)] per trained segment, in time order."""
    cols = list(dict.fromkeys(res["eval_names"]))
    visits = list(res["sequence"]) if res["protocol"] == "P2" else cols
    ends = np.cumsum(res["per_regime_transitions"]).tolist()
    starts = [0] + ends[:-1]
    return [(s, e, c) for s, e, c in zip(starts, ends, visits)], cols


def run_metrics(res: dict, experts: dict | None) -> dict:
    out = {"sec_per_1e6": float(res["seconds"]) / res["transitions"] * 1e6}
    evs = sorted(res["evals"], key=lambda e: (e["transitions"], e["tag"] != "dense"))
    t = np.array([e["transitions"] for e in evs], float)
    P = p_matrix(res)
    if res["protocol"] == "P3":
        return out                                         # plan 10.2: no true regimes
    segs, cols = _segments(res)
    ci = {c: i for i, c in enumerate(cols)}
    diag = np.array([P[j, ci[c]] for j, (_, _, c) in enumerate(segs)])
    out["APl"] = float(diag.mean())
    out["AG"] = float(np.mean([P[j - 1, ci[segs[j][2]]] for j in range(1, len(segs))]))
    later = []
    for j, (_, e, c) in enumerate(segs[:-1]):
        later.append(np.array([ev["p"][c] for ev in evs if ev["transitions"] > e]))
    out["AMF"] = average_max_forgetting(diag[:-1], later)
    cur = []
    for ev in evs:
        if ev["transitions"] <= 0:
            continue
        j = next(k for k, (s, e, _) in enumerate(segs) if s < ev["transitions"] <= e)
        cur.append(ev["p"][segs[j][2]])
    out["online"] = online_average(np.array(cur))
    if res["protocol"] in FT_PROTOCOLS and experts is not None:
        enc = "mlp_node" if res["method_id"] in MLP_METHODS else "gin_dense"
        fts, speeds, auc200 = [], [], []
        for j in range(1, len(segs)):
            s, e, c = segs[j]
            ex = experts[(c, enc, res["seed"])]
            p_c = np.array([ev["p"][c] for ev in evs])
            a = auc(t, p_c, s, e)
            a0 = auc(ex["t"], ex["p"], 0, ex["t"][-1])
            fts.append((a - a0) / (1 - a0))
            inside = (t > s) & (t <= e)
            speeds.append(adaptation_speed(t[inside] - s, p_c[inside], ex["final"]))
            auc200.append(auc(t, p_c, s, s + 200_000))
        out["FT"] = float(np.mean(fts))
        out["adapt_speed"] = float(np.mean(speeds))
        out["auc_first_200k"] = float(np.mean(auc200))
    if res["protocol"] in DET_PROTOCOLS and res["method_id"] in DETECTORS:
        dq = detection_quality(res["change_times"], res.get("detections", []), res["transitions"])
        out["det_mean_delay"] = dq["mean_delay"]
        out["det_false_alarms_per_1e6"] = dq["false_alarms_per_1e6"]
        out["det_missed"] = dq["missed"]
        out["det_delays"] = dq["delays"]
    return out


def table(recs: dict, experts) -> dict:
    out = {}
    for r in recs.values():
        res = r["result"]
        if r["job"]["kind"] != "s2":
            continue
        out.setdefault((res["method_id"], res["protocol"]), {})[(res["order"], res["seed"])] = run_metrics(res, experts)
    return out


METRICS = ["AMF", "APl", "AG", "online", "FT", "adapt_speed", "auc_first_200k", "det_mean_delay",
           "det_false_alarms_per_1e6", "det_missed", "sec_per_1e6"]


def summarize(tab: dict) -> dict:
    out = {}
    m1_eff = {p: np.median([v["sec_per_1e6"] for v in runs.values()]) for (m, p), runs in tab.items() if m == "M1"}
    for (m, proto), runs in sorted(tab.items()):
        keys = sorted(runs)
        d = {}
        for met in METRICS:
            vals = [(k, runs[k][met]) for k in keys if met in runs[k] and runs[k][met] is not None
                    and not (isinstance(runs[k][met], float) and np.isnan(runs[k][met]))]
            if len(vals) < 2:
                continue
            ks, x = [k for k, _ in vals], np.array([v for _, v in vals], float)
            v, lo, hi = iqm_ci(x, ks)
            d[met] = {"iqm": v, "ci": [lo, hi], "mean": float(x.mean()), "std": float(x.std(ddof=1)), "n": len(x)}
        if "sec_per_1e6" in d and proto in m1_eff:
            d["wall_clock_vs_M1"] = float(np.median([runs[k]["sec_per_1e6"] for k in keys]) / m1_eff[proto])
        if any("det_delays" in runs[k] for k in keys):
            d["det_delays_all"] = [x for k in keys for x in runs[k].get("det_delays", [])]
        out[f"{m}|{proto}"] = d
    return out
