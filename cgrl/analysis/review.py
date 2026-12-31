"""Analysis of the review runs (pre-registration Amendments 19-21). Committed before any result was opened.

python -m cgrl.analysis.review DIR_WITH_THE_FIVE_RESULT_FILES   -> results/review/{integrity,analysis}.json

Primary: paired differences averaged over the three orders, t interval over the seeds (10 seeds, or 5 on
LC1, XC1 and D1); two-sided p, Holm over all AP comparisons and separately over all AF comparisons;
non-inferiority margin 0.005 in AP. With ten seeds, seeds 0-4 and seeds 5-9 are also given alone.
Secondary: stratified bootstrap of the IQM difference (Amendment 12)."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from ..config import load_configs
from ..stage2 import extra as X
from .metrics import detection_quality
from .stage2 import diff_ci, holm, iqm_ci, run_metrics, seq_ap_af

REPO = Path(__file__).resolve().parents[2]
MARGIN = 0.005
FIVE = ["P1", "P2", "P3", "P4", "C1"]
COMPARISONS = (                                    # (a, b, protocols); difference = a - b
    [("M11", "M1-LR", ["P1", "C1"]), ("M11", "M7-W", ["C1"]), ("M11", "M9-W", ["C1"]),              # Amendment 19
     ("M11", "M15", ["P1", "P3", "P4", "C1"]),
     ("M11-C", "M11", ["P1", "P4", "C1"]), ("M11-C", "M7", ["P1", "P4", "C1"]), ("M11-C", "M9", ["P1", "P4", "C1"]),
     ("M11", "M1-LR", ["LC1"]), ("M11", "M7", ["LC1"]), ("M11", "M15", ["LC1"]),
     ("M11", "M7", FIVE), ("M11", "M9", FIVE),                                                      # Amendment 20
     ("M11", "M7", ["XC1"]), ("M11", "M15", ["XC1"]), ("M11", "M1-LR", ["XC1"]),
     ("M11", "M7", ["D1"]), ("M11", "M9", ["D1"]), ("M11", "M15", ["D1"]), ("M11", "M1-LR", ["D1"])])


def load(folder):
    recs, tune = {}, {}
    for p in X.PARTS:
        with gzip.open(Path(folder) / f"review_runs_{p}_results.json.gz", "rt", encoding="utf-8") as g:
            r = json.load(g)["records"]
        tune[p] = {k: v for k, v in r.items() if k.startswith("x12_tune")}
        for k, v in r.items():
            if not k.startswith("x12_tune"):
                assert k not in recs, k
                recs[k] = v
    return recs, tune


def integrity(recs, tune, cfg):
    lam, table = {}, {}
    for p in X.TUNING_PARTS:
        step = X.tuning_step({k: v["result"]["AP"] for k, v in tune[p].items()}, cfg, ["x"])
        lam[p], table[p] = step[1], {str(k): v for k, v in step[2].items()}
    want = {j["id"] for j in X.all_jobs(lam["A"], "o", ["x"])}
    bad = [k for k, v in recs.items() if not v["ok"] or not v["result"]["finite"]]
    return {"lambda0_M15": lam, "tuning_AP": table, "tuning_identical": table["A"] == table["E"], "planned": len(want),
            "records": len(recs), "missing": sorted(want - set(recs)), "unexpected": sorted(set(recs) - want), "bad": bad,
            "commits": sorted({v["job"]["commit"] for v in recs.values()}), "torch": sorted({v["result"]["torch"] for v in recs.values()}),
            "second_attempts": sum(v["attempt"] > 1 for v in recs.values()), "repeats": X.check_repeats(recs),
            "ok": set(recs) == want and not bad and lam["A"] == lam["E"]}


def metrics(res):
    if res["protocol"] == "LC1":                    # Amendment 13's rule for repeated regimes
        cols = list(dict.fromkeys(res["eval_names"]))
        P = np.array([[res["rows"][k][c] for c in cols] for k in sorted(res["rows"], key=int)])
        ap, af = seq_ap_af(P, cols, cols * X.CYCLES)
        return {"AP": ap, "AF": af}
    m = run_metrics(res)
    return {"AP": m["AP"], "AF": m["AF"]}


def tables(recs):
    """{(arm, protocol): {(order, seed): {AP, AF}}}: new runs plus Phase 8 for seeds 0-4 of M7, M9, M11."""
    t = defaultdict(dict)
    for k, v in recs.items():
        if not k.startswith("x12_repeat"):
            j = v["job"]
            t[j["method"], j["protocol"]][j["order"], j["seed"]] = metrics(v["result"])
    per = json.loads((REPO / "results/phase8/final_analysis.json").read_text())["per_run"]
    for m in ("M7", "M9", "M11"):
        for p in FIVE:
            for o in range(3):
                for s in range(5):
                    assert (o, s) not in t[m, p]
                    t[m, p][o, s] = per[f"{m}|{p}|o{o}|s{s}"]
    return t


def seed_diff(t, a, b, p, q, seeds):
    d = np.array([np.mean([t[a, p][o, s][q] - t[b, p][o, s][q] for o in range(3)]) for s in seeds])
    n, m, se = len(d), d.mean(), d.std(ddof=1) / len(d) ** 0.5
    h = stats.t.ppf(0.975, n - 1) * se
    return {"mean": float(m), "ci": [float(m - h), float(m + h)], "p": float(stats.ttest_1samp(d, 0).pvalue), "n": n}


def compare(t):
    rows = {"AP": [], "AF": []}
    for a, b, protos in COMPARISONS:
        for p in protos:
            keys = sorted(set(t[a, p]) & set(t[b, p]))
            seeds = sorted({s for _, s in keys})
            assert len(keys) == 3 * len(seeds) and seeds == list(range(5 if p in ("LC1", "XC1", "D1") else 10)), (a, b, p, len(keys))
            for q in rows:
                r = {"a": a, "b": b, "protocol": p, **seed_diff(t, a, b, p, q, seeds)}
                if len(seeds) == 10:
                    r["old_seeds"], r["new_seeds"] = seed_diff(t, a, b, p, q, range(5)), seed_diff(t, a, b, p, q, range(5, 10))
                d, lo, hi = diff_ci([t[a, p][k][q] for k in keys], [t[b, p][k][q] for k in keys], keys)
                r["bootstrap_iqm"] = [d, lo, hi]
                if q == "AP":
                    r["non_inferior"], r["smallest_margin"] = bool(r["ci"][0] > -MARGIN), max(0.0, -r["ci"][0])
                rows[q].append(r)
    for q in rows:
        for r, h in zip(rows[q], holm([r["p"] for r in rows[q]])):
            r["p_holm"] = h
            up = r["mean"] > 0 if q == "AP" else r["mean"] < 0
            r["favours"] = "none" if r["ci"][0] <= 0 <= r["ci"][1] else (r["a"] if up else r["b"])
    return rows


def describe(t):
    out = {}
    for (m, p), runs in sorted(t.items()):
        keys = sorted(runs)
        out[f"{m}|{p}"] = {"runs": len(keys), **{q: dict(zip(("iqm", "lo", "hi"), iqm_ci([runs[k][q] for k in keys], keys)))
                                                 | {"mean": float(np.mean([runs[k][q] for k in keys]))} for q in ("AP", "AF")}}
    return out


def detection(recs):
    g = defaultdict(list)
    for k, v in recs.items():
        r = v["result"]
        if not k.startswith("x12_repeat") and v["job"]["method"] in ("M11", "M11-C", "M9", "M9-W") and r["protocol"] != "P3":
            g[v["job"]["method"], r["protocol"]].append(detection_quality(r["change_times"], r["detections"], r["transitions"]) | {"changes": len(r["change_times"])})
    return {f"{m}|{p}": {"runs": len(x), "changes": sum(y["changes"] for y in x), "missed": sum(y["missed"] for y in x),
                         "mean_delay": float(np.mean([d for y in x for d in y["delays"]])) if any(y["delays"] for y in x) else None,
                         "false_alarms_per_1e6": float(np.mean([y["false_alarms_per_1e6"] for y in x]))} for (m, p), x in sorted(g.items())}


def main(folder):
    out = REPO / "results" / "review"
    out.mkdir(parents=True, exist_ok=True)
    recs, tune = load(folder)
    I = integrity(recs, tune, load_configs())
    (out / "integrity.json").write_text(json.dumps(I, indent=1))
    print(json.dumps({k: v for k, v in I.items() if k != "tuning_AP"}, indent=1), I["tuning_AP"]["A"])
    assert I["ok"], "incomplete"
    t = tables(recs)
    sec = defaultdict(list)
    for k, v in recs.items():
        sec[v["result"]["protocol"]].append(v["wall_seconds"])
    A = {"margin": MARGIN, "comparisons": compare(t), "descriptives": describe(t), "detection": detection(recs),
         "median_job_seconds": {p: float(np.median(x)) for p, x in sec.items()},
         "per_run": {f"{m}|{p}|o{o}|s{s}": v for (m, p), r in t.items() for (o, s), v in r.items()}}
    (out / "analysis.json").write_text(json.dumps(A, indent=1))
    return A


if __name__ == "__main__":
    main(sys.argv[1])
