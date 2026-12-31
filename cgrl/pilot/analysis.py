"""Decisions of the pilot and the report of the feasibility check.

Pilot (pre-registration Section 4):
  rule 1  budget: per tuning family, the smallest b in {250k, 500k, 1M} with p_b >= 0.99 * p_2M
          (within 1% of the 2M score); the per-regime budget is the largest of these over the
          three families, then 500k if that is <= 500k, else 1M. (The rule names no aggregation
          over families; the largest one is the only choice under which every family has
          converged, and is written here before the pilot runs.)
  rule 5  c from the cscale job.
  G1      every test passes on the GPU; aggregate throughput >= 10k transitions/s.
Feasibility check (Amendments 1 and 2): report per regime, and the case A / B / C decision, which
reads the sealed run 3 only when run 1 does not meet the forgetting criterion.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_BOOT = 10_000


# ------------------------------------------------------------------------------- pilot decisions
def decide_budget(budget_results):
    per_family = {}
    for r in budget_results:
        p = {int(k): v for k, v in r["p"].items()}
        target = 0.99 * p[2_000_000]
        ok = [b for b in (250_000, 500_000, 1_000_000) if p[b] >= target]
        per_family[r["family"]] = {"p": p, "target_99pct_of_2M": target,
                                   "smallest_within_1pct": min(ok) if ok else None}
    smallest = [v["smallest_within_1pct"] for v in per_family.values()]
    worst = None if any(s is None for s in smallest) else max(smallest)
    if worst is None:
        budget, note = 1_000_000, ("a family is not within 1% of its 2M score even at 1M; the rule's "
                                   "largest option (1M) is used and this is reported")
    else:
        budget, note = (500_000 if worst <= 500_000 else 1_000_000), "rule 1 as written"
    return {"per_family": per_family, "largest_needed": worst, "budget_per_regime": budget, "note": note}


def summarize_throughput(single, multi):
    """single: results of 1 worker per method; multi: {label: [results of the concurrent workers]}."""
    s = {r["method"]: r["tps"] for r in single}
    agg = {k: {"workers": len(v), "aggregate_tps": float(sum(r["transitions_timed"] for r in v) /
                                                         max(r["seconds_timed"] for r in v)),
               "per_worker_tps": [r["tps"] for r in v]} for k, v in multi.items()}
    ft = s.get("M1")
    over = {m: ft / v for m, v in s.items()} if ft else {}
    return {"single_worker_tps": s, "multi_worker": agg, "overhead_vs_ft_gnn": over}


# Section 11 of the plan: raw transitions at a 500k budget, per phase and kind of method.
RAW = {  # phase: [(raw transitions, kind)]
    "Stage 1": [(455e6, "ft")],
    "Tuning": [(210e6, "mix")],
    "Stage 2 shard A": [(427.5e6, "mix"), (50e6, "other")],
    "Stage 2 shard B": [(427.5e6 + 525e6, "mix")],
    "Stage 2 shard C": [(427.5e6, "mix"), (270e6, "sgbc")],
    # Amendments 3-4: track C1 (14 methods x 3 orders x 5 seeds x 5 regimes, no regime-1 reuse)
    # and ablation A5 on C1 (15 runs); runs only because N02 run 4 forgot
    "Stage 2 shard C1": [(525e6, "mix"), (37.5e6, "sgbc")],
}
FIXED_HOURS = {"Robustness (evaluation only, plan estimate)": 0.6}


def recompute_runtime(agg_tps, overhead, budget):
    """hours = sum raw x factor / (aggregate FT-GNN throughput x 3600). Measured factors: FT 1.0,
    BC-type = M7's, SGBC = M11's; methods not measured (EWC, UPGD, ...) keep the plan's 1.05.
    `mix` is the plan's half BC-type / half other split. A 1M budget doubles every raw count."""
    f = {"ft": 1.0, "other": 1.05, "bc": overhead.get("M7", 1.3), "sgbc": overhead.get("M11", 1.3)}
    f["mix"] = 0.5 * (f["bc"] + f["other"])
    scale = budget / 500_000
    rows, total = {}, 0.0
    for ph, parts in RAW.items():
        h = sum(raw * scale * f[k] for raw, k in parts) / (agg_tps * 3600)
        rows[ph] = round(h, 2); total += h
    rows.update(FIXED_HOURS); total += sum(FIXED_HOURS.values())
    return {"factors": f, "budget_scale": scale, "hours": rows, "total_gpu_hours": round(total, 2),
            "formula": "Section 11: sum(raw x factor) / (aggregate throughput x 3600)"}


# ------------------------------------------------------------------------------- feasibility check
def _boot_ci(x, rng):
    x = np.asarray(x, dtype=np.float64)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def _references(pool_paths, name):
    z = np.load(pool_paths(name))
    opt = z["opt"].astype(np.float64)
    return {"greedy": opt / z["greedy"], "approx2": opt / z["approx2"],
            "in_train": int(z["in_train"].sum()) if "in_train" in z.files else 0}


def regime_table(run, pool_paths, seed=0):
    """Amendment 1, item 1: per regime i that is not the last, peak vs final vs greedy/2-approx."""
    rng = np.random.default_rng(seed)
    names = run["order_names"]
    G = {int(k): v for k, v in run["row_graphs"].items()}
    last = len(names) - 1
    out = []
    for i, name in enumerate(names[:-1]):
        peak, final = np.array(G[i][name]), np.array(G[last][name])
        ref = _references(pool_paths, name)
        d = peak - final
        lo, hi = _boot_ci(d, rng)
        gap_lo, gap_hi = _boot_ci(final - ref["greedy"], rng)
        pg = float(ref["greedy"].mean())
        out.append({
            "regime": i, "name": name,
            "p_peak": float(peak.mean()), "p_final": float(final.mean()),
            "p_greedy": pg, "p_2approx": float(ref["approx2"].mean()),
            "delta": float(d.mean()), "delta_ci95": [lo, hi], "delta_ci_halfwidth": (hi - lo) / 2,
            "forgetting": bool(lo > 0),
            "gap_to_greedy_peak": float(peak.mean()) - pg, "gap_to_greedy_final": float(final.mean()) - pg,
            "final_minus_greedy_ci95": [gap_lo, gap_hi], "final_below_greedy": bool(gap_hi < 0),
            "headroom_lost": float(d.mean() / (1 - pg)) if pg < 1 else None,
            "eval_graphs_also_in_training": ref["in_train"],
        })
    return out


def trigger_report(run):
    """Amendment 1, item 3: each true switch's first detection, delays, misses and false alarms."""
    det = sorted(run.get("detections") or [])
    ch = list(run["change_times"])
    ends = ch[1:] + [float("inf")]
    used, per = set(), []
    for c, e in zip(ch, ends):
        hit = next((t for t in det if c <= t < e), None)
        per.append({"change_at": c, "detected_at": hit, "delay_transitions": None if hit is None else hit - c})
        if hit is not None:
            used.add(hit)
    false = [t for t in det if t not in used]
    return {"switches": per, "missed": sum(p["detected_at"] is None for p in per),
            "false_alarms": false, "n_false_alarms": len(false), "tau": run.get("tau")}


def interference_report(m1, m11, value_coef, entropy_coef):
    """Amendment 1, item 4: plasticity (peak p of M11 vs M1 on each regime), BC/PPO loss ratio."""
    names = m1["order_names"]
    peak = lambda r, i: r["rows"][str(i)][names[i]] if str(i) in r["rows"] else r["rows"][i][names[i]]
    plast = [{"regime": i, "name": n, "p_peak_M1": peak(m1, i), "p_peak_M11": peak(m11, i),
              "difference": peak(m11, i) - peak(m1, i)} for i, n in enumerate(names)]
    U = m11["updates_per_regime"]
    ratios = []
    for k in range(len(names)):
        seg = m11["train_log"][k * U:(k + 1) * U]
        r = [s.get("extra", 0.0) / max(abs(s["pg"] + value_coef * s["vf"] - entropy_coef * s["ent"]), 1e-12)
             for s in seg]
        ratios.append({"regime": k, "median_bc_over_ppo": float(np.median(r)) if r else None,
                       "max_bc_over_ppo": float(np.max(r)) if r else None})
    finite = all(np.isfinite([s.get(k, 0.0) for s in run["train_log"] for k in ("pg", "vf", "ent", "extra")]).all()
                 for run in (m1, m11)) and m1["params_finite"] and m11["params_finite"]
    return {"plasticity": plast, "bc_over_ppo_loss": ratios, "all_values_finite": bool(finite)}


def check_report(run1, run2, pool_paths, value_coef, entropy_coef):
    t1 = regime_table(run1, pool_paths)
    return {"run1_M1": t1, "run2_M11": regime_table(run2, pool_paths),
            "forgetting_run1": any(r["forgetting"] for r in t1),
            "trigger_M11": trigger_report(run2),
            "interference": interference_report(run1, run2, value_coef, entropy_coef),
            "budget": run1["budget"], "c": run2.get("c"), "g_M11": run2.get("g")}


def decide(report, sealed_path: Path, pool_paths):
    """Amendment 2. The sealed run 3 is opened ONLY if run 1 does not meet the criterion."""
    if report["forgetting_run1"]:
        return {"case": "A", "action": "continue the plan unchanged",
                "run3": "fallback run made, not used (sealed file not opened)"}
    run3 = json.loads(Path(sealed_path).read_text())["result"]
    t3 = regime_table(run3, pool_paths)
    if any(r["forgetting"] for r in t3):
        return {"case": "B", "action": "adopt the G2 fallback for P1 before Stage 1 (Section 5); "
                                       "nothing else changes", "run3_M1": t3}
    return {"case": "C", "action": "stop: no Stage 1 or Stage 2 run; decide with the supervisor "
                                   "and record Amendment 3 first", "run3_M1": t3}


def decide_c1(report_c1):
    """Amendment 3: C1 runs in Stage 2 only if run 4 (FT-GNN on C1) meets the forgetting criterion."""
    if report_c1["forgetting_run1"]:
        return {"C1": "run in Stage 2", "reason": "run 4 (FT-GNN, C1) forgets: Delta CI above 0 in at least one regime"}
    return {"C1": "not run further", "reason": "run 4 shows no forgetting even with cost conflict; reported as such"}
