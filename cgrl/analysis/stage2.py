"""Phase 8 statistics: AP / AF per run, IQM with bootstrap CIs, probability of improvement,
paired Wilcoxon tests with Holm correction, and the H3 / H5 verdicts (Amendment 12)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .metrics import average_forgetting, average_performance

N_BOOT = 20000
ALPHA = 0.05


# ---------------------------------------------------------------- loading
def load_shards(paths) -> dict:
    recs = {}
    for p in paths:
        with gzip.open(p, "rt") as f:
            for jid, r in json.load(f)["records"].items():
                if jid in recs:
                    raise ValueError(f"job {jid} appears in more than one shard file")
                recs[jid] = r
    return recs


def integrity(recs: dict, expected_ids, commit: str | None = None) -> dict:
    ids = set(recs)
    exp = set(expected_ids)
    bad = [j for j, r in recs.items() if not r.get("ok") or not r["result"].get("finite", False)]
    commits = sorted({r["job"].get("commit") for r in recs.values()})
    torches = sorted({r["result"].get("torch") for r in recs.values()})
    return {"records": len(recs), "missing": sorted(exp - ids), "unexpected": sorted(ids - exp),
            "not_ok_or_not_finite": bad, "commits": commits, "torch": torches,
            "ok": not (exp - ids) and not (ids - exp) and not bad and len(commits) == 1 and len(torches) == 1
                  and (commit is None or commits == [commit])}


# ---------------------------------------------------------------- per-run metrics
def p_matrix(res: dict) -> np.ndarray:
    """Rows: end of each regime / segment (P3: each anchor time 625k, 1.25M, ...).
    Columns: the distinct evaluation regimes in first-visit order (P3: the 5 anchors)."""
    cols = list(dict.fromkeys(res["eval_names"]))
    rows = [res["rows"][k] for k in sorted(res["rows"], key=int)]
    return np.array([[r[c] for c in cols] for r in rows], dtype=float)


def p3_ap_af(P: np.ndarray) -> tuple[float, float]:
    """P3 (plan 10.2): rows at anchor times 625k..2.5M (anchor 1..4 reached), columns anchors 0..4.
    Row i corresponds to anchor i+1. AP = mean of the last row. AF = mean over anchors j = 0..3 of
    max over rows whose anchor is >= max(j, 1) and before the last row, minus the last row."""
    n_rows, n_cols = P.shape
    assert n_rows == n_cols - 1, P.shape
    last = P[-1]
    ap = float(last.mean())
    drops = []
    for j in range(n_cols - 1):
        first_row = max(j, 1) - 1
        prev = P[first_row:n_rows - 1, j]
        drops.append(float(prev.max() - last[j]) if len(prev) else 0.0)
    return ap, float(np.mean(drops))


def seq_ap_af(P: np.ndarray, cols: list, visits: list) -> tuple[float, float]:
    """Sequential protocols, repeats allowed (Amendment 13). visits[i] = regime trained in row i.
    AP = mean of the last row. AF = mean over every regime except the one trained last of
    (max of p on it from its first visit up to the row before the last) - (p in the last row).
    Without repeats this is exactly plan 10.2's AF."""
    assert P.shape == (len(visits), len(cols)), (P.shape, visits, cols)
    last = P[-1]
    drops = []
    for j, c in enumerate(cols):
        if c == visits[-1]:
            continue
        f = visits.index(c)
        drops.append(float(P[f:len(visits) - 1, j].max() - last[j]))
    return float(last.mean()), float(np.mean(drops))


def protocol_columns(protocol: str, cfg) -> list:
    """Evaluation regimes of a protocol, for the single-row joint references (order 0's names)."""
    from ..stage2.runs import eval_names
    return list(dict.fromkeys(eval_names(protocol, 0, cfg)))


def run_metrics(res: dict, cfg=None) -> dict:
    rows = res["rows"]
    if len(rows) == 1:                                  # joint references: one evaluation at the end
        cols = protocol_columns(res["protocol"], cfg)
        r = next(iter(rows.values()))
        return {"AP": float(np.mean([r[c] for c in cols])), "AF": None}
    P = p_matrix(res)
    if res["protocol"] == "P3":
        ap, af = p3_ap_af(P)
    else:
        cols = list(dict.fromkeys(res["eval_names"]))
        visits = list(res["sequence"]) if res["protocol"] == "P2" else cols
        ap, af = seq_ap_af(P, cols, visits)
    return {"AP": ap, "AF": af}


def table(recs: dict, cfg=None) -> dict:
    """{(method_id, protocol): {(order, seed): {"AP", "AF"}}}"""
    out = {}
    for r in recs.values():
        res, job = r["result"], r["job"]
        key = (job["method"], job["protocol"])
        out.setdefault(key, {})[(job["order"], job["seed"])] = run_metrics(res, cfg)
    return out


# ---------------------------------------------------------------- statistics
def iqm(x) -> float:
    return float(stats.trim_mean(np.asarray(x, float), 0.25))


def _iqm_rows(X: np.ndarray) -> np.ndarray:
    """IQM of every row (same as scipy.stats.trim_mean(row, 0.25))."""
    return stats.trim_mean(X, 0.25, axis=1)


def _strata(keys):
    """Stratified bootstrap: resample seeds within each order (5 runs per order)."""
    orders = sorted({o for o, _ in keys})
    return [np.array([i for i, (o, _) in enumerate(keys) if o == oo]) for oo in orders]


def _boot_idx(keys, rng, n_boot) -> np.ndarray:
    """(n_boot, n_runs) indices; each stratum is resampled within itself."""
    cols = [s[rng.integers(0, len(s), (n_boot, len(s)))] for s in _strata(keys)]
    return np.concatenate(cols, axis=1)


def iqm_ci(x, keys, seed=0, n_boot=N_BOOT):
    x = np.asarray(x, float)
    bs = _iqm_rows(x[_boot_idx(keys, np.random.default_rng(seed), n_boot)])
    return iqm(x), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def diff_ci(a, b, keys, seed=0, n_boot=N_BOOT):
    """IQM(a) - IQM(b) on matched runs, the same bootstrap indices for both."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = _boot_idx(keys, np.random.default_rng(seed), n_boot)
    bs = _iqm_rows(a[idx]) - _iqm_rows(b[idx])
    return iqm(a) - iqm(b), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _poi(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rows of x vs rows of y: P(X > Y) + 0.5 P(X = Y)."""
    gt = (x[:, :, None] > y[:, None, :]).mean(axis=(1, 2))
    eq = (x[:, :, None] == y[:, None, :]).mean(axis=(1, 2))
    return gt + 0.5 * eq


def prob_improvement(a, b, keys, higher_better=True, seed=0, n_boot=N_BOOT):
    """P(X > Y) for X a run of a, Y a run of b (ties count 1/2), rliable's definition, with bootstrap CI
    (a and b resampled independently, each stratified by order)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not higher_better:
        a, b = -a, -b
    rng = np.random.default_rng(seed)
    ia, ib = _boot_idx(keys, rng, n_boot), _boot_idx(keys, rng, n_boot)
    bs = _poi(a[ia], b[ib])
    return float(_poi(a[None], b[None])[0]), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def wilcoxon(a, b, alternative):
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def summary(x, keys) -> dict:
    x = np.asarray(x, float)
    m, lo, hi = iqm_ci(x, keys)
    return {"iqm": m, "ci": [lo, hi], "mean": float(x.mean()), "std": float(x.std(ddof=1)), "n": len(x)}


def matched(tab, m1, m2, proto, metric):
    keys = sorted(set(tab[(m1, proto)]) & set(tab[(m2, proto)]))
    assert len(keys) == 15, (m1, m2, proto, len(keys))
    return ([tab[(m1, proto)][k][metric] for k in keys], [tab[(m2, proto)][k][metric] for k in keys], keys)


# ---------------------------------------------------------------- comparisons (Amendment 12)
def better(tab, m, ref, proto, metric, higher_better):
    """"m has higher AP / lower AF than ref": the 95% CI of IQM(m) - IQM(ref) excludes 0 in the
    hypothesized direction, and the one-sided paired Wilcoxon test (raw p, Holm applied by the caller)."""
    a, b, keys = matched(tab, m, ref, proto, metric)
    d, lo, hi = diff_ci(a, b, keys)
    ci_ok = lo > 0 if higher_better else hi < 0
    p = wilcoxon(a, b, "greater" if higher_better else "less")
    poi = prob_improvement(a, b, keys, higher_better)
    return {"claim": f"{m} {'higher' if higher_better else 'lower'} {metric} than {ref} on {proto}",
            "kind": "superiority", "diff_iqm": d, "diff_ci": [lo, hi], "ci_ok": ci_ok, "p": p,
            "prob_improvement": poi[0], "poi_ci": [poi[1], poi[2]]}


def not_below(tab, m, ref, proto, metric="AP"):
    """"m's AP is within the 95% CI of, or above, ref": IQM(m) >= lower end of ref's IQM 95% CI,
    and the one-sided paired Wilcoxon test of m < ref is not significant after Holm."""
    a, b, keys = matched(tab, m, ref, proto, metric)
    _, lo_ref, _ = iqm_ci(b, keys)
    ci_ok = iqm(a) >= lo_ref
    p = wilcoxon(a, b, "less")
    poi = prob_improvement(a, b, keys, True)
    return {"claim": f"{m} {metric} within the 95% CI of, or above, {ref} on {proto}",
            "kind": "not_below", "iqm_m": iqm(a), "ref_ci_low": lo_ref, "ci_ok": ci_ok, "p": p,
            "prob_improvement": poi[0], "poi_ci": [poi[1], poi[2]]}


def forgets(tab, m, proto):
    """"m forgets": AF IQM 95% CI excludes 0 (lower end > 0) and the one-sided Wilcoxon of AF > 0."""
    keys = sorted(tab[(m, proto)])
    x = [tab[(m, proto)][k]["AF"] for k in keys]
    s, lo, hi = iqm_ci(x, keys)
    p = float(stats.wilcoxon(x, alternative="greater").pvalue) if any(v != 0 for v in x) else 1.0
    return {"claim": f"{m} AF > 0 on {proto}", "kind": "superiority", "iqm": s, "ci": [lo, hi],
            "ci_ok": lo > 0, "p": p}


def decide(tests: list[dict]) -> dict:
    """Holm within the hypothesis; each test passes iff its CI criterion and its corrected test agree."""
    adj = holm([t["p"] for t in tests])
    for t, pa in zip(tests, adj):
        t["p_holm"] = pa
        t["test_ok"] = pa < ALPHA if t["kind"] == "superiority" else pa >= ALPHA
        t["passes"] = bool(t["ci_ok"] and t["test_ok"])
        t["agree"] = bool(t["ci_ok"] == t["test_ok"])
    return {"tests": tests, "confirmed": all(t["passes"] for t in tests)}


def hypotheses(tab, sgbc="M11") -> dict:
    return {
        "H3a": decide([better(tab, sgbc, "M9", "P3", "AP", True), better(tab, sgbc, "M9", "P3", "AF", False)]),
        "H3b": decide([not_below(tab, sgbc, "M7", "P1")]),
        "H5a": decide([forgets(tab, "M1", "C1")]),
        "H5b": decide([better(tab, sgbc, "M1", "C1", "AF", False), not_below(tab, sgbc, "M7", "C1")]),
    }


def descriptives(tab) -> dict:
    out = {}
    for (m, proto), runs in sorted(tab.items()):
        keys = sorted(runs)
        out[f"{m}|{proto}"] = {k: summary([runs[x][k] for x in keys], keys) for k in ("AP", "AF")
                               if all(runs[x][k] is not None for x in keys)}
    return out


def run(paths, expected_ids, commit, out_path, methods_for_descriptives=None):
    recs = load_shards(paths)
    integ = integrity(recs, expected_ids, commit)
    tab = table(recs)
    desc = descriptives({k: v for k, v in tab.items()
                         if methods_for_descriptives is None or k[0] in methods_for_descriptives})
    res = {"integrity": integ, "descriptives": desc,
           "confirmatory_M11": hypotheses(tab, "M11"),
           "exploratory_M11-L1": hypotheses(tab, "M11-L1"),
           "per_run": {f"{m}|{p}|o{o}|s{s}": v for (m, p), runs in tab.items() for (o, s), v in runs.items()}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- Amendment 13: H4 and the full tables
def two_sided(tab, m, ref, proto, metric):
    a, b, keys = matched(tab, m, ref, proto, metric)
    d, lo, hi = diff_ci(a, b, keys)
    poi = prob_improvement(a, b, keys, metric == "AP")
    return {"claim": f"{m} vs {ref} on {proto}, {metric}", "diff_iqm": d, "diff_ci": [lo, hi],
            "ci_excludes_0": bool(lo > 0 or hi < 0), "p": wilcoxon(a, b, "two-sided"),
            "prob_improvement": poi[0], "poi_ci": [poi[1], poi[2]]}


def h4(tab, protocols=("P1", "P2", "P3", "P4", "C1")) -> dict:
    tests = [two_sided(tab, "M11", ref, p, met) for ref in ("M13", "M14") for p in protocols for met in ("AP", "AF")]
    for t, pa in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = pa
        t["differs"] = bool(t["ci_excludes_0"] and pa < ALPHA)
        t["agree"] = bool(t["ci_excludes_0"] == (pa < ALPHA))
    return {"label": "exploratory", "holm_family_size": len(tests), "tests": tests}


def vs_all(tab, m="M11") -> dict:
    """Plan 10.1: SGBC against every other method on each protocol (matched runs): IQM difference with CI
    and probability of improvement. Descriptive, no tests."""
    out = {}
    for (ref, proto), runs in sorted(tab.items()):
        if ref == m or (m, proto) not in tab or len(set(runs) & set(tab[(m, proto)])) != 15:
            continue
        for met in ("AP", "AF"):
            if any(v[met] is None for v in runs.values()):
                continue
            a, b, keys = matched(tab, m, ref, proto, met)
            d, lo, hi = diff_ci(a, b, keys)
            poi = prob_improvement(a, b, keys, met == "AP")
            out[f"{m} vs {ref}|{proto}|{met}"] = {"diff_iqm": d, "diff_ci": [lo, hi], "prob_improvement": poi[0],
                                                 "poi_ci": [poi[1], poi[2]]}
    return out


def run_final(paths, expected_ids, commit, cfg, out_path, block1_path=None):
    recs = load_shards(paths)
    integ = integrity(recs, expected_ids, commit)
    tab = table(recs, cfg)
    res = {"integrity": integ, "descriptives": descriptives(tab),
           "confirmatory_M11": hypotheses(tab, "M11"), "exploratory_M11-L1": hypotheses(tab, "M11-L1"),
           "H4": h4(tab), "M11_vs_all": vs_all(tab, "M11"),
           "per_run": {f"{m}|{p}|o{o}|s{s}": v for (m, p), runs in tab.items() for (o, s), v in runs.items()}}
    if block1_path:
        b1 = json.loads(Path(block1_path).read_text())
        res["block1_reproduced"] = all(
            json.dumps(b1[f], sort_keys=True) == json.dumps(json.loads(json.dumps(res[f])), sort_keys=True)
            for f in ("confirmatory_M11", "exploratory_M11-L1"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    return res
