"""Stage 1 analysis (plan Phase 6), exactly as fixed in results/stage1/ANALYSIS_SPEC.md.

Input: the N03 result records (n03_results.json.gz) and the distance table (distances.csv).
Output: G2, Spearman table, mixed models, verdicts for H1/H2, and the g decision (decision rule 2).
"""
from __future__ import annotations

import gzip
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

DESCRIPTORS = ("combined", "degree", "clustering", "wl", "spectral")
N_BOOT = 10_000
CONDITIONS = [("gin_dense", False), ("gin_dense", True), ("mlp_node", False), ("mlp_node", True)]
COND_NAME = {("gin_dense", False): "GNN trainable", ("gin_dense", True): "GNN frozen",
             ("mlp_node", False): "MLP trainable", ("mlp_node", True): "MLP frozen"}


# ------------------------------------------------------------------------------- inputs
def load_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as g:
        return json.load(g)["records"]


def load_distances(path):
    d = pd.read_csv(path)
    return d.rename(columns={f"d_{k}": k for k in DESCRIPTORS})


def pair_type(A, B, fam_cfg):
    main = set(fam_cfg["main"])
    if A in main and B in main:
        return "cross"
    for name, g in fam_cfg["graded"].items():
        if g["base"] == A and B in g["variants"]:
            return name
    raise ValueError(f"unknown pair type for {A}->{B}")


def run_table(records, fam_cfg):
    """One row per pair run (800): AF, AG, condition, seed, pair type, and per-graph AF."""
    rows = []
    for jid, r in records.items():
        if r["job"]["kind"] != "s1_pair":
            continue
        x = r["result"]
        before, after = np.asarray(x["p_A_graphs_before"]), np.asarray(x["p_A_graphs_after"])
        rows.append({"A": x["A"], "B": x["B"], "encoder": x["encoder"], "frozen": bool(x["frozen"]),
                     "seed": int(x["seed"]), "AF": float(x["forgetting"]), "AG": float(x["p_B_zero_shot"]),
                     "ptype": pair_type(x["A"], x["B"], fam_cfg), "af_graphs": before - after, "job": jid})
    t = pd.DataFrame(rows)
    assert len(t) == 800 and t.groupby(["A", "B", "encoder", "frozen"]).size().eq(5).all()
    # the recorded AF is the mean of the per-graph AF (same 100 graphs)
    assert np.allclose(t["AF"], [g.mean() for g in t["af_graphs"]], atol=1e-6)
    return t


def pair_table(runs, dist):
    """Seed-averaged: one row per pair x condition (160), with every descriptor's d."""
    p = (runs.groupby(["A", "B", "encoder", "frozen", "ptype"], as_index=False)[["AF", "AG"]].mean())
    p = p.merge(dist, on=["A", "B"], how="left", validate="many_to_one")
    assert len(p) == 160 and not p[list(DESCRIPTORS)].isna().any().any()
    return p


# ------------------------------------------------------------------------------- G2
def boot_mean_ci(x, rng, n_boot=N_BOOT):
    x = np.asarray(x, dtype=np.float64)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def g2(records, runs, fam_cfg):
    experts, p4 = [], []
    for jid, r in records.items():
        if r["job"]["kind"] != "s1_expert":
            continue
        x = r["result"]
        row = {"job": jid, "regime": r["job"]["regime"], "encoder": x["encoder"], "seed": int(r["job"]["seed"]),
               "p": x["p"], "p_greedy": x["p_greedy"], "margin": x["p"] - (x["p_greedy"] - 0.05)}
        row["pass"] = row["margin"] >= 0
        (p4 if jid.startswith("stage1_p4ref") else experts).append(row)
    assert len(experts) == 60 and len(p4) == 50, (len(experts), len(p4))
    ft = runs[(runs.encoder == "gin_dense") & (~runs.frozen) & (runs.ptype == "cross")]
    cross = []
    for (A, B), g in ft.groupby(["A", "B"]):
        assert len(g) == 5
        per_graph = np.mean(np.stack(g["af_graphs"].to_list()), axis=0)      # seed-averaged, 100 graphs
        lo, hi = boot_mean_ci(per_graph, np.random.default_rng(0))
        cross.append({"A": A, "B": B, "AF": float(per_graph.mean()), "ci": [lo, hi], "ci_above_0": lo > 0})
    assert len(cross) == 20
    a = all(e["pass"] for e in experts)
    b = any(c["ci_above_0"] for c in cross)
    return {"experts_all_pass": a, "experts": experts, "p4_references_all_pass": all(e["pass"] for e in p4),
            "p4_references": p4, "ft_gnn_cross_pairs": cross,
            "pairs_with_forgetting_ci_above_0": sum(c["ci_above_0"] for c in cross),
            "forgetting_visible": b, "G2_pass": a and b}


# ------------------------------------------------------------------------------- Spearman
def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def spearman_table(pairs, n_boot=N_BOOT):
    pairs = pairs.sort_values(["A", "B"]).reset_index(drop=True)
    keys = pairs[["A", "B"]].drop_duplicates().reset_index(drop=True)
    idx = np.random.default_rng(0).integers(0, len(keys), size=(n_boot, len(keys)))   # shared resamples
    rows = []
    for outcome in ("AF", "AG"):
        for cond in CONDITIONS:
            sub = pairs[(pairs.encoder == cond[0]) & (pairs.frozen == cond[1])]
            sub = keys.merge(sub, on=["A", "B"], how="left", validate="one_to_one")
            assert len(sub) == 40
            for desc in DESCRIPTORS:
                d, y = sub[desc].to_numpy(), sub[outcome].to_numpy()
                alt = "greater" if outcome == "AF" else "two-sided"
                res = stats.spearmanr(d, y, alternative=alt)
                boot, dropped = [], 0
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for ii in idx:
                        rb = stats.spearmanr(d[ii], y[ii]).statistic
                        if np.isfinite(rb):
                            boot.append(rb)
                        else:
                            dropped += 1
                rows.append({"outcome": outcome, "condition": COND_NAME[cond], "descriptor": desc,
                             "rho": float(res.statistic), "ci_lo": float(np.quantile(boot, 0.025)),
                             "ci_hi": float(np.quantile(boot, 0.975)), "p": float(res.pvalue),
                             "alternative": alt, "boot_dropped": dropped})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for _, g in t.groupby(["outcome", "condition"]):
        t.loc[g.index, "p_holm"] = holm(g["p"])
    return t


# ------------------------------------------------------------------------------- mixed models
def fit_mixed(runs, dist, desc, outcome):
    import statsmodels.formula.api as smf
    d = dist[["A", "B", desc]].rename(columns={desc: "d"})
    d["dz"] = (d["d"] - d["d"].mean()) / d["d"].std(ddof=0)
    t = runs.merge(d, on=["A", "B"], how="left", validate="many_to_one")
    t["gnn"] = (t.encoder == "gin_dense").astype(float)
    t["frozen_"] = t.frozen.astype(float)
    t["y"] = t[outcome]
    t["one"] = 1
    model = smf.mixedlm("y ~ dz * gnn * frozen_", t, groups="one", re_formula="0",
                        vc_formula={"seed": "0 + C(seed)", "ptype": "0 + C(ptype)"})
    fit, used = None, None
    for method in ("lbfgs", "powell", "nm"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                f = model.fit(reml=True, method=method)
            except Exception:                                  # noqa: BLE001 - try the next optimizer
                continue
        fe_var = np.diag(f.cov_params().loc[f.fe_params.index, f.fe_params.index].to_numpy())
        if f.converged and np.all(np.isfinite(fe_var)) and np.all(fe_var > 0):   # spec addendum A
            fit, used = f, method
            break
    if fit is None:
        return {"descriptor": desc, "outcome": outcome, "converged": False}
    fe = fit.fe_params
    cov = fit.cov_params().loc[fe.index, fe.index]
    combos = {"MLP trainable": ["dz"], "GNN trainable": ["dz", "dz:gnn"],
              "MLP frozen": ["dz", "dz:frozen_"], "GNN frozen": ["dz", "dz:gnn", "dz:frozen_", "dz:gnn:frozen_"]}
    sd_y = float(t["y"].std(ddof=0))
    slopes = {}
    for name, terms in combos.items():
        w = pd.Series(0.0, index=fe.index)
        w[terms] = 1.0
        est = float(w @ fe)
        se = float(np.sqrt(w @ cov @ w))
        slopes[name] = {"slope_per_sd_d": est, "se": se, "ci": [est - 1.96 * se, est + 1.96 * se],
                        "p_one_sided_gt0": float(stats.norm.sf(est / se)),
                        "slope_in_sd_of_outcome": est / sd_y if sd_y > 0 else None}
    b, se_b = float(fe["gnn"]), float(np.sqrt(cov.loc["gnn", "gnn"]))
    return {"descriptor": desc, "outcome": outcome, "converged": True, "optimizer": used,
            "n": int(len(t)), "fixed_effects": {k: float(v) for k, v in fe.items()},
            "fixed_effects_se": {k: float(np.sqrt(cov.loc[k, k])) for k in fe.index},
            "variance_components": {k: float(v) for k, v in zip(model.exog_vc.names, fit.vcomp)},
            "residual_variance": float(fit.scale), "slopes": slopes,
            "gnn_coef": {"estimate": b, "se": se_b, "ci": [b - 1.96 * se_b, b + 1.96 * se_b],
                         "p_one_sided_lt0": float(stats.norm.cdf(b / se_b))}}


def mixed_models(runs, dist):
    out = [fit_mixed(runs, dist, desc, o) for o in ("AF", "AG") for desc in DESCRIPTORS]
    for o in ("AF", "AG"):
        fits = [m for m in out if m["outcome"] == o]
        if all(m["converged"] for m in fits):
            for key, getp in (("slope_gnn_trainable_p_holm", lambda m: m["slopes"]["GNN trainable"]["p_one_sided_gt0"]),
                              ("gnn_coef_p_holm", lambda m: m["gnn_coef"]["p_one_sided_lt0"])):
                for m, ph in zip(fits, holm([getp(m) for m in fits])):
                    m[key] = float(ph)
    return out


# ------------------------------------------------------------------------------- verdicts and g
def verdicts(sp, mm):
    row = sp[(sp.outcome == "AF") & (sp.condition == "GNN trainable") & (sp.descriptor == "combined")].iloc[0]
    m = next(x for x in mm if x["outcome"] == "AF" and x["descriptor"] == "combined")
    h1 = bool(row.ci_lo > 0 and row.p_holm < 0.05)
    h2 = None
    if m["converged"]:
        h2 = bool(m["gnn_coef"]["ci"][1] < 0 and m.get("gnn_coef_p_holm", 1.0) < 0.05)
    return {"H1": {"confirmed": h1, "rho": row.rho, "ci": [row.ci_lo, row.ci_hi], "p_holm": row.p_holm,
                   "mixed_slope_gnn_trainable": m["slopes"]["GNN trainable"] if m["converged"] else None},
            "H2": {"confirmed": h2, "gnn_coef": m["gnn_coef"] if m["converged"] else None,
                   "p_holm": m.get("gnn_coef_p_holm")},
            "rule": "results/stage1/ANALYSIS_SPEC.md, Section 4"}


def decide_g(sp):
    row = sp[(sp.outcome == "AF") & (sp.condition == "GNN trainable") & (sp.descriptor == "combined")].iloc[0]
    above = bool(row.ci_lo > 0)
    return {"g": "distance" if above else "one",
            "rule": "PREREGISTRATION.md Section 4, rule 2: if the 95% CI of rho(AF, d_combined) for trainable "
                    "GNN lies entirely above 0, g(d) = clip(d / median(d), 0.25, 4) ('distance'); otherwise g = 1 ('one')",
            "rho": float(row.rho), "ci": [float(row.ci_lo), float(row.ci_hi)], "ci_entirely_above_0": above}


def write_g(decision, path, commit=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc = {"g": decision["g"], "decided_by": "cgrl/stage1/analysis.py (Phase 6)", "rule": decision["rule"],
           "rho_AF_d_combined_gnn_trainable": round(decision["rho"], 6),
           "ci95": [round(c, 6) for c in decision["ci"]], "code_commit": commit}
    Path(path).write_text("# Written by the Phase 6 analysis script. Do not edit by hand.\n"
                          + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


# ------------------------------------------------------------------------------- plots
def scatter(pairs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for outcome in ("AF", "AG"):
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
        for ax, cond in zip(axes.ravel(), CONDITIONS):
            s = pairs[(pairs.encoder == cond[0]) & (pairs.frozen == cond[1])]
            for pt, g in s.groupby("ptype"):
                ax.scatter(g["combined"], g[outcome], s=18, label=pt)
            ax.axhline(0, lw=0.6, color="0.6")
            ax.set_title(COND_NAME[cond], fontsize=10)
            ax.set_xscale("log")
        for ax in axes[1]:
            ax.set_xlabel("d(A, B), combined descriptor (MMD², log scale)")
        for ax in axes[:, 0]:
            ax.set_ylabel(outcome + (" (forgetting, + = forgot)" if outcome == "AF" else " (zero-shot p on B)"))
        axes[0, 0].legend(fontsize=7, title="pair type", title_fontsize=7)
        fig.suptitle(f"Stage 1: d(A, B) vs {outcome}, seeds averaged (40 pairs per panel)")
        fig.tight_layout()
        fig.savefig(Path(out_dir) / f"scatter_d_vs_{outcome}.png", dpi=130)
        plt.close(fig)


# ------------------------------------------------------------------------------- driver
def run(results_dir, fam_cfg, out_dir, g_path, commit=None, n_boot=N_BOOT):
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(results_dir / "n03_results.json.gz")
    dist = load_distances(results_dir / "distances.csv")
    runs = run_table(records, fam_cfg)
    pairs = pair_table(runs, dist)
    G2 = g2(records, runs, fam_cfg)
    sp = spearman_table(pairs, n_boot=n_boot)
    mm = mixed_models(runs, dist)
    V = verdicts(sp, mm)
    gd = decide_g(sp)
    write_g(gd, g_path, commit)
    pairs.to_csv(out_dir / "pair_table.csv", index=False)
    sp.to_csv(out_dir / "spearman.csv", index=False)
    (out_dir / "g2.json").write_text(json.dumps(G2, indent=1, default=float))
    (out_dir / "mixed_models.json").write_text(json.dumps(mm, indent=1, default=float))
    (out_dir / "verdicts.json").write_text(json.dumps({"verdicts": V, "g_decision": gd, "G2_pass": G2["G2_pass"],
                                                       "code_commit": commit}, indent=1, default=float))
    scatter(pairs, out_dir)
    return {"G2": G2, "spearman": sp, "mixed": mm, "verdicts": V, "g": gd}
