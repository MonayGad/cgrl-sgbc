"""Stage 1 exploratory analysis, as fixed in results/stage1/EXPLORATORY_SPEC.md.

Exploratory only: confirms no hypothesis and configures nothing in Stage 2.
"""
from __future__ import annotations

import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .analysis import COND_NAME, CONDITIONS, N_BOOT, load_distances, load_records, pair_type


def pair_runs(records, fam_cfg):
    rows = []
    for r in records.values():
        if r["job"]["kind"] != "s1_pair":
            continue
        x = r["result"]
        rows.append({"A": x["A"], "B": x["B"], "encoder": x["encoder"], "frozen": bool(x["frozen"]),
                     "seed": int(x["seed"]), "AF": x["forgetting"], "AG": x["p_B_zero_shot"],
                     "gain": x["p_B_final"] - x["p_B_zero_shot"], "ptype": pair_type(x["A"], x["B"], fam_cfg)})
    t = pd.DataFrame(rows)
    assert len(t) == 800
    return t


def _q(b, q):
    b = b[np.isfinite(b)]
    return float(np.quantile(b, q)) if len(b) else float("nan")


def _rho(x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stats.spearmanr(x, y).statistic


def e1(runs, dist, n_boot=N_BOOT):
    p = runs.groupby(["A", "B", "encoder", "frozen"], as_index=False)[["AF", "AG", "gain"]].mean()
    p = p.merge(dist[["A", "B", "combined"]], on=["A", "B"], validate="many_to_one")
    keys = p[["A", "B"]].drop_duplicates().sort_values(["A", "B"]).reset_index(drop=True)
    idx = np.random.default_rng(0).integers(0, len(keys), size=(n_boot, len(keys)))
    rows = []
    for cond in CONDITIONS:
        s = keys.merge(p[(p.encoder == cond[0]) & (p.frozen == cond[1])], on=["A", "B"], validate="one_to_one")
        af = s["AF"].to_numpy()
        boots = {}
        for pred in ("AG", "gain", "combined"):
            x = s[pred].to_numpy()
            res = stats.spearmanr(x, af)
            b = np.array([_rho(x[i], af[i]) for i in idx])
            boots[pred] = b
            ok = np.isfinite(b)
            rows.append({"condition": COND_NAME[cond], "predictor": pred, "rho": float(res.statistic),
                         "ci_lo": _q(b, 0.025), "ci_hi": _q(b, 0.975),
                         "p_two_sided": float(res.pvalue), "boot_dropped": int((~ok).sum())})
        diff = boots["gain"] - boots["combined"]
        ok = np.isfinite(diff)
        rows.append({"condition": COND_NAME[cond], "predictor": "gain minus combined",
                     "rho": float(stats.spearmanr(s["gain"], af).statistic - stats.spearmanr(s["combined"], af).statistic),
                     "ci_lo": _q(diff, 0.025), "ci_hi": _q(diff, 0.975),
                     "p_two_sided": None, "boot_dropped": int((~ok).sum())})
    return pd.DataFrame(rows), p


def eta2(y, groups):
    y = np.asarray(y, float)
    g = pd.Series(y).groupby(np.asarray(groups))
    ss_between = float(sum(len(v) * (v.mean() - y.mean()) ** 2 for _, v in g))
    ss_total = float(((y - y.mean()) ** 2).sum())
    return ss_between / ss_total if ss_total > 0 else 0.0


def e2(runs, dist, fam_cfg, n_perm=N_BOOT):
    main = list(fam_cfg["main"])
    cross = runs[runs.ptype == "cross"]
    p = cross.groupby(["A", "B", "encoder", "frozen"], as_index=False)["AF"].mean()
    out, by_target = {}, []
    dmap = {(a, b): v for a, b, v in zip(dist.A, dist.B, dist.combined)}
    d_asym = max(abs(dmap[(a, b)] - dmap[(b, a)]) / max(dmap[(a, b)], dmap[(b, a)]) for a, b in combinations(main, 2))
    for cond in CONDITIONS:
        s = p[(p.encoder == cond[0]) & (p.frozen == cond[1])].reset_index(drop=True)
        assert len(s) == 20
        y = s["AF"].to_numpy()
        rng = np.random.default_rng(0)
        res = {}
        for role in ("B", "A"):
            obs = eta2(y, s[role])
            perm = np.array([eta2(y, rng.permutation(s[role].to_numpy())) for _ in range(n_perm)])
            res[f"eta2_{'target' if role == 'B' else 'source'}"] = obs
            res[f"p_perm_{'target' if role == 'B' else 'source'}"] = float((1 + (perm >= obs).sum()) / (1 + n_perm))
        af = {(a, b): v for a, b, v in zip(s.A, s.B, s.AF)}
        fwd = np.array([af[(a, b)] for a, b in combinations(main, 2)])
        bwd = np.array([af[(b, a)] for a, b in combinations(main, 2)])
        r = stats.spearmanr(fwd, bwd)
        res.update(rho_AF_AB_vs_BA=float(r.statistic), p_two_sided=float(r.pvalue),
                   mean_abs_asymmetry=float(np.abs(fwd - bwd).mean()),
                   mean_abs_AF=float(np.abs(np.concatenate([fwd, bwd])).mean()))
        out[COND_NAME[cond]] = res
        runs_c = cross[(cross.encoder == cond[0]) & (cross.frozen == cond[1])]
        for B, g in runs_c.groupby("B"):
            v = g["AF"].to_numpy()
            assert len(v) == 20
            m = v[np.random.default_rng(0).integers(0, len(v), size=(n_perm, len(v)))].mean(1)
            by_target.append({"condition": COND_NAME[cond], "target_B": B, "mean_AF": float(v.mean()),
                              "ci_lo": float(np.quantile(m, 0.025)), "ci_hi": float(np.quantile(m, 0.975))})
    out["d_combined_max_relative_asymmetry"] = float(d_asym)
    return out, pd.DataFrame(by_target)


def scatter(p, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for ax, cond in zip(axes.ravel(), CONDITIONS):
        s = p[(p.encoder == cond[0]) & (p.frozen == cond[1])]
        ax.scatter(s["gain"], s["AF"], s=18)
        ax.axhline(0, lw=0.6, color="0.6")
        ax.set_title(COND_NAME[cond], fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("adaptation gain on B = p_B final − p_B zero-shot")
    for ax in axes[:, 0]:
        ax.set_ylabel("AF (+ = forgot)")
    fig.suptitle("Exploratory: adaptation gain vs forgetting (40 pairs per panel, seeds averaged)")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "scatter_adaptation_vs_AF.png", dpi=130)
    plt.close(fig)


def run(results_dir, fam_cfg, out_dir, n_boot=N_BOOT):
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = pair_runs(load_records(results_dir / "n03_results.json.gz"), fam_cfg)
    dist = load_distances(results_dir / "distances.csv")
    t1, p = e1(runs, dist, n_boot)
    r2, bt = e2(runs, dist, fam_cfg, n_boot)
    t1.to_csv(out_dir / "e1_predictors.csv", index=False)
    (out_dir / "e2_source_target.json").write_text(json.dumps(r2, indent=1))
    bt.to_csv(out_dir / "e2_by_target.csv", index=False)
    scatter(p, out_dir)
    return {"e1": t1, "e2": r2, "by_target": bt}
