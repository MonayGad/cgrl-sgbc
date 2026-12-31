"""Phase 10 figures (plan 10.1, item 3). Static PNGs, light surface, palette of the dataviz reference.

python -m cgrl.analysis.figures <phase8_results_dir> <out_dir>
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .stage2 import load_shards, p_matrix

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GRAY = "#b8b8b8"
# four highlighted methods: identity by color AND line style, direct-labelled
HL = {"M11": ("#f47230", "-", "SGBC (M11)"), "M1": ("#257de0", "--", "FT (M1)"),
      "M7": ("#00b894", "-.", "BC-Oracle (M7)"), "M9": ("#f2a600", ":", "BC-Reward (M9)")}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 1. p matrices
def p_matrices(recs, out):
    for proto in ("P1", "C1"):
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"wspace": 0.08})
        for ax, m in zip(axes, ("M1", "M7", "M9", "M11")):
            mats = [p_matrix(r["result"]) for r in recs.values()
                    if r["result"]["method_id"] == m and r["result"]["protocol"] == proto and r["job"]["kind"] == "s2"]
            M = np.mean(mats, axis=0)
            im = ax.imshow(M, cmap=BLUES, vmin=0.90 if proto == "C1" else 0.96, vmax=1.0)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7,
                            color="white" if (M[i, j] - im.norm.vmin) / (im.norm.vmax - im.norm.vmin) > 0.62 else INK)
            ax.set_title(HL[m][2], fontsize=10, color=INK)
            ax.set_xticks(range(5), [f"R{j + 1}" for j in range(5)])
            ax.set_yticks(range(5), [f"after R{i + 1}" for i in range(5)] if m == "M1" else [])
            ax.tick_params(colors=INK2, labelsize=8, length=0)
            for s in ax.spines.values():
                s.set_visible(False)
        cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
        cb.ax.tick_params(labelsize=8, colors=INK2); cb.outline.set_visible(False)
        fig.suptitle(f"{proto}: p on regime j (column) after training through regime i (row), mean of 15 runs; "
                     "regimes in visiting order", fontsize=10, color=INK, x=0.45)
        _save(fig, out / f"fig_pmatrix_{proto}.png")


# ---------------------------------------------------------------- 2. lifetime curves
def lifetime(recs, out, proto="C1", order=0):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for m, (col, ls, lab) in HL.items():
        runs = [r["result"] for r in recs.values() if r["result"]["method_id"] == m and r["result"]["protocol"] == proto
                and r["result"]["order"] == order and r["job"]["kind"] == "s2"]
        first = runs[0]["eval_names"][0]
        grid = sorted({e["transitions"] for e in runs[0]["evals"]})
        cur, r1 = [], []
        for res in runs:
            ev = {e["transitions"]: e["p"] for e in res["evals"]}
            ends = np.cumsum(res["per_regime_transitions"])
            cur.append([ev[t][res["eval_names"][min(int(np.searchsorted(ends, t)), 4)]] for t in grid])
            r1.append([ev[t][first] for t in grid])
        x = np.array(grid) / 1e6
        axes[0].plot(x, np.mean(cur, 0), color=col, ls=ls, lw=2, label=lab)
        axes[1].plot(x, np.mean(r1, 0), color=col, ls=ls, lw=2, label=lab)
        if m == "M11":
            det = np.array(runs[0]["detections"]) / 1e6
            axes[1].plot(det, np.full_like(det, 0.893), "|", color=col, ms=9, mew=1.5)
            axes[1].text(det[-1] + 0.04, 0.893, "SGBC triggers (seed 0)", fontsize=8, color=INK2, va="center")
    ct = np.array(runs[0]["change_times"]) / 1e6
    for ax, title in zip(axes, ("p on the regime being trained (online)", f"p on regime 1 ({first})")):
        _style(ax)
        for c in ct:
            ax.axvline(c, color=AXIS, lw=1, zorder=0)
        ax.set_xlabel("transitions (millions); vertical lines = regime changes", fontsize=9, color=INK2)
        ax.set_title(title, fontsize=10, color=INK)
    axes[0].set_ylabel("p = OPT / cover cost", fontsize=9, color=INK2)
    axes[0].set_ylim(0.88, 1.0)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"{proto}, order {order}: mean of 5 seeds", fontsize=10, color=INK)
    _save(fig, out / f"fig_lifetime_{proto}.png")


# ---------------------------------------------------------------- 3. Pareto AP vs AF
def pareto(final, out):
    D = final["descriptives"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    for ax, proto in zip(axes, ("P1", "P2", "P3", "P4", "C1")):
        pts = {k.split("|")[0]: v for k, v in D.items() if k.endswith("|" + proto) and "AF" in v}
        for m, v in pts.items():
            if m in HL or m == "M10":
                continue
            ax.scatter(v["AF"]["iqm"], v["AP"]["iqm"], s=30, color=GRAY, edgecolor="white", lw=1, zorder=2)
        for m in list(HL) + ["M10"]:
            if m not in pts:
                continue
            v = pts[m]
            col = HL[m][0] if m in HL else INK2
            ax.scatter(v["AF"]["iqm"], v["AP"]["iqm"], s=48, color=col, edgecolor="white", lw=1.2, zorder=3)
            off = {"M11": (5, 4), "M9": (5, -11), "M7": (-22, -11), "M1": (5, 3), "M10": (5, 3)}[m]
            ax.annotate(m, (v["AF"]["iqm"], v["AP"]["iqm"]), xytext=off, textcoords="offset points",
                        fontsize=8, color=INK)
        _style(ax)
        ax.set_title(proto, fontsize=10, color=INK)
        ax.set_xlabel("AF (IQM, lower is better)", fontsize=8, color=INK2)
    axes[0].set_ylabel("AP (IQM, higher is better)", fontsize=8, color=INK2)
    fig.suptitle("AP vs AF per method (gray: other methods and ablations; M10 stores every graph)", fontsize=10, color=INK)
    _save(fig, out / "fig_pareto.png")


# ---------------------------------------------------------------- 4. efficiency and detection
def efficiency_detection(sec, out):
    ms = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12", "M13", "M14"]
    vals = [sec[f"{m}|P1"]["wall_clock_vs_M1"] for m in ms]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    ax.barh(range(len(ms)), vals, color=[HL["M11"][0] if m == "M11" else "#84b9f3" for m in ms], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(ms)), ms); ax.invert_yaxis()
    ax.axvline(1, color=AXIS, lw=1)
    _style(ax); ax.grid(axis="y", visible=False)
    ax.set_title("Wall-clock per 10⁶ transitions relative to FT (P1, median)", fontsize=10, color=INK)
    ax = axes[1]
    dets = [("M9", "P1"), ("M11", "P1"), ("M12", "P1"), ("M9", "P4"), ("M11", "P4"), ("M12", "P4")]
    data = [np.array(sec[f"{m}|{p}"].get("det_delays_all", [])) / 1e3 for m, p in dets]
    ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, medianprops={"color": INK},
               boxprops={"facecolor": "#cce3fd", "edgecolor": "#338ced"}, whiskerprops={"color": "#338ced"},
               capprops={"color": "#338ced"}, flierprops={"markeredgecolor": "#338ced", "markersize": 4})
    ax.set_yticks(range(1, len(dets) + 1), [f"{m} {p}" for m, p in dets]); ax.invert_yaxis()
    _style(ax); ax.grid(axis="y", visible=False)
    ax.set_xlabel("detection delay (thousand transitions)", fontsize=9, color=INK2)
    ax.set_title("Detection delay of the detected changes (A1 = M11)", fontsize=10, color=INK)
    _save(fig, out / "fig_efficiency_detection.png")


# ---------------------------------------------------------------- 5. robustness
def robustness(p9, out):
    S, G = p9["final_summary"], p9["greedy_reference"]
    sets = ["ER_n80", "ER_n160", "BA_n80", "BA_n160", "RR4", "TZOO_in", "TZOO_large",
            "NOISE_ER", "NOISE_BA", "NOISE_WS", "NOISE_SBM", "NOISE_GRID"]
    for proto in ("P1", "C1"):
        ms = [m for m in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12", "M13", "M14",
                          "Joint", "SupGNN-seq", "SupGNN-joint"] if f"{m}|{proto}|ER_n80" in S]
        M = np.array([[S[f"{m}|{proto}|{s}"]["p"]["iqm"] - G[s]["p"] for s in sets] for m in ms])
        fig, ax = plt.subplots(figsize=(11, 0.36 * len(ms) + 1.4))
        lim = 0.04
        cmap = LinearSegmentedColormap.from_list("div", ["#d24a2d", "#f4a989", "#efefef", "#84b9f3", "#1757ac"])
        ax.imshow(np.clip(M, -lim, lim), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j]) > 0.03 else INK)
        ax.set_xticks(range(len(sets)), sets, rotation=35, ha="right"); ax.set_yticks(range(len(ms)), ms)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"Phase 9, {proto} final checkpoints: IQM p minus the greedy heuristic's p on the same graphs "
                     "(blue = better than greedy)", fontsize=10, color=INK)
        _save(fig, out / f"fig_robustness_{proto}.png")


def main(p8_dir, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    recs = load_shards(sorted(glob.glob(str(Path(p8_dir) / "*.gz"))))
    final = json.loads(Path("results/phase8/final_analysis.json").read_text())
    sec = json.loads(Path("results/phase10/secondary_metrics.json").read_text())
    p9 = json.loads(Path("results/phase9/phase9_summary.json").read_text())
    p_matrices(recs, out); lifetime(recs, out, "C1"); lifetime(recs, out, "P1")
    pareto(final, out); efficiency_detection(sec, out); robustness(p9, out)
    print(sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
