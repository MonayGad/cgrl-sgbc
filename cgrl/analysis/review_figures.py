"""Figure and LaTeX tables of the review runs (Amendments 19-21), all from results/review/analysis.json.

python -m cgrl.analysis.review_figures PAPER_DIR"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from . import paper_figures as F

A = json.loads((Path(__file__).resolve().parents[2] / "results/review/analysis.json").read_text())
PROT = ["P1", "P2", "P3", "P4", "C1", "LC1", "XC1", "D1"]
TITLE = {**F.PNAME, "LC1": "LC1 long", "XC1": "XC1 larger", "D1": "D1 dom. set"}
ARMS = [("M7", r"BC-Oracle, $\lambda_0$=1"), ("M7-W", r"BC-Oracle, $\lambda_0$=0.01"), ("M9", r"BC-Reward, $\lambda_0$=1"),
        ("M9-W", r"BC-Reward, $\lambda_0$=0.01"), ("M15", "BC-Always"), ("M1-LR", "FT-GNN, same rate")]
TEX = {"M11": "SGBC", "M11-C": "SGBC, own statistics", "M7": r"BC-Oracle, $\lambda_0{=}1$", "M7-W": r"BC-Oracle, $\lambda_0{=}0.01$",
       "M9": r"BC-Reward, $\lambda_0{=}1$", "M9-W": r"BC-Reward, $\lambda_0{=}0.01$", "M15": "BC-Always", "M1-LR": "FT-GNN, same rate"}


def figure(out):
    plt.rcParams.update(F.RC)
    fig, axes = plt.subplots(2, 8, figsize=(F.W2, 3.45), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.995, top=0.935, bottom=0.175, hspace=0.5, wspace=0.13)
    for r, met in enumerate(("AP", "AF")):
        R = {(x["b"], x["protocol"]): x for x in A["comparisons"][met] if x["a"] == "M11"}
        for ax, p in zip(axes[r], PROT):
            for y, (m, _) in enumerate(ARMS):
                x = R.get((m, p))
                if x is None:
                    continue
                sig, out0 = x["p_holm"] < 0.05, x["favours"] != "none"
                c = F.ORANGE if sig else F.BLUE if out0 else F.DOT
                ax.plot([1000 * v for v in x["ci"]], [y, y], color=c, lw=1.4, solid_capstyle="round")
                ax.plot(1000 * x["mean"], y, "s" if sig else "o", ms=4.2, color=c if out0 else "white", mec=c, mew=1.1)
            F._ax(ax); ax.axvline(0, color=F.INK2, lw=0.8, zorder=1); ax.set_ylim(len(ARMS) - .4, -.6)
            ax.tick_params(axis="y", length=0, colors=F.INK)
            if r == 0:
                ax.set_title(TITLE[p], fontsize=7.5)
        for grp in (axes[r][:4], axes[r][4:]):
            lo, hi = min(a.get_xlim()[0] for a in grp), max(a.get_xlim()[1] for a in grp)
            for a in grp:
                a.set_xlim(lo, hi); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, steps=[1, 2, 5, 10]))
        fig.text(0.575, axes[r][0].get_position().y0 - 0.092, f"SGBC minus comparator, {met} " + r"($\times10^{-3}$; "
                 + ("right" if met == "AP" else "left") + " favors SGBC)", ha="center", va="center", fontsize=8)
    axes[0][0].set_yticks(range(len(ARMS)), [n for _, n in ARMS])
    H = [plt.Line2D([], [], marker=mk, color=c, mfc=f, mec=c, ms=4.2, lw=1.4, label=t) for mk, c, f, t in
         (("s", F.ORANGE, F.ORANGE, "significant after Holm correction"), ("o", F.BLUE, F.BLUE, "95% CI excludes 0"), ("o", F.DOT, "white", "95% CI includes 0"))]
    fig.legend(handles=H, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.575, -0.012))
    F._save(fig, Path(out), "fig18_timing")


def n(x, k=1):
    return f"{1000 * x:+.{k}f}".replace("-", "$-$").replace("+", "$+$")


def ci(r):
    return f"{n(r['mean'])} [{n(r['ci'][0])}, {n(r['ci'][1])}]"


def tables(out):
    D, rows = A["descriptives"], ["M11", "M11-C", "M7", "M7-W", "M9", "M9-W", "M15", "M1-LR"]
    def tab(met, best):
        t = []
        for m in rows:
            c = []
            for p in PROT:
                v = D.get(f"{m}|{p}")
                if v is None:
                    c.append("--"); continue
                s = f"{v[met]['iqm']:.4f}".replace("-", "$-$")
                top = best(D[f"{k}|{p}"][met]["iqm"] for k in rows if f"{k}|{p}" in D)
                c.append(rf"\underline{{{s}}}" if v[met]["iqm"] == top else s)
            t.append(f"{'SGBC (ours)' if m == 'M11' else TEX[m]} & " + " & ".join(c) + r" \\")
        return t
    head = " & P1 & P2 & P3 & P4 & C1 & LC1 & XC1 & D1"
    o = [r"\begin{table*}[t]\centering\footnotesize", r"\caption{Follow-up runs: average performance AP (IQM). P1--C1: 30 runs (three orders, ten seeds); LC1, XC1, and D1: 15 runs (five seeds). "
         r"Underlined: best of the column. ``SGBC, own statistics'' standardizes the signatures without data from other families. --: not run. Table~S10 of the supplement gives AF.}\label{tab:follow}",
         r"\begin{tabular}{lcccccccc}\toprule", "Method" + head + r" \\\midrule", *tab("AP", max), r"\bottomrule\end{tabular}\end{table*}"]
    (out / "tables/tab_follow.tex").write_text("\n".join(o) + "\n")
    o = [r"\begin{table*}[!ht]\centering\footnotesize", r"\caption{Follow-up runs: average forgetting AF (IQM), as Table~VI of the paper. Underlined: lowest of the column.}\label{tab:followaf}",
         r"\begin{tabular}{lcccccccc}\toprule", "Method" + head + r" \\\midrule", *tab("AF", min), r"\bottomrule\end{tabular}\end{table*}"]
    (out / "tables/tab_s_followaf.tex").write_text("\n".join(o) + "\n")
    for met, lab in (("AP", "revap"), ("AF", "revaf")):
        ap = met == "AP"
        o = [r"\begin{table*}[!ht]\centering\scriptsize\setlength{\tabcolsep}{4pt}",
             rf"\caption{{All 37 planned follow-up comparisons in {met}, in $10^{{-3}}$: paired difference (first minus second) over the seeds with its 95\% CI, Holm-corrected $p$ over the 37 comparisons, and the same difference on seeds 0--4 and on the new seeds 5--9 alone. "
             + (r"NI: the first is not inferior at the margin of 5 fixed before the runs." if ap else r"A negative difference means that the first forgets less.") + rf"}}\label{{tab:{lab}}}",
             r"\begin{tabular}{lllclcll" + ("c" if ap else "") + r"}\toprule", "First & Second & Prot. & Seeds & Difference & Holm $p$ & Seeds 0--4 & Seeds 5--9" + (" & NI" if ap else "") + r" \\\midrule"]
        last = None
        for r in A["comparisons"][met]:
            key = (r["a"], r["b"])
            if last and key != last:
                o.append(r"\addlinespace[1pt]")
            pv = "$<$0.001" if r["p_holm"] < 0.001 else f"{r['p_holm']:.3f}"
            o.append(f"{TEX[r['a']]} & {TEX[r['b']]} & {r['protocol']} & {r['n']} & {ci(r)} & {pv} & " + (f"{ci(r['old_seeds'])} & {ci(r['new_seeds'])}" if "old_seeds" in r else "-- & --")
                     + ((" & yes" if r["non_inferior"] else " & no") if ap else "") + r" \\")
            last = key
        o.append(r"\bottomrule\end{tabular}\end{table*}")
        (out / f"tables/tab_s_{lab}.tex").write_text("\n".join(o) + "\n")
    T = A["detection"]
    o = [r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{4pt}", r"\caption{Change detection in the follow-up runs: missed changes, mean delay in $10^3$ transitions, and false alarms (FA) per $10^6$ transitions.}\label{tab:det}",
         r"\begin{tabular}{llccc}\toprule", r"Method & Prot. & Missed & Delay & FA \\\midrule"]
    for i, (m, ps) in enumerate((("M11", ["P1", "P2", "P4", "C1", "LC1", "XC1", "D1"]), ("M11-C", ["P1", "P4", "C1"]), ("M9", ["P1", "P2", "P4", "C1", "D1"]))):
        if i:
            o.append(r"\midrule")
        for j, p in enumerate(ps):
            v = T[f"{m}|{p}"]
            o.append(f"{({'M11': 'SGBC (ours)', 'M9': 'BC-Reward'}.get(m, TEX[m])) if j == 0 else ''} & {p} & {v['missed']}/{v['changes']} & {v['mean_delay'] / 1000:.1f} & {v['false_alarms_per_1e6']:.2f} \\\\")
    o.append(r"\bottomrule\end{tabular}\end{table}")
    (out / "tables/tab_det.tex").write_text("\n".join(o) + "\n")
    d = lambda m: rf"{D[m + '|C1']['AP']['iqm']:.4f} {{\tiny[{D[m + '|C1']['AP']['lo']:.4f}, {D[m + '|C1']['AP']['hi']:.4f}]}}"
    l1 = json.loads((Path(__file__).resolve().parents[2] / "results/phase8/final_analysis.json").read_text())["descriptives"]["M11-L1|C1"]["AP"]
    o = [r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{4pt}", r"\caption{AP on C1 by consolidation strength and by what sets the time of consolidation (IQM, 95\% CI; 30 runs each, $^*$ 15 runs).}\label{tab:strength}",
         r"\begin{tabular}{lcc}\toprule", r"Time of consolidation & $\lambda_0=0.01$ & $\lambda_0=1$ \\\midrule",
         rf"True change times (BC-Oracle) & {d('M7-W')} & {d('M7')} \\", rf"Reward test (BC-Reward) & {d('M9-W')} & {d('M9')} \\",
         rf"Structural test (SGBC) & {d('M11')} & {l1['iqm']:.4f} {{\tiny[{l1['ci'][0]:.4f}, {l1['ci'][1]:.4f}]}}$^*$ \\", rf"Always (BC-Always) & {d('M15')} & -- \\", r"\bottomrule\end{tabular}\end{table}"]
    (out / "tables/tab_strength.tex").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    P = Path(sys.argv[1])
    figure(P / "figures"); tables(P)
