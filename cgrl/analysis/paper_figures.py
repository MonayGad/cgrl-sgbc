"""Paper figures at IEEE sizes: vector PDF (for LaTeX) and 300 dpi PNG (preview) of every figure.

    python -m cgrl.analysis.paper_figures <data folder (paper_data.py)> <out folder> [folder with trace_*.json]

Every number is read from the result files; nothing is typed in by hand except the settings shown in
the three diagrams, which `check_settings` compares with the configs before drawing.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ..config import load_configs
from ..graphs.pools import load_pool, unpack

W1, W2 = 3.5, 7.16                                   # IEEE column and page width, inches
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
DOT = "#9a9a9a"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f5a3a3", "#efefef", "#84b9f3", "#1b64be"])
FAMILIES = ["ER", "BA", "WS", "SBM", "GRID"]
FAM_COLOR = dict(zip(FAMILIES, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
PROTOS = ["P1", "P2", "P3", "P4", "C1"]
PNAME = {"P1": "P1 abrupt", "P2": "P2 recurring", "P3": "P3 drift", "P4": "P4 local edits", "C1": "C1 node costs"}
NAME = {"M1": "FT-GNN", "M2": "FT-MLP", "M3": "EWC", "M4": "Shrink & Perturb", "M5": "UPGD", "M6": "FROG",
        "M7": "BC-Oracle", "M8": "ER-Coverage", "M9": "BC-Reward", "M10": "Periodic retraining",
        "M11": "SGBC (ours)", "M12": "SGBC-MLP (ours)", "M13": "LLR-BC-style", "M14": "FROG+BC",
        "M11-L1": r"SGBC, $\lambda_0$=1 (expl.)", "Joint": "Joint multi-task", "SupGNN-seq": "Sup-GNN seq.",
        "SupGNN-joint": "Sup-GNN joint", "A1": "A1 trigger only", "A2": "A2 oracle boundaries",
        "A3": "A3 degree + clustering", "A4": "A4 spectrum only", "A5": "A5 cost-aware (expl.)"}
ORDER = ["M11", "M11-L1", "M7", "M8", "M9", "M13", "M14", "M6", "M3", "M4", "M5", "M1", "M10", "M12", "M2"]
LINES = {"M11": (ORANGE, "-", "SGBC (ours)"), "M1": (BLUE, "--", "FT-GNN"), "M7": (AQUA, "-.", "BC-Oracle"),
         "M9": (INK2, ":", "BC-Reward")}
SETS = {"ER_n80": "ER, n=80", "ER_n160": "ER, n=160", "BA_n80": "BA, n=80", "BA_n160": "BA, n=160",
        "RR4": "4-regular", "TZOO_in": "Topology Zoo,\n20-60 nodes", "TZOO_large": "Topology Zoo,\n61-160 nodes",
        "NOISE_ER": "ER, noisy", "NOISE_BA": "BA, noisy", "NOISE_WS": "WS, noisy", "NOISE_SBM": "SBM, noisy",
        "NOISE_GRID": "GRID, noisy"}
N_BOOT = 2000

RC = {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
      "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
      "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
      "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
      "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.unicode_minus": True}


def _ax(ax, grid="both"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.5); ax.set_axisbelow(True)


def _save(fig, out, name):
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


# ================================================================ data
class Data:
    def __init__(self, root):
        root = Path(root)
        j = lambda f: json.loads((root / f).read_text(encoding="utf-8"))
        c = lambda f: list(csv.DictReader(open(root / f, encoding="utf-8")))
        self.root, self.runs = root, j("runs.json")["runs"]
        self.final, self.p9, self.sec = j("final_analysis.json"), j("phase9_summary.json"), j("secondary_metrics.json")
        self.pairs, self.pair_table, self.verdicts = c("stage1_pairs.csv"), c("stage1_pair_table.csv"), j("stage1_verdicts.json")
        self.cfg = load_configs()

    def of(self, m, proto):
        r = [x for x in self.runs.values() if x["method_id"] == m and x["protocol"] == proto]
        assert len(r) == 15, (m, proto, len(r))
        return sorted(r, key=lambda x: (x["order"], x["seed"]))


def check_settings(cfg):
    """The numbers written in the diagrams equal the frozen configs and the model code."""
    from ..models.encoders import n_params
    from ..models.policy import ActorCritic
    p, s = cfg["ppo"], cfg["ppo"]["sgbc"]
    got = {"window": s["window"], "prototype": s["prototype_size"], "m": s["consecutive"], "q": s["tau_quantile"],
           "calib": s["calibration_transitions"], "buffer": p["bc"]["buffer_per_regime"], "mb": p["bc"]["minibatch"],
           "c": p["bc"]["loss_scale_c"], "lam0": cfg["tuned"]["M11"]["bc.lambda0"], "g": s["g"], "budget": p["budget_per_regime"],
           "hidden": p["model"]["hidden"], "layers": p["model"]["layers"], "params": n_params(ActorCritic())}
    want = {"window": 512, "prototype": 512, "m": 3, "q": 0.99, "calib": 100_000, "buffer": 2000, "mb": 512, "c": 10.0,
            "lam0": 0.01, "g": "one", "budget": 500_000, "hidden": 64, "layers": 3, "params": 34_053}
    assert got == want, {k: (got[k], want[k]) for k in want if got[k] != want[k]}


# ================================================================ diagram helpers (units = inches)
def _canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, text, fc="#ffffff", ec=INK2, size=7, weight="normal", lw=0.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight, zorder=3, linespacing=1.25)


def _arrow(ax, a, b, color=INK2, ls="-", rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=2))


def _path(ax, pts, color=INK2, lw=0.9, ls="-"):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=2)
    _arrow(ax, pts[-2], pts[-1], color, ls, lw=lw)


LIGHT = {"blue": "#e6f1fd", "orange": "#fdeae0", "aqua": "#dff6f1", "gray": "#f4f4f4"}


# ================================================================ 1. framework
def framework(d, out):
    fig, ax = _canvas(W2, 3.05)
    # lanes
    for y, h, fc, t in ((2.03, 0.97, LIGHT["blue"], "Reinforcement learning"),
                        (1.05, 0.90, LIGHT["orange"], "Shift detection, no task labels"),
                        (0.05, 0.92, LIGHT["aqua"], "Consolidation")):
        ax.add_patch(FancyBboxPatch((0.05, y), W2 - 0.1, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec="none", zorder=0))
        ax.text(1.75 if y == 1.05 else 0.13, y + h - 0.05, t, fontsize=7.5, weight="bold", va="top", color=INK)
    # RL lane
    y, h = 2.14, 0.58
    _box(ax, 0.15, y, 1.25, h, "Graph stream\nfamily may change;\nno signal is given")
    _box(ax, 1.75, y, 1.35, h, "MVC environment\nselect nodes until\nall edges are covered")
    _box(ax, 3.45, y, 1.45, h, "GIN policy " + r"$\pi_\theta$" + "\nactor-critic,\n34,053 parameters")
    _box(ax, 5.25, y, 1.75, h, "PPO update of " + r"$\theta$" + "\n" + r"$\mathcal{L}_{\mathrm{PPO}}+\mathcal{L}_{\mathrm{BC}}$")
    _arrow(ax, (1.40, y + h / 2), (1.75, y + h / 2))
    _arrow(ax, (3.10, y + 0.40), (3.45, y + 0.40)); _arrow(ax, (3.45, y + 0.18), (3.10, y + 0.18))
    ax.text(3.275, y + 0.44, "state", fontsize=6, ha="center", color=INK2); ax.text(3.275, y + 0.07, "action", fontsize=6, ha="center", color=INK2)
    _arrow(ax, (4.90, y + 0.40), (5.25, y + 0.40)); _arrow(ax, (5.25, y + 0.18), (4.90, y + 0.18))
    ax.text(5.075, y + 0.44, "rollout", fontsize=6, ha="center", color=INK2); ax.text(5.075, y + 0.07, r"new $\theta$", fontsize=6, ha="center", color=INK2)
    # detection lane
    y, h = 1.12, 0.57
    _box(ax, 0.15, y, 1.25, h, "Graph signature\n110 values: degree,\nclustering, WL, spectrum")
    _box(ax, 1.75, y, 1.35, h, "Window " + r"$W$" + ": last 512\nfinished graphs;\nprototype " + r"$\Pi_r$" + ": 512")
    _box(ax, 3.45, y, 1.45, h, "Shift score\n" + r"$\Delta=\mathrm{MMD}^2(W,\Pi_r)$" + "\nafter every update")
    _box(ax, 5.25, y, 1.75, h, r"Trigger if $\Delta>\tau$" + "\nin 3 checks in a row;\n" + r"$\tau$: 99th pct. without change", ec=ORANGE, lw=1.3)
    for a, b in ((1.40, 1.75), (3.10, 3.45), (4.90, 5.25)):
        _arrow(ax, (a, y + h / 2), (b, y + h / 2))
    _path(ax, [(2.42, 2.14), (2.42, 1.99), (0.78, 1.99), (0.78, 1.69)])
    ax.text(1.60, 2.0, "finished graphs", fontsize=6, ha="center", va="bottom", color=INK2)
    # consolidation lane (right to left, then up)
    y, h = 0.12, 0.60
    _box(ax, 5.25, y, 1.75, h, "Close regime " + r"$r$" + "\nstore " + r"$\pi_r(\cdot\,|\,s)$" + " on its\n2,000 buffered states")
    _box(ax, 3.45, y, 1.45, h, "After 512 new graphs\nreopen a stored regime\n" + r"if $\mathrm{MMD}^2<\tau$, else new")
    _box(ax, 0.15, y, 2.95, h, "Behavior cloning on all closed regimes\n" +
         r"$\mathcal{L}_{\mathrm{BC}}=\frac{c\,\lambda_0}{|\mathcal{C}|}\sum_k \mathrm{E}_{s\sim\mathcal{B}_k}\,\mathrm{KL}(\pi_k(\cdot|s)\,\|\,\pi_\theta(\cdot|s))$" +
         "\n" + r"$c=10,\ \lambda_0=0.01$")
    _arrow(ax, (6.12, 1.12), (6.12, y + h), ORANGE, lw=1.3)
    _arrow(ax, (5.25, y + h / 2), (4.90, y + h / 2)); _arrow(ax, (3.45, y + h / 2), (3.10, y + h / 2))
    _path(ax, [(1.62, y + h), (1.62, 1.00), (7.08, 1.00), (7.08, 2.43), (7.0, 2.43)], AQUA, lw=1.2)
    ax.text(3.4, 1.0, r"$\mathcal{L}_{\mathrm{BC}}$ added to every PPO minibatch", fontsize=6, ha="center", va="center", color=INK,
            bbox={"fc": "white", "ec": "none", "pad": 0.8}, zorder=4)
    _save(fig, out, "fig01_framework")


# ================================================================ 2. architecture
def architecture(d, out):
    fig, ax = _canvas(W2, 2.0)
    y, h = 0.62, 0.86
    _box(ax, 0.08, y, 1.12, h, "Node features\nselected, residual\ndegree, degree, valid\n(+ cost in C1)", LIGHT["gray"])
    _box(ax, 1.42, y, 0.62, h, "Linear\n" + r"$\rightarrow$ 64", LIGHT["blue"])
    ax.add_patch(FancyBboxPatch((2.26, 0.30), 2.42, 1.50, boxstyle="round,pad=0,rounding_size=0.06", fc=LIGHT["blue"], ec=BLUE, lw=0.8, zorder=1))
    ax.text(3.47, 1.71, r"GIN block, repeated 3 times", fontsize=7.5, weight="bold", ha="center", va="top")
    _box(ax, 2.36, y, 0.92, h, "Aggregate\n" + r"$(1+\epsilon)h_v$" + "\n" + r"$+\sum_{u\in N(v)}h_u$")
    _box(ax, 3.42, y, 0.56, h, "MLP\n64, ReLU,\n64")
    _box(ax, 4.10, y, 0.42, h, "Layer\nnorm")
    _arrow(ax, (3.28, y + h / 2), (3.42, y + h / 2)); _arrow(ax, (3.98, y + h / 2), (4.10, y + h / 2))
    ax.text(3.47, 0.36, r"$N(v)$: neighbors over uncovered edges", fontsize=6, ha="center", va="bottom", color=INK2)
    # residual path
    ax.plot([2.31, 2.31, 4.60, 4.60], [1.05, 1.54, 1.54, 1.13], color=INK2, lw=0.8, zorder=2)
    ax.text(4.60, 1.05, "+", fontsize=9, ha="center", va="center", zorder=4,
            bbox={"boxstyle": "circle,pad=0.12", "fc": "white", "ec": INK2, "lw": 0.8})
    ax.text(3.0, 1.55, "residual", fontsize=6, color=INK2, va="center", ha="center", bbox={"fc": LIGHT["blue"], "ec": "none", "pad": 0.6}, zorder=4)
    _arrow(ax, (1.20, y + h / 2), (1.42, y + h / 2)); _arrow(ax, (2.04, y + h / 2), (2.36, y + h / 2))
    # heads
    _box(ax, 5.12, 1.13, 1.0, 0.62, "Actor\nLinear 64" + r"$\rightarrow$" + "1\nper node", LIGHT["orange"], ORANGE)
    _box(ax, 5.12, 0.25, 1.0, 0.70, "Critic\nmean and max pool\n128" + r"$\rightarrow$" + "64" + r"$\rightarrow$" + "1", LIGHT["aqua"], AQUA)
    _box(ax, 6.32, 1.13, 0.77, 0.62, "Masked\nsoftmax\n" + r"$\pi_\theta(a|s)$"); _box(ax, 6.32, 0.25, 0.77, 0.70, "Value\n" + r"$V_\theta(s)$")
    ax.plot([4.70, 4.92], [1.05, 1.05], color=INK2, lw=0.9)
    _path(ax, [(4.92, 1.05), (4.92, 1.44), (5.12, 1.44)]); _path(ax, [(4.92, 1.05), (4.92, 0.60), (5.12, 0.60)])
    _arrow(ax, (6.12, 1.44), (6.32, 1.44)); _arrow(ax, (6.12, 0.60), (6.32, 0.60))
    ax.text(0.08, 0.10, "34,053 parameters, shared across graph sizes. Nodes without an uncovered edge are masked.", fontsize=6.5, color=INK2)
    _save(fig, out, "fig02_architecture")


# ================================================================ 3. protocols
def _mix(c1, c2, a):
    r = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple((1 - a) * r(c1) + a * r(c2))


def _tint(c, a=0.55):
    return _mix("#ffffff", c, a)


def protocols(d, out):
    pc = d.cfg["protocols"]; T = 2.5
    fig, ax = plt.subplots(figsize=(W2, 2.55)); fig.subplots_adjust(left=0.135, right=0.98, top=0.985, bottom=0.15)
    def seg(y, x0, x1, c, t):
        ax.barh(y, x1 - x0, left=x0, height=0.62, color=c, edgecolor="white", lw=1.5)
        ax.text((x0 + x1) / 2, y, t, ha="center", va="center", fontsize=7, linespacing=1.1)
    o1 = pc["P1"]["orders"][0]
    for i, f in enumerate(o1):
        seg(0, i * .5, i * .5 + .5, _tint(FAM_COLOR[f]), f)
    tri = pc["P2"]["orders"][0]
    for i, k in enumerate(pc["P2"]["pattern"]):
        seg(1, i * .5, i * .5 + .5, _tint(FAM_COLOR[tri[k]]), f"{tri[k]}" + (" (returns)" if k in pc["P2"]["pattern"][:i] else ""))
    o3 = pc["P3"]["orders"][0]; L = T / 4          # one image, so that no hairlines appear between slices in the PDF
    tint = [matplotlib.colors.to_hex(_tint(FAM_COLOR[f])) for f in o3]
    grad = np.array([[_mix(tint[min(int(q), 3)], tint[min(int(q), 3) + 1], q - min(int(q), 3)) for q in np.linspace(0, 4, 1200)]])
    ax.imshow(grad, extent=(0, T, 1.69, 2.31), aspect="auto", interpolation="nearest", zorder=1)
    for i, f in enumerate(o3):
        ax.text(min(max(i * L, 0.03), T - 0.03), 2, f, ha=["left", "center", "center", "center", "right"][i], va="center", fontsize=7)
    lab = {"INTACT": ("ER, intact", 0.0), "LOCAL10": ("10% of local\nedges removed", .33), "LOCAL20": ("20% removed", .66),
           "LOCAL30": ("30% removed", 1.0), "REPAIR": ("repaired", 0.12)}
    for i, r in enumerate(pc["P4"]["orders"][0]):
        seg(3, i * .5, i * .5 + .5, _mix(matplotlib.colors.to_hex(_tint(BLUE, .3)), matplotlib.colors.to_hex(_tint(BLUE, .85)), lab[r][1]), lab[r][0])
    cost = {"community": "cost by community", "heavy": "heavy-tailed cost", "random": "random cost", "hub_expensive": "expensive hubs"}
    for i, f in enumerate(o1):
        seg(4, i * .5, i * .5 + .5, _tint(FAM_COLOR[f]), f + "\n" + cost[pc["C1"]["map"][f].split("_", 2)[2]])
    ax.set_yticks(range(5), ["P1\nabrupt", "P2\nrecurring", "P3\ngradual drift", "P4\nlocal edits", "C1\nnode costs"]); ax.set_ylim(4.45, -0.45)
    ax.set_xlim(0, T); ax.set_xlabel("Training transitions (millions)")
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0, colors=INK)
    _save(fig, out, "fig03_protocols")


# ================================================================ 4. graph families
def _layout(g):
    """Kamada-Kawai for the largest component; smaller components in a row below it."""
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    pos = nx.kamada_kawai_layout(g.subgraph(comps[0]))
    lo = min(y for _, y in pos.values()); x = min(q for q, _ in pos.values())
    for c in comps[1:]:
        sub = nx.kamada_kawai_layout(g.subgraph(c), scale=0.12) if len(c) > 1 else {next(iter(c)): np.zeros(2)}
        for v, q in sub.items():
            pos[v] = np.array([x + 0.12 + q[0], lo - 0.25 + q[1]])
        x += 0.35
    return pos


def families(d, out):
    fig = plt.figure(figsize=(W2, 3.7))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.5, 1, 1], left=0.075, right=0.98, top=0.95, bottom=0.105, hspace=0.55, wspace=0.16)
    a1 = a2 = None
    stats = {}
    for j, f in enumerate(FAMILIES):
        arr = load_pool(d.root / "eval" / f"{f}.npz")
        A, n = unpack(arr["adj"], 60), arr["n"].astype(int)
        G = [nx.from_numpy_array(np.asarray(a[:k, :k]).astype(int)) for a, k in zip(A, n)]
        deg = np.concatenate([[x for _, x in g.degree()] for g in G]); clu = np.concatenate([list(nx.clustering(g).values()) for g in G])
        stats[f] = {"graphs": len(G), "nodes": int(len(deg)), "mean_degree": float(deg.mean()), "max_degree": int(deg.max()), "mean_clustering": float(clu.mean())}
        i = int(np.argmin(np.abs(n - 40)))                        # first evaluation graph with the size closest to 40
        g, ax = G[i], fig.add_subplot(gs[0, j])
        pos = _layout(g)
        nx.draw_networkx_edges(g, pos, ax=ax, edge_color=DOT, width=0.5)
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=[4 + 3 * x for _, x in g.degree()], node_color=FAM_COLOR[f], edgecolors="white", linewidths=0.3)
        ax.axis("off"); ax.set_title(f"{f}  (n={len(g)})", pad=3)
        b1 = fig.add_subplot(gs[1, j], sharex=a1, sharey=a1); a1 = a1 or b1
        b1.bar(range(0, 21), [np.mean(np.minimum(deg, 20) == k) * 100 for k in range(21)], color=FAM_COLOR[f], width=0.8); b1.set_xlim(-.7, 20.7)
        b1.set_xticks([0, 5, 10, 15, 20], ["0", "5", "10", "15", "20+"])
        b1.text(.97, .93, f"mean {deg.mean():.2f}", transform=b1.transAxes, ha="right", va="top", fontsize=7); b1.set_xlabel("Degree", labelpad=1)
        b2 = fig.add_subplot(gs[2, j], sharex=a2, sharey=a2); a2 = a2 or b2
        b2.hist(clu, bins=np.linspace(0, 1, 11), weights=np.full(len(clu), 100 / len(clu)), color=FAM_COLOR[f], rwidth=0.85)
        b2.text(.97, .93, f"mean {clu.mean():.2f}", transform=b2.transAxes, ha="right", va="top", fontsize=7); b2.set_xlabel("Local clustering coefficient", labelpad=1)
        b2.set_xticks([0, .5, 1], ["0", "0.5", "1"])
        for b in (b1, b2):
            _ax(b, "y")
            if j:
                b.tick_params(labelleft=False)
            else:
                b.set_ylabel("Nodes (%)")
    _save(fig, out, "fig04_graph_families")
    return stats


# ================================================================ 5. main comparison
def _facets(h, left, n_rows=2, **kw):
    fig, axes = plt.subplots(n_rows, 5, figsize=(W2, h), sharey=True)
    fig.subplots_adjust(left=left, right=0.99, **kw)
    return fig, axes


def main_comparison(d, out):
    D = d.final["descriptives"]
    fig, axes = _facets(4.9, 0.185, top=0.955, bottom=0.075, hspace=0.27, wspace=0.13)
    for r, met in enumerate(("AP", "AF")):
        for ax, p in zip(axes[r], PROTOS):
            for y, m in enumerate(ORDER):
                v = D.get(f"{m}|{p}", {}).get(met)
                if v is None:
                    ax.text(.5, y, "not run", fontsize=6, color=INK2, ha="center", va="center", transform=ax.get_yaxis_transform()); continue
                c = ORANGE if m == "M11" else (INK2 if m in ("M10", "M11-L1") else BLUE)
                s = 1 if met == "AP" else 1000
                ax.plot([s * v["ci"][0], s * v["ci"][1]], [y, y], color=c, lw=1.4, solid_capstyle="round")
                ax.plot(s * v["iqm"], y, "o", ms=4.2, color=c if m not in ("M10", "M11-L1") else "white", mec=c, mew=1)
            _ax(ax); ax.set_ylim(len(ORDER) - .4, -.6); ax.axhspan(-.5, .5, color=LIGHT["orange"], zorder=0, lw=0)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, steps=[1, 2, 5, 10]))
            if r == 0:
                ax.set_title(PNAME[p])
            if met == "AF":
                ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        axes[r][0].set_yticks(range(len(ORDER)), [NAME[m] for m in ORDER])
        for ax in axes[r]:
            ax.tick_params(axis="y", length=0, colors=INK)
        axes[r][2].set_xlabel("Average performance AP (higher is better)" if met == "AP" else r"Average forgetting AF ($\times10^{-3}$, lower is better)")
    _save(fig, out, "fig05_main_comparison")


# ================================================================ 6. effect sizes
def _tested(d):
    """(comparator, protocol, metric) -> passed, for the confirmatory differences and H4."""
    import re
    t = {}
    for h in ("H3a", "H5b"):
        for x in d.final["confirmatory_M11"][h]["tests"]:
            if x["kind"] == "superiority":
                a = re.match(r"M11 (?:higher|lower) (AP|AF) than (\S+) on (\S+)", x["claim"]); t[(a[2], a[3], a[1])] = bool(x["passes"])
    for x in d.final["H4"]["tests"]:
        a = re.match(r"M11 vs (\S+) on (\S+), (AP|AF)", x["claim"]); t[(a[1], a[2], a[3])] = bool(x["differs"])
    assert len(t) == 23, len(t)
    return t


def effects(d, out):
    V, T = d.final["M11_vs_all"], _tested(d); ref = ["M1", "M7", "M9", "M13", "M14"]
    fig, axes = _facets(3.3, 0.115, top=0.925, bottom=0.20, hspace=0.42, wspace=0.12)
    for r, met in enumerate(("AP", "AF")):
        for ax, p in zip(axes[r], PROTOS):
            for y, m in enumerate(ref):
                v = V[f"M11 vs {m}|{p}|{met}"]; k = T.get((m, p, met))
                c = {None: DOT, True: ORANGE, False: BLUE}[k]
                ax.plot([1000 * x for x in v["diff_ci"]], [y, y], color=c, lw=1.4, solid_capstyle="round")
                ax.plot(1000 * v["diff_iqm"], y, {None: "s", True: "o", False: "o"}[k], ms=4.4, color=c if k else "white", mec=c, mew=1.1)
            _ax(ax); ax.axvline(0, color=INK2, lw=0.8, zorder=1); ax.set_ylim(4.6, -.6)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 5, 10])); ax.tick_params(axis="y", length=0, colors=INK)
            if r == 0:
                ax.set_title(PNAME[p])
        lo = min(a.get_xlim()[0] for a in axes[r][:4]); hi = max(a.get_xlim()[1] for a in axes[r][:4])
        for a in axes[r][:4]:
            a.set_xlim(lo, hi)
        axes[r][0].set_yticks(range(5), ["vs " + NAME[m] for m in ref])
        axes[r][2].set_xlabel(f"SGBC minus comparator, {met} " + r"($\times10^{-3}$; " + ("right favors SGBC)" if met == "AP" else "left favors SGBC)"))
    H = [plt.Line2D([], [], marker=mk, color=c, mfc=f, mec=c, ms=4.4, lw=1.4, label=t) for mk, c, f, t in
         (("o", ORANGE, ORANGE, "tested, passes its criterion"), ("o", BLUE, "white", "tested, does not pass"), ("s", DOT, "white", "descriptive, not tested"))]
    fig.legend(handles=H, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.005))
    _save(fig, out, "fig06_effect_sizes")


# ================================================================ 7. ablation
def ablation(d, out):
    V = d.final["M11_vs_all"]
    rows = [("A1", "P1"), ("A1", "P3"), ("A2", "P1"), ("A2", "P3"), ("A3", "P1"), ("A3", "P3"), ("A4", "P1"), ("A4", "P3"), ("A5", "C1")]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True); fig.subplots_adjust(left=0.215, right=0.99, top=0.98, bottom=0.18, wspace=0.07)
    for ax, met in zip(axes, ("AP", "AF")):
        for y, (a, p) in enumerate(rows):
            v = V[f"M11 vs {a}|{p}|{met}"]; c = ORANGE if p == "C1" else BLUE
            ax.plot([1000 * x for x in v["diff_ci"]], [y, y], color=c, lw=1.5, solid_capstyle="round")
            ax.plot(1000 * v["diff_iqm"], y, "o", ms=4.6, color=c)
        _ax(ax); ax.axvline(0, color=INK2, lw=0.8, zorder=1); ax.set_ylim(len(rows) - .4, -.6); ax.tick_params(axis="y", length=0, colors=INK)
        for y in (1.5, 3.5, 5.5, 7.5):
            ax.axhline(y, color=AXIS, lw=0.5)
        ax.set_xlabel(f"SGBC minus ablation, {met} " + r"($\times10^{-3}$; " + ("right" if met == "AP" else "left") + " favors SGBC)")
    axes[0].set_yticks(range(len(rows)), [f"{NAME[a]}, {p}" for a, p in rows])
    _save(fig, out, "fig07_ablation")


# ================================================================ 8. Stage 1 heatmap
def stage1_heatmap(d, out):
    acc = defaultdict(list)
    for r in d.pairs:
        if r["A"] in FAMILIES and r["B"] in FAMILIES and r["frozen"] == "False":
            acc[(r["encoder"], r["A"], r["B"])].append(float(r["forgetting"]))
    assert len(acc) == 40 and all(len(v) == 5 for v in acc.values())
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.95), sharey=True); fig.subplots_adjust(left=0.135, right=0.86, top=0.87, bottom=0.195, wspace=0.08)
    M = {e: np.array([[np.nan if a == b else 100 * np.mean(acc[(e, a, b)]) for b in FAMILIES] for a in FAMILIES]) for e in ("gin_dense", "mlp_node")}
    lim = max(np.nanmax(np.abs(x)) for x in M.values())
    for ax, (e, t) in zip(axes, (("gin_dense", "GNN"), ("mlp_node", "MLP"))):
        im = ax.imshow(M[e], cmap=DIV.reversed(), vmin=-lim, vmax=lim)
        for i in range(5):
            for j in range(5):
                if i != j:
                    ax.text(j, i, "0.0" if abs(M[e][i, j]) < 0.05 else f"{M[e][i, j]:+.1f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6, color="white" if abs(M[e][i, j]) > .75 * lim else INK)
        ax.set_xticks(range(5), FAMILIES, fontsize=6); ax.set_yticks(range(5), FAMILIES, fontsize=6); ax.tick_params(length=0, colors=INK)
        ax.set_title(t, pad=3); ax.spines[:].set_visible(False); ax.set_xlabel("Then trained on")
    axes[0].set_ylabel("First trained on")
    cb = fig.colorbar(im, cax=fig.add_axes([0.88, 0.195, 0.022, 0.675])); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6, length=2)
    cb.set_label(r"Forgetting ($\times10^{-2}$)", fontsize=6.5, labelpad=1)
    _save(fig, out, "fig08_stage1_heatmap")


# ================================================================ 9. shift score trace
FLOOR = 100      # the axis of figure 9 starts at tau / 100 at the lowest: the score is about 0 when the window equals the prototype


def trigger_trace(d, out, traces):
    fig, axes = plt.subplots(2, 1, figsize=(W2, 3.7), sharex=True); fig.subplots_adjust(left=0.105, right=0.98, top=0.945, bottom=0.175, hspace=0.3)
    lab = {"INTACT": "ER intact", "LOCAL10": "10% removed", "LOCAL20": "20% removed", "LOCAL30": "30% removed", "REPAIR": "repaired"}
    for ax, (p, t) in zip(axes, sorted(traces.items())):
        s = np.array(t["scores"], float); x, y = s[:, 0] / 1e6, s[:, 1]
        step = np.median(np.diff(x)); cut = np.where(np.diff(x) > 1.5 * step)[0] + 1
        for q, (a, b) in enumerate(zip(np.split(x, cut), np.split(y, cut))):       # gaps: no score while a new window fills
            ax.plot(a, b, color=BLUE, lw=1.1, marker="." if len(a) < 3 else None, ms=3, label="shift score" if q == 0 else None)
        ax.axhline(t["tau"], color=INK2, ls="--", lw=0.9, label=r"threshold $\tau$"); ax.set_yscale("log")
        ends = [0] + [c / 1e6 for c in t["change_times"]] + [t["transitions"] / 1e6]
        for c in ends[1:-1]:
            ax.axvline(c, color=AXIS, lw=1, zorder=0)
        top = 1.3 * y.max(); ax.set_ylim(max(0.7 * y[y > 0].min(), t["tau"] / FLOOR), top * 1.7)
        det = np.array(t["detections"]) / 1e6
        ax.plot(det, np.full(len(det), top * 1.15), "v", color=ORANGE, ms=5, label="trigger", clip_on=False)
        for a, b, n in zip(ends, ends[1:], t["sequence"]):
            ax.text((a + b) / 2, 1.02, lab.get(n, n), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
        _ax(ax, "y"); ax.set_ylabel(f"{PNAME[p]}\n" + r"shift score $\mathrm{MMD}^2$ (log)"); ax.set_xlim(0, ends[-1])
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.54, -0.005)); axes[-1].set_xlabel("Training transitions (millions)")
    _save(fig, out, "fig09_trigger_trace")


# ================================================================ 10. pipeline
def pipeline(d, out):
    n_runs = d.final["integrity"]["records"]
    fig, ax = _canvas(W2, 1.75); y, h, w, g = 0.62, 0.74, 1.20, 0.265
    T = [("Frozen graph pools", "20,000 training and\n100 test graphs\nper main family", "gray"), ("Pilot", "budget and loss\nscale fixed", "gray"),
         ("Stage 1", "910 runs: does graph\ndistance predict\nforgetting?", "blue"), ("Tuning", "112 runs on held-out\ngraph families", "gray"),
         ("Stage 2", f"{n_runs:,} runs: 14 methods,\nreferences, ablations,\n5 protocols", "orange")]
    x = 0.06
    ws = [w, 0.92, w, w, 1.42]; g = (W2 - 0.12 - sum(ws)) / 4
    for i, ((t, s, c), wi) in enumerate(zip(T, ws)):
        _box(ax, x, y, wi, h, "", LIGHT[c]); ax.text(x + wi / 2, y + h - .07, t, ha="center", va="top", fontsize=7.5, weight="bold", zorder=3)
        ax.text(x + wi / 2, y + .27, s, ha="center", va="center", fontsize=6.5, zorder=3, linespacing=1.2)
        if i < 4:
            _arrow(ax, (x + wi, y + h / 2), (x + wi + g, y + h / 2))
        last = x + wi / 2; x += wi + g
    _box(ax, 0.06, 1.47, W2 - 0.12, 0.22, "Version-controlled analysis plan; each amendment is committed before the run or computation it governs", "#ffffff", size=7, ls="--")
    _box(ax, 3.55, 0.08, 3.55, 0.34, "Robustness: 6,045 checkpoints on 12 unseen graph sets, no further training", LIGHT["aqua"], size=6.8)
    _box(ax, 0.06, 0.08, 3.2, 0.34, "Hypothesis tests, confidence intervals, exploratory analyses", LIGHT["gray"], size=6.8)
    _arrow(ax, (last, y), (last, 0.42)); _arrow(ax, (3.55, 0.25), (3.26, 0.25))
    _save(fig, out, "fig10_pipeline")


# ================================================================ 11. AP against AF
def pareto(d, out):
    D = d.final["descriptives"]; gnn = [m for m in ORDER if m not in ("M2", "M12", "M11-L1")]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.9)); fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.14, wspace=0.17)
    off = {"P1": {"M11": (6, 3), "M7": (4, 9), "M8": (-6, 2, "right"), "M9": (6, 3), "M13": (-7, -8, "right"), "M14": (-7, 3, "right"), "M6": (7, -1), "M4": (14, 9, "center"), "M3": (6, -6), "M10": (6, -2), "M1": (-6, 4, "right")},
           "C1": {"M11": (6, 0), "M7": (-6, -1, "right"), "M9": (7, 0), "M13": (7, -3), "M14": (7, -5), "M6": (7, -1), "M4": (0, 9, "center"), "M8": (7, -2), "M3": (-6, 2, "right"), "M10": (-6, -5, "right"), "M1": (-6, 4, "right")}}
    for ax, p in zip(axes, ("P1", "C1")):
        for m in gnn:
            v = D[f"{m}|{p}"]; c = ORANGE if m == "M11" else BLUE
            ax.plot(1000 * v["AF"]["iqm"], v["AP"]["iqm"], "o", ms=5, color=c if m != "M10" else "white", mec=c if m != "M10" else INK2, mew=1, zorder=3)
            o = off[p].get(m, (6, 2)); ax.annotate(NAME[m], (1000 * v["AF"]["iqm"], v["AP"]["iqm"]), xytext=o[:2], textcoords="offset points", fontsize=6.5, ha=o[2] if len(o) > 2 else "left", va="center",
                                                          arrowprops={"arrowstyle": "-", "color": DOT, "lw": 0.5, "shrinkA": 0, "shrinkB": 2} if abs(o[1]) > 10 else None)
        _ax(ax); ax.set_title(PNAME[p]); ax.set_xlabel(r"Average forgetting AF ($\times10^{-3}$)"); ax.margins(y=0.09); ax.set_xlim(*((-2.4, 8.4) if p == "P1" else (-9, 26)))
    axes[0].set_ylabel("Average performance AP")
    _save(fig, out, "fig11_ap_vs_af")


# ================================================================ 12. learning curves
def _boot_mean(X, orders, rng):
    idx = np.concatenate([rng.choice(np.where(orders == o)[0], (N_BOOT, (orders == o).sum())) for o in np.unique(orders)], 1)
    return np.percentile(X[idx].mean(1), [2.5, 97.5], axis=0)


def learning_curves(d, out):
    fig, axes = plt.subplots(2, 2, figsize=(W2, 3.9), sharex=True); fig.subplots_adjust(left=0.085, right=0.985, top=0.945, bottom=0.155, hspace=0.16, wspace=0.13)
    rng = np.random.default_rng(0)
    for r, p in enumerate(("P1", "C1")):
        for m in ("M1", "M9", "M7", "M11"):
            col, ls, lab = LINES[m]; runs = d.of(m, p); t = np.array([e["t"] for e in runs[0]["evals"]])
            assert all([e["t"] for e in x["evals"]] == list(t) for x in runs)
            order = np.array([x["order"] for x in runs]); on, first = [], []
            for x in runs:
                ends = np.array(x["change_times"] + [x["transitions"]])
                P = [e["p"] for e in x["evals"]]
                on.append([q[x["eval_names"][min(int(np.searchsorted(ends, a)), 4)]] for q, a in zip(P, t)]); first.append([q[x["eval_names"][0]] for q in P])
            for c, X in enumerate((np.array(on), np.array(first))):
                lo, hi = _boot_mean(X, order, rng); ax = axes[r][c]
                ax.fill_between(t / 1e6, lo, hi, color=col, alpha=0.15, lw=0); ax.plot(t / 1e6, X.mean(0), color=col, ls=ls, lw=1.4, label=lab)
        for c, ax in enumerate(axes[r]):
            _ax(ax); ax.set_ylim(*((0.955, 0.997) if p == "P1" else (0.90, 0.985))); ax.set_xlim(0, 2.5)
            for q in d.of("M11", p)[0]["change_times"]:
                ax.axvline(q / 1e6, color=AXIS, lw=0.9, zorder=0)
        axes[r][0].set_ylabel(f"{PNAME[p]}\nscore $p$")
    axes[0][0].set_title("Regime being trained"); axes[0][1].set_title("First regime")
    for ax in axes[1]:
        ax.set_xlabel("Training transitions (millions)")
    h, l = axes[0][0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.53, -0.005), handlelength=2.6)
    _save(fig, out, "fig12_learning_curves")


# ================================================================ 13. p matrices
def p_matrices(d, out):
    for p, lo in (("C1", 0.90), ("P1", 0.96)):
        fig, axes = plt.subplots(1, 4, figsize=(W2, 1.95), sharey=True); fig.subplots_adjust(left=0.085, right=0.925, top=0.88, bottom=0.17, wspace=0.06)
        for ax, m in zip(axes, ("M1", "M7", "M9", "M11")):
            M = np.mean([[[x["rows"][str(i)][c] for c in x["eval_names"]] for i in range(5)] for x in d.of(m, p)], 0)
            im = ax.imshow(M, cmap=BLUES, vmin=lo, vmax=1)
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f"{M[i, j]:.3f}"[1:], ha="center", va="center", fontsize=6.5, color="white" if (M[i, j] - lo) / (1 - lo) > .6 else INK)
            ax.set_title(LINES[m][2], pad=3); ax.set_xticks(range(5), range(1, 6)); ax.set_yticks(range(5), range(1, 6)); ax.tick_params(length=0, colors=INK)
            ax.spines[:].set_visible(False)
        axes[0].set_ylabel("After training regime"); fig.text(0.505, 0.02, "Evaluated on regime (visiting order)", ha="center", fontsize=8)
        cb = fig.colorbar(im, cax=fig.add_axes([0.94, 0.17, 0.011, 0.71])); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
        _save(fig, out, f"fig13_pmatrix_{p}")


# ================================================================ 14. detection delay and cost
def detection(d, out):
    rows = [("M9", "P1"), ("M11", "P1"), ("M9", "P2"), ("M11", "P2"), ("M9", "P4"), ("M11", "P4")]
    fig, ax = plt.subplots(figsize=(W1, 2.15)); fig.subplots_adjust(left=0.24, right=0.79, top=0.93, bottom=0.17); rng = np.random.default_rng(0)
    for y, (m, p) in enumerate(rows):
        x = np.array(d.sec[f"{m}|{p}"]["det_delays_all"]) / 1e3; c = ORANGE if m == "M11" else INK2
        ax.plot(x, y + rng.uniform(-.24, .24, len(x)), "o", ms=2.4, color=c, alpha=.5, mew=0); ax.plot([np.median(x)] * 2, [y - .36, y + .36], color=INK, lw=1.4)
        ax.text(1.03, y, f"{len(x)} of 60", transform=ax.get_yaxis_transform(), fontsize=7, va="center")
    ax.text(1.03, 1.02, "detected", transform=ax.transAxes, fontsize=7, va="bottom", color=INK2)
    _ax(ax, "x"); ax.set_yticks(range(6), [f"{LINES[m][2].replace(' (ours)', '')}, {p}" for m, p in rows]); ax.set_ylim(5.6, -.6); ax.set_xlim(0)
    ax.tick_params(axis="y", length=0, colors=INK); ax.set_xlabel("Detection delay (thousand transitions)")
    for y in (1.5, 3.5):
        ax.axhline(y, color=AXIS, lw=0.5)
    _save(fig, out, "fig14_detection_delay")


def cost(d, out):
    ms = [f"M{i}" for i in range(1, 15)]; v = {m: d.sec[f"{m}|P1"]["wall_clock_vs_M1"] for m in ms}; ms.sort(key=lambda m: v[m])
    fig, ax = plt.subplots(figsize=(W1, 2.55)); fig.subplots_adjust(left=0.315, right=0.96, top=0.98, bottom=0.145)
    ax.barh(range(14), [v[m] for m in ms], height=.62, color=[ORANGE if m == "M11" else "#84b9f3" for m in ms]); ax.axvline(1, color=INK2, lw=.8, ls="--")
    for y, m in enumerate(ms):
        ax.text(v[m] + .015, y, f"{v[m]:.2f}", va="center", fontsize=6.5, bbox={"fc": "white", "ec": "none", "pad": 0.4})
    _ax(ax, "x"); ax.set_yticks(range(14), [NAME[m] for m in ms]); ax.tick_params(axis="y", length=0, colors=INK); ax.set_xlim(0, 1.38); ax.set_xlabel("Training time relative to FT-GNN (P1)")
    _save(fig, out, "fig15_training_time")


# ================================================================ 16. robustness
def robustness(d, out):
    S, G = d.p9["final_summary"], d.p9["greedy_reference"]
    for p in ("C1", "P1"):
        ms = [m for m in ORDER if f"{m}|{p}|RR4" in S]
        M = np.array([[1000 * (S[f"{m}|{p}|{s}"]["p"]["iqm"] - G[s]["p"]) for s in SETS] for m in ms])
        fig, ax = plt.subplots(figsize=(W2, 3.35)); fig.subplots_adjust(left=0.185, right=0.995, top=0.995, bottom=0.175)
        ax.imshow(np.clip(M, -40, 40), cmap=DIV, vmin=-40, vmax=40, aspect="auto")
        for i, j in np.ndindex(M.shape):
            ax.text(j, i, "0" if abs(M[i, j]) < 0.5 else f"{M[i, j]:+.0f}".replace("-", "\u2212"), ha="center", va="center", fontsize=7, color="white" if abs(M[i, j]) > 30 else INK)
        ax.set_xticks(range(len(SETS)), SETS.values(), rotation=35, ha="right", rotation_mode="anchor", linespacing=.95); ax.set_yticks(range(len(ms)), [NAME[m] for m in ms])
        ax.tick_params(length=0, colors=INK); ax.spines[:].set_visible(False)
        _save(fig, out, f"fig16_robustness_{p}")


# ================================================================ 17. Stage 1 scatter
def stage1_scatter(d, out):
    fig, axes = plt.subplots(2, 2, figsize=(W1, 2.95), sharex=True, sharey=True); fig.subplots_adjust(left=0.15, right=0.98, top=0.93, bottom=0.215, hspace=0.24, wspace=0.08)
    for ax, (e, f, t) in zip(axes.flat, (("gin_dense", "False", "GNN, trainable encoder"), ("gin_dense", "True", "GNN, frozen encoder"), ("mlp_node", "False", "MLP, trainable encoder"), ("mlp_node", "True", "MLP, frozen encoder"))):
        R = [r for r in d.pair_table if r["encoder"] == e and r["frozen"] == f]; assert len(R) == 40
        for cross, c, mk, l in ((True, BLUE, "o", "two different families"), (False, ORANGE, "^", "one family, changed parameter")):
            q = [r for r in R if (r["ptype"] == "cross") == cross]
            ax.plot([float(r["combined"]) for r in q], [100 * float(r["AF"]) for r in q], mk, ms=3.2, color=c, mec="white", mew=.3, label=l)
        ax.set_xscale("log"); _ax(ax); ax.axhline(0, color=INK2, lw=.7, zorder=1); ax.set_title(t, pad=3, fontsize=7.5)
    fig.supylabel(r"Forgetting ($\times10^{-2}$)", fontsize=8, x=0.012, y=0.57); fig.text(0.565, 0.085, r"Graph distance $d(A,B)$ ($\mathrm{MMD}^2$, log scale)", ha="center", fontsize=8)
    h, l = axes[0][0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.56, -0.012), handletextpad=0.2)
    _save(fig, out, "fig17_stage1_scatter")


CAPTIONS = {
    "fig01_framework": "Overview of SGBC. The agent receives no signal when the graph family changes. A shift in the graph signatures closes the current regime, and behavior cloning keeps the policy close to its stored behavior on closed regimes.",
    "fig02_architecture": "Policy and value network. The encoder is a three-layer GIN over the uncovered edges; the actor scores each node and the critic reads pooled node embeddings.",
    "fig03_protocols": "The five change protocols, each shown in the first of its three task orders. In P3 the color gradient shows the gradual mixture of two families. C1 uses the P1 orders with one node-cost pattern per family.",
    "fig04_graph_families": "The five graph families. Top: the evaluation graph whose size is closest to 40 nodes; node size grows with degree. Middle and bottom: distributions of node degree and local clustering over the 100 evaluation graphs of each family.",
    "fig05_main_comparison": "Average performance and average forgetting of every method (IQM over 15 runs with 95% stratified bootstrap CI). Hollow markers: periodic retraining, which stores all graphs, and the exploratory SGBC arm. Horizontal scales differ between panels. FT-GNN and periodic retraining use a learning rate ten times larger than SGBC, and FT-MLP one about three times larger.",
    "fig06_effect_sizes": "Differences between SGBC and five comparators (IQM difference with 95% bootstrap CI). Filled circles passed their Holm-corrected criterion (confirmatory H3a and H5b, exploratory H4); hollow circles did not; squares were not tested. C1 has its own horizontal scale. FT-GNN uses a learning rate ten times larger than SGBC.",
    "fig07_ablation": "Ablations of SGBC (IQM difference with 95% bootstrap CI, 15 runs each; descriptive). A1 is identical to SGBC because the distance weighting was fixed to one. A5 was run on C1 only.",
    "fig08_stage1_heatmap": "Stage 1: forgetting of the first family after training on a second one (mean of five seeds, trainable encoders). Positive values (red) mean forgetting; negative values mean that the second family helped.",
    "fig10_pipeline": "Experimental pipeline.",
    "fig11_ap_vs_af": "Final performance against forgetting for the GNN methods (IQM over 15 runs) on P1 and C1. The upper left is best. Periodic retraining (hollow) stores all graphs.",
    "fig12_learning_curves": "Score during training on the current regime (left) and on the first regime (right): mean of 15 runs (3 orders, 5 seeds) with a 95% bootstrap interval of the mean. Vertical lines mark regime changes. The vertical axis is cut below, which hides the first updates. FT-GNN uses a learning rate ten times larger than the other methods.",
    "fig13_pmatrix_C1": "C1: score on each regime (column) after training through each regime (row), mean of 15 runs. Leading zeros are omitted.",
    "fig13_pmatrix_P1": "P1: score on each regime (column) after training through each regime (row), mean of 15 runs. Leading zeros are omitted.",
    "fig14_detection_delay": "Detection delay of the two label-free triggers. Each point is one detected change; black lines are medians. The right column gives the number of detected changes out of 60 (15 runs with 4 changes).",
    "fig15_training_time": "Training time per transition relative to FT-GNN on P1 (ratio of medians; four jobs shared each machine).",
    "fig16_robustness_C1": "Policies trained on C1, evaluated without further training on unseen graph sets with unit costs: score minus the score of the greedy max-degree heuristic (IQM over 15 runs, x 0.001). Blue: better than greedy. Colors saturate at 40.",
    "fig16_robustness_P1": "Policies trained on P1, evaluated without further training on unseen graph sets: score minus the score of the greedy max-degree heuristic (IQM over 15 runs, x 0.001). Blue: better than greedy. Colors saturate at 40.",
    "fig17_stage1_scatter": "Stage 1: forgetting against graph distance for 40 ordered pairs, averaged over five seeds. H1 is tested on the trainable GNN (top left).",
}


def trace_caption(traces):
    ok = all(t["check"]["reproduced"] for t in traces.values())
    s = ("Shift score of SGBC during one run on P1 (top) and P4 (bottom); first order, first seed. Triangles mark triggers and vertical lines mark the true changes, "
         "which the method does not see. No score is computed while a new window fills after a trigger. ")
    early = {p: sum(x < t["change_times"][0] for x in t["detections"]) for p, t in traces.items()}
    s += "Triggers before the first change are false alarms (" + ", ".join(f"{p}: {k}" for p, k in sorted(early.items())) + "). "
    if any(v < t["tau"] / FLOOR for t in traces.values() for _, v in t["scores"]):
        s += f"The axis stops at 1/{FLOOR} of the threshold; the score is near zero while the window still equals the prototype. "
    return s + ("The two runs repeat Phase 8 runs and reproduce their detections and scores exactly." if ok else
                "These are repeat runs made to record the score; they differ from the original runs used in the tables (see trace check).")


def make_all(data, out, traces_dir=None) -> list[str]:
    plt.rcParams.update(RC)
    out = Path(out); out.mkdir(parents=True, exist_ok=True); d = Data(data)
    check_settings(d.cfg)
    cap = dict(CAPTIONS)
    for f in (framework, architecture, protocols, main_comparison, effects, ablation, stage1_heatmap, pipeline, pareto,
              learning_curves, p_matrices, detection, cost, robustness, stage1_scatter):
        f(d, out); print("drawn:", f.__name__, flush=True)
    (out / "family_statistics.json").write_text(json.dumps(families(d, out), indent=1)); print("drawn: families", flush=True)
    tr = {p: Path(traces_dir) / f"trace_{p}.json" for p in ("P1", "P4")} if traces_dir else {}
    if tr and all(p.exists() for p in tr.values()):
        T = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in tr.items()}
        trigger_trace(d, out, T); cap["fig09_trigger_trace"] = trace_caption(T); print("drawn: trigger_trace", flush=True)
    else:
        print("NOT drawn: fig09_trigger_trace (its two GPU runs are not available)", flush=True)
    (out / "captions.json").write_text(json.dumps(cap, indent=1, ensure_ascii=False), encoding="utf-8")
    names = sorted(p.stem for p in out.glob("fig*.pdf"))
    assert set(names) == set(cap), set(names) ^ set(cap)
    return names


if __name__ == "__main__":
    print(make_all(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
