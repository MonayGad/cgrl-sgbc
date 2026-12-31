"""Conflict test (2026-12-17). CPU only, no training, changes nothing in the design.

Question: is there anything to forget? For each regime we pick the best rule from a fixed family of
simple rules (selected on training graphs), then apply every regime's best rule to every other
regime's evaluation graphs. If a regime loses clearly when it is run with another regime's best
rule, the regimes CONFLICT and a learner that moves from one to the other can forget.

Everything that decides the outcome is fixed below (RULE GRID, PATTERNS, THRESHOLDS) and was
committed before the test was run. Results: conflict_test.json, conflict_test.md.

    python results/diagnosis/conflict_test.py [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# ============================================================================ FIXED BEFORE THE RUN
TOPOLOGIES = ["ER", "BA", "WS", "SBM", "GRID"]          # the five main families (P1)
FALLBACK = ["WS_b0.0", "GRID_d0.0"]                     # G2 fallback families, unit weights only
N_TRAIN, N_EVAL = 100, 100                              # graphs per regime: rule selection / evaluation

# Weight patterns. "unit" is the current task. Each weight is drawn per graph, deterministically
# from (pattern, topology, split, graph index), then quantized to multiples of 0.001.
#   hub_cheap      w = (deg+1)^-1 x U(0.75, 1.25)      high-degree nodes cheap
#   hub_expensive  w = (deg+1)^+1 x U(0.75, 1.25)      high-degree nodes expensive
#   community      a connected region of n/3 nodes (BFS ball from a random node) costs U(0.2, 0.6),
#                  the rest U(1.0, 2.0)                (a region, so it applies to every topology)
#   random         w = U(0.5, 1.5), independent of structure
#   heavy          w = LogNormal(0, 1), independent of structure  [5th pattern, added as a CONTROL:
#                  large cost spread with no link to structure. If it conflicts as much as the
#                  structure-linked patterns, conflict comes from cost variance alone, not from
#                  how costs sit on the structure, and SGBC's structural trigger would be beside
#                  the point.]
PATTERNS = ["unit", "hub_cheap", "hub_expensive", "community", "random", "heavy"]

# Rule family: at every step take the legal node with the highest
#   score = a*log(uncovered edges) + b*[adjacent to a node with 1 uncovered edge]
#         + e*[has 1 uncovered edge itself] + c*log(w) + d*(clustering coefficient)
# Ties are broken by a fixed tiny noise per (graph, node), the same for every rule.
# (a=1, c=-1 is weighted greedy; a=1, b=3 is the leaf rule of the diagnosis.)
GRID_A = [0.0, 1.0, 2.0]
GRID_B = [0.0, 1.0, 3.0]
GRID_E = [0.0, 3.0]
GRID_C = [-2.0, -1.0, -0.5, 0.0, 1.0]
GRID_D = [-1.0, 0.0, 1.0]

# Thresholds.
CLEAR_LOSS = 0.03      # a "clear loss": regime i scores >= 3 points of p lower with regime j's best
                       # rule than with its own, AND the 95% paired bootstrap CI of the loss
                       # excludes 0. (3 points is about 6x the CI half-width of the feasibility
                       # check's Delta in the smoke runs, and larger than the whole headroom the
                       # simple rule leaves on the main families, 0.5-2.5 points.)
N_BOOT = 2000
# Outcome, on all ordered pairs (i != j) of the 25 weighted regimes (5 topologies x 5 non-unit
# patterns, 600 pairs):
#   share of pairs with a clear loss >= 30%    -> "clear conflict": option 4 can produce forgetting
#   5% <= share < 30%                          -> "weak conflict": report, decide with the supervisor
#   share < 5%                                 -> "no conflict": option 4 is dropped
# Current families (unit weights, 5 main): the diagnosis is confirmed if every loss is < 0.01.
SHARE_CLEAR, SHARE_NONE = 0.30, 0.05
UNIT_CONFIRM = 0.01
# ============================================================================


def regimes():
    out = [(t, "unit") for t in TOPOLOGIES + FALLBACK]
    out += [(t, p) for t in TOPOLOGIES for p in PATTERNS if p != "unit"]
    return out


def name(t, p):
    return t if p == "unit" else f"{t}|{p}"


def rules():
    return list(itertools.product(GRID_A, GRID_B, GRID_E, GRID_C, GRID_D))


# ----------------------------------------------------------------------------- graphs and weights
def load_graphs(topo, split, k):
    from cgrl.env.streams import GraphPool
    from cgrl.graphs.pools import load_pool
    if topo == "GRID_d0.0":
        from cgrl.config import load_configs
        from cgrl.graphs.build import _collect, _run, _units
        spec = {"generator": "grid_deleted", "params": {"delete_frac": 0.0}}
        d, _ = _collect(_run(_units(split, {topo: (spec, k)}, load_configs()), 1, set()), split)
        arr = d[topo]
    else:
        arr = load_pool(ROOT / "data" / "cgrl-pools" / split / f"{topo}.npz")
    pool = GraphPool.from_arrays(topo, arr, 60, limit=k)
    return pool.A.numpy(), pool.n.numpy()


def weights(A, n, topo, pattern, split):
    from cgrl.graphs.pools import graph_seed
    G, N = A.shape[0], A.shape[1]
    W = np.zeros((G, N))
    for g in range(G):
        k = int(n[g]); a = A[g, :k, :k]; deg = a.sum(1)
        rng = np.random.default_rng(graph_seed(f"weights|{pattern}|{topo}", split, g))
        if pattern == "unit":
            w = np.ones(k)
        elif pattern == "hub_cheap":
            w = (deg + 1.0) ** -1 * rng.uniform(0.75, 1.25, k) * 4
        elif pattern == "hub_expensive":
            w = (deg + 1.0) * rng.uniform(0.75, 1.25, k) / 4
        elif pattern == "community":
            start = int(rng.integers(k)); seen = [start]; q = [start]; target = max(1, round(k / 3))
            while q and len(seen) < target:
                v = q.pop(0)
                for u in rng.permutation(np.nonzero(a[v])[0]):
                    if u not in seen and len(seen) < target:
                        seen.append(int(u)); q.append(int(u))
            w = rng.uniform(1.0, 2.0, k); w[seen] = rng.uniform(0.2, 0.6, len(seen))
        elif pattern == "random":
            w = rng.uniform(0.5, 1.5, k)
        elif pattern == "heavy":
            w = rng.lognormal(0.0, 1.0, k)
        W[g, :k] = np.maximum(1, np.round(w * 1000)) / 1000
    return W


def _opt_one(args):
    from ortools.sat.python import cp_model
    a, w = args
    n = a.shape[0]
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    iu, ju = np.nonzero(np.triu(a, 1))
    for u, v in zip(iu.tolist(), ju.tolist()):
        m.AddBoolOr([x[u], x[v]])
    wi = np.round(w * 1000).astype(int)
    m.Minimize(sum(int(c) * v for c, v in zip(wi, x)))
    s = cp_model.CpSolver(); s.parameters.num_workers = 1; s.parameters.max_time_in_seconds = 60.0
    st = s.Solve(m)
    return s.ObjectiveValue() / 1000.0, st == cp_model.OPTIMAL


def optimum(A, n, W, pool):
    res = pool.map(_opt_one, [(A[g, :n[g], :n[g]], W[g, :n[g]]) for g in range(A.shape[0])], chunksize=8)
    return np.array([r[0] for r in res]), all(r[1] for r in res)


# ----------------------------------------------------------------------------- rule rollouts
def clustering(A):
    Af = torch.from_numpy(A).float()
    tri = (torch.bmm(Af, Af) * Af).sum(-1) / 2
    d = Af.sum(-1); pairs = d * (d - 1) / 2
    return torch.where(pairs > 0, tri / pairs.clamp(min=1), torch.zeros_like(tri))


def rule_costs(A, W, rule_list, chunk=27):
    """Cost of the cover each rule builds on each graph: (n_rules, n_graphs)."""
    At = torch.from_numpy(A)
    Wt = torch.from_numpy(W).float()
    logw = torch.log(Wt.clamp(min=1e-3))
    cl = clustering(A)
    G, N = W.shape
    noise = torch.rand(G, N, generator=torch.Generator().manual_seed(0)) * 1e-6
    out = []
    for s in range(0, len(rule_list), chunk):
        R_ = torch.tensor(rule_list[s:s + chunk]).float()
        K = len(R_)
        a, b, e, c, d = (R_[:, i].view(K, 1, 1) for i in range(5))
        sel = torch.zeros(K, G, N, dtype=torch.bool)
        for _ in range(N + 1):
            free = ~sel
            Rr = At.unsqueeze(0) & free.unsqueeze(-1) & free.unsqueeze(-2)
            rdeg = Rr.sum(-1)
            legal = free & (rdeg > 0)
            act = legal.any(-1)
            if not bool(act.any()):
                break
            leaf = rdeg == 1
            lnbr = (Rr & leaf.unsqueeze(-2)).any(-1)
            sc = (a * torch.log(rdeg.clamp(min=1).float()) + b * lnbr.float() + e * leaf.float()
                  + c * logw.unsqueeze(0) + d * cl.unsqueeze(0) + noise.unsqueeze(0))
            sc = torch.where(legal, sc, torch.full_like(sc, -1e9))
            pick = torch.nn.functional.one_hot(sc.argmax(-1), N).bool() & act.unsqueeze(-1)
            sel |= pick
        out.append((sel.float() * Wt.unsqueeze(0)).sum(-1))
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------- main
def boot_ci(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    q = ap.parse_args().quick
    torch.set_num_threads(4)
    ntr, nev = (10, 10) if q else (N_TRAIN, N_EVAL)
    regs = regimes() if not q else [("ER", "unit"), ("BA", "unit"), ("GRID_d0.0", "unit"),
                                    ("ER", "hub_cheap"), ("ER", "hub_expensive"), ("BA", "community")]
    RL = rules()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    data = {}
    graphs = {}
    with Pool(4) as pool:
        for t, p in regs:
            for split, k in (("train", ntr), ("eval", nev)):
                if (t, split) not in graphs:
                    graphs[(t, split)] = load_graphs(t, split, k)
                A, n = graphs[(t, split)]
                W = weights(A, n, t, p, split)
                opt, proven = optimum(A, n, W, pool)
                data[(t, p, split)] = (A, n, W, opt, proven)
            log(f"graphs and exact optima: {name(t, p)}")
    # 1. best rule per regime on its training graphs (mean p = OPT / cost)
    best, train_p = {}, {}
    for t, p in regs:
        A, n, W, opt, _ = data[(t, p, "train")]
        P = opt[None, :] / rule_costs(A, W, RL)
        mp = P.mean(1)
        best[(t, p)] = int(mp.argmax()); train_p[(t, p)] = float(mp.max())
        log(f"best rule {name(t, p)}: {dict(zip('abecd', RL[best[(t, p)]]))}  train p {mp.max():.4f}")
    # 2. cross matrix on evaluation graphs: row i = graphs of regime i, column j = best rule of j
    chosen = sorted(set(best.values()))
    evalP = {}
    for t, p in regs:
        A, n, W, opt, _ = data[(t, p, "eval")]
        costs = rule_costs(A, W, [RL[k] for k in chosen])
        evalP[(t, p)] = {k: opt / costs[i] for i, k in enumerate(chosen)}
    rng = np.random.default_rng(0)
    names = [name(t, p) for t, p in regs]
    M, Lmat, CL = {}, {}, {}
    for i, ri in enumerate(regs):
        own = evalP[ri][best[ri]]
        for j, rj in enumerate(regs):
            other = evalP[ri][best[rj]]
            loss = own - other
            lo, hi = boot_ci(loss, rng)
            M[(i, j)] = float(other.mean()); Lmat[(i, j)] = float(loss.mean())
            CL[(i, j)] = bool(loss.mean() >= CLEAR_LOSS and lo > 0)
    # 3. outcome by the fixed rule
    idx = {r: k for k, r in enumerate(regs)}
    weighted = [r for r in regs if r[1] != "unit"]
    pairs_w = [(idx[a], idx[b]) for a in weighted for b in weighted if a != b]
    share = float(np.mean([CL[pq] for pq in pairs_w])) if pairs_w else float("nan")
    main_unit = [r for r in regs if r[1] == "unit" and r[0] in TOPOLOGIES]
    pairs_u = [(idx[a], idx[b]) for a in main_unit for b in main_unit if a != b]
    max_unit = max((Lmat[pq] for pq in pairs_u), default=float("nan"))
    if share >= SHARE_CLEAR:
        case = "clear conflict: option 4 can produce forgetting"
    elif share >= SHARE_NONE:
        case = "weak conflict: report and decide with the supervisor"
    else:
        case = "no conflict: option 4 is dropped"

    def share_of(pred):
        sel = [pq for pq in pairs_w if pred(regs[pq[0]], regs[pq[1]])]
        return (float(np.mean([CL[pq] for pq in sel])), len(sel)) if sel else (None, 0)
    breakdown = {
        "same topology, different pattern": share_of(lambda a, b: a[0] == b[0]),
        "same pattern, different topology": share_of(lambda a, b: a[1] == b[1]),
        "both different": share_of(lambda a, b: a[0] != b[0] and a[1] != b[1]),
        "pairs involving 'heavy' (control)": share_of(lambda a, b: "heavy" in (a[1], b[1])),
        "pairs without 'heavy'": share_of(lambda a, b: "heavy" not in (a[1], b[1])),
    }
    res = {
        "quick": q, "regimes": names, "rules": RL, "best_rule": {name(*r): dict(zip("abecd", RL[best[r]])) for r in regs},
        "train_p_best": {name(*r): train_p[r] for r in regs},
        "eval_p_own": {name(*r): M[(idx[r], idx[r])] for r in regs},
        "cross_p": [[M[(i, j)] for j in range(len(regs))] for i in range(len(regs))],
        "loss": [[Lmat[(i, j)] for j in range(len(regs))] for i in range(len(regs))],
        "clear_loss": [[CL[(i, j)] for j in range(len(regs))] for i in range(len(regs))],
        "optima_all_proven": {name(t, p) + "|" + s: v[4] for (t, p, s), v in data.items()},
        "unit_main_max_loss": max_unit, "unit_confirms_diagnosis": bool(max_unit < UNIT_CONFIRM),
        "weighted_share_clear": share, "weighted_pairs": len(pairs_w), "outcome": case,
        "breakdown": breakdown,
        "fixed": {"CLEAR_LOSS": CLEAR_LOSS, "SHARE_CLEAR": SHARE_CLEAR, "SHARE_NONE": SHARE_NONE,
                  "UNIT_CONFIRM": UNIT_CONFIRM, "N_TRAIN": ntr, "N_EVAL": nev, "N_BOOT": N_BOOT},
        "seconds": time.time() - t0,
    }
    out = Path(__file__).parent / ("conflict_test_quick.json" if q else "conflict_test.json")
    out.write_text(json.dumps(res, indent=1))
    log(f"unit (current) max loss {max_unit:.4f} -> confirms diagnosis: {max_unit < UNIT_CONFIRM}")
    log(f"weighted: clear-loss share {share:.3f} of {len(pairs_w)} pairs -> {case}")
    log(json.dumps(breakdown))


if __name__ == "__main__":
    main()
