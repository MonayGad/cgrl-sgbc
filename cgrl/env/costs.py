"""Node costs for the positive-control track C1 (pre-registration Amendment 3).

The formulas and seeds are exactly those of results/diagnosis/conflict_test.py (commit f3b9098), so
C1 graphs carry the same costs the conflict test measured (checked in tests/test_costs.py).
Costs are drawn per graph from (pattern, topology, split, row in the frozen pool) and quantized
to multiples of 0.001, so integer CP-SAT objectives (x 1000) are exact.
"""
from __future__ import annotations

import numpy as np

from ..graphs.pools import graph_seed

PATTERNS = ("unit", "hub_cheap", "hub_expensive", "community", "random", "heavy")


def c1_name(topology: str, pattern: str) -> str:
    return f"C1_{topology}_{pattern}"


def parse_c1(name: str):
    """'C1_GRID_hub_expensive' -> ('GRID', 'hub_expensive'); None for other names."""
    if not name.startswith("C1_"):
        return None
    topo, pattern = name[3:].split("_", 1)
    assert pattern in PATTERNS, name
    return topo, pattern


def graph_costs(a: np.ndarray, topology: str, pattern: str, split: str, index: int) -> np.ndarray:
    """Costs of one graph. a: (k, k) bool adjacency of its k real nodes."""
    k = a.shape[0]
    deg = a.sum(1)
    rng = np.random.default_rng(graph_seed(f"weights|{pattern}|{topology}", split, index))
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
    else:
        raise ValueError(pattern)
    return np.maximum(1, np.round(w * 1000)) / 1000


def pool_costs(A: np.ndarray, n: np.ndarray, topology: str, pattern: str, split: str, start: int = 0) -> np.ndarray:
    """(G, N) costs for a pool; padding nodes get cost 0. Row g uses graph index start + g."""
    G, N = A.shape[0], A.shape[1]
    W = np.zeros((G, N), dtype=np.float32)
    for g in range(G):
        k = int(n[g])
        W[g, :k] = graph_costs(A[g, :k, :k], topology, pattern, split, start + g)
    return W


# ------------------------------------------------------------------ references on one graph
def weighted_greedy(a: np.ndarray, w: np.ndarray) -> float:
    """Cost of the cover built by: take the node with the largest uncovered degree / cost."""
    R = a.copy(); cost = 0.0
    while R.any():
        d = R.sum(1)
        v = int(np.argmax(np.where(d > 0, d / w, -1.0)))
        cost += float(w[v]); R[v, :] = False; R[:, v] = False
    return cost


def local_ratio_2approx(a: np.ndarray, w: np.ndarray) -> float:
    """Bar-Yehuda & Even local-ratio 2-approximation of minimum-weight vertex cover."""
    r = w.astype(np.float64).copy()
    iu, ju = np.nonzero(np.triu(a, 1))
    for u, v in zip(iu.tolist(), ju.tolist()):
        d = min(r[u], r[v]); r[u] -= d; r[v] -= d
    cover = r <= 1e-12
    return float(w[cover].sum())


def exact_weighted(a: np.ndarray, w: np.ndarray, time_limit: float = 60.0):
    """Exact minimum-weight cover with CP-SAT on integer costs (w x 1000).
    Returns (cost, proven optimal, cover bool[n])."""
    from ortools.sat.python import cp_model
    n = a.shape[0]
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    iu, ju = np.nonzero(np.triu(a, 1))
    for u, v in zip(iu.tolist(), ju.tolist()):
        m.AddBoolOr([x[u], x[v]])
    wi = np.round(w * 1000).astype(int)
    m.Minimize(sum(int(c) * v for c, v in zip(wi, x)))
    s = cp_model.CpSolver(); s.parameters.num_workers = 1; s.parameters.max_time_in_seconds = time_limit
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT status {s.StatusName(st)}")
    cover = np.array([s.BooleanValue(v) for v in x], dtype=bool)
    return float(wi[cover].sum()) / 1000.0, st == cp_model.OPTIMAL, cover


COST_SIG_DIM = 3


def cost_signature(A, n, w):
    """Per-graph cost statistics for the cost-aware SGBC descriptor (ablation A5, Amendment 4):
    mean of log cost, std of log cost, Pearson correlation of degree and cost (0 when either is
    constant), all over the graph's real nodes. A: (G,N,N) bool, n: (G,), w: (G,N). Returns (G,3)."""
    import torch
    G, N = w.shape
    valid = torch.arange(N, device=w.device)[None, :] < n[:, None]
    vf = valid.float(); k = vf.sum(-1).clamp(min=1)
    lw = torch.log(w.clamp(min=1e-6)) * vf
    m = lw.sum(-1) / k
    sd = (((lw - m[:, None]) * vf).pow(2).sum(-1) / k).sqrt()
    deg = A.float().sum(-1) * vf
    md, mw = deg.sum(-1) / k, (w * vf).sum(-1) / k
    dd, dw = (deg - md[:, None]) * vf, (w - mw[:, None]) * vf
    num = (dd * dw).sum(-1)
    den = (dd.pow(2).sum(-1) * dw.pow(2).sum(-1)).sqrt()
    corr = torch.where(den > 1e-9, num / den.clamp(min=1e-12), torch.zeros_like(num))
    return torch.stack([m, sd, corr], -1).float()
