"""Exact Minimum Vertex Cover with OR-Tools CP-SAT (single worker, fixed seed -> deterministic)."""
from __future__ import annotations

import numpy as np


def exact_mvc(A: np.ndarray, time_limit: float | None = None, seed: int = 0, hint: np.ndarray | None = None):
    """A: (n, n) bool adjacency. Returns (cover_bool[n], objective, lower_bound, is_optimal)."""
    from ortools.sat.python import cp_model

    n = A.shape[0]
    iu, ju = np.nonzero(np.triu(A, 1))
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    for u, v in zip(iu.tolist(), ju.tolist()):
        m.AddBoolOr([x[u], x[v]])
    m.Minimize(sum(x))
    if hint is not None:                      # e.g. the greedy cover: CP-SAT never returns worse
        for v, h in zip(x, hint.tolist()):
            m.AddHint(v, bool(h))
    s = cp_model.CpSolver()
    s.parameters.num_workers = 1
    s.parameters.random_seed = seed
    if time_limit is not None:
        s.parameters.max_time_in_seconds = float(time_limit)
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT status {s.StatusName(st)}")
    cover = np.array([s.BooleanValue(v) for v in x], dtype=bool)
    return cover, int(round(s.ObjectiveValue())), int(round(s.BestObjectiveBound())), st == cp_model.OPTIMAL


def is_cover(A: np.ndarray, cover: np.ndarray) -> bool:
    """True if every edge has at least one endpoint in the cover."""
    unc = ~cover
    return not np.any(A & unc[:, None] & unc[None, :])
