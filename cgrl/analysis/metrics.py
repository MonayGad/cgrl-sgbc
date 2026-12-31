"""Continual-learning metrics, exactly as defined in Section 10.2 of the implementation plan.

P is the N x N matrix with P[i, j] = p on regime j after training through regime i (0-based
here; the plan writes 1-based). Higher p is better; AF and AMF are positive when the agent forgets.
"""
from __future__ import annotations

import numpy as np


def _P(P) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    assert P.ndim == 2 and P.shape[0] == P.shape[1]
    return P


def average_performance(P) -> float:
    """AP = (1/N) sum_j P[N-1, j]."""
    P = _P(P)
    return float(P[-1].mean())


def average_forgetting(P) -> float:
    """AF = (1/(N-1)) sum_{j<N-1} [max_{j<=l<N-1} P[l, j] - P[N-1, j]]."""
    P = _P(P)
    N = len(P)
    return float(np.mean([P[j:N - 1, j].max() - P[N - 1, j] for j in range(N - 1)]))


def average_max_forgetting(own_end: np.ndarray, later: list[np.ndarray]) -> float:
    """AMF: mean over regimes j < N-1 of the largest drop below p at the end of j's own training,
    at any later checkpoint. own_end[j] = P[j, j]; later[j] = p on regime j at every later
    evaluation point. A regime that never drops contributes 0."""
    drops = [max(0.0, float(own_end[j] - np.min(later[j]))) if len(later[j]) else 0.0
             for j in range(len(later))]
    return float(np.mean(drops))


def plasticity(P) -> float:
    """APl = (1/N) sum_j P[j, j]."""
    return float(np.diag(_P(P)).mean())


def zero_shot_transfer(P) -> float:
    """AG = (1/(N-1)) sum_{j>0} P[j-1, j]."""
    P = _P(P)
    return float(np.mean([P[j - 1, j] for j in range(1, len(P))]))


def auc(t: np.ndarray, p: np.ndarray, t0: float, t1: float) -> float:
    """Normalized area under p(t) on [t0, t1] (trapezoid, linear interpolation at the ends)."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    grid = np.union1d(t[(t > t0) & (t < t1)], [t0, t1])
    return float(np.trapezoid(np.interp(grid, t, p), grid) / (t1 - t0))


def forward_transfer(auc_j: list[float], auc_scratch: list[float]) -> float:
    """FT = mean over j>0 of (AUC_j - AUC_j^scratch) / (1 - AUC_j^scratch). Lists are for j = 1..N-1."""
    return float(np.mean([(a - s) / (1 - s) for a, s in zip(auc_j, auc_scratch)]))


def adaptation_speed(t_since_change: np.ndarray, p: np.ndarray, p_scratch: float, cap: float = 500_000) -> float:
    """Transitions after a change until p >= 0.9 p_scratch (first evaluation point); `cap` if never."""
    t_since_change, p = np.asarray(t_since_change, float), np.asarray(p, float)
    hit = np.nonzero(p >= 0.9 * p_scratch)[0]
    return float(min(t_since_change[hit[0]], cap)) if len(hit) else float(cap)


def online_average(p_current: np.ndarray) -> float:
    """Mean of the current-regime p over all evaluation points."""
    return float(np.mean(p_current))


def detection_quality(change_times: list[int], detections: list[int], total: int) -> dict:
    """Match detections to true changes.

    The first detection in [c_k, c_{k+1}) detects change k (delay = d - c_k); every other
    detection (including any before the first change) is a false alarm; a change with no
    detection in its interval is missed. change_times excludes the start of the sequence.
    """
    c = sorted(change_times)
    d = sorted(detections)
    bounds = c + [float("inf")]
    delays, matched = [], set()
    for k in range(len(c)):
        inside = [x for x in d if bounds[k] <= x < bounds[k + 1]]
        if inside:
            delays.append(inside[0] - c[k])
            matched.add(inside[0])
    false_alarms = len(d) - len(matched)
    return {"delays": delays, "mean_delay": float(np.mean(delays)) if delays else float("nan"),
            "missed": len(c) - len(delays), "false_alarms": false_alarms,
            "false_alarms_per_1e6": false_alarms / total * 1e6}


# ------------------------------------------------------------------ plasticity diagnostics
def dormant_fraction(acts: np.ndarray, tau: float = 0.025) -> float:
    """Fraction of units whose mean |activation|, divided by the layer mean, is <= tau
    (Sokar et al., 2023). acts: (samples, units)."""
    s = np.abs(np.asarray(acts, float)).mean(0)
    return float(np.mean(s / (s.mean() + 1e-12) <= tau))


def effective_rank(emb: np.ndarray, delta: float = 0.01) -> int:
    """srank_delta: smallest k whose top-k singular values hold 1 - delta of the sum (Kumar et al., 2021)."""
    sv = np.linalg.svd(np.asarray(emb, float), compute_uv=False)
    c = np.cumsum(sv) / sv.sum()
    return int(np.searchsorted(c, 1 - delta) + 1)
