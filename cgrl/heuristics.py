"""Classical MVC baselines required by the assignment (no learning)."""
from __future__ import annotations

import numpy as np


def greedy_max_degree(A: np.ndarray) -> np.ndarray:
    """Repeatedly take the node with the most uncovered edges (ties -> lowest index)."""
    R = A.copy()
    cover = np.zeros(A.shape[0], dtype=bool)
    while R.any():
        v = int(np.argmax(R.sum(1)))
        cover[v] = True
        R[v, :] = False
        R[:, v] = False
    return cover


def two_approx_matching(A: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Both endpoints of a maximal matching (edges scanned in random order).

    Returns (cover, matching_size). matching_size is a LOWER bound on OPT.
    """
    iu, ju = np.nonzero(np.triu(A, 1))
    cover = np.zeros(A.shape[0], dtype=bool)
    size = 0
    for k in rng.permutation(len(iu)):
        u, v = int(iu[k]), int(ju[k])
        if not cover[u] and not cover[v]:
            cover[u] = cover[v] = True
            size += 1
    return cover, size
