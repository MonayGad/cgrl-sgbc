"""Per-graph structural descriptors and a WL graph hash, computed from the adjacency matrix.

Layout of the signature vector (110 float32 values), all parts are histograms
normalized to sum to 1, so graphs of different sizes are comparable:

    degree      16  bins 0..14 and 15+
    clustering  10  bins on [0, 1]
    wl          64  WL-1 colours of iterations 1-2, hashed into 64 bins
    spectral    20  normalized-Laplacian eigenvalues, bins on [0, 2]

Everything is invariant to node relabelling (tested).
"""
from __future__ import annotations

import hashlib

import numpy as np

SLICES = {"degree": slice(0, 16), "clustering": slice(16, 26), "wl": slice(26, 90), "spectral": slice(90, 110)}
DIM = 110
DESCRIPTORS = {
    "combined": ["degree", "clustering", "wl", "spectral"],
    "degree_clustering": ["degree", "clustering"],
    "spectral": ["spectral"],
    "degree": ["degree"],
    "clustering": ["clustering"],
    "wl": ["wl"],
}

_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xBF58476D1CE4E5B9)
_C3 = np.uint64(0x94D049BB133111EB)


def _splitmix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + _C1
        z = (z ^ (z >> np.uint64(30))) * _C2
        z = (z ^ (z >> np.uint64(27))) * _C3
        return z ^ (z >> np.uint64(31))


def wl_colours(A: np.ndarray, iterations: int) -> list[np.ndarray]:
    """WL refinement with a commutative (sum) neighbour hash; returns colours per iteration (0..T)."""
    Au = A.astype(np.uint64)
    c = _splitmix(A.sum(1).astype(np.uint64))
    out = [c]
    for _ in range(iterations):
        with np.errstate(over="ignore"):
            s = Au @ _splitmix(c)
            c = _splitmix(c ^ _splitmix(s + np.uint64(0x2545F4914F6CDD1D)))
        out.append(c)
    return out


def wl_graph_hash(A: np.ndarray) -> int:
    """Isomorphism-invariant 63-bit hash used to keep evaluation graphs out of training pools.

    Plain 1-WL started from degrees cannot tell apart regular graphs of the same degree and
    size (every 4-regular graph on n nodes would get the same hash). So refinement starts from
    exact integer walk statistics per node: degree, triangles (diag A^3) and closed 4-walks
    (diag A^4), and the payload also holds trace(A^k) for k = 3..6. All integers, so the hash
    does not depend on node order or floating-point noise. Distinct graphs can still collide
    (rarely); a collision only causes an unnecessary redraw, never leakage.

    63 bits so it always fits int64/uint64 exactly (a Python int >= 2**63 in a mixed list
    would make numpy fall back to float64 and lose precision)."""
    Ai = A.astype(np.int64)
    A2 = Ai @ Ai
    A3 = A2 @ Ai
    A4 = A2 @ A2
    with np.errstate(over="ignore"):
        init = _splitmix(np.diag(A4).astype(np.uint64) * np.uint64(0x100000001B3)
                         ^ _splitmix(np.diag(A3).astype(np.uint64))
                         ^ _splitmix(_splitmix(A.sum(1).astype(np.uint64))))
    Au = A.astype(np.uint64)
    c = init
    for _ in range(3):
        with np.errstate(over="ignore"):
            c = _splitmix(c ^ _splitmix(Au @ _splitmix(c) + np.uint64(0x2545F4914F6CDD1D)))
    traces = [int(np.trace(A3)), int(np.trace(A4)), int((A3 * A2).sum()), int((A3 * A3).sum())]
    payload = np.concatenate([[np.uint64(A.shape[0])], np.array(traces, dtype=np.uint64), np.sort(c)]).tobytes()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") & ((1 << 63) - 1)


def signature(A: np.ndarray) -> np.ndarray:
    """A: (n, n) bool adjacency of ONE graph, trimmed to its n nodes."""
    n = A.shape[0]
    Af = A.astype(np.float64)
    deg = Af.sum(1)
    sig = np.zeros(DIM, dtype=np.float32)

    sig[SLICES["degree"]] = np.bincount(np.minimum(deg, 15).astype(int), minlength=16) / n

    tri = np.einsum("ij,jk,ki->i", Af, Af, Af) / 2.0
    pairs = deg * (deg - 1) / 2.0
    clust = np.divide(tri, pairs, out=np.zeros(n), where=pairs > 0)
    h, _ = np.histogram(clust, bins=10, range=(0.0, 1.0))
    sig[SLICES["clustering"]] = h / n

    cols = np.concatenate(wl_colours(A, 2)[1:])
    sig[SLICES["wl"]] = np.bincount((cols % np.uint64(64)).astype(int), minlength=64) / len(cols)

    inv = np.divide(1.0, np.sqrt(deg), out=np.zeros(n), where=deg > 0)
    L = np.diag((deg > 0).astype(float)) - inv[:, None] * Af * inv[None, :]
    # round so that eigenvalues sitting on a bin edge (e.g. the frequent exact 1.0) do not
    # jump between bins through floating-point noise that depends on node order
    ev = np.clip(np.round(np.linalg.eigvalsh(L), 6), 0.0, 2.0)
    h, _ = np.histogram(ev, bins=20, range=(0.0, 2.0))
    sig[SLICES["spectral"]] = h / n
    return sig


def select(sig: np.ndarray, descriptor: str) -> np.ndarray:
    """Columns of a (..., 110) signature array that belong to a descriptor."""
    idx = np.concatenate([np.arange(DIM)[SLICES[p]] for p in DESCRIPTORS[descriptor]])
    return sig[..., idx]
