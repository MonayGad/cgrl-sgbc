"""Compact storage of graph pools and deterministic per-graph seeds.

A graph is stored as a bit-packed n_max x n_max boolean adjacency matrix plus its
node count. At n_max = 60 that is 450 bytes per graph.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import networkx as nx
import numpy as np


def graph_seed(regime: str, split: str, index: int, salt: int = 0) -> int:
    """Deterministic 63-bit seed; different `split` strings give disjoint, independent streams."""
    h = hashlib.blake2b(f"{regime}|{split}|{index}|{salt}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") & ((1 << 63) - 1)


def to_adjacency(G: nx.Graph, n_max: int) -> np.ndarray:
    n = G.number_of_nodes()
    if n > n_max:
        raise ValueError(f"graph has {n} nodes > n_max={n_max}")
    A = np.zeros((n_max, n_max), dtype=bool)
    for u, v in G.edges():
        A[u, v] = A[v, u] = True
    return A


def pack(A: np.ndarray) -> np.ndarray:
    return np.packbits(A.reshape(-1))


def unpack(packed: np.ndarray, n_max: int) -> np.ndarray:
    """packed: (..., nbytes) uint8 -> (..., n_max, n_max) bool."""
    bits = np.unpackbits(packed, axis=-1, count=n_max * n_max)
    return bits.reshape(*packed.shape[:-1], n_max, n_max).astype(bool)


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pool(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
