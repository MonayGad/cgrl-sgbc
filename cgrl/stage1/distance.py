"""Structural distance d(A, B) between two training pools (pre-registration Amendment 5, item 3).

500 training graphs per side (numpy default_rng(crc32("dist|A|B")), without replacement), their
signatures restricted to the descriptor and standardized with the frozen pools' sig_norm; RBF
bandwidth = median pairwise Euclidean distance of the 1,000 pooled signatures; d = biased MMD^2.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import torch

from ..cl.sgbc import descriptor_index, mmd2_rbf
from ..graphs.pools import load_pool

DESCS = ("degree", "clustering", "wl", "spectral", "combined")
PER_SIDE = 500


def _sample(root, name, rng):
    sig = load_pool(Path(root) / "train" / f"{name}.npz")["sig"]
    return sig[rng.choice(len(sig), PER_SIDE, replace=False)].astype(np.float64)


def distance(root, a: str, b: str, sig_norm: dict) -> dict:
    rng = np.random.default_rng(zlib.crc32(f"dist|{a}|{b}".encode()))
    X, Y = _sample(root, a, rng), _sample(root, b, rng)
    mu, sd = np.asarray(sig_norm["mean"], np.float64), np.asarray(sig_norm["std"], np.float64)
    out = {}
    for d in DESCS:
        cols = descriptor_index(d).numpy()
        x = torch.from_numpy((X[:, cols] - mu[cols]) / sd[cols])
        y = torch.from_numpy((Y[:, cols] - mu[cols]) / sd[cols])
        Z = torch.cat([x, y])
        D = torch.cdist(Z, Z)
        bw = float(D[torch.triu(torch.ones_like(D, dtype=torch.bool), 1)].median().clamp(min=1e-9))
        out[d] = float(mmd2_rbf(x, y, bw))
    return out


def all_pairs(cfg):
    from itertools import permutations
    fam = cfg["families"]
    pairs = list(permutations(fam["main"], 2))
    for g in fam["graded"].values():
        pairs += [(g["base"], v) for v in g["variants"]]
    return pairs


def distance_table(root, cfg, sig_norm, pairs=None):
    return [{"A": a, "B": b, **{f"d_{k}": v for k, v in distance(root, a, b, sig_norm).items()}}
            for a, b in (pairs or all_pairs(cfg))]


def pilot_pairs(table):
    """Amendment 5, item 2: of the 16 pairs whose source is ER or WS, the smallest, the 8th smallest
    (lower median) and the largest combined distance."""
    cand = sorted((r for r in table if r["A"] in ("ER", "WS")), key=lambda r: r["d_combined"])
    assert len(cand) == 16, len(cand)
    return [cand[0], cand[7], cand[-1]]
