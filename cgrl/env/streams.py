"""Graph streams: where the batched environment draws its next graphs from.

A `GraphPool` is one regime's pool unpacked onto the device once. A `GraphStream` samples from
one pool, or from a weighted mixture of pools (P3 mixture drift), with its own seeded
torch.Generator, so a run's sequence of graphs depends only on its seed.

Graph ids are global within a stream: id = pool_index * ID_STRIDE + row, so SGBC can look up
the precomputed signature of every finished graph without recomputing it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..graphs.pools import load_pool, unpack

ID_STRIDE = 1_000_000


@dataclass
class GraphPool:
    name: str
    A: torch.Tensor        # (G, N, N) bool
    n: torch.Tensor        # (G,) long
    sig: torch.Tensor      # (G, 110) float32
    clust: torch.Tensor | None = None    # (G, N) float, local clustering, computed once at load
    opt: torch.Tensor | None = None      # (G,) long, eval/supervised pools only
    greedy: torch.Tensor | None = None
    cover: torch.Tensor | None = None    # (G, N) bool, supervised pools only
    w: torch.Tensor | None = None        # (G, N) float node costs; C1 track only (Amendment 3)
    csig: torch.Tensor | None = None     # (G, 3) cost statistics for ablation A5 (Amendment 4)
    problem: str = "mvc"                 # "mds": Minimum Dominating Set (Amendment 20)

    def __post_init__(self):
        if self.clust is None:
            from .mvc_batched import clustering
            self.clust = torch.cat([clustering(self.A[i:i + 4096]) for i in range(0, len(self.A), 4096)]) \
                if len(self.A) else torch.zeros(0, self.A.shape[-1], device=self.A.device)

    @property
    def n_max(self) -> int:
        return self.A.shape[-1]

    def __len__(self) -> int:
        return self.A.shape[0]

    @classmethod
    def from_arrays(cls, name, arrays: dict, n_max: int, device="cpu", limit: int | None = None):
        sl = slice(None, limit)
        dev = torch.device(device)
        A = torch.from_numpy(unpack(arrays["adj"][sl], n_max)).to(dev)
        pool = cls(name, A, torch.from_numpy(arrays["n"][sl].astype(np.int64)).to(dev),
                   torch.from_numpy(arrays["sig"][sl].astype(np.float32)).to(dev))
        if "w" in arrays:                  # C1 pools: weighted optimum and greedy are floats
            pool.w = torch.from_numpy(arrays["w"][sl].astype(np.float32)).to(dev)
            from .costs import cost_signature
            pool.csig = cost_signature(pool.A, pool.n, pool.w)
        if "opt" in arrays:
            dt = np.float32 if "w" in arrays else np.int64
            pool.opt = torch.from_numpy(arrays["opt"][sl].astype(dt)).to(dev)
            pool.greedy = torch.from_numpy(arrays["greedy"][sl].astype(dt)).to(dev)
            cov = np.unpackbits(arrays["cover"][sl], axis=-1, count=n_max).astype(bool)
            pool.cover = torch.from_numpy(cov).to(dev)
        return pool

    @classmethod
    def load(cls, root: Path | str, split: str, regime: str, n_max: int = 60, device="cpu",
             limit: int | None = None):
        return cls.from_arrays(regime, load_pool(Path(root) / split / f"{regime}.npz"), n_max, device, limit)

    @classmethod
    def from_graphs(cls, name, graphs, n_max, device="cpu"):
        """Small pools from networkx graphs (tests)."""
        from ..graphs.pools import to_adjacency
        from ..graphs.signatures import signature
        A = np.stack([to_adjacency(g, n_max) for g in graphs])
        n = np.array([g.number_of_nodes() for g in graphs])
        sig = np.stack([signature(a[:k, :k]) for a, k in zip(A, n)])
        dev = torch.device(device)
        return cls(name, torch.from_numpy(A).to(dev), torch.from_numpy(n).long().to(dev),
                   torch.from_numpy(sig).float().to(dev))


class GraphStream:
    """Samples graphs from a weighted mixture of pools.

    Every pool ever used by the stream is registered once and keeps its index, so a graph id
    (= pool_index * ID_STRIDE + row) stays valid after set_pools() switches regimes. Buffers of
    old states (BC, EWC) therefore store only (graph id, selected-node bits).
    """

    def __init__(self, pools: list[GraphPool], seed: int, weights=None, device="cpu"):
        self.device = torch.device(device)
        self.registry: list[GraphPool] = []
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        self.set_pools(pools, weights)

    @property
    def n_max(self) -> int:
        return self.registry[0].n_max

    @property
    def problem(self) -> str:
        return self.registry[0].problem

    def register(self, pool: GraphPool) -> int:
        for i, q in enumerate(self.registry):
            if q is pool:
                return i
        assert not self.registry or pool.n_max == self.n_max
        assert not self.registry or (pool.w is None) == (self.registry[0].w is None), "mixing cost and unit pools"
        assert not self.registry or pool.problem == self.problem, "mixing problems"
        self.registry.append(pool)
        return len(self.registry) - 1

    def set_pools(self, pools: list[GraphPool], weights=None):
        """Switch the active pools (and mixture weights). The random generator continues."""
        assert pools
        self.active = [self.register(p) for p in pools]
        self.set_weights(weights)

    @property
    def pools(self) -> list[GraphPool]:
        return [self.registry[i] for i in self.active]

    def set_weights(self, weights=None):
        k = len(self.active)
        w = torch.ones(k) if weights is None else torch.as_tensor(weights, dtype=torch.float)
        assert len(w) == k and (w >= 0).all() and w.sum() > 0
        self.weights = (w / w.sum()).to(self.device)

    def sample(self, k: int):
        """Returns A (k,N,N) bool, n (k,) long, clustering (k,N), graph ids (k,) long.

        No host synchronisation: with several pools, k graphs are drawn from every pool and the
        mixture choice is applied with torch.where (pools are few, at most 2 in P3)."""
        j0 = self.active[0]
        p = self.registry[j0]
        idx = torch.randint(len(p), (k,), generator=self.gen, device=self.device)
        A, n, cl, ids = p.A[idx], p.n[idx], p.clust[idx], idx + j0 * ID_STRIDE
        if len(self.active) > 1:
            which = torch.multinomial(self.weights, k, replacement=True, generator=self.gen)
            for slot, j in enumerate(self.active[1:], start=1):
                q = self.registry[j]
                idx = torch.randint(len(q), (k,), generator=self.gen, device=self.device)
                m = which == slot
                A = torch.where(m.view(-1, 1, 1), q.A[idx], A)
                n = torch.where(m, q.n[idx], n)
                cl = torch.where(m.view(-1, 1), q.clust[idx], cl)
                ids = torch.where(m, idx + j * ID_STRIDE, ids)
        return A, n, cl, ids

    def _gather(self, ids: torch.Tensor, attr: str):
        """Look up a per-graph attribute by global id (loops over the few registered pools)."""
        pool_of, row = ids // ID_STRIDE, ids % ID_STRIDE
        first = getattr(self.registry[0], attr)
        out = torch.zeros((len(ids),) + tuple(first.shape[1:]), dtype=first.dtype, device=self.device)
        for j, q in enumerate(self.registry):
            m = pool_of == j
            val = getattr(q, attr)[row.clamp(max=len(q) - 1)]
            out = torch.where(m.view(-1, *([1] * (out.dim() - 1))), val, out)
        return out

    def lookup(self, ids: torch.Tensor):
        """A, n, clustering of graphs by global id."""
        return self._gather(ids, "A"), self._gather(ids, "n"), self._gather(ids, "clust")

    @property
    def has_costs(self) -> bool:
        return self.registry[0].w is not None

    def costs(self, ids: torch.Tensor) -> torch.Tensor:
        """Node costs of graphs by global id (C1 track)."""
        return self._gather(ids, "w")

    def cost_signatures(self, ids: torch.Tensor) -> torch.Tensor:
        """Cost statistics of graphs by global id (ablation A5)."""
        return self._gather(ids, "csig")

    def signatures(self, ids: torch.Tensor) -> torch.Tensor:
        """Precomputed signatures of graphs by global id."""
        return self._gather(ids, "sig")

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self):
        return {"gen": self.gen.get_state(), "active": list(self.active), "weights": self.weights.cpu()}

    def load_state_dict(self, st):
        self.gen.set_state(st["gen"])
        self.active = list(st["active"])
        self.weights = st["weights"].to(self.device)
