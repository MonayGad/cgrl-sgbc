"""Batched Minimum Vertex Cover environment; all state lives on one device.

Episode: start from a graph with no node selected. Each step selects one node that still has
an uncovered edge (reward -1). The episode ends when every edge is covered, so the return is
minus the size of the cover the policy built.

Two modes:
* training (`stream` given): finished slots are refilled at once from the stream (auto-reset);
* evaluation (`load(A, n)`): a fixed batch of graphs; finished slots stay finished.

Node features (columns of x):
    0 selected, 1 residual degree / 16, 2 degree / 16, 3 valid, 4 clustering coefficient
    5 cost / mean cost of the graph   (C1 track only, Amendment 3; the main track has 5 columns)

Costs: every node has a cost (1 in the main track, so the reward is exactly -1 per node there);
the C1 track uses per-node costs and the reward is minus the cost of the chosen node.
The GIN encoder uses columns 0-3; the per-node MLP baseline also uses column 4 (a static
structural feature it cannot compute itself) plus features it derives from R.
"""
from __future__ import annotations

import torch

N_FEAT = 5


def clustering(A: torch.Tensor) -> torch.Tensor:
    """Local clustering coefficient per node, (B,N,N) bool -> (B,N) float."""
    Af = A.float()
    tri = (torch.bmm(Af, Af) * Af).sum(-1) / 2.0
    d = Af.sum(-1)
    pairs = d * (d - 1) / 2.0
    return torch.where(pairs > 0, tri / pairs.clamp(min=1.0), torch.zeros_like(tri))


def observe_dominating(A, valid, sel, deg, clust, cost=None):
    """Observation for Minimum Dominating Set (Amendment 20). Same columns as for vertex cover, with
    0 dominated (selected or next to a selected node) and 1 number of undominated nodes in the closed
    neighbourhood / 16. Edges: those that touch an undominated node. Legal: every node that dominates something new."""
    assert cost is None, "the dominating-set track has unit costs"
    und = valid & ~(sel | (A & sel.unsqueeze(1)).any(-1))
    u = (A & und.unsqueeze(1)).sum(-1) + und.long()
    R = A & (und.unsqueeze(2) | und.unsqueeze(1))
    x = torch.stack([(valid & ~und).float(), u.float() / 16, deg / 16, valid.float(), clust], -1)
    return x, R, valid, valid & (u > 0)


def observe_state(A, valid, sel, deg, clust, cost=None, problem="mvc"):
    """Observation of arbitrary states (also used to rebuild buffered states for BC/EWC).
    `cost` (B,N) adds column 5, cost / mean cost over the graph's nodes (C1 track)."""
    if problem == "mds":
        return observe_dominating(A, valid, sel, deg, clust, cost)
    free = ~sel
    R = A & free.unsqueeze(2) & free.unsqueeze(1)
    rdeg = R.sum(-1)
    mask = valid & ~sel & (rdeg > 0)
    cols = [sel.float(), rdeg.float() / 16, deg / 16, valid.float(), clust]
    if cost is not None:
        vf = valid.float()
        mean = (cost * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1)
        cols.append(cost / mean.clamp(min=1e-6) * vf)
    x = torch.stack(cols, -1)
    return x, R, valid, mask


class BatchedMVCEnv:
    def __init__(self, B: int, n_max: int, device="cpu", stream=None, costs: bool | None = None):
        self.B, self.N = B, n_max
        self.dev = torch.device(device)
        self.stream = stream
        self.costs = bool(stream.has_costs) if (costs is None and stream is not None) else bool(costs)
        self.problem = "mvc" if stream is None else stream.problem
        self.cost = torch.ones(B, n_max, device=self.dev)
        self.A = torch.zeros(B, n_max, n_max, dtype=torch.bool, device=self.dev)
        self.valid = torch.zeros(B, n_max, dtype=torch.bool, device=self.dev)
        self.sel = torch.zeros_like(self.valid)
        self.deg = torch.zeros(B, n_max, device=self.dev)
        self.clust = torch.zeros(B, n_max, device=self.dev)
        self.graph_id = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.ep_len = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.active = torch.ones(B, dtype=torch.bool, device=self.dev)   # eval mode: not yet finished
        self._ar = torch.arange(n_max, device=self.dev)
        self._rows = torch.arange(B, device=self.dev)
        if stream is not None:
            self.reset_slots(torch.ones(B, dtype=torch.bool, device=self.dev))

    # ------------------------------------------------------------------ state
    def residual(self) -> torch.Tensor:
        free = ~self.sel
        return self.A & free.unsqueeze(2) & free.unsqueeze(1)

    def unfinished(self) -> torch.Tensor:
        """(B,) bool: an uncovered edge (vertex cover) or an undominated node (dominating set) is left."""
        if self.problem == "mds":
            return (self.valid & ~(self.sel | (self.A & self.sel.unsqueeze(1)).any(-1))).any(1)
        return self.residual().flatten(1).any(1)

    def observe(self):
        """Returns x (B,N,5), R (B,N,N) bool, valid (B,N), action mask (B,N)."""
        return observe_state(self.A, self.valid, self.sel, self.deg, self.clust,
                             self.cost if self.costs else None, self.problem)

    # ------------------------------------------------------------------ transitions
    def step(self, a: torch.Tensor):
        """a: (B,) node index per slot.

        Returns reward (B,), done (B,), and the graph id and episode length of every slot as they
        were BEFORE the auto-reset (read them where done is True). No host synchronisation.
        In evaluation mode, finished slots ignore their action and get reward 0.
        """
        act = self.active
        hit = torch.zeros_like(self.sel)
        hit[self._rows, a] = True
        self.sel |= hit & act.unsqueeze(1)
        self.ep_len += act.long()
        reward = (-self.cost[self._rows, a] * act.float()) if self.costs else -act.float()
        done = act & ~self.unfinished()
        ids, lens = self.graph_id.clone(), self.ep_len.clone()
        if self.stream is not None:
            self.reset_slots(done)
        else:
            self.active = act & ~done
        return reward, done, ids, lens

    def reset_slots(self, mask: torch.Tensor):
        """Refill the slots in `mask` (a fresh batch is drawn for all B slots; no host sync)."""
        A_new, n_new, cl_new, gid = self.stream.sample(self.B)
        m1, m2 = mask.view(-1, 1), mask.view(-1, 1, 1)
        self.A = torch.where(m2, A_new, self.A)
        self.valid = torch.where(m1, self._ar < n_new.unsqueeze(1), self.valid)
        self.sel = self.sel & ~m1
        self.deg = torch.where(m1, A_new.sum(-1).float(), self.deg)
        self.clust = torch.where(m1, cl_new, self.clust)
        self.ep_len = torch.where(mask, torch.zeros_like(self.ep_len), self.ep_len)
        self.graph_id = torch.where(mask, gid, self.graph_id)
        if self.costs:
            self.cost = torch.where(m1, self.stream.costs(gid), self.cost)

    def load(self, A: torch.Tensor, n: torch.Tensor, w: torch.Tensor | None = None, problem: str = "mvc"):
        """Evaluation mode: a fixed batch of len(A) <= B graphs (w: node costs, C1 track)."""
        k = A.shape[0]
        assert k <= self.B and self.stream is None
        self.problem = problem
        mask = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
        mask[:k] = True
        self.A.zero_(); self.valid.zero_(); self.sel.zero_()
        A, n = A.to(self.dev), n.to(self.dev)
        self.A[:k] = A
        self.valid[:k] = self._ar < n.unsqueeze(1)
        self.deg[:k] = A.sum(-1).float()
        self.clust.zero_()
        self.clust[:k] = clustering(A)
        self.ep_len.zero_()
        self.graph_id[:k] = torch.arange(k, device=self.dev)
        self.active = mask.clone()
        self.costs = w is not None
        self.cost = torch.ones(self.B, self.N, device=self.dev)
        if w is not None:
            self.cost[:k] = w.to(self.dev)

    def cover(self) -> torch.Tensor:
        return self.sel.clone()

    _STATE = ("A", "valid", "sel", "deg", "clust", "graph_id", "ep_len", "active", "cost")

    def state_dict(self):
        return {k: getattr(self, k).clone() for k in self._STATE}

    def load_state_dict(self, st):
        for k in self._STATE:
            setattr(self, k, st[k].clone().to(self.dev))
