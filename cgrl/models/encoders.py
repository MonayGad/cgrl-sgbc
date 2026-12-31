"""Node encoders: dense GIN (the GNN policy) and a per-node MLP (the RL-without-GNN baseline).

Both share the same block structure (input projection, 3 residual blocks with LayerNorm,
hidden 64). The ONLY difference is the neighbour aggregation term R @ h, which the MLP lacks;
instead the MLP receives fixed hand-crafted local features, so it is a fair, not straw-man,
baseline. Parameter counts differ by < 2% (tested).
"""
from __future__ import annotations

import torch
from torch import nn

GIN_FEATURES = [0, 1, 2, 3]          # selected, residual degree, degree, valid
MLP_IN = 5 + 3                        # + clustering (env) + 3 features derived from R


def mlp_node_features(x: torch.Tensor, R: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """x (B,N,5) -> (B,N,8): env features + mean / max residual degree of the residual neighbours
    and the number of nodes reachable over 2 uncovered edges (fixed computations, nothing learned)."""
    Rf = R.float()
    rdeg = x[..., 1]                                       # already / 16
    nb = Rf.sum(-1)
    mean_nb = torch.where(nb > 0, torch.bmm(Rf, rdeg.unsqueeze(-1)).squeeze(-1) / nb.clamp(min=1), torch.zeros_like(nb))
    max_nb = (Rf * rdeg.unsqueeze(1)).amax(-1)
    two = (torch.bmm(Rf, Rf) > 0) & ~torch.eye(R.shape[-1], dtype=torch.bool, device=R.device)
    two_hop = (two & valid.unsqueeze(1)).sum(-1).float() / 32
    return torch.cat([x, mean_nb.unsqueeze(-1), max_nb.unsqueeze(-1), two_hop.unsqueeze(-1)], -1)


class _Blocks(nn.Module):
    def __init__(self, in_dim, hid, layers, message_passing: bool):
        super().__init__()
        self.mp = message_passing
        self.inp = nn.Linear(in_dim, hid)
        self.mlps = nn.ModuleList(nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid))
                                  for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hid) for _ in range(layers))
        if message_passing:
            self.eps = nn.Parameter(torch.zeros(layers))

    def aggregate(self, h, Rf, l):
        """GIN inner aggregation (1 + eps) h + sum over residual neighbours (tested against PyG)."""
        return (1 + self.eps[l]) * h + torch.bmm(Rf, h)

    def forward(self, f, R, valid):
        v = valid.unsqueeze(-1).float()
        h = self.inp(f) * v
        Rf = R.float() if self.mp else None
        for l, (mlp, ln) in enumerate(zip(self.mlps, self.norms)):
            z = self.aggregate(h, Rf, l) if self.mp else h
            h = (h + ln(mlp(z))) * v
        return h


class DenseGIN(nn.Module):
    def __init__(self, hid=64, layers=3, costs=False):
        super().__init__()
        self.cols = GIN_FEATURES + ([5] if costs else [])      # C1 track: + cost / mean cost
        self.net = _Blocks(len(self.cols), hid, layers, message_passing=True)
        self.out_dim = hid

    def forward(self, x, R, valid):
        return self.net(x[..., self.cols], R, valid)


class NodeMLP(nn.Module):
    def __init__(self, hid=64, layers=3, costs=False):
        super().__init__()
        self.net = _Blocks(MLP_IN + (1 if costs else 0), hid, layers, message_passing=False)
        self.out_dim = hid

    def forward(self, x, R, valid):
        return self.net(mlp_node_features(x, R, valid), R, valid)


ENCODERS = {"gin_dense": DenseGIN, "mlp_node": NodeMLP}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
