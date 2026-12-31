"""GNN-based non-RL baseline: the same DenseGIN trained with BCE to predict membership in the
exact cover (supervised pools of Phase 1).

Decoding: node scores are computed once on the initial graph; the environment then repeatedly
selects the highest-scoring node that still has an uncovered edge, so the result is always a
valid cover and is measured exactly like the RL policies.
"""
from __future__ import annotations

import torch
from torch import nn

from ..env.mvc_batched import BatchedMVCEnv
from ..models.encoders import DenseGIN
from ..models.policy import NEG
from ..rl.evaluate import rollout_covers


class SupGNN(nn.Module):
    def __init__(self, hid=64, layers=3):
        super().__init__()
        self.encoder = DenseGIN(hid, layers)
        self.head = nn.Linear(hid, 1)

    def forward(self, x, R, valid):
        return self.head(self.encoder(x, R, valid)).squeeze(-1)


def initial_obs(A: torch.Tensor, n: torch.Tensor, device):
    env = BatchedMVCEnv(A.shape[0], A.shape[-1], device=device)
    env.load(A, n)
    return env.observe()


def train_epochs(model: SupGNN, pools: list, epochs: float, batch: int = 128, lr: float = 1e-3,
                 seed: int = 0, device="cpu", opt=None):
    """BCE training on the union of `pools` (supervised pools: need .cover). `epochs` may be
    fractional. Returns the optimizer, so sequential training can continue with the same state."""
    g = torch.Generator().manual_seed(seed)
    A = torch.cat([p.A for p in pools]); n = torch.cat([p.n for p in pools])
    y = torch.cat([p.cover for p in pools]).float()
    opt = opt or torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, int(round(epochs * len(A) / batch)))
    model.train()
    losses = []
    for s in range(steps):
        idx = torch.randint(len(A), (batch,), generator=g)
        x, R, valid, _ = initial_obs(A[idx], n[idx], device)
        logits = model(x, R, valid)
        loss = nn.functional.binary_cross_entropy_with_logits(logits[valid], y[idx].to(device)[valid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return opt, losses


@torch.no_grad()
def decode_covers(model: SupGNN, A: torch.Tensor, n: torch.Tensor, device="cpu") -> torch.Tensor:
    model.eval()
    x, R, valid, _ = initial_obs(A, n, device)
    scores = model(x, R, valid)
    return rollout_covers(None, A, n, device, score_fn=lambda x, R, v, mask: scores.masked_fill(~mask, NEG))
