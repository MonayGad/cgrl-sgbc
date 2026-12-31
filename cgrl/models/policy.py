"""Actor-critic over node embeddings, with masked categorical action distributions."""
from __future__ import annotations

import torch
from torch import nn

from .encoders import ENCODERS

NEG = -1e9     # finite, so entropy and log-softmax never produce NaN


class ActorCritic(nn.Module):
    def __init__(self, encoder="gin_dense", hid=64, layers=3, costs=False):
        super().__init__()
        self.encoder_name, self.costs = encoder, costs
        self.encoder = ENCODERS[encoder](hid, layers, costs=costs)
        d = self.encoder.out_dim
        self.actor = nn.Linear(d, 1)
        self.critic = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def embed(self, x, R, valid):
        return self.encoder(x, R, valid)

    def heads(self, h, valid, mask):
        logits = self.actor(h).squeeze(-1).masked_fill(~mask, NEG)
        v = valid.unsqueeze(-1)
        cnt = v.sum(1).clamp(min=1)
        mean = (h * v).sum(1) / cnt
        mx = h.masked_fill(~v, NEG).amax(1)
        mx = torch.where(valid.any(1, keepdim=True), mx, torch.zeros_like(mx))
        value = self.critic(torch.cat([mean, mx], -1)).squeeze(-1)
        return logits, value

    def forward(self, x, R, valid, mask):
        """Returns masked logits (B,N), value (B,), node embeddings (B,N,d)."""
        h = self.embed(x, R, valid)
        logits, value = self.heads(h, valid, mask)
        return logits, value, h


def masked_log_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits, -1)


def masked_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, -1)
    p = logp.exp()
    return -(p * logp).masked_fill(~mask, 0.0).sum(-1)
