"""Compact state storage, uniform reservoirs and the shared behaviour-cloning machinery.

A buffered state is (graph id, selected-node bits, time stamp): 24 bytes, because the graph
itself is looked up in the stream's pools by id and the selected set of a graph with at most
63 nodes fits one int64. Observations are rebuilt on demand with env.observe_state.
"""
from __future__ import annotations

import torch

from ..env.mvc_batched import observe_state
from ..models.policy import NEG


# ------------------------------------------------------------------ bit packing
def sel_to_bits(sel: torch.Tensor) -> torch.Tensor:
    """(B, N<=63) bool -> (B,) int64; larger N (Amendment 20) -> (B, ceil(N / 63)) int64."""
    N = sel.shape[-1]
    if N > 63:
        return torch.stack([sel_to_bits(sel[:, i:i + 63]) for i in range(0, N, 63)], -1)
    w = torch.ones(N, dtype=torch.long, device=sel.device) << torch.arange(N, device=sel.device)
    return (sel.long() * w).sum(-1)


def bits_to_sel(bits: torch.Tensor, N: int) -> torch.Tensor:
    if N > 63:
        return torch.cat([bits_to_sel(bits[:, j], min(63, N - i)) for j, i in enumerate(range(0, N, 63))], -1)
    return ((bits.unsqueeze(-1) >> torch.arange(N, device=bits.device)) & 1).bool()


def rebuild_obs(stream, gid: torch.Tensor, bits: torch.Tensor):
    """Observation (x, R, valid, mask) of buffered states."""
    A, n, cl = stream.lookup(gid)
    N = A.shape[-1]
    valid = torch.arange(N, device=A.device) < n.unsqueeze(1)
    cost = stream.costs(gid) if stream.has_costs else None
    return observe_state(A, valid, bits_to_sel(bits, N), A.sum(-1).float(), cl, cost, stream.problem)


# ------------------------------------------------------------------ reservoir
class Reservoir:
    """Uniform sample without replacement of everything added since the last reset.

    Every item gets an i.i.d. U(0,1) key and the `capacity` items with the largest keys are kept
    (priority sampling). This is exactly uniform, needs no host sync, and items added before a
    cutoff time are themselves a uniform sample of those items, so a detected boundary can drop
    everything stamped after its estimated change point without biasing the rest.
    `extra` optionally stores one tensor row per item (e.g. decision-time action probabilities).
    """

    def __init__(self, capacity: int, seed: int, device="cpu", extra_shape=None, extra_dtype=torch.float16):
        self.cap, self.dev = capacity, torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))
        self.extra_shape, self.extra_dtype = extra_shape, extra_dtype
        self.reset()

    def reset(self):
        c, d = self.cap, self.dev
        self.key = torch.full((c,), -1.0, device=d)          # -1: empty slot
        self.gid = torch.zeros(c, dtype=torch.long, device=d)
        self.bits = torch.zeros(c, dtype=torch.long, device=d)
        self.stamp = torch.zeros(c, dtype=torch.long, device=d)
        self.extra = (torch.zeros((c,) + tuple(self.extra_shape), dtype=self.extra_dtype, device=d)
                      if self.extra_shape is not None else None)

    def add(self, gid, bits, stamp, keep=None, extra=None):
        """Add a batch. `keep` (bool, optional) excludes items without a host sync."""
        if bits.dim() == 2 and self.bits.dim() == 1:         # more than 63 nodes: one row of words per state
            self.bits = torch.zeros(self.cap, bits.shape[1], dtype=torch.long, device=self.dev)
        k = torch.rand(len(gid), generator=self.gen, device=self.dev)
        if keep is not None:
            k = torch.where(keep, k, torch.full_like(k, -1.0))
        st = stamp if torch.is_tensor(stamp) else torch.full_like(gid, int(stamp))
        keys = torch.cat([self.key, k])
        top = keys.topk(self.cap).indices
        cat = lambda a, b: torch.cat([a, b])[top]
        self.gid, self.bits, self.stamp = cat(self.gid, gid), cat(self.bits, bits), cat(self.stamp, st)
        if self.extra is not None:
            self.extra = cat(self.extra, extra.to(self.extra_dtype))
        self.key = keys[top]

    def items(self, before: int | None = None):
        """(gid, bits, stamp, extra) of filled slots, optionally only those stamped < before."""
        m = self.key >= 0
        if before is not None:
            m &= self.stamp < before
        ex = self.extra[m] if self.extra is not None else None
        return self.gid[m], self.bits[m], self.stamp[m], ex

    def __len__(self):
        return int((self.key >= 0).sum())

    def state_dict(self):
        return {"key": self.key, "gid": self.gid, "bits": self.bits, "stamp": self.stamp,
                "extra": self.extra, "gen": self.gen.get_state()}

    def load_state_dict(self, st):
        for k in ("key", "gid", "bits", "stamp", "extra"):
            setattr(self, k, None if st[k] is None else st[k].clone().to(self.dev))
        self.gen.set_state(st["gen"])


# ------------------------------------------------------------------ behaviour cloning
@torch.no_grad()
def action_probs(policy, stream, gid, bits, chunk=1024):
    """Current policy's action distribution on buffered states (float16), computed once."""
    out = []
    for i in range(0, len(gid), chunk):
        x, R, valid, mask = rebuild_obs(stream, gid[i:i + chunk], bits[i:i + chunk])
        logits, _, _ = policy(x, R, valid, mask)
        out.append(torch.softmax(logits, -1).to(torch.float16))
    return torch.cat(out) if out else torch.zeros(0, stream.n_max, dtype=torch.float16)


def kl_terms(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-state KL over the legal actions.

    forward: KL(pi_old || pi_theta)   (BC-Oracle, ER-Coverage, BC-Reward, SGBC, FROG+BC)
    reverse: KL(pi_theta || pi_old)   (LLR-BC DsBC, Pei et al. 2026, Eq. 1)
    """
    logq = torch.log_softmax(logits.masked_fill(~mask, NEG), -1)
    tp = target.float().masked_fill(~mask, 0.0)
    tp = tp / tp.sum(-1, keepdim=True).clamp(min=1e-8)
    logp = tp.clamp(min=1e-8).log()
    if kind == "forward":
        t = tp * (logp - logq)
    elif kind == "reverse":
        q = logq.exp()
        t = q * (logq - logp)
    else:
        raise ValueError(kind)
    return t.masked_fill(~mask, 0.0).sum(-1)


def caew_weights(target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Confidence-aware experience weights (Pei et al. 2026, Sec. 3.2), normalized over the batch:
    w(e) = 1 - var(P) / var_max(|P|), var_max(n) = (n - 1) / n^2, w_bar = w / sum(w).
    var is the population variance of P over the |P| legal actions (the one-hot maximum then
    equals var_max, so w is in [0, 1]; low confidence = low variance = high weight)."""
    tp = target.float().masked_fill(~mask, 0.0)
    n = mask.sum(-1).float().clamp(min=1)
    mean = 1.0 / n
    var = ((tp - mean.unsqueeze(-1)).pow(2).masked_fill(~mask, 0.0)).sum(-1) / n
    var_max = (n - 1) / n.pow(2)
    w = torch.where(n > 1, 1 - var / var_max.clamp(min=1e-12), torch.zeros_like(n)).clamp(min=0)
    return w / w.sum().clamp(min=1e-12)


class BCBank:
    """Closed regimes for BC: per regime the buffered states and their cached snapshot targets."""

    def __init__(self, stream, device="cpu"):
        self.stream, self.dev = stream, torch.device(device)
        self.regimes: dict[int, dict] = {}

    def store(self, key: int, policy, gid, bits, targets=None):
        if targets is None:
            targets = action_probs(policy, self.stream, gid, bits)
        self.regimes[key] = {"gid": gid.clone(), "bits": bits.clone(), "target": targets.clone()}

    def drop(self, key):
        self.regimes.pop(key, None)

    def nbytes(self) -> int:
        return sum(r["gid"].numel() * 8 + r["bits"].numel() * 8 + r["target"].numel() * 2
                   for r in self.regimes.values())

    def loss(self, policy, weights: dict[int, float], n: int, gen, kl="forward", weighting="uniform"):
        """One BC minibatch of n states: a regime is drawn uniformly among those with weight > 0,
        then a state uniformly inside it; each state's KL is multiplied by its regime's weight.
        (Uniform regime sampling + weights in the loss is an unbiased estimate of
        sum_k lambda_k E_k[KL] / K and does not let large-weight regimes crowd out the others.)"""
        keys = [k for k, w in weights.items() if w > 0 and k in self.regimes and len(self.regimes[k]["gid"])]
        if not keys:
            return None
        r_idx = torch.randint(len(keys), (n,), generator=gen, device=self.dev)
        gids, bits, tgt, lam = [], [], [], []
        for j, k in enumerate(keys):                  # few regimes: short loop, fixed shapes
            R = self.regimes[k]
            pick = torch.randint(len(R["gid"]), (n,), generator=gen, device=self.dev)
            gids.append(R["gid"][pick]); bits.append(R["bits"][pick]); tgt.append(R["target"][pick])
            lam.append(torch.full((n,), float(weights[k]), device=self.dev))
        sel = lambda xs: torch.stack(xs)[r_idx, torch.arange(n, device=self.dev)]
        gid, bit, target, w = sel(gids), sel(bits), sel(tgt), sel(lam)
        return bc_loss_states(policy, self.stream, gid, bit, target, w, kl, weighting)


def bc_loss_states(policy, stream, gid, bits, target, w, kl="forward", weighting="uniform"):
    x, R, valid, mask = rebuild_obs(stream, gid, bits)
    logits, _, _ = policy(x, R, valid, mask)
    terms = kl_terms(logits, target, mask, kl)
    if weighting == "confidence":
        return (w * caew_weights(target, mask) * terms).sum()
    return (w * terms).mean()
