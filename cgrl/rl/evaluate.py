"""Greedy-decoding evaluation on fixed evaluation pools: p = OPT / |cover| per graph."""
from __future__ import annotations

import torch

from ..env.mvc_batched import BatchedMVCEnv


@torch.no_grad()
def rollout_covers(policy, A: torch.Tensor, n: torch.Tensor, device="cpu", score_fn=None, w=None, problem="mvc") -> torch.Tensor:
    """Greedy (argmax) episodes on a fixed batch of graphs. Returns the cover size of each graph,
    or its cost when node costs `w` are given (C1 track).

    score_fn(x, R, valid, mask) -> logits overrides the policy (used by Sup-GNN decoding)."""
    env = BatchedMVCEnv(A.shape[0], A.shape[-1], device=device)
    env.load(A, n, w, problem)
    was_training = policy.training if policy is not None else False
    if policy is not None:
        policy.eval()
    for _ in range(A.shape[-1] + 1):
        x, R, valid, mask = env.observe()
        if score_fn is not None:
            logits = score_fn(x, R, valid, mask)
        else:
            logits, _, _ = policy(x, R, valid, mask)
        env.step(logits.argmax(-1))
        if not bool(env.active.any()):
            break
    assert not bool(env.active.any()), "episode longer than n_max steps"
    if policy is not None and was_training:
        policy.train()
    return env.sel.sum(-1) if w is None else (env.sel.float() * env.cost).sum(-1)


def evaluate_pool(policy, pool, device="cpu", score_fn=None) -> dict:
    """Mean p and per-graph p on one evaluation pool (needs pool.opt)."""
    sizes = rollout_covers(policy, pool.A, pool.n, device, score_fn, pool.w, pool.problem).float()
    p = pool.opt.float().to(sizes.device) / sizes
    # a cover smaller than the optimum is impossible: it would mean an evaluation bug
    assert bool((p <= 1.0 + 1e-6).all()), "cover smaller than OPT: evaluation bug"
    return {"p": float(p.mean()), "p_graphs": p.cpu(), "cover": sizes.cpu()}


def evaluate_regimes(policy, pools: dict, device="cpu") -> dict[str, float]:
    """One column of the p matrix: mean p on every regime's evaluation pool."""
    return {name: evaluate_pool(policy, pool, device)["p"] for name, pool in pools.items()}


def heuristic_p(pool) -> dict:
    """Greedy max-degree reference on the same graphs (precomputed in Phase 1)."""
    p = pool.opt.float() / pool.greedy.float()
    return {"p": float(p.mean()), "p_graphs": p.cpu()}
