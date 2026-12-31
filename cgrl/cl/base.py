"""Hook interface through which every continual-learning method plugs into the shared PPO loop.

Fine-tuning (M1, M2) is this base class unchanged. Every other method overrides only the hooks
it needs, so all methods share exactly the same PPO code, budget and evaluation.
"""
from __future__ import annotations

import torch


class Method:
    name = "FT"
    uses_boundaries = "none"     # none | oracle | first_only | detected_reward | detected_structural

    def bind(self, trainer):
        """Called once when the trainer is built (access to policy, env, stream, config)."""
        self.trainer = trainer

    def optimizer_factory(self, params, ppo_cfg):
        return torch.optim.AdamW(params, lr=ppo_cfg["lr"], weight_decay=ppo_cfg["weight_decay"])

    def on_regime_start(self, regime_index: int, info: dict):
        """Oracle boundary (start of regime `regime_index`, 0 = first). The runner calls it only
        for methods with uses_boundaries in (oracle, first_only). `info`: name, updates (length of
        the regime in PPO updates), n_regimes, transitions."""

    def choose_stream(self, pools, weights, info: dict):
        """The runner's schedule proposes (pools, weights) before every update; a method may
        replace them (periodic retraining trains on all regimes seen so far)."""
        return pools, weights

    def on_rollout_step(self, step: dict):
        """After every vectorized environment step (no host sync). Keys: obs (x, R, valid, mask) and
        gid / sel of every slot at observation time, action, logits, done, t (transitions so far)."""

    def on_episode_end(self, done: torch.Tensor, graph_ids: torch.Tensor, lengths: torch.Tensor,
                       transitions: int):
        """After every step. Full-batch tensors (no host sync): graphs finished where `done`;
        `graph_ids` index the stream (precomputed signatures); `lengths` = cover sizes."""

    def extra_loss(self, mb: dict) -> torch.Tensor | None:
        """Added to the PPO loss on every minibatch (e.g. behaviour cloning)."""
        return None

    def on_update_end(self, stats: dict):
        """After each PPO update (one rollout). `stats` may be extended for logging."""

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict):
        pass
