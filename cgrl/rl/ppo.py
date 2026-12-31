"""PPO over the batched MVC environment, shared by every method.

All rollout tensors stay on the device and there is no host sync inside the rollout loop;
statistics are reduced once per update. Action sampling and minibatch shuffling use the
trainer's own torch.Generator, so a run is reproducible from its seed.
"""
from __future__ import annotations

import torch
from torch import nn

from ..cl.base import Method
from ..models.policy import ActorCritic, masked_entropy


def sample_actions(logits: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Categorical sample via the Gumbel-max trick with an explicit generator."""
    u = torch.rand(logits.shape, generator=gen, device=logits.device).clamp_(1e-20, 1.0)
    return (logits - torch.log(-torch.log(u))).argmax(-1)


class PPOTrainer:
    def __init__(self, policy: ActorCritic, env, ppo_cfg: dict, method: Method | None = None,
                 seed: int = 0, device="cpu"):
        self.policy, self.env, self.cfg = policy, env, ppo_cfg
        self.dev = torch.device(device)
        self.method = method or Method()
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed) + 7919)
        self.method.bind(self)
        self.opt = self.method.optimizer_factory(self.policy.parameters(), ppo_cfg)
        self.transitions = 0
        self.updates = 0
        self.T = ppo_cfg["rollout_len"]
        self.scale = float(ppo_cfg["value_scale"])

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def collect(self):
        env, T, B = self.env, self.T, self.env.B
        N = env.N
        buf = {
            "x": torch.empty(T, B, N, 6 if env.costs else 5, device=self.dev),   # 6: C1 cost feature
            "R": torch.empty(T, B, N, N, dtype=torch.bool, device=self.dev),
            "valid": torch.empty(T, B, N, dtype=torch.bool, device=self.dev),
            "mask": torch.empty(T, B, N, dtype=torch.bool, device=self.dev),
            "action": torch.empty(T, B, dtype=torch.long, device=self.dev),
            "logp": torch.empty(T, B, device=self.dev),
            "value": torch.empty(T, B, device=self.dev),
            "reward": torch.empty(T, B, device=self.dev),
            "done": torch.empty(T, B, dtype=torch.bool, device=self.dev),
        }
        ep_lens, n_eps = torch.zeros((), device=self.dev), torch.zeros((), device=self.dev)
        for t in range(T):
            x, R, valid, mask = env.observe()
            gid_obs, sel_obs = env.graph_id.clone(), env.sel.clone()
            logits, value, _ = self.policy(x, R, valid, mask)
            a = sample_actions(logits, self.gen)
            logp = torch.log_softmax(logits, -1).gather(-1, a.unsqueeze(-1)).squeeze(-1)
            reward, done, gids, lens = env.step(a)
            buf["x"][t], buf["R"][t], buf["valid"][t], buf["mask"][t] = x, R, valid, mask
            buf["action"][t], buf["logp"][t], buf["value"][t] = a, logp, value
            buf["reward"][t], buf["done"][t] = reward / self.scale, done
            self.method.on_rollout_step({"obs": (x, R, valid, mask), "gid": gid_obs, "sel": sel_obs,
                                         "action": a, "logits": logits, "done": done,
                                         "t": self.transitions})
            self.transitions += B
            self.method.on_episode_end(done, gids, lens, self.transitions)
            ep_lens += (lens * done).sum()
            n_eps += done.sum()
        x, R, valid, mask = env.observe()
        _, last_value, _ = self.policy(x, R, valid, mask)
        adv = torch.zeros(T, B, device=self.dev)
        gae = torch.zeros(B, device=self.dev)
        gamma, lam = self.cfg["gamma"], self.cfg["gae_lambda"]
        for t in reversed(range(T)):
            nv = last_value if t == T - 1 else buf["value"][t + 1]
            nonterm = (~buf["done"][t]).float()
            delta = buf["reward"][t] + gamma * nv * nonterm - buf["value"][t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        buf["adv"] = adv
        buf["ret"] = adv + buf["value"]
        buf["_ep_len_sum"], buf["_ep_count"] = ep_lens, n_eps
        return buf

    # ------------------------------------------------------------------ update
    def update(self, buf):
        c = self.cfg
        T, B = self.T, self.env.B
        flat = {k: v.reshape(T * B, *v.shape[2:]) for k, v in buf.items() if not k.startswith("_")}
        n = T * B
        mb_size = n // c["minibatches"]
        acc = {k: torch.zeros((), device=self.dev) for k in ("pg", "vf", "ent", "extra", "kl", "clipfrac")}
        steps = 0
        for _ in range(c["epochs"]):
            perm = torch.randperm(n, generator=self.gen, device=self.dev)
            for i in range(c["minibatches"]):
                idx = perm[i * mb_size:(i + 1) * mb_size]
                mb = {k: v[idx] for k, v in flat.items()}
                logits, value, _ = self.policy(mb["x"], mb["R"], mb["valid"], mb["mask"])
                logp_all = torch.log_softmax(logits, -1)
                logp = logp_all.gather(-1, mb["action"].unsqueeze(-1)).squeeze(-1)
                adv = mb["adv"]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ratio = torch.exp(logp - mb["logp"])
                pg = -torch.min(ratio * adv, ratio.clamp(1 - c["clip"], 1 + c["clip"]) * adv).mean()
                vf = 0.5 * (value - mb["ret"]).pow(2).mean()
                ent = masked_entropy(logits, mb["mask"]).mean()
                loss = pg + c["value_coef"] * vf - c["entropy_coef"] * ent
                extra = self.method.extra_loss(mb)
                if extra is not None:
                    loss = loss + extra
                    acc["extra"] += extra.detach()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                # only trainable parameters: a frozen encoder (FROG, M6/M14) must not enter the norm
                nn.utils.clip_grad_norm_([p for p in self.policy.parameters() if p.requires_grad], c["max_grad_norm"])
                self.opt.step()
                with torch.no_grad():
                    acc["pg"] += pg; acc["vf"] += vf; acc["ent"] += ent
                    acc["kl"] += (mb["logp"] - logp).mean()
                    acc["clipfrac"] += ((ratio - 1).abs() > c["clip"]).float().mean()
                steps += 1
        self.updates += 1
        stats = {k: float(v) / steps for k, v in acc.items()}          # one host sync per update
        cnt = float(buf["_ep_count"])
        stats["mean_episode_len"] = float(buf["_ep_len_sum"]) / cnt if cnt else float("nan")
        stats["episodes"] = cnt
        stats["transitions"] = self.transitions
        self.method.on_update_end(stats)
        return stats

    def set_optimizer(self, params=None, lr=None):
        """Re-create the optimizer (FROG freezing, periodic retraining)."""
        cfg = dict(self.cfg) if lr is None else {**self.cfg, "lr": lr}
        params = self.policy.parameters() if params is None else params
        self.opt = self.method.optimizer_factory(params, cfg)

    def state_dict(self):
        return {"policy": {k: v.clone() for k, v in self.policy.state_dict().items()},
                "opt": self.opt.state_dict(), "gen": self.gen.get_state(),
                "env": self.env.state_dict(), "stream": self.env.stream.state_dict(),
                "transitions": self.transitions, "updates": self.updates,
                "method": self.method.state_dict(),
                "trainable": [p.requires_grad for p in self.policy.parameters()]}

    def load_state_dict(self, st):
        self.policy.load_state_dict(st["policy"])
        for p, r in zip(self.policy.parameters(), st["trainable"]):
            p.requires_grad_(r)
        self.method.load_state_dict(st["method"])          # may rebuild the optimizer first
        self.opt.load_state_dict(st["opt"])
        self.gen.set_state(st["gen"])
        self.env.load_state_dict(st["env"])
        self.env.stream.load_state_dict(st["stream"])
        self.transitions, self.updates = st["transitions"], st["updates"]

    def train_updates(self, n_updates: int, callback=None):
        """Exactly n_updates PPO updates (= n_updates * rollout_len * n_envs transitions)."""
        history = []
        for _ in range(n_updates):
            self.policy.train()
            stats = self.update(self.collect())
            history.append(stats)
            if callback is not None:
                callback(self, stats)
        return history

    def train(self, n_transitions: int, callback=None):
        """Runs PPO until `n_transitions` more transitions. callback(trainer, stats) after each update."""
        target = self.transitions + n_transitions
        history = []
        while self.transitions < target:
            self.policy.train()
            stats = self.update(self.collect())
            history.append(stats)
            if callback is not None:
                callback(self, stats)
        return history
