"""The remaining Stage 2 methods and the factory that builds any method from methods.yaml.

M1/M2  FT (base Method)                M3  EWC (online, oracle boundaries)
M4  Shrink & perturb (oracle)          M5  UPGD (AdaptiveUPGD, as in the authors' PPO code)
M6  FROG-style frozen encoder          M10 Periodic retraining (oracle, unbounded memory)
"""
from __future__ import annotations

import torch
from torch.func import functional_call, grad, vmap

from ..models.policy import ActorCritic
from .base import Method
from .bc_methods import BCOracle, BCReward, FrogBC, LLRBC, freeze_encoder
from .memory import Reservoir, rebuild_obs, sel_to_bits
from .sgbc import SGBC


class FT(Method):
    name = "FT"


class EWC(Method):
    """Online EWC: at each oracle boundary, the diagonal Fisher of the policy on `fisher_states`
    states of the finished regime (uniform reservoir; actions sampled from the policy) is added
    to a running sum, and the anchor moves to the current parameters.
    Penalty: lambda / 2 * sum_i F_i (theta_i - theta*_i)^2."""
    name = "EWC-online"
    uses_boundaries = "oracle"

    def __init__(self, lam=1e3, fisher_states=1024, seed=0):
        self.lam, self.nf, self.seed = lam, fisher_states, seed
        self.F = self.anchor = None

    def bind(self, trainer):
        super().bind(trainer)
        self.dev = trainer.dev
        self.res = Reservoir(self.nf, seed=self.seed * 1000 + 501, device=self.dev)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(self.seed * 7 + 17)

    def on_rollout_step(self, step):
        self.res.add(step["gid"], sel_to_bits(step["sel"]), step["t"])

    def fisher(self, chunk=128):
        pol = self.trainer.policy
        names = [n for n, p in pol.named_parameters() if p.requires_grad]
        params = {n: p.detach() for n, p in pol.named_parameters() if p.requires_grad}
        buffers = {n: b for n, b in pol.named_buffers()}
        gid, bits, _, _ = self.res.items()
        F = {n: torch.zeros_like(p) for n, p in params.items()}
        frozen = {n: p.detach() for n, p in pol.named_parameters() if not p.requires_grad}

        def logp(prm, x, R, valid, mask, a):
            out = functional_call(pol, ({**prm, **frozen}, buffers), (x[None], R[None], valid[None], mask[None]))
            return torch.log_softmax(out[0], -1)[0].gather(0, a.reshape(1)).squeeze(0)

        g_fn = vmap(grad(logp), in_dims=(None, 0, 0, 0, 0, 0))
        for i in range(0, len(gid), chunk):
            x, R, valid, mask = rebuild_obs(self.trainer.env.stream, gid[i:i + chunk], bits[i:i + chunk])
            with torch.no_grad():
                logits, _, _ = pol(x, R, valid, mask)
                u = torch.rand(logits.shape, generator=self.gen, device=self.dev).clamp_(1e-20, 1.0)
                a = (logits - torch.log(-torch.log(u))).argmax(-1)
            gs = g_fn(params, x, R, valid, mask, a)
            for n in names:
                F[n] += gs[n].pow(2).sum(0)
        return {n: f / max(1, len(gid)) for n, f in F.items()}

    def on_regime_start(self, k, info):
        if k == 0:
            return
        Fk = self.fisher()
        self.F = Fk if self.F is None else {n: self.F[n] + Fk[n] for n in Fk}
        self.anchor = {n: p.detach().clone() for n, p in self.trainer.policy.named_parameters() if n in Fk}
        self.res.reset()

    def penalty(self):
        if self.F is None:
            return None
        tot = 0.0
        for n, p in self.trainer.policy.named_parameters():
            if n in self.F:
                tot = tot + (self.F[n] * (p - self.anchor[n]).pow(2)).sum()
        return 0.5 * self.lam * tot

    def extra_loss(self, mb):
        return self.penalty()

    def state_dict(self):
        return {"F": self.F, "anchor": self.anchor, "res": self.res.state_dict(), "gen": self.gen.get_state()}

    def load_state_dict(self, st):
        self.F, self.anchor = st["F"], st["anchor"]
        self.res.load_state_dict(st["res"])
        self.gen.set_state(st["gen"])


def fresh_policy_like(policy: ActorCritic, seed: int) -> ActorCritic:
    """A newly initialized network of the same architecture (seeded, no effect on global RNG)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        new = ActorCritic(policy.encoder_name, policy.encoder.out_dim, len(policy.encoder.net.mlps),
                          costs=getattr(policy, "costs", False))
    return new.to(next(policy.parameters()).device)


class ShrinkPerturb(Method):
    """At each oracle boundary: theta <- alpha * theta + noise_scale * eps, eps ~ initialization."""
    name = "ShrinkPerturb"
    uses_boundaries = "oracle"

    def __init__(self, alpha=0.7, noise_scale=0.01, seed=0):
        self.alpha, self.noise, self.seed = alpha, noise_scale, seed

    @torch.no_grad()
    def on_regime_start(self, k, info):
        if k == 0:
            return
        eps = fresh_policy_like(self.trainer.policy, self.seed * 1000 + 300 + k)
        for p, e in zip(self.trainer.policy.parameters(), eps.parameters()):
            p.mul_(self.alpha).add_(self.noise * e)


class AdaptiveUPGD(torch.optim.Optimizer):
    """Utility-based Perturbed Gradient Descent, adaptive version used for PPO by Elsayed &
    Mahmood (ICLR 2024), transcribed from github.com/mohmdelsayed/upgd, core/run/rl/adaupgd.py
    (MIT license). Only changes: Gaussian noise drawn from an explicit generator (determinism)
    and the global utility maximum taken with one torch.max instead of per-tensor comparisons
    (same value)."""

    def __init__(self, params, lr=1e-5, weight_decay=0.001, beta_utility=0.999, sigma=0.001,
                 beta1=0.9, beta2=0.999, eps=1e-5, generator=None):
        defaults = dict(lr=lr, weight_decay=weight_decay, beta_utility=beta_utility, sigma=sigma,
                        beta1=beta1, beta2=beta2, eps=eps)
        super().__init__(params, defaults)
        self.generator = generator

    @torch.no_grad()
    def step(self, closure=None):
        maxes = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["avg_utility"] = torch.zeros_like(p)
                    state["first_moment"] = torch.zeros_like(p)
                    state["sec_moment"] = torch.zeros_like(p)
                state["step"] += 1
                state["avg_utility"].mul_(group["beta_utility"]).add_(-p.grad * p, alpha=1 - group["beta_utility"])
                state["first_moment"].mul_(group["beta1"]).add_(p.grad, alpha=1 - group["beta1"])
                state["sec_moment"].mul_(group["beta2"]).add_(p.grad ** 2, alpha=1 - group["beta2"])
                maxes.append(state["avg_utility"].max())
        if not maxes:
            return
        global_max_util = torch.stack(maxes).max()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                bc_u = 1 - group["beta_utility"] ** state["step"]
                bc1 = 1 - group["beta1"] ** state["step"]
                bc2 = 1 - group["beta2"] ** state["step"]
                exp_avg = state["first_moment"] / bc1
                exp_avg_sq = state["sec_moment"] / bc2
                noise = torch.randn(p.shape, generator=self.generator, device=p.device) * group["sigma"]
                scaled_utility = torch.sigmoid((state["avg_utility"] / bc_u) / global_max_util)
                p.mul_(1 - group["lr"] * group["weight_decay"]).add_(
                    (exp_avg * (1 - scaled_utility)) / (exp_avg_sq.sqrt() + group["eps"]) + noise * (1 - scaled_utility),
                    alpha=-2.0 * group["lr"])


class UPGD(Method):
    name = "UPGD"
    uses_boundaries = "none"

    def __init__(self, sigma=1e-2, beta_utility=0.999, seed=0):
        self.sigma, self.beta_u, self.seed = sigma, beta_utility, seed

    def optimizer_factory(self, params, ppo_cfg):
        self.gen = getattr(self, "gen", None) or torch.Generator(device=self.trainer.dev)
        self.gen.manual_seed(self.seed * 7 + 19)
        return AdaptiveUPGD(params, lr=ppo_cfg["lr"], weight_decay=ppo_cfg["weight_decay"],
                            beta_utility=self.beta_u, sigma=self.sigma, eps=1e-5, generator=self.gen)

    def state_dict(self):
        return {"gen": self.gen.get_state()}

    def load_state_dict(self, st):
        self.gen.set_state(st["gen"])


class FROG(Method):
    """GNN encoder frozen after regime 1 (first oracle boundary only); the heads keep training
    with their own (tuned) learning rate."""
    name = "FROG"
    uses_boundaries = "first_only"

    def __init__(self, head_lr=3e-4):
        self.head_lr, self.frozen = head_lr, False

    def on_regime_start(self, k, info):
        if k == 1 and not self.frozen:
            freeze_encoder(self.trainer, self.head_lr)
            self.frozen = True

    def state_dict(self):
        return {"frozen": self.frozen}

    def load_state_dict(self, st):
        self.frozen = st["frozen"]
        if self.frozen:
            freeze_encoder(self.trainer, self.head_lr)


class PeriodicRetrain(Method):
    """At each oracle boundary: re-initialize the network and optimizer and train the regime's
    budget on a uniform mixture of every pool seen so far (stores all graphs: unbounded memory)."""
    name = "PeriodicRetrain"
    uses_boundaries = "oracle"

    def __init__(self, seed=0):
        self.seed, self.seen, self.k = seed, [], 0

    def choose_stream(self, pools, weights, info):
        for p in pools:
            if all(p is not q for q in self.seen):
                self.seen.append(p)
        if self.k == 0:
            return pools, weights
        return list(self.seen), None

    @torch.no_grad()
    def on_regime_start(self, k, info):
        self.k = k
        if k == 0:
            return
        new = fresh_policy_like(self.trainer.policy, self.seed * 1000 + 700 + k)
        self.trainer.policy.load_state_dict(new.state_dict())
        self.trainer.set_optimizer()

    def state_dict(self):
        return {"k": self.k, "seen_names": [p.name for p in self.seen]}

    def load_state_dict(self, st):
        self.k = st["k"]
        reg = {p.name: p for p in self.trainer.env.stream.registry}
        self.seen = [reg[n] for n in st["seen_names"]]


# ------------------------------------------------------------------ factory
def make_method(method_id: str, cfg: dict, seed: int, values: dict | None = None, sig_norm=None):
    """Build a method from methods.yaml. `values` sets tuned parameters by their config name
    (e.g. {"bc.lambda0": 1.0}); defaults are the middle grid values until Phase 7 freezes them.
    Returns (method, encoder name, ppo overrides)."""
    mcfg = cfg["methods"]
    ppo, bc, sg = cfg["ppo"]["ppo"], cfg["ppo"]["bc"], cfg["ppo"]["sgbc"]
    if method_id in mcfg["ablations"]:
        ab = mcfg["ablations"][method_id]
        base = dict(mcfg["methods"][ab["base"]])
        base.update({k: v for k, v in ab.items() if k not in ("name", "base", "protocols")})
        spec, name = base, ab["name"]
    else:
        spec = dict(mcfg["methods"][method_id]); name = spec["name"]
    tune = spec.get("tune", {})
    vals = {tune["param"]: tune["grid"][1]} if tune else {}
    tuned = cfg.get("tuned")                      # Phase 7 (configs/frozen/tuned.yaml), once it exists
    if tuned:
        vals.update(tuned[ab["base"] if method_id in mcfg["ablations"] else method_id])
    vals.update(values or {})
    lr = vals.get("ppo.lr", ppo["lr"])
    c = bc["loss_scale_c"] if bc["loss_scale_c"] is not None else 1.0
    bc_kw = dict(lambda0=vals.get("bc.lambda0", 1.0), c=c, buffer=bc["buffer_per_regime"],
                 candidates=bc["candidate_reservoir"], minibatch=bc["minibatch"], seed=seed)
    kind = spec["name"]
    if kind in ("FT-GNN", "FT-MLP"):
        m = FT()
    elif kind == "EWC-online":
        m = EWC(lam=vals["ewc.lambda"], fisher_states=spec["fisher_states"], seed=seed)
    elif kind == "ShrinkPerturb":
        m = ShrinkPerturb(alpha=vals["snp.alpha"], noise_scale=spec["noise_scale"], seed=seed)
    elif kind == "UPGD":
        m = UPGD(sigma=vals["upgd.sigma"], seed=seed)
    elif kind == "FROG":
        m = FROG(head_lr=vals["frog.head_lr"])
    elif kind in ("BC-Oracle", "ER-Coverage"):
        m = BCOracle(select=spec["buffer_select"], **bc_kw)
    elif kind == "BC-Reward":
        m = BCReward(threshold_sigma=vals["detector.threshold_sigma"],
                     calibration_transitions=sg["calibration_transitions"], select="reservoir", **bc_kw)
    elif kind == "PeriodicRetrain":
        m = PeriodicRetrain(seed=seed)
    elif kind in ("SGBC-GNN", "SGBC-MLP"):
        m = SGBC(window=sg["window"], calibration_transitions=sg["calibration_transitions"],
                 tau_quantile=sg["tau_quantile"], consecutive=sg["consecutive"], max_regimes=sg["max_regimes"],
                 descriptor=spec.get("descriptor", sg["descriptor"]), g=vals.get("sgbc.g", sg["g"] or "one"),
                 weighting=spec.get("weighting", "distance_g"), boundaries=spec.get("boundaries", "detected"),
                 sig_mean=None if sig_norm is None else sig_norm["mean"],
                 sig_std=None if sig_norm is None else sig_norm["std"], select="reservoir",
                 cost_desc=spec.get("cost_descriptor", False), cost_norm=sg.get("cost_norm"), **bc_kw)
    elif kind == "LLR-BC-style":
        m = LLRBC(lambda0=vals["bc.lambda0"], c=c, buffer=bc["buffer_per_regime"],
                  end_window=bc["end_of_regime_window"], minibatch=bc["minibatch"], seed=seed)
    elif kind == "FROG+BC":
        m = FrogBC(head_lr=vals.get("frog.head_lr", 3e-4), select="reservoir", **bc_kw)
    else:
        raise ValueError(kind)
    m.name = name
    if method_id in mcfg["ablations"] and spec.get("boundaries") == "oracle":
        m.uses_boundaries = "oracle"
    return m, spec["encoder"], {"lr": lr}
