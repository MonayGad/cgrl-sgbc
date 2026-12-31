"""Behaviour-cloning methods built on the shared machinery of cl/memory.py.

M7  BC-Oracle     oracle boundaries, uniform reservoir buffer, forward KL, constant lambda
M8  ER-Coverage   as M7, buffer chosen by k-center coverage of state embeddings
M9  BC-Reward     as M7, boundaries detected by a two-sided Page-Hinkley test on normalized return
M13 LLR-BC-style  Pei et al. (ICLR 2026) adapted: decision-time distributions buffered only at the
                  end of each regime, one global reservoir, CaEW weights, reverse-KL DsBC
M14 FROG+BC       M6's frozen encoder after regime 1 + M7's BC replay on the heads
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .base import Method
from .memory import BCBank, Reservoir, bc_loss_states, rebuild_obs, sel_to_bits


class BCMethod(Method):
    """Collects a uniform candidate reservoir per (oracle or detected) regime, closes regimes into
    the BC bank with cached snapshot targets, and adds the BC loss to every PPO minibatch."""
    name = "BC"
    kl = "forward"
    weighting = "uniform"

    def __init__(self, lambda0=1.0, c=1.0, buffer=2000, candidates=10000, minibatch=512,
                 select="reservoir", seed=0):
        self.lam0, self.c, self.buffer, self.ncand, self.mb = lambda0, c, buffer, candidates, minibatch
        self.select, self.seed = select, seed
        self.cur = 0
        self.detections: list[int] = []

    def bind(self, trainer):
        super().bind(trainer)
        self.dev = trainer.dev
        self.stream = trainer.env.stream
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(self.seed * 7 + 11)
        self.bank = BCBank(self.stream, self.dev)
        self.res: dict[int, Reservoir] = {0: self._new_res(0)}

    def _new_res(self, key):
        return Reservoir(self.ncand, seed=self.seed * 1000 + key + 1, device=self.dev)

    # ------------------------------------------------------------------ collection
    def on_rollout_step(self, step):
        self.res[self.cur].add(step["gid"], sel_to_bits(step["sel"]), step["t"])

    # ------------------------------------------------------------------ closing a regime
    def choose_states(self, gid, bits):
        k = min(self.buffer, len(gid))
        if self.select == "reservoir":
            idx = torch.randperm(len(gid), generator=self.gen, device=self.dev)[:k]
        elif self.select == "kcenter_embedding":
            idx = self._kcenter(gid, bits, k)
        else:
            raise ValueError(self.select)
        return gid[idx], bits[idx]

    @torch.no_grad()
    def _kcenter(self, gid, bits, k, chunk=1024):
        """Greedy k-center on graph-level embeddings [mean, max] of the current encoder."""
        pol = self.trainer.policy
        embs = []
        for i in range(0, len(gid), chunk):
            x, R, valid, mask = rebuild_obs(self.stream, gid[i:i + chunk], bits[i:i + chunk])
            h = pol.embed(x, R, valid)
            v = valid.unsqueeze(-1)
            mean = (h * v).sum(1) / v.sum(1).clamp(min=1)
            mx = h.masked_fill(~v, -1e9).amax(1)
            embs.append(torch.cat([mean, mx], -1))
        E = torch.cat(embs)
        first = int(torch.randint(len(E), (1,), generator=self.gen, device=self.dev))
        chosen = [first]
        dist = (E - E[first]).norm(dim=-1)
        for _ in range(k - 1):
            j = int(dist.argmax())
            chosen.append(j)
            dist = torch.minimum(dist, (E - E[j]).norm(dim=-1))
        return torch.tensor(chosen, device=self.dev)

    def close(self, key, cutoff=None):
        gid, bits, _, _ = self.res[key].items(before=cutoff)
        if len(gid) == 0:
            return
        gid, bits = self.choose_states(gid, bits)
        self.bank.store(key, self.trainer.policy, gid, bits)

    # ------------------------------------------------------------------ loss
    def bc_weights(self) -> dict[int, float]:
        return {k: self.lam0 for k in self.bank.regimes if k != self.cur}

    def extra_loss(self, mb):
        L = self.bank.loss(self.trainer.policy, self.bc_weights(), self.mb, self.gen, self.kl, self.weighting)
        return None if L is None else self.c * L

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self):
        return {"cur": self.cur, "gen": self.gen.get_state(), "detections": list(self.detections),
                "res": {k: r.state_dict() for k, r in self.res.items()},
                "bank": {k: {kk: vv.clone() for kk, vv in v.items()} for k, v in self.bank.regimes.items()}}

    def load_state_dict(self, st):
        self.cur, self.detections = st["cur"], list(st["detections"])
        self.gen.set_state(st["gen"])
        self.res = {}
        for k, rs in st["res"].items():
            self.res[k] = self._new_res(k)
            self.res[k].load_state_dict(rs)
        self.bank.regimes = {k: {kk: vv.clone().to(self.dev) for kk, vv in v.items()} for k, v in st["bank"].items()}


class BCOracle(BCMethod):
    """M7 (select=reservoir) and M8 (select=kcenter_embedding)."""
    name = "BC-Oracle"
    uses_boundaries = "oracle"

    def on_regime_start(self, k, info):
        if k == 0:
            return
        self.close(self.cur)
        self.cur = k
        self.res[k] = self._new_res(k)


class FrogBC(BCOracle):
    """M14: encoder frozen after regime 1 (head lr from M6) + BC replay on the heads."""
    name = "FROG+BC"

    def __init__(self, head_lr=3e-4, **kw):
        super().__init__(**kw)
        self.head_lr = head_lr
        self.frozen = False

    def on_regime_start(self, k, info):
        super().on_regime_start(k, info)
        if k == 1 and not self.frozen:
            freeze_encoder(self.trainer, self.head_lr)
            self.frozen = True

    def state_dict(self):
        return {**super().state_dict(), "frozen": self.frozen}

    def load_state_dict(self, st):
        super().load_state_dict(st)
        self.frozen = st["frozen"]
        if self.frozen:
            freeze_encoder(self.trainer, self.head_lr)


def freeze_encoder(trainer, head_lr):
    for p in trainer.policy.encoder.parameters():
        p.requires_grad_(False)
        p.grad = None          # stale pre-freeze gradients must not reach gradient clipping
    heads = [p for n, p in trainer.policy.named_parameters() if not n.startswith("encoder.")]
    trainer.set_optimizer(heads, lr=head_lr)


class PageHinkley:
    """Two-sided Page-Hinkley test on a scalar stream (one value per PPO update).

    sigma is estimated during calibration from first differences, std(diff(x)) / sqrt(2), which is
    insensitive to the learning trend; alarm threshold lambda = k sigma (k tuned: 2, 3, 4).
    Drift tolerance delta = 1.0 sigma, fixed before any experiment (2026-12-17) by the same
    false-alarm standard SGBC must meet (<= 1 alarm per 10^6 transitions on a stationary stream)
    at the grid's middle threshold k = 3: in simulation delta = 0.5 sigma gave 3.0 alarms per 10^6,
    delta = 1.0 sigma gave 0.63, and a 20% drop in normalized return was still detected at once.
    Returns the estimated change point (index of the extreme of the cumulative sum) on alarm."""

    def __init__(self, k_sigma: float, drift_sigma: float = 1.0):
        self.k, self.drift = k_sigma, drift_sigma
        self.sigma = None
        self.reset()

    def reset(self):
        self.n, self.mean = 0, 0.0
        self.up = self.up_min = 0.0
        self.dn = self.dn_max = 0.0
        self.up_arg = self.dn_arg = 0
        self.idx: list = []

    def calibrate(self, xs):
        xs = np.asarray(xs, float)
        self.sigma = float(np.std(np.diff(xs)) / math.sqrt(2)) if len(xs) > 2 else float(np.std(xs))
        self.sigma = max(self.sigma, 1e-6)

    def update(self, x: float, tag):
        """Feed one value; returns the tag of the estimated change point if an alarm fires."""
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.idx.append(tag)
        d = self.drift * self.sigma
        self.up += x - self.mean - d            # detects an increase
        self.dn += x - self.mean + d            # detects a decrease
        if self.up < self.up_min:
            self.up_min, self.up_arg = self.up, self.n
        if self.dn > self.dn_max:
            self.dn_max, self.dn_arg = self.dn, self.n
        lam = self.k * self.sigma
        if self.up - self.up_min > lam:
            return self.idx[min(self.up_arg, self.n - 1)]
        if self.dn_max - self.dn > lam:
            return self.idx[min(self.dn_arg, self.n - 1)]
        return None


class BCReward(BCMethod):
    """M9: like M7, but regimes are closed when a Page-Hinkley test on the normalized episode
    return (-cover size / n, averaged per PPO update) fires. No recurrence detection."""
    name = "BC-Reward"
    uses_boundaries = "detected_reward"

    def __init__(self, threshold_sigma=3.0, calibration_transitions=100_000, **kw):
        super().__init__(**kw)
        self.ph = PageHinkley(threshold_sigma)
        self.cal_t = calibration_transitions
        self.cal_xs: list[float] = []
        self.next_key = 1

    def bind(self, trainer):
        super().bind(trainer)
        self.acc = torch.zeros(2, device=self.dev)

    def on_episode_end(self, done, graph_ids, lengths, transitions):
        n = self.stream._gather(graph_ids, "n").float()
        self.acc += torch.stack([(done * (-lengths.float() / n.clamp(min=1))).sum(), done.sum().float()])

    def on_update_end(self, stats):
        s, c = self.acc.tolist()                     # one host sync per update
        self.acc.zero_()
        t_now = self.trainer.transitions
        t_start = t_now - self.trainer.T * self.trainer.env.B
        if c == 0:
            return
        x = s / c
        stats["norm_return"] = x
        if self.ph.sigma is None:
            self.cal_xs.append(x)
            if t_now >= self.cal_t:
                self.ph.calibrate(self.cal_xs)
            return
        cp = self.ph.update(x, t_start)
        if cp is not None:
            self.detections.append(t_now)
            self.close(self.cur, cutoff=cp)
            self.cur = self.next_key
            self.next_key += 1
            self.res[self.cur] = self._new_res(self.cur)
            self.ph.reset()

    def state_dict(self):
        ph = {k: getattr(self.ph, k) for k in ("sigma", "n", "mean", "up", "up_min", "dn", "dn_max", "up_arg", "dn_arg")}
        ph["idx"] = list(self.ph.idx)
        return {**super().state_dict(), "ph": ph, "cal_xs": list(self.cal_xs), "next_key": self.next_key,
                "acc": self.acc.clone()}

    def load_state_dict(self, st):
        super().load_state_dict(st)
        for k, v in st["ph"].items():
            setattr(self.ph, k, v)
        self.cal_xs, self.next_key, self.acc = list(st["cal_xs"]), st["next_key"], st["acc"].clone().to(self.dev)


class LLRBC(Method):
    """M13, LLR-BC adapted from Pei et al. (ICLR 2026), Sec. 3, to PPO + GIN on MVC.

    * Buffer: only the last `end_window` transitions of each (oracle) regime, the counterpart of
      "the final epoch of each task"; each experience is (state, decision-time action distribution
      P). One global reservoir over all regimes (the paper's unscaled default), with capacity
      buffer x number of regimes, i.e. the same total memory every other BC method has at the end.
    * Loss (Eq. 1-2): L = L_PPO + c * lambda0 * sum_e w_bar(e) KL(pi_theta || P) over legal actions,
      with CaEW weights w(e) = 1 - var(P) / var_max(|P|), normalized over the sampled minibatch.
    * Minibatch of 512 buffered states per PPO minibatch, like every BC method.
    """
    name = "LLR-BC-style"
    uses_boundaries = "oracle"

    def __init__(self, lambda0=1.0, c=1.0, buffer=2000, end_window=50_000, minibatch=512, seed=0):
        self.lam0, self.c, self.buffer, self.window, self.mb, self.seed = lambda0, c, buffer, end_window, minibatch, seed
        self.res = None
        self.window_start = math.inf

    def bind(self, trainer):
        super().bind(trainer)
        self.dev = trainer.dev
        self.stream = trainer.env.stream
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(self.seed * 7 + 13)

    def on_regime_start(self, k, info):
        if self.res is None:
            self.res = Reservoir(self.buffer * info["n_regimes"], seed=self.seed * 1000 + 999, device=self.dev,
                                 extra_shape=(self.trainer.env.N,))
        end = info["transitions"] + info["updates"] * self.trainer.T * self.trainer.env.B
        self.window_start = end - self.window

    def on_rollout_step(self, step):
        if self.res is not None and step["t"] >= self.window_start:
            probs = torch.softmax(step["logits"], -1)
            self.res.add(step["gid"], sel_to_bits(step["sel"]), step["t"], extra=probs)

    def extra_loss(self, mb):
        if self.res is None:
            return None
        gid, bits, _, P = self.res.items()
        if len(gid) == 0:
            return None
        pick = torch.randint(len(gid), (self.mb,), generator=self.gen, device=self.dev)
        w = torch.full((self.mb,), self.lam0, device=self.dev)
        L = bc_loss_states(self.trainer.policy, self.stream, gid[pick], bits[pick], P[pick], w,
                           kl="reverse", weighting="confidence")
        return self.c * L

    def state_dict(self):
        return {"res": None if self.res is None else self.res.state_dict(), "window_start": self.window_start,
                "gen": self.gen.get_state(), "cap": None if self.res is None else self.res.cap}

    def load_state_dict(self, st):
        self.window_start = st["window_start"]
        self.gen.set_state(st["gen"])
        if st["res"] is not None:
            self.res = Reservoir(st["cap"], seed=0, device=self.dev, extra_shape=(self.trainer.env.N,))
            self.res.load_state_dict(st["res"])
