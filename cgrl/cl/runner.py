"""Runs one method through one protocol: schedule, boundaries, evaluation, checkpoints.

Budget: every regime lasts exactly U = round(budget / (rollout_len * n_envs)) PPO updates, for
every method (61 updates = 499,712 transitions at the default 500k, 512 envs, 16 steps).
P3 lasts round(5 * budget / (rollout_len * n_envs)) updates in total.

Boundary information: only methods with uses_boundaries in {oracle, first_only} receive
on_regime_start (first_only: only for regimes 0 and 1). In P3 those boundaries are the anchor
times (every total/4), a best case for them. Methods with detected boundaries never see them.

P3 schedule: segment s (s = 0..3) covers [s U/4, (s+1) U/4). Inside it the drift level
l = min(12, floor(13 * frac)) goes 0..12 in 13 equal steps, alpha = l / 12; level 0 is the pure
anchor s and level 12 the pure anchor s+1, so there are 1 + 4 x 12 = 49 distinct distributions.
Mixture segments draw from anchor s+1 with probability alpha; parametric segments (WS <-> ER)
use the WS pool with beta interpolated linearly (start + (end - start) * alpha) for levels 1..11,
and the pure next anchor at level 12 (so WS -> ER ends on ER itself, symmetric with ER -> WS).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..env.mvc_batched import BatchedMVCEnv
from ..env.streams import GraphStream
from ..models.policy import ActorCritic
from ..rl.evaluate import evaluate_pool
from ..rl.ppo import PPOTrainer


@dataclass
class Step:
    regime: int          # index of the (oracle) regime / P3 segment this update belongs to
    label: str           # name of the regime (abrupt) or of the segment's start anchor (P3)
    pools: tuple         # names of the training pools
    weights: tuple | None
    boundary: bool       # first update of an oracle regime
    true_change: bool    # the distribution really changes here (abrupt protocols only)


def updates_per_regime(budget: int, rollout_len: int, n_envs: int) -> int:
    return max(1, round(budget / (rollout_len * n_envs)))


def ws_drift_name(beta: float, ws_anchor_beta: float = 0.1) -> str:
    return "WS" if abs(beta - ws_anchor_beta) < 1e-9 else f"WSdrift_b{beta:.4f}"


def build_schedule(protocol: str, order: int, cfg: dict, U: int) -> list[Step]:
    pc = cfg["protocols"][protocol]
    if "base" in pc:                         # C1: the base protocol's orders, regimes renamed
        base = cfg["protocols"][pc["base"]]
        pc = dict(base, orders=[[pc["map"][x] for x in o] for o in base["orders"]])
    if pc["type"] == "mixture":              # joint multi-task reference (Amendment 8, item 3)
        names = tuple(pc["regimes"])
        return [Step(0, "joint", names, None, u == 0, False) for u in range(U * int(pc["segments"]))]
    if pc["type"] == "abrupt":
        o = pc["orders"][order]
        seq = [o[x] for x in pc["pattern"]] if "pattern" in pc else list(o)
        out = []
        for i, name in enumerate(seq):
            for u in range(U):
                out.append(Step(i, name, (name,), None, u == 0, u == 0 and i > 0))
        return out
    # P3 drift
    anchors = pc["orders"][order]
    K = pc["points_per_segment"]
    total = round(len(anchors) * U)
    para = {(p["from"], p["to"]): p for p in pc["parametric_segments"]}
    out, prev_seg = [], -1
    for u in range(total):
        s = min(len(anchors) - 2, int(u * (len(anchors) - 1) // total))
        seg_len = total / (len(anchors) - 1)
        frac = (u - s * seg_len) / seg_len
        level = min(K, int(math.floor((K + 1) * frac)))
        a = level / K
        frm, to = anchors[s], anchors[s + 1]
        if (frm, to) in para:
            p = para[(frm, to)]
            if level == 0:
                pools, w = (frm,), None
            elif level == K:                 # every segment ends exactly at its next anchor
                pools, w = (to,), None
            else:
                beta = round(p["start"] + (p["end"] - p["start"]) * a, 6)
                pools, w = (ws_drift_name(beta),), None
        else:
            pools, w = ((frm,), None) if level == 0 else (((to,), None) if level == K else ((frm, to), (1 - a, a)))
        out.append(Step(s, frm, pools, w, s != prev_seg, False))
        prev_seg = s
    return out


class ProtocolRun:
    """One run. `train_pool(name)` and `eval_pools` (dict name -> GraphPool with opt) are given by
    the caller, so tests can use small pools and Kaggle the frozen cgrl-pools dataset."""

    def __init__(self, method, encoder: str, protocol: str, order: int, cfg: dict, seed: int,
                 train_pool, eval_pools: dict, device="cpu", n_envs=None, rollout_len=None,
                 budget=None, ppo_overrides=None, eval_every=None, dense_every=None, dense_window=None):
        self.cfg, self.protocol, self.order, self.seed = cfg, protocol, order, seed
        self.dev = torch.device(device)
        ppo = dict(cfg["ppo"]["ppo"]); ppo.update(ppo_overrides or {})
        if rollout_len:
            ppo["rollout_len"] = rollout_len
        B = n_envs or cfg["ppo"]["env"]["n_envs"]
        self.U = updates_per_regime(budget or cfg["ppo"]["budget_per_regime"], ppo["rollout_len"], B)
        self.schedule = build_schedule(protocol, order, cfg, self.U)
        self.n_regimes = self.schedule[-1].regime + 1
        self.train_pool = train_pool
        ev = cfg["ppo"]["evaluation"]
        self.eval_every = eval_every or ev["every"]
        self.dense_every = dense_every or ev["dense_after_change"]["every"]
        self.dense_window = dense_window or ev["dense_after_change"]["window"]
        self.eval_pools = eval_pools
        first = self.schedule[0]
        costs = train_pool(first.pools[0]).w is not None          # C1 track (Amendment 3)
        torch.manual_seed(seed)
        m = cfg["ppo"]["model"]
        self.policy = ActorCritic(encoder, m["hidden"], m["layers"], costs=costs).to(self.dev)
        stream = GraphStream([train_pool(n) for n in first.pools], seed=seed, weights=first.weights, device=self.dev)
        env = BatchedMVCEnv(B, stream.n_max, self.dev, stream)
        self.method = method
        self.trainer = PPOTrainer(self.policy, env, ppo, method, seed=seed, device=self.dev)
        self.u = 0
        self.per_regime_transitions = [0] * self.n_regimes
        self.evals: list[dict] = []
        self.rows: dict[int, dict] = {}
        self.ckpts: dict[int, dict] = {}         # policy weights at the end of every regime (Phase 9)
        self.change_times: list[int] = []
        self.train_log: list[dict] = []
        self._next_eval = 0
        self._dense_until = -1
        self._next_dense = None
        self._cur_key = None

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, tag, per_graph=False):
        out = {name: evaluate_pool(self.policy, pool, self.dev) for name, pool in self.eval_pools.items()}
        rec = {"transitions": self.trainer.transitions, "update": self.u, "tag": tag,
               "p": {name: o["p"] for name, o in out.items()}}
        if per_graph:                       # end of each regime: per-graph p for paired bootstrap CIs
            rec["p_graphs"] = {name: [round(float(x), 6) for x in o["p_graphs"]] for name, o in out.items()}
        self.evals.append(rec)
        return rec

    def _maybe_eval(self, step: Step):
        t = self.trainer.transitions
        if t >= self._next_eval:
            self.evaluate("periodic")
            while self._next_eval <= t:
                self._next_eval += self.eval_every
        elif self._next_dense is not None and t <= self._dense_until and t >= self._next_dense:
            self.evaluate("dense")
        if self._next_dense is not None:
            while self._next_dense <= t:
                self._next_dense += self.dense_every
            if self._next_dense > self._dense_until:
                self._next_dense = None

    # ------------------------------------------------------------------ main loop
    def run(self, until_update: int | None = None, callback=None):
        end = len(self.schedule) if until_update is None else min(until_update, len(self.schedule))
        if self.u == 0 and not self.evals:
            self.evaluate("start")
            self._next_eval = self.eval_every
        while self.u < end:
            st = self.schedule[self.u]
            info = {"name": st.label, "updates": self._regime_len(st.regime), "n_regimes": self.n_regimes,
                    "transitions": self.trainer.transitions}
            if st.boundary:
                b = self.method.uses_boundaries
                if b == "oracle" or (b == "first_only" and st.regime <= 1):
                    self.method.on_regime_start(st.regime, info)
            if st.true_change:
                self.change_times.append(self.trainer.transitions)
                self._dense_until = self.trainer.transitions + self.dense_window
                self._next_dense = self.trainer.transitions + self.dense_every
            pools = [self.train_pool(n) for n in st.pools]
            pools, w = self.method.choose_stream(pools, st.weights, info)
            key = (tuple(id(p) for p in pools), None if w is None else tuple(w))
            if key != self._cur_key:
                self.trainer.env.stream.set_pools(pools, w)
                self._cur_key = key
            self.trainer.train_updates(1, self._log_update if callback is None else callback)
            self.per_regime_transitions[st.regime] += self.trainer.T * self.trainer.env.B
            self.u += 1
            last_of_regime = self.u == len(self.schedule) or self.schedule[self.u].regime != st.regime
            if last_of_regime:
                self.rows[st.regime] = self.evaluate(f"end_regime_{st.regime}", per_graph=True)
                self.ckpts[st.regime] = {k: v.detach().to("cpu", copy=True) for k, v in self.policy.state_dict().items()}
                if self._next_eval <= self.trainer.transitions:
                    self._next_eval = self.trainer.transitions + self.eval_every
            else:
                self._maybe_eval(st)
        return self

    def _log_update(self, trainer, stats):
        keep = ("pg", "vf", "ent", "extra", "kl", "mean_episode_len", "transitions")
        self.train_log.append({k: stats[k] for k in keep if k in stats})

    def _regime_len(self, r):
        return sum(1 for s in self.schedule if s.regime == r)

    # ------------------------------------------------------------------ results
    def p_matrix(self, columns: list[str]):
        """rows = end of each regime/segment, columns = evaluation regimes."""
        return [[self.rows[i]["p"][c] for c in columns] for i in sorted(self.rows)]

    def result(self) -> dict:
        return {"protocol": self.protocol, "order": self.order, "seed": self.seed, "method": self.method.name,
                "updates_per_regime": self.U, "per_regime_transitions": self.per_regime_transitions,
                "transitions": self.trainer.transitions, "evals": self.evals,
                "rows": {k: v["p"] for k, v in self.rows.items()},
                "sequence": [self.schedule[i * 1].label for i in range(0, len(self.schedule), self.U)][: self.n_regimes],
                "change_times": self.change_times, "train_log": self.train_log,
                "row_graphs": {k: v.get("p_graphs") for k, v in self.rows.items()},
                "detections": list(getattr(self.method, "detections", []))}

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self):
        return {"trainer": self.trainer.state_dict(), "u": self.u, "evals": list(self.evals),
                "rows": dict(self.rows), "per_regime_transitions": list(self.per_regime_transitions),
                "change_times": list(self.change_times), "next_eval": self._next_eval,
                "train_log": list(self.train_log),
                "dense_until": self._dense_until, "next_dense": self._next_dense,
                "cpu_rng": torch.get_rng_state()}

    def load_state_dict(self, st):
        # restore the stream's pools as they were at the checkpoint before loading tensors
        st_steps = self.schedule[max(0, st["u"] - 1)]
        pools = [self.train_pool(n) for n in st_steps.pools]
        for p in pools:
            self.trainer.env.stream.register(p)
        self.trainer.load_state_dict(st["trainer"])
        self._cur_key = None
        self.u, self.evals, self.rows = st["u"], list(st["evals"]), dict(st["rows"])
        self.per_regime_transitions, self.change_times = list(st["per_regime_transitions"]), list(st["change_times"])
        self.train_log = list(st.get("train_log", []))
        self._next_eval, self._dense_until, self._next_dense = st["next_eval"], st["dense_until"], st["next_dense"]
        torch.set_rng_state(st["cpu_rng"])
