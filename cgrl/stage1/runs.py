"""Stage 1 runs (plan Phase 5; pre-registration Amendment 5).

expert   scratch FT on one regime for exactly U updates (= one regime of Stage 2). Saves the whole run
         state at the end (policy, AdamW moments, RNG, env, stream) plus, recorded during the regime:
           * a uniform reservoir of 10,000 states with their decision-time action probabilities
             (BC methods draw their 2,000-state buffer from it; ER-Coverage its k-center set);
           * every state of the last ceil(50,000 / n_envs) rollout steps, with probabilities (M13);
           * the normalized episode return of every PPO update (M9's Page-Hinkley statistics).
         P4 references are experts on a P4 regime.
pair     loads the expert of A (same encoder and seed) exactly as a checkpoint at the end of regime 1,
         evaluates A and B (p_A before, zero-shot p_B), trains U updates on B (trainable: FT; frozen:
         encoder frozen at the boundary, heads trained with the base learning rate) and evaluates
         again. p_B's learning curve is the run's evaluation log.

Each run is one regime ("S1" protocol injected into a copy of the config), so every Stage 1 run
uses exactly the budget, evaluation schedule and PPO code of Stage 2.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..cl.base import Method
from ..cl.bc_methods import freeze_encoder
from ..cl.memory import Reservoir, sel_to_bits
from ..cl.runner import ProtocolRun
from ..config import load_configs

RESERVOIR = 10_000
LAST_WINDOW = 50_000


class FrozenAfterA(Method):
    """Stage 1 'frozen after A': encoder frozen at the start of B, heads trained at the base lr."""
    name = "FT-frozen"
    uses_boundaries = "first_only"

    def __init__(self, lr):
        self.lr, self.frozen = lr, False

    def on_regime_start(self, k, info):
        if k == 1 and not self.frozen:
            freeze_encoder(self.trainer, self.lr)
            self.frozen = True

    def state_dict(self):
        return {"frozen": self.frozen}

    def load_state_dict(self, st):
        self.frozen = st.get("frozen", False)
        if self.frozen:
            freeze_encoder(self.trainer, self.lr)


class ExpertRecorder(Method):
    """Plain fine-tuning (FT) that also records what Stage 2 needs to reuse the expert."""
    name = "FT"

    def __init__(self, seed):
        self.seed = seed

    def bind(self, trainer):
        super().bind(trainer)
        dev, B, N = trainer.dev, trainer.env.B, trainer.env.N
        self.stream = trainer.env.stream
        self.res = Reservoir(RESERVOIR, seed=self.seed * 1000 + 501, device=dev, extra_shape=(N,))
        self.K = math.ceil(LAST_WINDOW / B)                       # rollout steps kept
        self.last_gid = torch.zeros(self.K, B, dtype=torch.long, device=dev)
        self.last_bits = torch.zeros(self.K, B, dtype=torch.long, device=dev)
        self.last_stamp = torch.full((self.K, B), -1, dtype=torch.long, device=dev)
        self.last_probs = torch.zeros(self.K, B, N, dtype=torch.float16, device=dev)
        self.steps = 0
        self.acc = torch.zeros(2, device=dev)
        self.returns: list[float] = []

    def on_rollout_step(self, step):
        bits = sel_to_bits(step["sel"])
        probs = torch.softmax(step["logits"].float(), -1)
        self.res.add(step["gid"], bits, step["t"], extra=probs)
        i = self.steps % self.K
        self.last_gid[i], self.last_bits[i] = step["gid"], bits
        self.last_stamp[i] = step["t"]
        self.last_probs[i] = probs.to(torch.float16)
        self.steps += 1

    def on_episode_end(self, done, graph_ids, lengths, transitions):
        n = self.stream._gather(graph_ids, "n").float()
        self.acc += torch.stack([(done * (-lengths.float() / n.clamp(min=1))).sum(), done.sum().float()])

    def on_update_end(self, stats):
        s, c = self.acc.tolist()
        self.acc.zero_()
        self.returns.append(s / c if c else float("nan"))

    def artifact(self):
        order = [(self.steps + j) % self.K for j in range(self.K)]       # oldest first
        keep = self.last_stamp[order].flatten() >= 0
        gid, bits, stamp, probs = self.res.items()
        return {"reservoir": {"gid": gid, "bits": bits, "stamp": stamp, "probs": probs},
                "last_window": {"gid": self.last_gid[order].flatten()[keep],
                                "bits": self.last_bits[order].flatten()[keep],
                                "stamp": self.last_stamp[order].flatten()[keep],
                                "probs": self.last_probs[order].flatten(0, 1)[keep]},
                "returns": list(self.returns)}

    def state_dict(self):
        return {}                     # the artifact is saved separately; pairs load a fresh method


def s1_cfg(seq):
    cfg = copy.deepcopy(load_configs())
    cfg["protocols"]["S1"] = {"type": "abrupt", "orders": [list(seq)]}
    return cfg


def _pools(job, dev):
    from ..pilot.jobs import Pools
    key = (tuple(job["roots"]), str(dev))
    cache = _pools.__dict__.setdefault("cache", {})
    if key not in cache:
        cache.clear()
        cache[key] = Pools(job["roots"], dev)
    P = cache[key]
    if len(P.cache) > 8:                                  # bound GPU memory in a long-lived worker
        P.cache.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return P


def p_greedy(pool):
    return float((pool.opt.float() / pool.greedy.float()).mean())


def _finite(policy):
    return bool(all(torch.isfinite(p).all() for p in policy.parameters()))


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def expert(job, dev):
    """job: regime, encoder, seed, roots, artifact (path), [n_envs, rollout_len, budget] (tests only)."""
    t0 = time.time()
    P = _pools(job, dev)
    A = job["regime"]
    cfg = s1_cfg([A])
    rec = ExpertRecorder(job["seed"])
    ev = P(A, "eval", limit=job.get("eval_limit"))
    TP = lambda n: P(n, limit=job.get("limit"))              # limit: CPU tests only
    run = ProtocolRun(rec, job["encoder"], "S1", 0, cfg, job["seed"], TP, {A: ev}, device=dev,
                      n_envs=job.get("n_envs"), rollout_len=job.get("rollout_len"), budget=job.get("budget"))
    run.run(); _sync(dev)
    p = run.rows[0]["p"][A]
    art = {"run": run.state_dict(), **rec.artifact(),
           "meta": {k: job[k] for k in ("regime", "encoder", "seed")} | {"U": run.U, "p_final": p,
                                                                       "torch": torch.__version__}}
    path = Path(job["artifact"]); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(art, tmp); tmp.replace(path)
    pg = p_greedy(ev)
    return {"regime": A, "encoder": job["encoder"], "seed": job["seed"], "p": p, "p_greedy": pg,
            "reaches_greedy_minus_0.05": p >= pg - 0.05, "p_graphs": run.rows[0]["p_graphs"][A],
            "evals": run.evals, "train_log": run.train_log, "returns": rec.returns,
            "transitions": run.trainer.transitions, "U": run.U, "finite": _finite(run.policy),
            "reservoir_states": len(rec.res), "last_window_states": int(art["last_window"]["gid"].numel()),
            "seconds": time.time() - t0, "torch": torch.__version__}


def _map_to(dev):
    """torch.load map_location: a tensor saved on a GPU goes to `dev`'s GPU, a tensor saved on the
    CPU stays on the CPU (RNG states, AdamW's step counters, stream weights), exactly as an
    in-memory resume sees them. Every worker sees its GPU as cuda:0 (CUDA_VISIBLE_DEVICES).
    Bug fixed (N03-pilot v1): map_location=dev also moved CPU RNG states to the GPU."""
    def f(storage, loc):
        if loc.startswith("cuda") and dev.type == "cuda":
            return storage.cuda(dev.index if dev.index is not None else torch.cuda.current_device())
        return storage                                       # deserialized on the CPU
    return f


def load_artifact(path, dev):
    return torch.load(path, map_location=_map_to(torch.device(dev)), weights_only=False)


def pair(job, dev):
    """job: A, B, encoder, frozen, seed, roots, expert_artifact, [n_envs, rollout_len, budget]."""
    t0 = time.time()
    P = _pools(job, dev)
    A, B = job["A"], job["B"]
    cfg = s1_cfg([A, B])
    m = FrozenAfterA(cfg["ppo"]["ppo"]["lr"]) if job["frozen"] else Method()
    evs = {A: P(A, "eval", limit=job.get("eval_limit")), B: P(B, "eval", limit=job.get("eval_limit"))}
    TP = lambda n: P(n, limit=job.get("limit"))
    run = ProtocolRun(m, job["encoder"], "S1", 0, cfg, job["seed"], TP, evs, device=dev,
                      n_envs=job.get("n_envs"), rollout_len=job.get("rollout_len"), budget=job.get("budget"))
    art = load_artifact(job["expert_artifact"], dev)
    meta = art["meta"]
    assert (meta["regime"], meta["encoder"], meta["seed"]) == (A, job["encoder"], job["seed"]), meta
    st = art["run"]
    st["trainer"]["method"] = m.state_dict()                   # the expert's recorder is not carried over
    run.load_state_dict(st)
    assert run.u == run.U, (run.u, run.U)
    run.per_regime_transitions += [0] * (run.n_regimes - len(run.per_regime_transitions))   # expert had 1 regime
    start = run.evaluate("pair_start", per_graph=True)
    run.run(); _sync(dev)
    end = run.rows[1]
    k0 = next(i for i, e in enumerate(run.evals) if e is start)          # evaluations of this pair only
    curve = [(e["transitions"], e["p"][B]) for e in run.evals[k0:]]
    return {"A": A, "B": B, "encoder": job["encoder"], "frozen": job["frozen"], "seed": job["seed"],
            "p_A_expert": meta["p_final"], "p_A_before": start["p"][A], "p_A_after": end["p"][A],
            "start_minus_expert": start["p"][A] - meta["p_final"],     # 0: the pair starts from the expert
            "forgetting": start["p"][A] - end["p"][A],
            "p_B_zero_shot": start["p"][B], "p_B_final": end["p"][B], "p_B_greedy": p_greedy(evs[B]),
            "p_A_graphs_before": start["p_graphs"][A], "p_A_graphs_after": end["p_graphs"][A],
            "p_B_graphs_zero_shot": start["p_graphs"][B], "p_B_graphs_final": end["p_graphs"][B],
            "p_B_curve": curve, "train_log": run.train_log[run.U:],
            "transitions_B": run.trainer.transitions - start["transitions"], "U": run.U,
            "finite": _finite(run.policy), "seconds": time.time() - t0, "torch": torch.__version__}


KINDS = {"s1_expert": expert, "s1_pair": pair}
