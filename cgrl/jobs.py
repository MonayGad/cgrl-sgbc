"""Enumerate every RL training run of the project from the configs.

This is the single source of truth for experiment counts and transition budgets
(plan, Section 0.4). Later phases use the same job list for the Kaggle queue.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Any


@dataclass(frozen=True)
class Job:
    block: str                 # stage1_* | tuning | stage2 | stage2_c1 | stage2_l1 | ablation | ablation_c1 | joint | sup
    method: str
    protocol: str | None
    order: int | None
    seed: int
    transitions: int
    extra: tuple = field(default_factory=tuple)

    @property
    def id(self) -> str:
        parts = [self.block, self.method, self.protocol or "-", str(self.order), f"s{self.seed}", *map(str, self.extra)]
        return "__".join(parts)


def _segments(protocol: str, prot: dict) -> int:
    if protocol == "P2":
        return len(prot["P2"]["pattern"])
    if protocol == "P3":
        return len(prot["P3"]["orders"][0])   # 5 anchors -> 5 x budget in total
    return len(prot[protocol]["orders"][0])


def enumerate_jobs(cfg: dict[str, Any]) -> list[Job]:
    fam, prot, ppo, meth = cfg["families"], cfg["protocols"], cfg["ppo"], cfg["methods"]
    B = ppo["budget_per_regime"]
    seeds = prot["seeds"]
    encoders = ("gin_dense", "mlp_node")
    jobs: list[Job] = []

    # ---- Stage 1 experts: main families + size base
    for r in list(fam["main"]) + list(fam["size_base"]):
        for enc in encoders:
            for s in seeds:
                jobs.append(Job("stage1_expert", enc, None, None, s, B, (r,)))
    # ---- Stage 1 P4 references
    for r in fam["p4"]:
        for enc in encoders:
            for s in seeds:
                jobs.append(Job("stage1_p4ref", enc, None, None, s, B, (r,)))
    # ---- Stage 1 pairs: all ordered cross-family pairs + graded pairs
    pairs = list(permutations(fam["main"], 2))
    for g in fam["graded"].values():
        pairs += [(g["base"], v) for v in g["variants"]]
    for a, b in pairs:
        for c in meth["stage1"]["conditions"]:
            tag = f"{c['encoder']}{'-frozen' if c['frozen_after_A'] else ''}"
            for s in seeds:
                jobs.append(Job("stage1_pair", tag, None, None, s, B, (a, b)))

    # ---- Tuning (held-out sequence, no checkpoint reuse)
    t_segments = len(prot["TUNING"]["orders"][0])
    for mid, m in meth["methods"].items():
        for v in m["tune"]["grid"]:
            for s in prot["tuning_seeds"]:
                jobs.append(Job("tuning", mid, "TUNING", 0, s, t_segments * B, (m["tune"]["param"], v)))

    # ---- Stage 2 main. Amendment 8: no regime-1 reuse, every run trains all its regimes.
    for p in ("P1", "P2", "P3", "P4"):
        n_seg = _segments(p, prot)
        for mid in meth["methods"]:
            for o in range(len(prot[p]["orders"])):
                for s in seeds:
                    jobs.append(Job("stage2", mid, p, o, s, n_seg * B))

    # ---- Amendment 7: exploratory M11-L1 (SGBC, lambda0 = 1) on P1, P3 and C1
    for p in ("P1", "P3", "C1"):
        base = prot[p]["base"] if "base" in prot[p] else p
        n_seg = _segments(base, prot)
        for o in range(len(prot[base]["orders"])):
            for s in seeds:
                jobs.append(Job("stage2_l1", "M11-L1", p, o, s, n_seg * B))

    # ---- Track C1 (Amendment 3): every method, the 3 P1 orders mapped to C1, every seed. Regime 1
    #      has costs, so no unit-cost Stage 1 checkpoint is reused: 5 x budget per run.
    #      Runs only if N02 run 4 forgets.
    c1_orders = len(prot[prot["C1"]["base"]]["orders"])
    c1_seg = len(prot[prot["C1"]["base"]]["orders"][0])
    for mid in meth["methods"]:
        for o in range(c1_orders):
            for s in seeds:
                jobs.append(Job("stage2_c1", mid, "C1", o, s, c1_seg * B))

    # ---- Ablations (inherit M11's reuse rule); A5 runs on C1 only (Amendment 4)
    for aid in (k for k in meth["ablations"] if k != "protocols"):
        for p in meth["ablations"][aid].get("protocols", meth["ablations"]["protocols"]):
            if p == "C1":
                for o in range(c1_orders):
                    for s in seeds:
                        jobs.append(Job("ablation_c1", aid, "C1", o, s, c1_seg * B))
                continue
            n_seg = _segments(p, prot)
            for o in range(len(prot[p]["orders"])):
                for s in seeds:
                    jobs.append(Job("ablation", aid, p, o, s, n_seg * B))

    # ---- Joint multi-task references (one per protocol, order-independent)
    for p in meth["references"]["joint"]["protocols"]:
        for s in seeds:
            jobs.append(Job("joint", "Joint", p, None, s, _segments(p, prot) * B))

    # ---- Amendment 8: supervised GNN reference on P1 and P4 (no RL transitions)
    for p in ("P1", "P4"):
        for s in seeds:
            for o in range(len(prot[p]["orders"])):
                jobs.append(Job("sup", "SupGNN-seq", p, o, s, 0))
            jobs.append(Job("sup", "SupGNN-joint", p, None, s, 0))

    ids = [j.id for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    return jobs


def summarize(jobs: list[Job]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for j in jobs:
        n, t = out.get(j.block, (0, 0))
        out[j.block] = (n + 1, t + j.transitions)
    return out


if __name__ == "__main__":
    from .config import load_configs

    jobs = enumerate_jobs(load_configs())
    tot_n = tot_t = 0
    for block, (n, t) in summarize(jobs).items():
        print(f"{block:15s} runs={n:5d} transitions={t / 1e6:9.1f}M")
        tot_n += n
        tot_t += t
    print(f"{'TOTAL':15s} runs={tot_n:5d} transitions={tot_t / 1e9:9.3f}B")
