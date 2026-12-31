"""Phase 8 job list, blocks and shards (PREREGISTRATION Amendments 6-8).

Jobs are exactly the Phase 8 jobs of cgrl.jobs.enumerate_jobs: stage2, stage2_c1, stage2_l1,
ablation, ablation_c1, joint and sup. Block 1 (Amendments 6 and 7): M1, M7, M9, M11, M13 and
M11-L1 on P1, P3 and C1. Block 2: everything else.

Shards (Amendment 8, item 7; 6 shards since Amendment 9): jobs sorted by block, then id; each block dealt greedily to the
shard with the smallest total cost so far (cost = measured seconds of the job's kind), so every
account runs its block-1 share first and the shards end at about the same time.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..jobs import Job, enumerate_jobs

PHASE8 = ("stage2", "stage2_c1", "stage2_l1", "ablation", "ablation_c1", "joint", "sup")
BLOCK1_METHODS = {"M1", "M7", "M9", "M11", "M13", "M11-L1"}
BLOCK1_PROTOCOLS = {"P1", "P3", "C1"}


def block(j: Job) -> int:
    return 1 if (j.method in BLOCK1_METHODS and j.protocol in BLOCK1_PROTOCOLS
                 and j.block in ("stage2", "stage2_c1", "stage2_l1")) else 2


def job_dict(j: Job, out: Path, roots) -> dict:
    base = {"id": j.id, "block": j.block, "phase8_block": block(j), "seed": j.seed, "protocol": j.protocol,
            "roots": [str(r) for r in roots], "ckpt": str(Path(out) / "ckpts" / f"{j.id}.pt"), "deps": []}
    if j.block == "joint":
        return {**base, "kind": "joint", "method": "Joint", "order": None}
    if j.block == "sup":
        return {**base, "kind": "sup", "method": j.method, "variant": "seq" if j.method.endswith("seq") else "joint",
                "order": j.order}
    return {**base, "kind": "s2", "method": j.method, "order": j.order}


def phase8_jobs(cfg, out, roots) -> list[dict]:
    js = [j for j in enumerate_jobs(cfg) if j.block in PHASE8]
    assert len(js) == 840 + 210 + 45 + 120 + 15 + 20 + 40, len(js)
    return [job_dict(j, out, roots) for j in js]


def cost_key(job) -> str:
    """The kind whose measured time stands for this job's cost."""
    if job["kind"] in ("joint", "sup"):
        return job["kind"]
    m = job["method"]
    fam = {"M1": "ft", "M2": "ft", "M3": "other", "M4": "other", "M5": "other", "M6": "other", "M10": "other",
           "M7": "bc", "M8": "bc", "M9": "bc", "M13": "bc", "M14": "bc"}.get(m, "sgbc")
    return f"{fam}_{'P3' if job['protocol'] == 'P3' else ('C1' if job['protocol'] == 'C1' else 'abrupt')}"


def shards(jobs: list[dict], costs: dict, n: int = 6) -> list[list[str]]:
    """Deterministic split: block 1 first, greedy by cost within each block (ties: lowest shard)."""
    out = [[] for _ in range(n)]
    load = [0.0] * n
    for b in (1, 2):
        js = sorted((j for j in jobs if j["phase8_block"] == b), key=lambda j: (-costs[cost_key(j)], j["id"]))
        for j in js:
            k = min(range(n), key=lambda i: (load[i], i))
            out[k].append(j["id"])
            load[k] += costs[cost_key(j)]
    return out


def write_shards(jobs, costs, path, n=6, extra=None):
    sh = shards(jobs, costs, n)
    by_id = {j["id"]: j for j in jobs}
    doc = {"n_shards": n, "costs_seconds": costs, "rule": "cgrl/stage2/jobs.py shards() (Amendment 8, item 7)",
           **(extra or {}),
           "shards": [{"index": i, "jobs": ids,
                       "block1_jobs": sum(by_id[x]["phase8_block"] == 1 for x in ids),
                       "est_seconds": round(sum(costs[cost_key(by_id[x])] for x in ids), 1)} for i, ids in enumerate(sh)]}
    all_ids = [x for s in sh for x in s]
    assert sorted(all_ids) == sorted(by_id) and len(all_ids) == len(set(all_ids)), "shards must partition the jobs"
    doc["sha256_job_ids"] = hashlib.sha256("\n".join(sorted(all_ids)).encode()).hexdigest()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1))
    return doc
