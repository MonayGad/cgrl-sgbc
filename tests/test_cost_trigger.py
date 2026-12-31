"""Cost-only detection test, pre-registration Amendment 4 (criteria fixed there before this ran).

Streams of one topology whose node-cost pattern changes (random -> heavy -> community ->
hub_expensive -> hub_cheap), 30 PPO updates per pattern, finished graphs fed straight to the
detector (as in the Phase 3 detector tests). A detection counts for a switch if it falls within
3 checks (3 x 8,192 transitions) after it.

  1. M11 (topology descriptor) detects none of the 8 cost-only switches;
  2. A5 (topology + cost statistics) detects all 8;
  3. A5 raises <= 1 false alarm per 10^6 transitions on a stationary stream (ER, random costs);
  4. A5 still detects a topology switch (ER -> BA, random costs on both) within 3 checks.

The numbers are written to results/diagnosis/cost_trigger.json whether the test passes or not.
"""
import json
from pathlib import Path

import pytest

from test_methods import FakeTrainer, ROOT, need_pools, sig_norm
from cgrl.cl.sgbc import SGBC
from cgrl.config import load_configs
from cgrl.env.costs import c1_name
from cgrl.pilot.jobs import Pools

SEQ = ["random", "heavy", "community", "hub_expensive", "hub_cheap"]
PER = 30                                  # updates per cost pattern
CHECK = 16 * 512                          # transitions per PPO update (FakeTrainer)
WITHIN = 3                                # checks
OUT = Path(__file__).resolve().parents[1] / "results" / "diagnosis" / "cost_trigger.json"
_P = None


def P(name):
    global _P
    _P = _P or Pools([ROOT], "cpu")
    return _P(name)


def detector(cost_desc, pools, seed=0):
    m = SGBC(sig_mean=sig_norm()["mean"], sig_std=sig_norm()["std"], seed=seed, cal_draws=300,
             cost_desc=cost_desc, cost_norm=load_configs()["ppo"]["sgbc"]["cost_norm"])
    tr = FakeTrainer(pools, seed)
    m.bind(tr)
    return m, tr


def hits(detections, switches):
    return [any(0 < d - s <= WITHIN * CHECK for d in detections) for s in switches]


def cost_only(cost_desc, topo):
    m, tr = detector(cost_desc, [P(c1_name(topo, SEQ[0]))])
    tr.feed(m, PER)
    switches = []
    for pat in SEQ[1:]:
        switches.append(tr.transitions)
        tr.env.stream.set_pools([P(c1_name(topo, pat))])
        tr.feed(m, PER)
    return {"switches": switches, "detections": list(m.detections), "hit": hits(m.detections, switches),
            "tau": m.tau}


@need_pools
def test_cost_only_switches_m11_blind_a5_detects():
    res = {"criteria": "Amendment 4", "within_checks": WITHIN, "updates_per_pattern": PER, "sequence": SEQ}
    for topo in ("ER", "GRID"):
        res[f"M11_{topo}"] = cost_only(False, topo)
        res[f"A5_{topo}"] = cost_only(True, topo)
    # 3. stationary false alarms of A5
    m, tr = detector(True, [P(c1_name("ER", "random"))])
    tr.feed(m, 2 * 123)
    res["A5_stationary"] = {"transitions": tr.transitions, "detections": list(m.detections),
                            "per_million": len(m.detections) / (tr.transitions / 1e6)}
    # 4. topology switch still detected by A5
    m, tr = detector(True, [P(c1_name("ER", "random"))])
    tr.feed(m, PER)
    s = tr.transitions
    tr.env.stream.set_pools([P(c1_name("BA", "random"))])
    tr.feed(m, 10)
    res["A5_topology"] = {"switch": s, "detections": list(m.detections), "hit": hits(m.detections, [s])[0]}
    c1 = sum(sum(res[f"M11_{t}"]["hit"]) for t in ("ER", "GRID")) == 0
    c2 = all(all(res[f"A5_{t}"]["hit"]) for t in ("ER", "GRID"))
    c3 = res["A5_stationary"]["per_million"] <= 1.0
    c4 = res["A5_topology"]["hit"]
    res["pass"] = {"1_M11_blind": c1, "2_A5_detects_all": c2, "3_A5_false_alarms": c3, "4_A5_topology": c4}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    assert c1 and c2 and c3 and c4, res["pass"]
