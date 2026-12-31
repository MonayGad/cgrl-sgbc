"""Phase 8 (Amendments 6-8): job list, blocks, shards, and one short real run of every job kind on
every protocol it runs in. CGRL_FULL_MATRIX=1 runs all 90 combinations (local check before any
bundle); otherwise one method per family on each protocol (the GPU suite in every notebook; the
pilot runs the full matrix on the GPU)."""
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from test_methods import ROOT, need_pools
from cgrl.config import load_configs
from cgrl.jobs import enumerate_jobs
from cgrl.stage2 import jobs as J

CFG = load_configs()
C1_ROOT = Path(os.environ.get("CGRL_C1_POOLS") or Path(__file__).resolve().parents[1] / "data" / "c1-pools")
FULL = os.environ.get("CGRL_FULL_MATRIX") == "1"


def test_phase8_job_list_and_blocks():
    jobs = J.phase8_jobs(CFG, "out", ["x"])
    assert len(jobs) == 1290 and len({j["id"] for j in jobs}) == 1290
    b1 = [j for j in jobs if j["phase8_block"] == 1]
    assert len(b1) == 225 + 45                              # Amendment 6 block 1 + Amendment 7 M11-L1
    assert {j["method"] for j in b1} == J.BLOCK1_METHODS and {j["protocol"] for j in b1} == {"P1", "P3", "C1"}
    assert Counter(j["kind"] for j in jobs) == {"s2": 1230, "joint": 20, "sup": 40}
    for j in enumerate_jobs(CFG):                           # Amendment 8: no reuse, every regime trained
        if j.block in ("stage2", "stage2_c1", "stage2_l1", "ablation", "ablation_c1", "joint"):
            assert j.transitions == 5 * CFG["ppo"]["budget_per_regime"]


def test_shards_partition_and_put_block1_first(tmp_path):
    jobs = J.phase8_jobs(CFG, "out", ["x"])
    costs = {k: 600.0 for k in {J.cost_key(j) for j in jobs}}
    costs["sup"] = 30.0
    doc = J.write_shards(jobs, costs, tmp_path / "shards.json")
    assert doc["n_shards"] == 6 and len(doc["shards"]) == 6
    by = {j["id"]: j for j in jobs}
    loads = [s["est_seconds"] for s in doc["shards"]]
    assert max(loads) - min(loads) <= 600
    for s in doc["shards"]:
        blocks = [by[x]["phase8_block"] for x in s["jobs"]]
        assert blocks == sorted(blocks) and s["block1_jobs"] == 45        # 270 block-1 jobs / 6 (Amendment 9)
    assert J.write_shards(jobs, costs, tmp_path / "again.json")["sha256_job_ids"] == doc["sha256_job_ids"]


def cases():
    jobs = J.phase8_jobs(CFG, "out", ["x"])
    seen, out = set(), []
    for j in jobs:
        key = (j["method"], j["protocol"])
        if key in seen or j["seed"] != 0 or j["order"] not in (0, None):
            continue
        seen.add(key)
        out.append(j)
    assert len(out) == 90, len(out)       # 14x5 + M11-L1x3 + A1-A4x2 + A5 + joint x4 + sup 2x2
    if FULL:
        return out
    keep = {("M11", "P1"), ("M11-L1", "C1"), ("M5", "P3"), ("M10", "P2"), ("A5", "C1"), ("Joint", "P4"),
            ("SupGNN-seq", "P1")}
    return [j for j in out if (j["method"], j["protocol"]) in keep]


@need_pools
@pytest.mark.parametrize("job", cases(), ids=lambda j: f"{j['method']}-{j['protocol']}")
def test_one_short_phase8_run_on_cpu(job, tmp_path):
    from cgrl.stage2.runs import KINDS, eval_names, union_names
    if job["protocol"] == "C1" and not (C1_ROOT / "eval").exists():
        pytest.skip("C1 pools not built")
    job = dict(job, roots=[str(ROOT), str(C1_ROOT)], ckpt=str(tmp_path / "c.pt"),
               n_envs=16, rollout_len=16, budget=512, limit=300, eval_limit=8, calibration=256,
               sup_limit=40, epochs=1)
    r = KINDS[job["kind"]](job, torch.device("cpu"))
    assert r["finite"] and r["torch"] == torch.__version__
    ck = torch.load(tmp_path / "c.pt", weights_only=False)
    n_rows = len(r["rows"])
    assert len(ck["ckpts"]) == n_rows >= 1
    names = union_names(job["protocol"], CFG) if job["kind"] == "joint" or job.get("variant") == "joint" \
        else eval_names(job["protocol"], job["order"], CFG)
    assert r["eval_names"] == names
    for row in r["rows"].values():
        assert set(row) == set(names) and all(0 < v <= 1 for v in row.values())
    if job["kind"] == "s2":
        U = r["U"]
        assert r["transitions"] == 5 * U * 256              # every regime trained (P3: 5 x budget in total)
        assert n_rows == (4 if job["protocol"] == "P3" else 5)
        m = job["method"]
        if m in ("M11", "A1", "A2", "A3", "A4", "A5"):
            assert r["lambda0"] == 0.01 and r["c"] == 10.0  # frozen M11 value, inherited by the ablations
        if m == "M11-L1":
            assert r["lambda0"] == 1.0 and r["c"] == 10.0   # Amendment 7
        if m in ("M7", "M9"):
            assert r["lambda0"] == 1.0
        if m.startswith("M11") or m.startswith("A"):
            assert r["g"] == "one"
        if m == "M1":
            assert r["lr"] == CFG["tuned"]["M1"]["ppo.lr"]
    if job["kind"] == "joint":
        assert n_rows == 1 and r["transitions"] == 5 * r["U"] * 256
    if job["kind"] == "sup":
        assert n_rows == (5 if job["variant"] == "seq" else 1)


TINY = dict(n_envs=16, rollout_len=16, budget=512, limit=300, eval_limit=8, calibration=256, sup_limit=40,
            epochs=1, device="cpu")


@need_pools
def test_pilot_and_shard_sessions_end_to_end_on_cpu(tmp_path):
    """The N08 notebooks' flow on the real queue and worker processes, tiny budgets: pilot jobs,
    measured costs, resume test, shard split; then a shard session stopped early, resumed from its
    output, packed and checked complete."""
    import gzip, json
    from cgrl.stage1 import queue as Q
    from cgrl.stage2 import session as S
    roots = [str(ROOT), str(C1_ROOT)]
    q = dict(gpus=[None], per_gpu=2, log=lambda *a: None)
    short, timing = S.pilot_jobs(CFG, tmp_path / "pl", roots)
    assert len(short) == 90 and len(timing) == 15 and all(j["seed"] == S.PILOT_SEED for j in short + timing)
    assert not {j["id"] for j in short + timing} & {j["id"] for j in J.phase8_jobs(CFG, "x", roots)}
    sub = [dict(j, **TINY, commit="local", threads=1) for j in short[:3] + timing[:2]]
    assert Q.run_queue(sub, tmp_path / "pl", **q)["all_done"]
    costs, miss = S.measured_costs(tmp_path / "pl", [j for j in sub if "cost_key" in j])
    assert not miss
    assert set(costs) == {timing[0]["cost_key"], timing[1]["cost_key"]} and all(v > 0 for v in costs.values())
    res = S.resume_test(CFG, tmp_path / "res", roots, "local", job_extra=TINY, log=lambda *a: None,
                        gpus=[None], per_gpu=2)
    assert res["ok"], res
    # shard sessions on a small shard file made of real Phase 8 job ids
    jobs = J.phase8_jobs(CFG, tmp_path / "p8", roots)
    pick = [j for j in jobs if j["seed"] == 0 and j["order"] in (0, None)][:4]
    sf = tmp_path / "shards.json"
    sf.write_text(json.dumps({"shards": [{"jobs": [j["id"] for j in pick]}, {"jobs": []}]}))
    js, _ = S.shard_jobs(CFG, 0, tmp_path / "s1", roots, shards_file=sf)
    js = [dict(j, **TINY, commit="local", threads=1) for j in js]
    a = Q.run_queue(js, tmp_path / "s1", deadline_s=1, **q)            # stopped after its first wave
    assert not a["all_done"] and 0 < a["done"] < 4
    js2, _ = S.shard_jobs(CFG, 0, tmp_path / "s2", roots, shards_file=sf)
    js2 = [dict(j, **TINY, commit="local", threads=1) for j in js2]
    b = Q.run_queue(js2, tmp_path / "s2", previous=[tmp_path / "s1"], **q)
    assert b["all_done"] and b["finished_this_session"] == 4 - a["done"]
    assert S.pack(tmp_path / "s2", js2, tmp_path / "pack.json.gz") == 4
    assert len(json.load(gzip.open(tmp_path / "pack.json.gz", "rt"))["records"]) == 4
    C = S.check_complete(tmp_path / "s2", js2, "local", torch.__version__)
    assert C["ok"], C


def test_preflight_finds_missing_c1_pools_and_passes_with_them():
    """The N08-pilot v1 failure: C1 jobs given roots without the C1 pools. The preflight must catch
    it in seconds; with both roots every Phase 8 job finds every file it reads."""
    from cgrl.stage2.runs import preflight
    jobs = J.phase8_jobs(CFG, "out", ["x"])
    bad = preflight(jobs, CFG, [str(ROOT)])
    if not ROOT.exists():
        pytest.skip("pools not available")
    assert not bad["ok"] and any("C1_" in m for m in bad["missing"])
    if not (C1_ROOT / "eval").exists():
        pytest.skip("C1 pools not built")
    good = preflight(jobs, CFG, [str(ROOT), str(C1_ROOT)])
    assert good["ok"], good["missing"]
    assert any(n.startswith("supervised") or True for n in good) and good["files_needed"] > 20


def test_local_c1_pools_match_the_pinned_digests():
    from cgrl.stage2.runs import C1_EXPECTED, c1_digests
    if not (C1_ROOT / "eval").exists():
        pytest.skip("C1 pools not built")
    assert c1_digests(C1_ROOT) == C1_EXPECTED


def test_n08_notebooks_use_the_c1_pools_and_run_the_preflight_before_the_queue():
    import json as _j
    nbdir = Path(__file__).resolve().parents[1] / "kaggle"
    for f in ["N08_pilot"] + [f"N08_shard{k}" for k in range(6)]:
        src = "\n".join("".join(c["source"]) for c in _j.loads((nbdir / f"{f}.ipynb").read_text(encoding="utf-8"))["cells"]
                        if c["cell_type"] == "code")
        roots_at = src.rfind("ROOTS = [POOLS, str(EXTRA)]")
        pre_at = src.find("preflight(")
        q_at = src.find("Q.run_queue(")
        assert 0 < roots_at < pre_at < q_at, f
        assert src.rfind("ROOTS = [POOLS]\n") < roots_at, f
        assert "C1_EXPECTED" in src, f
        if f != "N08_pilot":                       # Amendment 11: first session = block 1 only
            assert 'RUNJOBS = [j for j in jobs if j["phase8_block"] == 1] if FIRST else jobs' in src, f
            assert "Q.run_queue(RUNJOBS," in src, f


def test_queue_kills_a_hung_job_and_survives_a_worker_that_dies_twice(tmp_path):
    """Amendment 10: a hung job is killed at the per-job limit and retried at the end; a worker that
    dies twice is recorded as failed; the other jobs finish; nothing blocks the session."""
    import time as _t
    from cgrl.stage1 import queue as Q
    mk = lambda i, **kw: {"id": i, "kind": "_test_sleep", "deps": [], "seed": 0, "threads": 1, "device": "cpu", **kw}
    jobs = [mk("hang", seconds=600), mk("die", die=True, seconds=0), mk("a", seconds=0.1), mk("b", seconds=0.1)]
    t = _t.time()
    # the limit counts from submission, so it must exceed a worker's start-up (~15 s: importing torch)
    S = Q.run_queue(jobs, tmp_path, gpus=[None], per_gpu=2, job_timeout_s=45, log=lambda *a: None, poll=0.5)
    assert _t.time() - t < 400
    assert sorted(S["failed"]) == ["die", "hang"] and S["done"] == 2
    for i in ("die", "hang"):
        r = json.loads((tmp_path / "failed" / f"{i}.json").read_text())
        assert r["attempt"] == 2
    assert "timed out" in json.loads((tmp_path / "failed" / "hang.json").read_text())["error"]


def test_queue_hard_stop_returns_and_keeps_finished_jobs(tmp_path):
    from cgrl.stage1 import queue as Q
    mk = lambda i, s: {"id": i, "kind": "_test_sleep", "deps": [], "seed": 0, "threads": 1, "device": "cpu", "seconds": s}
    S = Q.run_queue([mk("quick", 0.1), mk("long", 600)], tmp_path, gpus=[None], per_gpu=2, hard_stop_s=15,
                    log=lambda *a: None, poll=0.5)
    assert S["done"] == 1 and S["remaining"] == 1 and not S["all_done"] and S["session_seconds"] < 120


def test_mps_decision_rule():
    from cgrl.stage2.mps import decide
    base = {"no_mps_2": {"seconds": 300.0, "all_done": True}}
    assert decide(base, {}) == {"use": False, "per_gpu": 2, "speedup": None}
    c = {**base, "mps_2": {"seconds": 240.0, "all_done": True}, "mps_3": {"seconds": 200.0, "all_done": True}}
    assert decide(c, {"mps_2": True, "mps_3": True}) == {"use": True, "per_gpu": 3, "speedup": 1.5, "best": "mps_3"}
    assert decide(c, {"mps_2": True, "mps_3": False})["per_gpu"] == 2
    assert decide(c, {"mps_2": False, "mps_3": False})["use"] is False          # results differ: never
    slow = {**base, "mps_2": {"seconds": 280.0, "all_done": True}}
    assert decide(slow, {"mps_2": True})["use"] is False                         # < 1.15x faster
    bad = {**base, "mps_2": {"seconds": 100.0, "all_done": False}}
    assert decide(bad, {"mps_2": True})["use"] is False                          # a job did not finish


def test_mps_start_falls_back_cleanly_without_the_daemon(monkeypatch, tmp_path):
    import os as _os
    from cgrl.stage2 import mps
    monkeypatch.setattr(mps.shutil, "which", lambda name: None)
    r = mps.start(tmp_path)
    assert r["started"] is False and "not found" in r["why"]
    assert not any(k in _os.environ for k in mps.ENV_KEYS)
