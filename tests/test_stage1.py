"""Stage 1 (Phase 5, pre-registration Amendment 5): jobs, experts, pairs, distances, session queue.

The key equivalence: expert(A) then pair(A -> B) gives exactly the parameters of one uninterrupted
two-regime run [A, B] with the same method (CPU), for trainable and frozen conditions.
"""
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from test_methods import ROOT, need_pools
from cgrl.cl.base import Method
from cgrl.cl.runner import ProtocolRun
from cgrl.config import load_configs
from cgrl.jobs import enumerate_jobs
from cgrl.pilot.jobs import Pools
from cgrl.stage1 import runs
from cgrl.stage1.distance import all_pairs, distance, distance_table, pilot_pairs
from cgrl.stage1.queue import collect, n03_jobs, pilot_jobs, run_queue

CFG = load_configs()
SMALL = dict(device="cpu", n_envs=16, rollout_len=16, budget=1024, limit=300, eval_limit=10, threads=1)
PAIRS_FILE = Path(__file__).resolve().parents[1] / "results" / "stage1" / "distances_and_pilot_pairs.json"


def sig_norm():
    z = np.load(ROOT / "sig_norm.npz")
    return {"mean": z["mean"], "std": z["std"]}


# ------------------------------------------------------------------ job lists
def test_n03_jobs_are_the_preregistered_910(tmp_path):
    jobs = n03_jobs(CFG, tmp_path, ["x"])
    kinds = [j["kind"] for j in jobs]
    assert kinds.count("s1_expert") == 110 and kinds.count("s1_pair") == 800
    assert len({j["id"] for j in jobs}) == 910
    ref = {j.id for j in enumerate_jobs(CFG) if j.block.startswith("stage1_")}
    assert {j["id"] for j in jobs} == ref
    experts = {Path(j["artifact"]).stem for j in jobs if j["kind"] == "s1_expert"}
    for j in jobs:
        assert all(d in experts for d in j["deps"])
        if j["kind"] == "s1_pair":
            assert j["seed"] in range(5) and Path(j["expert_artifact"]).stem == j["deps"][0]
            assert f"__{j['A']}" in j["deps"][0] and j["encoder"] in j["deps"][0]


def test_pilot_jobs(tmp_path):
    pairs = json.loads(PAIRS_FILE.read_text())["pilot_pairs"]
    jobs = pilot_jobs(CFG, tmp_path, ["x"], pairs)
    assert len(jobs) == 18 and all(j["seed"] == 900 for j in jobs)
    assert sum(j["kind"] == "s1_pair" for j in jobs) == 13 and jobs[-1]["id"].endswith("__repeat")


# ------------------------------------------------------------------ distances
@need_pools
def test_distance_is_deterministic_and_pilot_pairs_match_the_committed_choice():
    sn = sig_norm()
    a = distance(ROOT, "ER", "SBM", sn)
    assert a == distance(ROOT, "ER", "SBM", sn) and set(a) == {"degree", "clustering", "wl", "spectral", "combined"}
    assert all(v >= 0 for v in a.values())
    assert len(all_pairs(CFG)) == 40
    committed = json.loads(PAIRS_FILE.read_text())
    cand = [r for r in committed["distances"] if r["A"] in ("ER", "WS")]
    recomputed = distance_table(ROOT, CFG, sn, [(r["A"], r["B"]) for r in cand])
    assert [[r["A"], r["B"]] for r in pilot_pairs(recomputed + [r for r in committed["distances"] if r["A"] not in ("ER", "WS")])] \
        == committed["pilot_pairs"]


# ------------------------------------------------------------------ expert and pair
def _expert(tmp_path, regime="ER", enc="gin_dense", seed=0):
    job = dict(SMALL, kind="s1_expert", regime=regime, encoder=enc, seed=seed, roots=[str(ROOT)],
               artifact=str(tmp_path / f"exp_{regime}_{enc}_{seed}.pt"))
    return job, runs.expert(job, torch.device("cpu"))


def _pair(tmp_path, ejob, B="SBM", frozen=False):
    job = dict(SMALL, kind="s1_pair", A=ejob["regime"], B=B, encoder=ejob["encoder"], frozen=frozen,
               seed=ejob["seed"], roots=[str(ROOT)], expert_artifact=ejob["artifact"])
    return runs.pair(job, torch.device("cpu"))


@need_pools
def test_expert_artifact_is_complete(tmp_path):
    job, res = _expert(tmp_path)
    art = torch.load(job["artifact"], weights_only=False)
    U = res["U"]
    assert res["transitions"] == U * 16 * 16 and len(res["returns"]) == U and res["finite"]
    assert art["run"]["u"] == U and "opt" in art["run"]["trainer"] and "gen" in art["run"]["trainer"]
    n_states = U * 16 * 16
    assert len(art["reservoir"]["gid"]) == min(runs.RESERVOIR, n_states)
    assert len(art["last_window"]["gid"]) == min(n_states, -(-runs.LAST_WINDOW // 16) * 16)
    st = art["last_window"]["stamp"]
    assert torch.all(st[1:] >= st[:-1])                                       # oldest first
    for part in ("reservoir", "last_window"):
        pr = art[part]["probs"].float()
        assert torch.allclose(pr.sum(-1), torch.ones(len(pr)), atol=1e-2)
    assert art["meta"]["p_final"] == res["p"] and 0 < res["p"] <= 1 and 0 < res["p_greedy"] <= 1


def _uninterrupted(method, A, B, enc, seed):
    P = Pools([ROOT], "cpu")
    cfg = runs.s1_cfg([A, B])
    evs = {A: P(A, "eval", limit=10), B: P(B, "eval", limit=10)}
    return ProtocolRun(method, enc, "S1", 0, cfg, seed, lambda n: P(n, limit=300), evs, device="cpu",
                       n_envs=16, rollout_len=16, budget=1024).run()


@need_pools
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("enc", ["gin_dense", "mlp_node"])
def test_expert_then_pair_equals_one_uninterrupted_two_regime_run(tmp_path, enc, frozen):
    ejob, eres = _expert(tmp_path, enc=enc)
    res = _pair(tmp_path, ejob, frozen=frozen)
    assert res["start_minus_expert"] == 0.0 and res["transitions_B"] == res["U"] * 256
    m = runs.FrozenAfterA(CFG["ppo"]["ppo"]["lr"]) if frozen else Method()
    full = _uninterrupted(m, "ER", "SBM", enc, 0)
    assert full.rows[0]["p"]["ER"] == eres["p"]
    assert full.rows[1]["p"]["ER"] == res["p_A_after"] and full.rows[1]["p"]["SBM"] == res["p_B_final"]


@need_pools
def test_frozen_pair_keeps_the_encoder(tmp_path, monkeypatch):
    ejob, _ = _expert(tmp_path)
    art = torch.load(ejob["artifact"], weights_only=False)
    enc0 = {k: v.clone() for k, v in art["run"]["trainer"]["policy"].items() if k.startswith("encoder.")}
    heads0 = {k: v.clone() for k, v in art["run"]["trainer"]["policy"].items() if not k.startswith("encoder.")}
    seen = {}
    orig = ProtocolRun.run

    def spy(self, *a, **k):
        out = orig(self, *a, **k)
        seen.update({k2: v.detach().clone() for k2, v in self.policy.state_dict().items()})
        return out
    monkeypatch.setattr(ProtocolRun, "run", spy)
    _pair(tmp_path, ejob, frozen=True)
    assert all(torch.equal(seen[k], v) for k, v in enc0.items())
    assert any(not torch.equal(seen[k], v) for k, v in heads0.items())


@need_pools
def test_pair_rejects_the_wrong_expert(tmp_path):
    ejob, _ = _expert(tmp_path)
    job = dict(SMALL, kind="s1_pair", A="ER", B="SBM", encoder="gin_dense", frozen=False, seed=1,
               roots=[str(ROOT)], expert_artifact=ejob["artifact"])
    with pytest.raises(AssertionError):
        runs.pair(job, torch.device("cpu"))


# ------------------------------------------------------------------ queue and sessions
def _small_jobs(out):
    pairs = json.loads(PAIRS_FILE.read_text())["pilot_pairs"]
    jobs = pilot_jobs(CFG, out, [str(ROOT)], pairs)
    jobs = [j for j in jobs if j["kind"] == "s1_expert" and j["regime"] == "ER"] + \
           [j for j in jobs if j["kind"] == "s1_pair" and j["A"] == "ER"]
    for j in jobs:
        j.update(SMALL)
    return jobs


@need_pools
def test_sessions_resume_at_job_level_and_match_one_session(tmp_path):
    one = tmp_path / "one"
    s = run_queue(_small_jobs(one), one, deadline_s=3600, gpus=[None], per_gpu=2, poll=0.2, log=lambda m: None)
    assert s["all_done"] and s["done"] == 6
    # session 1 stops right after its first jobs; sessions 2.. take the previous output as input
    prev, outs = [], []
    for k in range(6):
        o = tmp_path / f"s{k}"
        s = run_queue(_small_jobs(o), o, previous=prev[-1:], deadline_s=1 if k == 0 else 3600,
                      gpus=[None], per_gpu=2, poll=0.2, log=lambda m: None)
        prev.append(o)
        if k == 0:
            assert 0 < s["done"] < 6, s                    # session 1 really stopped part-way
        if s["all_done"]:
            break
    assert k >= 1 and s["all_done"]
    c1, c2 = collect(one, _small_jobs(one)), collect(prev[-1], _small_jobs(prev[-1]))
    assert c1["complete"] and c2["complete"] and not c2["failed"] and not c2["non_finite"]
    for jid, r in c1["records"].items():
        a, b = r["result"], c2["records"][jid]["result"]
        key = "p" if "p" in a else "p_B_final"
        assert a[key] == b[key], jid
        assert c2["records"][jid]["attempt"] == 1


@need_pools
def test_a_failing_job_is_retried_once_and_recorded(tmp_path):
    jobs = _small_jobs(tmp_path)[:1]
    jobs[0]["regime"] = "NO_SUCH_POOL"
    s = run_queue(jobs, tmp_path, deadline_s=3600, gpus=[None], per_gpu=1, poll=0.2, log=lambda m: None)
    rec = json.loads((tmp_path / "failed" / f"{jobs[0]['id']}.json").read_text())
    assert not s["all_done"] and s["failed"] == [jobs[0]["id"]] and rec["attempt"] == 2



@need_pools
def test_artifact_loading_keeps_cpu_saved_tensors_on_the_cpu(tmp_path):
    # Kaggle bug (N03-pilot v1): map_location="cuda" moved the CPU RNG states to the GPU and
    # Generator.set_state refused them. The loader must keep CPU-saved tensors on the CPU.
    job, _ = _expert(tmp_path)
    raw = torch.load(job["artifact"], map_location="cpu", weights_only=False)
    st = runs.load_artifact(job["artifact"], "cpu")
    assert st["run"]["trainer"]["gen"].dtype == torch.uint8 and st["run"]["cpu_rng"].device.type == "cpu"
    assert torch.equal(st["run"]["trainer"]["policy"]["encoder.lin0.weight"] if "encoder.lin0.weight" in
                       st["run"]["trainer"]["policy"] else next(iter(st["run"]["trainer"]["policy"].values())),
                       raw["run"]["trainer"]["policy"]["encoder.lin0.weight"] if "encoder.lin0.weight" in
                       raw["run"]["trainer"]["policy"] else next(iter(raw["run"]["trainer"]["policy"].values())))
    f = runs._map_to(torch.device("cuda"))
    cpu_storage = torch.zeros(3, dtype=torch.uint8).untyped_storage()
    assert f(cpu_storage, "cpu") is cpu_storage                # CPU-saved: never moved, whatever dev is
    assert runs._map_to(torch.device("cpu"))(cpu_storage, "cuda:0") is cpu_storage
