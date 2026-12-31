"""Phase 7 tuning (results/tuning/TUNING_SPEC.md): rounds, selection, G3, frozen values, one run."""
import shutil

import numpy as np
import pytest
import torch
import yaml

from test_methods import ROOT, need_pools
from cgrl.cl.methods import make_method
from cgrl.config import CONFIG_DIR, load_configs
from cgrl.jobs import enumerate_jobs
from cgrl.tuning import plan as tp

CFG = load_configs()


def fill(stepped, ap):
    """Answer every job of a step with ap(job)."""
    return {j["id"]: ap(j) for j in stepped["jobs"]}


def drive(ap, max_rounds=10):
    pl, done, stages = tp.Planner(CFG, ["x"]), {}, []
    for _ in range(max_rounds):
        st = pl.step(done)
        stages.append((st["stage"], len(st.get("jobs", []))))
        if st["stage"] == "done":
            return st, done, stages
        done.update(fill(st, ap))
    raise AssertionError(stages)


def test_frozen_pilot_values_are_loaded():
    assert CFG["ppo"]["bc"]["loss_scale_c"] == 10.0 and CFG["ppo"]["sgbc"]["g"] == "one"
    m, _, _ = make_method("M7", CFG, 0)
    assert m.c == 10.0


def test_round_ids_match_the_preregistered_job_list():
    st = tp.Planner(CFG, ["x"]).step({})
    ref = {j.id for j in enumerate_jobs(CFG) if j.block == "tuning"}
    assert st["stage"] == "round 1" and len(st["jobs"]) == 72 and len(ref) == 84
    assert {j["id"] for j in st["jobs"]} <= ref
    assert len({j["id"] for j in st["jobs"]}) == 72


def middle_best(j):
    g = CFG["methods"]["methods"][j["method"]]["tune"]["grid"]
    return 0.9 + (0.01 if j["value"] == g[1] else 0.0) + 1e-4 * j["seed"]


def test_no_edge_means_84_runs_and_dependencies_from_round_1():
    st, done, stages = drive(middle_best)
    assert [s for s, _ in stages] == ["round 1", "round 2", "done"] and len(done) == 84
    assert not st["g3_triggered"]
    f = st["final"]
    assert f["M9"]["bc.lambda0"] == f["M7"]["bc.lambda0"] == 1.0
    assert f["M14"]["frog.head_lr"] == f["M6"]["frog.head_lr"] == 3e-4
    r2 = [k for k in done if k.startswith("tuning__M9")]
    assert len(r2) == 6 and all(k.endswith("__bc.lambda0__1.0") for k in r2)


def test_an_edge_extends_every_method_by_one_value():
    def ap(j):                                   # M1 prefers the largest lr, beyond the grid too
        if j["method"] == "M1":
            return 0.9 + 10 * j["value"]
        return middle_best(j)
    st, done, stages = drive(ap)
    assert st["g3_triggered"] and st["at_edge_before_extension"]["M1"]
    assert st["extension"]["M1"] == {"value": 3e-3, "reason": "edge-last"}
    assert st["final"]["M1"]["ppo.lr"] == 3e-3 and st["selected_at_new_edge_after_extension"]["M1"]
    assert len(done) == 84 + 28                  # one extra value x 2 seeds for all 14 methods
    for m in CFG["methods"]["methods"]:
        assert len(st["scores"][m]) == 4


def test_dependency_change_reruns_the_dependent_method():
    def ap(j):                                   # M7 prefers lambda0 = 100 (beyond the grid)
        if j["method"] == "M7":
            return 0.9 + 1e-3 * j["value"]
        return middle_best(j)
    st, done, stages = drive(ap)
    assert st["final"]["M7"]["bc.lambda0"] == 100.0 == st["final"]["M9"]["bc.lambda0"]
    m9 = [k for k in done if k.startswith("tuning__M9") and k.endswith("__bc.lambda0__100.0")]
    assert len(m9) == 8                          # 3 grid values + 1 extra, 2 seeds, at the new dependency
    assert any("rerun" in s for s, _ in stages)


def test_selection_tie_rule():
    g = [0.1, 1.0, 10.0]
    assert tp.select({0.1: [0.5, 0.5], 1.0: [0.5, 0.5], 10.0: [0.4, 0.4]}, g) == 1.0
    assert tp.select({0.1: [0.5, 0.5], 10.0: [0.5, 0.5], 1.0: [0.4, 0.4]}, g) == 0.1
    assert tp.select({0.9: [0.6, 0.6], 0.7: [0.5, 0.5], 0.5: [0.4, 0.4]}, [0.9, 0.7, 0.5]) == 0.9


def test_tuned_file_sets_method_values_and_ablations_inherit(tmp_path):
    st, _, _ = drive(middle_best)
    cdir = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, cdir)
    st["final"]["M11"]["bc.lambda0"] = 10.0
    tp.write_tuned(st, cdir / "frozen" / "tuned.yaml", "abc")
    cfg = load_configs(cdir)
    assert cfg["tuned"]["M11"] == {"bc.lambda0": 10.0}
    assert make_method("M11", cfg, 0)[0].lam0 == 10.0
    assert make_method("A1", cfg, 0)[0].lam0 == 10.0
    assert make_method("M9", cfg, 0)[0].lam0 == cfg["tuned"]["M7"]["bc.lambda0"]
    assert make_method("M1", cfg, 0)[2]["lr"] == cfg["tuned"]["M1"]["ppo.lr"]


@need_pools
@pytest.mark.parametrize("mid,dep", [("M1", None), ("M11", None), ("M9", ("bc.lambda0", 1.0)), ("M10", None)])
def test_one_tuning_run_on_cpu(mid, dep):
    from cgrl.tuning.runs import tune
    grid = CFG["methods"]["methods"][mid]["tune"]["grid"]
    job = tp.make_job(CFG, mid, grid[1], 100, [ROOT], dep)
    job.update(n_envs=16, rollout_len=16, budget=1024, limit=300, eval_limit=10, calibration=512)
    r = tune(job, torch.device("cpu"))
    assert np.array(r["P"]).shape == (5, 5) and r["finite"] and 0 < r["AP"] <= 1
    assert r["transitions"] == 5 * r["U"] * 256 and r["sequence"] == ["RGG", "PLC", "RoC", "RGG", "PLC"]
    if mid in ("M11", "M9"):
        assert r["c"] == 10.0
    if mid == "M11":
        assert r["g"] == "one"


def fake_queue(ap, budget=None):
    """Stands in for Q.run_queue: answers jobs with ap(job), at most `budget` jobs per call."""
    import json
    calls = []

    def run_queue(jobs, out, deadline_s=None, log=print, **kw):
        calls.append(len(jobs))
        n = len(jobs) if budget is None else min(budget, len(jobs))
        for j in jobs[:n]:
            (out / "done" / f"{j['id']}.json").write_text(json.dumps(
                {"job": j, "ok": True, "result": {"AP": ap(j), "AF": 0.0, "finite": True, "method": j["method"],
                 "values": j["values"], "seed": j["seed"], "P": [[0.0]], "transitions": 0}}))
        rem = len(jobs) - n
        return {"all_done": rem == 0, "remaining": rem, "failed": []}
    return run_queue, calls


def test_session_driver_runs_all_rounds_and_writes_the_frozen_file(tmp_path, monkeypatch):
    from cgrl.tuning import session as S
    rq, calls = fake_queue(middle_best)
    monkeypatch.setattr(S.Q, "run_queue", rq)
    r = S.run_session(CFG, tmp_path / "t", ["x"], commit="abc", log=lambda *a: None)
    assert r["done"] and calls == [72, 12]
    S.write_outputs(CFG, tmp_path / "t", r["plan"], tmp_path / "tuned.yaml", "abc")
    doc = yaml.safe_load((tmp_path / "tuned.yaml").read_text())
    assert doc["code_commit"] == "abc" and doc["values"]["M11"] == {"bc.lambda0": 1.0}


def test_session_driver_resumes_in_a_new_session(tmp_path, monkeypatch):
    from cgrl.tuning import session as S
    rq, _ = fake_queue(middle_best, budget=50)       # the "deadline" stops each session after 50 jobs
    monkeypatch.setattr(S.Q, "run_queue", rq)
    a = S.run_session(CFG, tmp_path / "s1", ["x"], log=lambda *a: None)
    assert not a["done"] and a["stage"] == "round 1"
    b = S.run_session(CFG, tmp_path / "s2", ["x"], previous=[tmp_path / "s1"], log=lambda *a: None)
    assert b["done"]                                  # the rest of round 1 (22) and round 2 (12) fit
    assert len(list((tmp_path / "s2" / "done").glob("*.json"))) == 84
    rq, _ = fake_queue(middle_best, budget=5)
    monkeypatch.setattr(S.Q, "run_queue", rq)
    c = S.run_session(CFG, tmp_path / "s3", ["x"], previous=[tmp_path / "s1"], log=lambda *a: None)
    assert not c["done"] and c["remaining"] == 17     # stops inside round 1 with 22 - 5 left
