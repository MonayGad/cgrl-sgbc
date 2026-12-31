"""Phase 9 (Amendment 14): test pools, checkpoint reconstruction, the reproduction check and job list."""
import json
import os
from pathlib import Path

import pytest
import torch

from test_methods import ROOT, need_pools
from test_stage2 import C1_ROOT, CFG, TINY
from cgrl.stage2 import jobs as J
from cgrl.stage2 import robust as R

P9_ROOT = Path(os.environ.get("CGRL_P9_POOLS") or Path(__file__).resolve().parents[1] / "data" / "p9-pools")
need_p9 = pytest.mark.skipif(not (P9_ROOT / "eval").exists(), reason="Phase 9 pools not available")


@need_p9
def test_p9_pool_digests_are_pinned():
    assert R.p9_digests([P9_ROOT]) == R.P9_EXPECTED


@need_pools
@need_p9
def test_every_test_set_loads_with_its_size():
    for s in R.TEST_SETS:
        pool = R.load_test_pool([ROOT, P9_ROOT], s, "cpu", limit=4)
        assert len(pool) == 4 and pool.n_max == (160 if s in ("ER_n80", "ER_n160", "BA_n80", "BA_n160", "TZOO_large") else 60)
        assert bool((pool.lb <= pool.opt).all())


CASES = [("M11", "P1"), ("M5", "P3"), ("M11-L1", "C1"), ("Joint", "P4"), ("SupGNN-seq", "P1"), ("SupGNN-joint", "P4")]


def _phase8_job(method, proto):
    for j in J.phase8_jobs(CFG, "out", ["x"]):
        if j["method"] == method and j["protocol"] == proto and j["seed"] == 0 and j["order"] in (0, None):
            return j
    raise KeyError((method, proto))


@need_pools
@need_p9
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def test_phase9_job_reproduces_training_and_scores_every_set(case, tmp_path):
    from cgrl.stage2.runs import KINDS
    if case[1] == "C1" and not (C1_ROOT / "eval").exists():
        pytest.skip("C1 pools not built")
    roots = [str(ROOT), str(C1_ROOT), str(P9_ROOT)]
    j8 = dict(_phase8_job(*case), roots=roots, **{k: v for k, v in TINY.items() if k != "device"})
    src = tmp_path / "phase8"
    j8["ckpt"] = str(src / "ckpts" / f"{j8['id']}.pt")
    res = KINDS[j8["kind"]](j8, torch.device("cpu"))
    (src / "done").mkdir(parents=True)
    (src / "done" / f"{j8['id']}.json").write_text(json.dumps({"job": j8, "ok": True, "result": res}, default=float))
    [job] = R.p9_jobs([j8], [src], tmp_path / "p9", roots)
    job.update(eval_limit=TINY["eval_limit"], test_limit=6)
    out = R.KINDS["p9"](job, torch.device("cpu"))
    assert out["repro_ok"] and out["repro_max_diff"] == 0.0, out["repro"]
    assert sorted(out["checkpoints"]) == sorted(str(k) for k in res["rows"])
    for scores in out["checkpoints"].values():
        assert set(scores) == set(R.TEST_SETS)
        for s in scores.values():
            assert 0 < s["p_lb"] <= s["p"] and s["graphs"] == 6


def test_p9_jobs_refuse_missing_checkpoints(tmp_path):
    j8 = _phase8_job("M11", "P1")
    (tmp_path / "done").mkdir()
    (tmp_path / "done" / f"{j8['id']}.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        R.p9_jobs([j8], [tmp_path], tmp_path / "o", ["x"])
