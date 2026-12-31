"""Phase 0 validation: configs are consistent and the experiment count matches the plan."""
import copy

import pytest

from cgrl.config import ConfigError, all_regimes, load_configs, validate
from cgrl.jobs import enumerate_jobs, summarize


@pytest.fixture(scope="module")
def cfg():
    return load_configs()


def test_configs_load_and_validate(cfg):
    assert set(cfg) - {"tuned"} == {"families", "protocols", "ppo", "methods"}


def test_frozen_tuned_values_cover_every_method(cfg):
    from cgrl.tuning.plan import EXT, WAVE2
    meth = cfg["methods"]["methods"]
    assert set(cfg["tuned"]) == set(meth)                       # Phase 7 is frozen (configs/frozen/tuned.yaml)
    for m, v in cfg["tuned"].items():
        p = meth[m]["tune"]["param"]
        assert v[p] in list(meth[m]["tune"]["grid"]) + list(EXT[p])
        assert set(v) == {p} | ({WAVE2[m][0]} if m in WAVE2 else set())
        if m in WAVE2:
            assert v[WAVE2[m][0]] == cfg["tuned"][WAVE2[m][1]][WAVE2[m][0]]


def test_experiment_counts_match_plan(cfg):
    s = summarize(enumerate_jobs(cfg))
    runs = {k: v[0] for k, v in s.items()}
    assert runs == {
        "stage1_expert": 60,
        "stage1_p4ref": 50,
        "stage1_pair": 800,
        "tuning": 84,
        "stage2": 840,
        "ablation": 120,
        "joint": 20,
        "stage2_c1": 210,          # Amendment 3: 14 methods x 3 orders x 5 seeds
        "ablation_c1": 15,         # Amendment 4: A5 x 3 orders x 5 seeds
        "stage2_l1": 45,           # Amendment 7: M11-L1 x {P1, P3, C1} x 3 orders x 5 seeds
        "sup": 40,                 # Amendment 8: Sup-GNN {3 orders seq + joint} x {P1, P4} x 5 seeds
    }
    assert sum(runs.values()) == 1974 + 225 + 45 + 40


def test_transition_budget_matches_plan(cfg):
    s = summarize(enumerate_jobs(cfg))
    t = {k: v[1] for k, v in s.items()}
    assert t["stage1_expert"] + t["stage1_p4ref"] + t["stage1_pair"] == 455_000_000
    assert t["tuning"] == 210_000_000
    assert t["stage2"] == 2_100_000_000           # Amendment 8: 840 runs x 5 regimes x 500k, no reuse
    assert t["ablation"] == 300_000_000
    assert t["joint"] == 50_000_000
    assert t["stage2_c1"] == 525_000_000          # 210 runs x 5 regimes x 500k, no regime-1 reuse
    assert t["ablation_c1"] == 37_500_000
    assert t["stage2_l1"] == 112_500_000
    assert t["sup"] == 0
    assert sum(t.values()) == 3_790_000_000


def test_stage1_has_40_distinct_pairs(cfg):
    pairs = {j.extra for j in enumerate_jobs(cfg) if j.block == "stage1_pair"}
    assert len(pairs) == 40
    assert all(a != b for a, b in pairs)


def test_eval_and_tuning_families_never_in_main_protocols(cfg):
    fam, prot = cfg["families"], cfg["protocols"]
    held_out = set(fam["tuning"]) | set(fam["robustness"])
    for p in ("P1", "P3", "P4"):
        for o in prot[p]["orders"]:
            assert not held_out & set(o)
    for o in prot["P2"]["orders"]:
        assert not held_out & set(o.values())


def test_validation_catches_errors(cfg):
    bad = copy.deepcopy(cfg)
    bad["protocols"]["P1"]["orders"][0][0] = "BA"        # duplicate family in an order
    with pytest.raises(ConfigError):
        validate(bad)
    bad = copy.deepcopy(cfg)
    bad["methods"]["methods"]["M1"]["tune"]["grid"] = [1e-4, 3e-4]
    with pytest.raises(ConfigError):
        validate(bad)


def test_all_regimes_defined(cfg):
    regs = all_regimes(cfg["families"])
    assert len(cfg["families"]["main"]) == 5
    for r in regs.values():
        assert "generator" in r


def test_tuning_grids_are_numbers():
    import copy
    from cgrl.config import ConfigError, load_configs, validate
    cfg = load_configs()
    for m in cfg["methods"]["methods"].values():
        assert all(isinstance(v, float) for v in m["tune"]["grid"]), m["tune"]
    bad = copy.deepcopy(cfg)
    bad["methods"]["methods"]["M3"]["tune"]["grid"] = ["1.0e2", "1.0e3", "1.0e4"]
    try:
        validate(bad)
        raise AssertionError("string grid accepted")
    except ConfigError:
        pass
