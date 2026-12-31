"""Phase 6 analysis on synthetic Stage 1 records with a known answer (ANALYSIS_SPEC.md)."""
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cgrl.config import CONFIG_DIR, load_configs
from cgrl.stage1 import analysis as an

CFG = load_configs()
FAM = CFG["families"]
DIST = Path(__file__).resolve().parents[1] / "results" / "stage1" / "distances.csv"


def fake_records(slope_gnn_trainable, rng, expert_margin=0.02, noise=0.002, gnn_shift=0.0):
    dist = an.load_distances(DIST)
    dz = (dist["combined"] - dist["combined"].mean()) / dist["combined"].std(ddof=0)
    recs = {}
    seed_eff = rng.normal(0, 0.002, 5)                       # real data has seed and pair-type variance
    type_eff = {t: rng.normal(0, 0.002) for t in sorted(set(an.pair_type(a, b, FAM) for a, b in zip(dist.A, dist.B)))}   # sorted: set order depends on PYTHONHASHSEED
    for (_, row), z in zip(dist.iterrows(), dz):
        for enc in ("gin_dense", "mlp_node"):
            for frozen in (False, True):
                for seed in range(5):
                    slope = slope_gnn_trainable if (enc == "gin_dense" and not frozen) else 0.0
                    base = (0.01 + slope * z + (gnn_shift if enc == "gin_dense" else 0.0)
                            + seed_eff[seed] + type_eff[an.pair_type(row.A, row.B, FAM)])
                    before = 0.95 + rng.normal(0, 0.001, 100)
                    after = before - (base + rng.normal(0, noise, 100))
                    jid = f"stage1_pair__{enc}{'-frozen' if frozen else ''}__s{seed}__{row.A}__{row.B}"
                    recs[jid] = {"job": {"kind": "s1_pair"}, "result": {
                        "A": row.A, "B": row.B, "encoder": enc, "frozen": frozen, "seed": seed,
                        "forgetting": float((before - after).mean()), "p_B_zero_shot": float(0.9 - 0.01 * z),
                        "p_A_graphs_before": before.tolist(), "p_A_graphs_after": after.tolist()}}
    for prefix, regimes in (("stage1_expert", ["ER", "BA", "WS", "SBM", "GRID", "ER_n20_30"]),
                            ("stage1_p4ref", list(FAM["p4"]))):
        for reg in regimes:
            for enc in ("gin_dense", "mlp_node"):
                for seed in range(5):
                    recs[f"{prefix}__{enc}__s{seed}__{reg}"] = {
                        "job": {"kind": "s1_expert", "regime": reg, "seed": seed},
                        "result": {"encoder": enc, "p": 0.95 - 0.05 + expert_margin, "p_greedy": 0.95}}
    return recs


def write_inputs(tmp, recs):
    tmp.mkdir(parents=True, exist_ok=True)
    with gzip.open(tmp / "n03_results.json.gz", "wt", encoding="utf-8") as g:
        json.dump({"records": recs}, g)
    shutil.copy(DIST, tmp / "distances.csv")


def test_holm_matches_hand_computed():
    assert np.allclose(an.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert an.holm([0.9, 0.8])[0] == 1.0


def test_pair_types_cover_the_40_pairs():
    dist = an.load_distances(DIST)
    types = [an.pair_type(a, b, FAM) for a, b in zip(dist.A, dist.B)]
    assert types.count("cross") == 20 and len(set(types)) == 6


def test_distance_dependent_forgetting_gives_g_distance_and_h1(tmp_path):
    write_inputs(tmp_path / "in", fake_records(0.01, np.random.default_rng(1)))
    out = an.run(tmp_path / "in", FAM, tmp_path / "out", tmp_path / "sgbc_g.yaml", n_boot=500)
    assert out["g"]["g"] == "distance" and out["g"]["ci"][0] > 0
    assert out["verdicts"]["H1"]["confirmed"]
    m = next(x for x in out["mixed"] if x["outcome"] == "AF" and x["descriptor"] == "combined")
    assert m["converged"]
    assert m["slopes"]["GNN trainable"]["slope_per_sd_d"] == pytest.approx(0.01, abs=0.002)
    assert abs(m["slopes"]["MLP trainable"]["slope_per_sd_d"]) < 0.002
    assert yaml.safe_load((tmp_path / "sgbc_g.yaml").read_text())["g"] == "distance"
    assert out["G2"]["G2_pass"] and out["G2"]["pairs_with_forgetting_ci_above_0"] >= 1
    for f in ("g2.json", "spearman.csv", "mixed_models.json", "verdicts.json", "pair_table.csv",
              "scatter_d_vs_AF.png", "scatter_d_vs_AG.png"):
        assert (tmp_path / "out" / f).exists(), f
    sp = pd.read_csv(tmp_path / "out" / "spearman.csv")
    assert len(sp) == 2 * 4 * 5 and sp["p_holm"].ge(sp["p"] - 1e-12).all()


def test_no_relationship_gives_g_one(tmp_path):
    write_inputs(tmp_path / "in", fake_records(0.0, np.random.default_rng(2)))
    out = an.run(tmp_path / "in", FAM, tmp_path / "out", tmp_path / "sgbc_g.yaml", n_boot=500)
    assert out["g"]["g"] == "one" and not out["verdicts"]["H1"]["confirmed"]


def test_h2_detects_a_gnn_advantage(tmp_path):
    write_inputs(tmp_path / "in", fake_records(0.0, np.random.default_rng(3), gnn_shift=-0.005))
    out = an.run(tmp_path / "in", FAM, tmp_path / "out", tmp_path / "g.yaml", n_boot=200)
    assert out["verdicts"]["H2"]["confirmed"]
    assert out["verdicts"]["H2"]["gnn_coef"]["estimate"] == pytest.approx(-0.005, abs=0.001)


def test_g2_fails_on_a_weak_expert_or_no_forgetting(tmp_path):
    rng = np.random.default_rng(4)
    recs = fake_records(0.0, rng, expert_margin=-0.01)
    out = an.g2(recs, an.run_table(recs, FAM), FAM)
    assert not out["experts_all_pass"] and not out["G2_pass"]
    recs = fake_records(0.0, rng)
    for r in recs.values():                       # no forgetting anywhere
        if r["job"]["kind"] == "s1_pair":
            r["result"]["p_A_graphs_after"] = r["result"]["p_A_graphs_before"]
            r["result"]["forgetting"] = 0.0
    out = an.g2(recs, an.run_table(recs, FAM), FAM)
    assert out["experts_all_pass"] and not out["forgetting_visible"] and not out["G2_pass"]


def test_config_reads_the_frozen_g(tmp_path):
    cdir = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, cdir)
    (cdir / "frozen" / "sgbc_g.yaml").unlink(missing_ok=True)
    assert load_configs(cdir)["ppo"]["sgbc"]["g"] is None
    an.write_g({"g": "distance", "rule": "r", "rho": 0.5, "ci": [0.1, 0.8]}, cdir / "frozen" / "sgbc_g.yaml")
    assert load_configs(cdir)["ppo"]["sgbc"]["g"] == "distance"
    (cdir / "frozen" / "sgbc_g.yaml").write_text("g: maybe\n")
    with pytest.raises(Exception):
        load_configs(cdir)


# ------------------------------------------------------------------ exploratory (EXPLORATORY_SPEC.md)
def test_eta2_and_target_driven_forgetting():
    from cgrl.stage1 import exploratory as ex
    assert ex.eta2([1, 1, 3, 3], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert ex.eta2([1, 3, 1, 3], ["a", "a", "b", "b"]) == pytest.approx(0.0)
    rng = np.random.default_rng(5)
    recs = fake_records(0.0, rng)
    for r in recs.values():                      # forgetting only when the target is WS
        if r["job"]["kind"] == "s1_pair":
            x = r["result"]
            x["p_B_final"] = x["p_B_zero_shot"] + rng.uniform(0, 0.02)
            x["forgetting"] = (0.02 if x["B"] == "WS" else 0.0) + rng.normal(0, 1e-4)
    runs = ex.pair_runs(recs, FAM)
    out, by_target = ex.e2(runs, an.load_distances(DIST), FAM, n_perm=300)
    g = out["GNN trainable"]
    assert g["eta2_target"] > 0.95 and g["p_perm_target"] < 0.01 and g["eta2_source"] < 0.3
    ws = by_target[(by_target.condition == "GNN trainable") & (by_target.target_B == "WS")].iloc[0]
    assert ws.ci_lo > 0.015
    t1, _ = ex.e1(runs, an.load_distances(DIST), n_boot=200)
    assert set(t1.predictor) == {"AG", "gain", "combined", "gain minus combined"} and len(t1) == 16
