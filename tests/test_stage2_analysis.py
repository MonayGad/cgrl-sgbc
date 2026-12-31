import numpy as np
import pytest

from cgrl.analysis import stage2 as S


def test_p3_ap_af_hand_computed():
    # rows: anchor 1..4 reached; columns: anchors 0..4
    P = np.array([[0.9, 0.8, 0.5, 0.5, 0.5],
                  [0.7, 0.9, 0.6, 0.5, 0.5],
                  [0.6, 0.7, 0.9, 0.6, 0.5],
                  [0.6, 0.6, 0.8, 0.9, 0.7]])
    ap, af = S.p3_ap_af(P)
    assert ap == pytest.approx(np.mean([0.6, 0.6, 0.8, 0.9, 0.7]))
    # j=0: max(rows 0..2)=0.9 -> 0.3; j=1: 0.9 -> 0.3; j=2: rows 1..2 -> 0.9 -> 0.1; j=3: row 2 -> 0.6 -> -0.3
    assert af == pytest.approx(np.mean([0.3, 0.3, 0.1, -0.3]))


def test_holm():
    assert S.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert S.holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert S.holm([0.03, 0.02]) == pytest.approx([0.04, 0.04])


def _tab(vals):
    keys = [(o, s) for o in range(3) for s in range(5)]
    return {k: v for k, v in zip(keys, vals)}


def test_verdicts_on_synthetic_data():
    rng = np.random.default_rng(0)
    tab = {}
    for proto in ("P1", "P3", "C1"):
        for m, ap, af in [("M1", 0.80, 0.10), ("M7", 0.90, 0.02), ("M9", 0.85, 0.05), ("M11", 0.90, 0.01)]:
            tab[(m, proto)] = _tab([{"AP": ap + 0.002 * rng.standard_normal(), "AF": af + 0.002 * rng.standard_normal()}
                                    for _ in range(15)])
    h = S.hypotheses(tab)
    assert all(h[k]["confirmed"] for k in ("H3a", "H3b", "H5a", "H5b"))
    # M11 far below M7: H3b must fail
    tab[("M11", "P1")] = _tab([{"AP": 0.5 + 0.002 * rng.standard_normal(), "AF": 0.0} for _ in range(15)])
    assert not S.hypotheses(tab)["H3b"]["confirmed"]
    # no difference between M11 and M9 on P3: H3a must fail
    tab[("M11", "P3")] = {k: dict(v) for k, v in tab[("M9", "P3")].items()}
    assert not S.hypotheses(tab)["H3a"]["confirmed"]


def test_stratified_bootstrap_keeps_order_counts():
    keys = [(o, s) for o in range(3) for s in range(5)]
    rng = np.random.default_rng(1)
    for idx in S._boot_idx(keys, rng, 50):  # rows
        assert [sum(1 for i in idx if keys[i][0] == o) for o in range(3)] == [5, 5, 5]


def test_vectorized_iqm_matches_scipy():
    from scipy import stats
    rng = np.random.default_rng(2)
    X = rng.random((7, 15))
    assert np.allclose(S._iqm_rows(X), [stats.trim_mean(r, 0.25) for r in X])


def test_seq_ap_af_equals_plan_definition_without_repeats():
    from cgrl.analysis.metrics import average_forgetting, average_performance
    rng = np.random.default_rng(3)
    P = rng.random((5, 5))
    cols = list("ABCDE")
    assert S.seq_ap_af(P, cols, cols) == pytest.approx((average_performance(P), average_forgetting(P)))


def test_seq_ap_af_p2_pattern():
    # visits A, B, A, C, B; columns A, B, C
    P = np.array([[0.9, 0.5, 0.5],
                  [0.7, 0.9, 0.5],
                  [0.95, 0.8, 0.6],
                  [0.8, 0.7, 0.9],
                  [0.85, 0.9, 0.7]])
    ap, af = S.seq_ap_af(P, list("ABC"), list("ABACB"))
    assert ap == pytest.approx(np.mean([0.85, 0.9, 0.7]))
    # A: max rows 0..3 = 0.95 -> 0.10; C: max rows 3..3 = 0.9 -> 0.2; B trained last: excluded
    assert af == pytest.approx(np.mean([0.10, 0.20]))


def test_secondary_segments_and_metrics_on_a_synthetic_p2_run():
    from cgrl.analysis import secondary as M
    T = 100
    res = {"protocol": "P2", "method_id": "M1", "seed": 0, "eval_names": ["A", "B", "C"],
           "sequence": ["A", "B", "A", "C", "B"], "per_regime_transitions": [T] * 5, "change_times": [T, 2 * T, 3 * T, 4 * T],
           "transitions": 5 * T, "seconds": 5.0,
           "rows": {str(i): {"A": 0.9, "B": 0.8, "C": 0.7} for i in range(5)},
           "evals": [{"transitions": t, "tag": "x", "p": {"A": 0.9, "B": 0.8, "C": 0.7}} for t in range(0, 5 * T + 1, 50)]}
    segs, cols = M._segments(res)
    assert [c for _, _, c in segs] == ["A", "B", "A", "C", "B"] and segs[2] == (2 * T, 3 * T, "A")
    m = M.run_metrics(res, None)
    assert m["APl"] == pytest.approx(np.mean([0.9, 0.8, 0.9, 0.7, 0.8]))
    assert m["AMF"] == pytest.approx(0.0) and m["sec_per_1e6"] == pytest.approx(1e4)
    assert "FT" not in m                       # no scratch experts given
