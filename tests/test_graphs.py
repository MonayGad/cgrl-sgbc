"""Phase 1 validation: generators, packing, signatures, exact MVC, heuristics."""
import itertools

import networkx as nx
import numpy as np
import pytest

from cgrl.config import all_regimes, load_configs
from cgrl.graphs.build import drift_regimes
from cgrl.graphs.exact import exact_mvc, is_cover
from cgrl.graphs.generators import generate
from cgrl.graphs.pools import graph_seed, pack, to_adjacency, unpack
from cgrl.graphs.signatures import DIM, SLICES, select, signature, wl_graph_hash
from cgrl.heuristics import greedy_max_degree, two_approx_matching

CFG = load_configs()
REGIMES = {k: v for k, v in all_regimes(CFG["families"]).items() if v["generator"] != "topology_zoo"}
REGIMES.update(drift_regimes(CFG))


def _graphs(spec, k, regime="t"):
    return [generate(spec, np.random.default_rng(graph_seed(regime, "test", i)), (20, 60)) for i in range(k)]


@pytest.mark.parametrize("name", sorted(REGIMES))
def test_every_regime_generates_valid_graphs(name):
    spec = REGIMES[name]
    lo, hi = spec.get("n_range", (20, 60))
    for G in _graphs(spec, 15, name):
        n = G.number_of_nodes()
        assert G.number_of_edges() > 0
        assert set(G.nodes()) == set(range(n))
        assert nx.number_of_selfloops(G) == 0
        if spec["generator"] != "ring_of_cliques_noisy":
            assert lo <= n <= hi
        else:
            assert lo - 4 < n <= hi


@pytest.mark.parametrize("name", ["ER", "BA", "WS", "SBM"])
def test_main_families_mean_degree_near_4(name):
    md = np.mean([2 * G.number_of_edges() / G.number_of_nodes() for G in _graphs(REGIMES[name], 200, name)])
    assert abs(md - 4) <= 0.3, md


def test_local_edits_change_the_graph_in_the_expected_direction():
    base = REGIMES["INTACT"]
    e = {r: np.mean([G.number_of_edges() for G in _graphs(REGIMES[r], 100, "same")]) for r in
         ("INTACT", "LOCAL10", "LOCAL30", "REPAIR")}
    assert e["LOCAL30"] < e["LOCAL10"] < e["INTACT"] < e["REPAIR"]
    assert base["params"]["mode"] == "intact"


def test_generation_is_deterministic_and_splits_differ():
    spec = REGIMES["BA"]
    a = generate(spec, np.random.default_rng(graph_seed("BA", "train", 7)))
    b = generate(spec, np.random.default_rng(graph_seed("BA", "train", 7)))
    c = generate(spec, np.random.default_rng(graph_seed("BA", "eval", 7)))
    assert nx.utils.graphs_equal(a, b)
    assert not nx.utils.graphs_equal(a, c)


def test_pack_roundtrip():
    G = _graphs(REGIMES["SBM"], 1)[0]
    A = to_adjacency(G, 60)
    p = pack(A)
    assert p.shape == (450,) and p.dtype == np.uint8
    assert np.array_equal(unpack(p[None], 60)[0], A)


@pytest.mark.parametrize("name", ["ER", "BA", "GRID", "RoC"])
def test_signature_and_wl_hash_are_permutation_invariant(name):
    G = _graphs(REGIMES[name], 1)[0]
    n = G.number_of_nodes()
    A = to_adjacency(G, 60)[:n, :n]
    perm = np.random.default_rng(0).permutation(n)
    B = A[np.ix_(perm, perm)]
    np.testing.assert_allclose(signature(A), signature(B), atol=1e-6)
    assert wl_graph_hash(A) == wl_graph_hash(B)


def test_signature_layout_and_normalization():
    G = _graphs(REGIMES["WS"], 1)[0]
    n = G.number_of_nodes()
    s = signature(to_adjacency(G, 60)[:n, :n])
    assert s.shape == (DIM,)
    for part, sl in SLICES.items():
        assert abs(s[sl].sum() - 1.0) < 1e-5, part
    assert select(s[None], "spectral").shape == (1, 20)
    assert select(s[None], "degree_clustering").shape == (1, 26)


def test_signatures_separate_families():
    """Mean signatures of different families must differ more than two halves of the same family."""
    sig = {r: np.stack([signature(to_adjacency(G, 60)[:G.number_of_nodes(), :G.number_of_nodes()])
                        for G in _graphs(REGIMES[r], 60, r)]) for r in ("ER", "BA", "GRID")}
    within = np.linalg.norm(sig["ER"][:30].mean(0) - sig["ER"][30:].mean(0))
    for other in ("BA", "GRID"):
        assert np.linalg.norm(sig["ER"].mean(0) - sig[other].mean(0)) > 3 * within


def _brute_mvc(A):
    n = A.shape[0]
    for k in range(n + 1):
        for S in itertools.combinations(range(n), k):
            c = np.zeros(n, bool); c[list(S)] = True
            if is_cover(A, c):
                return k


def test_exact_mvc_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(30):
        n = int(rng.integers(4, 12))
        G = nx.gnp_random_graph(n, 0.35, seed=int(rng.integers(1 << 30)))
        A = to_adjacency(G, n)
        cover, obj, lb, optimal = exact_mvc(A)
        assert optimal and is_cover(A, cover) and obj == cover.sum() == _brute_mvc(A) == lb


def test_heuristics_are_valid_and_bound_opt():
    for G in _graphs(REGIMES["ER"], 20):
        n = G.number_of_nodes()
        A = to_adjacency(G, 60)[:n, :n]
        g = greedy_max_degree(A)
        m_cov, m = two_approx_matching(A, np.random.default_rng(0))
        _, opt, _, optimal = exact_mvc(A, hint=g)
        assert optimal and is_cover(A, g) and is_cover(A, m_cov)
        assert m <= opt <= g.sum() and m_cov.sum() == 2 * m


def test_dedup_hash_separates_regular_graphs():
    """1-WL alone gives every d-regular graph of size n the same hash; ours must not."""
    hashes = set()
    for i in range(50):
        G = nx.random_regular_graph(4, 40, seed=i)
        hashes.add(wl_graph_hash(to_adjacency(G, 40)))
    assert len(hashes) >= 49
    G = nx.random_regular_graph(4, 40, seed=0)
    A = to_adjacency(G, 40)
    perm = np.random.default_rng(3).permutation(40)
    assert wl_graph_hash(A) == wl_graph_hash(A[np.ix_(perm, perm)])
    ring = to_adjacency(nx.circulant_graph(30, [1, 2]), 30)        # WS beta=0: truly one graph per n
    perm = np.random.default_rng(4).permutation(30)
    assert wl_graph_hash(ring) == wl_graph_hash(ring[np.ix_(perm, perm)])
