"""Graph generators for every regime in configs/families.yaml.

Every generator takes (n, rng, **params) and returns an undirected simple
networkx.Graph with nodes relabelled 0..n'-1 in a RANDOM order (so node index
carries no structural information). n' == n except where a family cannot hit n
exactly (ring_of_cliques_noisy uses a multiple of the clique size).

`rng` is a numpy Generator; networkx functions get integer seeds drawn from it,
so a graph is fully determined by the seed of `rng`.
"""
from __future__ import annotations

import math
from collections import deque

import networkx as nx
import numpy as np


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _relabel_random(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    nodes = list(G.nodes())
    perm = rng.permutation(len(nodes))
    mapping = {v: int(perm[i]) for i, v in enumerate(nodes)}
    H = nx.relabel_nodes(G, mapping)
    out = nx.Graph()
    out.add_nodes_from(range(len(nodes)))
    out.add_edges_from(H.edges())
    return out


# --------------------------------------------------------------------------- families
def erdos_renyi(n, rng, mean_degree):
    p = min(1.0, mean_degree / (n - 1))
    return nx.gnp_random_graph(n, p, seed=_seed(rng))


def barabasi_albert(n, rng, m):
    return nx.barabasi_albert_graph(n, m, seed=_seed(rng))


def watts_strogatz(n, rng, k, beta):
    return nx.connected_watts_strogatz_graph(n, k, beta, tries=200, seed=_seed(rng))


def sbm(n, rng, blocks, mean_degree, ratio_out_in):
    sizes = [n // blocks + (1 if i < n % blocks else 0) for i in range(blocks)]
    b = n / blocks
    # expected degree of a node: p_in (b - 1) + p_out (n - b), with p_out = r p_in
    p_in = min(1.0, mean_degree / ((b - 1) + ratio_out_in * (n - b)))
    p_out = min(1.0, ratio_out_in * p_in)
    P = [[p_in if i == j else p_out for j in range(blocks)] for i in range(blocks)]
    return nx.stochastic_block_model(sizes, P, seed=_seed(rng))


def grid_deleted(n, rng, delete_frac):
    """2-D grid with at least `delete_frac` of its nodes deleted at random, exactly n nodes kept."""
    n0 = math.ceil(n / (1.0 - delete_frac))
    rows = max(2, int(math.floor(math.sqrt(n0))))
    cols = math.ceil(n0 / rows)
    G = nx.grid_2d_graph(rows, cols)
    nodes = list(G.nodes())
    order = rng.permutation(len(nodes))
    n_del = len(nodes) - n                     # >= round(delete_frac * rows * cols)
    G.remove_nodes_from([nodes[i] for i in order[:n_del]])
    return G


def _bfs_ball(G: nx.Graph, rng: np.random.Generator, size: int) -> list:
    nodes = list(G.nodes())
    seen, ball = set(), []
    starts = deque(int(i) for i in rng.permutation(len(nodes)))
    while len(ball) < size and starts:
        s = nodes[starts.popleft()]
        if s in seen:
            continue
        q = deque([s]); seen.add(s)
        while q and len(ball) < size:
            v = q.popleft(); ball.append(v)
            nbrs = list(G.neighbors(v))
            for i in rng.permutation(len(nbrs)):
                u = nbrs[int(i)]
                if u not in seen:
                    seen.add(u); q.append(u)
    return ball


def erdos_local_edit(n, rng, mean_degree, mode, ball_frac=0.33, fail_frac=0.0, add_frac=0.0):
    """ER base graph with a LOCAL edit inside a random BFS ball covering ball_frac of the nodes.

    fail:   delete fail_frac of the edges incident to the ball (at least one endpoint inside)
    repair: keep all edges and add add_frac x (#incident edges) new random edges inside the ball
    intact: no edit
    """
    G = erdos_renyi(n, rng, mean_degree)
    if mode == "intact":
        return G
    ball = set(_bfs_ball(G, rng, max(2, math.ceil(ball_frac * n))))
    incident = [e for e in G.edges() if e[0] in ball or e[1] in ball]
    if mode == "fail":
        k = int(round(fail_frac * len(incident)))
        idx = rng.permutation(len(incident))[:k]
        G.remove_edges_from([incident[int(i)] for i in idx])
    elif mode == "repair":
        k = int(round(add_frac * len(incident)))
        bl = sorted(ball)
        cand = [(u, v) for i, u in enumerate(bl) for v in bl[i + 1:] if not G.has_edge(u, v)]
        idx = rng.permutation(len(cand))[:k]
        G.add_edges_from([cand[int(i)] for i in idx])
    else:
        raise ValueError(mode)
    return G


def random_geometric(n, rng, mean_degree):
    r = math.sqrt(mean_degree / (math.pi * (n - 1)))
    return nx.random_geometric_graph(n, r, seed=_seed(rng))


def powerlaw_cluster(n, rng, m, p_triangle):
    return nx.powerlaw_cluster_graph(n, m, p_triangle, seed=_seed(rng))


def ring_of_cliques_noisy(n, rng, clique_size, rewire_frac):
    num = max(3, n // clique_size)
    G = nx.ring_of_cliques(num, clique_size)
    nswap = int(round(rewire_frac * G.number_of_edges()))
    if nswap:
        nx.double_edge_swap(G, nswap=nswap, max_tries=100 * nswap + 100, seed=_seed(rng))
    return G


def random_regular(n, rng, d):
    return nx.random_regular_graph(d, n, seed=_seed(rng))


def topology_zoo(n, rng, **_):
    raise NotImplementedError(
        "Topology Zoo graphs are loaded from files (separate dataset cgrl-tzoo, built before Phase 9 "
        "after the license is checked); they are not generated."
    )


GENERATORS = {
    "erdos_renyi": erdos_renyi,
    "barabasi_albert": barabasi_albert,
    "watts_strogatz": watts_strogatz,
    "sbm": sbm,
    "grid_deleted": grid_deleted,
    "erdos_local_edit": erdos_local_edit,
    "random_geometric": random_geometric,
    "powerlaw_cluster": powerlaw_cluster,
    "ring_of_cliques_noisy": ring_of_cliques_noisy,
    "random_regular": random_regular,
    "topology_zoo": topology_zoo,
}


def generate(spec: dict, rng: np.random.Generator, default_n_range=(20, 60), max_tries: int = 100) -> nx.Graph:
    """Draw one graph for a regime spec {generator, params, [n_range]}; rejects edgeless graphs."""
    lo, hi = spec.get("n_range", default_n_range)
    fn = GENERATORS[spec["generator"]]
    for _ in range(max_tries):
        n = int(rng.integers(lo, hi + 1))
        G = fn(n, rng, **spec.get("params", {}))
        if G.number_of_edges() > 0:
            return _relabel_random(G, rng)
    raise RuntimeError(f"could not generate a non-empty graph for {spec}")
