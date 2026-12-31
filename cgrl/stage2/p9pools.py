"""Phase 9 test pools that Phase 1 did not build (Amendment 14).

TZOO_in     Topology Zoo graphs with 20-60 nodes (the training range), distinct up to WL hash.
TZOO_large  Topology Zoo graphs with 61-160 nodes, distinct up to WL hash.
NOISE_<F>   the 100 evaluation graphs of main family F (ER, BA, WS, SBM, GRID) with structural noise:
            k = round(m / 10) edge flips; each flip removes a uniformly chosen edge or adds a uniformly
            chosen non-edge (fair coin), seeded per graph. Optimum recomputed with CP-SAT.

Topology Zoo: github.com/sk2/topologyzoo (the dataset author's mirror; topology-zoo.org was unreachable
on 2026-12-20), commit e278b1b. Terms: free use, cite Knight et al., IEEE JSAC 2011. Each graph is made
undirected and simple (no self-loops, no parallel edges) and reduced to its largest connected component.

Usage: python -m cgrl.stage2.p9pools <tzoo_sources_dir> <cgrl_pools_root> <out_root> [workers]
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np

from ..graphs.build import EXACT_TIME_LIMIT_LARGE, EXACT_TIME_LIMIT_SMALL
from ..graphs.exact import exact_mvc, is_cover
from ..graphs.pools import graph_seed, load_pool, pack, save_npz, sha256_file, to_adjacency, unpack
from ..graphs.signatures import signature, wl_graph_hash
from ..heuristics import greedy_max_degree, two_approx_matching

TZOO_COMMIT = "e278b1bdaafea5dac33883bf9c97401db4cd7347"
MAIN = ("ER", "BA", "WS", "SBM", "GRID")
NOISE_RATE = 0.1


def tzoo_graphs(src: Path) -> list[tuple[str, nx.Graph]]:
    out = []
    for f in sorted(Path(src).glob("*.graphml")):
        G = nx.Graph(nx.read_graphml(f).to_undirected())
        G.remove_edges_from(list(nx.selfloop_edges(G)))
        if G.number_of_nodes() == 0:
            continue
        cc = max(nx.connected_components(G), key=len)
        H = nx.convert_node_labels_to_integers(G.subgraph(cc).copy(), ordering="sorted")
        out.append((f.stem, H))
    return out


def noisy(A: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    """A: (n, n) bool. Returns the noisy adjacency and the number of flips."""
    rng = np.random.default_rng(seed)
    A = A.copy()
    n = A.shape[0]
    m = int(np.triu(A, 1).sum())
    k = int(round(NOISE_RATE * m))
    for _ in range(k):
        iu, ju = np.triu_indices(n, 1)
        present = A[iu, ju]
        if rng.random() < 0.5 and present.any():
            idx = rng.choice(np.flatnonzero(present))
            A[iu[idx], ju[idx]] = A[ju[idx], iu[idx]] = False
        elif (~present).any():
            idx = rng.choice(np.flatnonzero(~present))
            A[iu[idx], ju[idx]] = A[ju[idx], iu[idx]] = True
    return A, k


def _solve(item):
    name, idx, A, n_max = item
    n = A.shape[0]
    tl = EXACT_TIME_LIMIT_SMALL if n <= 60 else EXACT_TIME_LIMIT_LARGE
    g = greedy_max_degree(A)
    cover, obj, lb, optimal = exact_mvc(A, time_limit=tl, seed=0, hint=g)
    mcov, msize = two_approx_matching(A, np.random.default_rng(graph_seed(name, "eval-match", idx)))
    full = np.zeros((n_max, n_max), dtype=bool); full[:n, :n] = A
    cpad = np.zeros(n_max, dtype=bool); cpad[:n] = cover
    return {"adj": pack(full), "n": n, "sig": signature(A), "wl_hash": wl_graph_hash(A), "opt": obj, "lb": lb,
            "optimal": optimal, "cover": np.packbits(cpad), "greedy": int(g.sum()), "matching": msize,
            "approx2": int(mcov.sum()), "valid": bool(is_cover(A, cover) and obj <= g.sum() and obj >= msize),
            "in_train": False}


def _arrays(recs):
    keys = ["adj", "n", "sig", "wl_hash", "opt", "lb", "optimal", "cover", "greedy", "matching", "approx2",
            "valid", "in_train"]
    arr = {k: np.array([r[k] for r in recs]) for k in keys}
    arr["n"] = arr["n"].astype(np.int16)
    arr["sig"] = arr["sig"].astype(np.float32)
    arr["wl_hash"] = arr["wl_hash"].astype(np.uint64)
    return arr


def build(tzoo_src, pools_root, out_root, workers=8) -> dict:
    out_root = Path(out_root)
    items, info = {}, {}
    # Topology Zoo, distinct up to WL hash (dated versions of the same network are often identical)
    seen, kept = {}, {"TZOO_in": [], "TZOO_large": []}
    for name, G in tzoo_graphs(tzoo_src):
        n = G.number_of_nodes()
        key = "TZOO_in" if 20 <= n <= 60 else "TZOO_large" if 60 < n <= 160 else None
        if key is None:
            continue
        A = to_adjacency(G, n)
        h = wl_graph_hash(A)
        if h in seen:
            continue
        seen[h] = name
        kept[key].append((name, A))
    for key, lst in kept.items():
        n_max = 60 if key == "TZOO_in" else 160
        items[key] = [(key, i, A, n_max) for i, (_, A) in enumerate(lst)]
        info[key] = {"graphs": [nm for nm, _ in lst]}
    # structural noise on the main families' evaluation graphs
    for fam in MAIN:
        z = load_pool(Path(pools_root) / "eval" / f"{fam}.npz")
        A_all = unpack(z["adj"], 60)
        lst, flips = [], []
        for i, (A, n) in enumerate(zip(A_all, z["n"])):
            B, k = noisy(A[:n, :n], graph_seed(f"NOISE_{fam}", "noise", i))
            lst.append((f"NOISE_{fam}", i, B, 60)); flips.append(k)
        items[f"NOISE_{fam}"] = lst
        info[f"NOISE_{fam}"] = {"source": f"eval/{fam}.npz", "mean_flips": float(np.mean(flips))}
    allitems = [it for lst in items.values() for it in lst]
    with Pool(workers) as p:
        solved = p.map(_solve, allitems, chunksize=4)
    by = {}
    for it, r in zip(allitems, solved):
        by.setdefault(it[0], []).append(r)
    manifest = {"tzoo_commit": TZOO_COMMIT, "noise_rate": NOISE_RATE, "pools": {}}
    for key, recs in by.items():
        arr = _arrays(recs)
        path = out_root / "eval" / f"{key}.npz"
        save_npz(path, **arr)
        manifest["pools"][key] = {**info[key], "count": len(recs), "n_min": int(arr["n"].min()),
                                  "n_max": int(arr["n"].max()), "proven_optimal": int(arr["optimal"].sum()),
                                  "all_valid": bool(arr["valid"].all()), "sha256": sha256_file(path)}
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    a = sys.argv[1:]
    print(json.dumps(build(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 8), indent=1)[:4000])
