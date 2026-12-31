"""Diagnosis (2026-12-17, before any N02 run, no training): how good are untrained policies and
simple rules on MVC, per family, compared with greedy and the optimum? CPU only.

    python results/diagnosis/diag_random.py  -> results/diagnosis/diag_random.json
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cgrl.config import load_configs
from cgrl.env.streams import GraphPool
from cgrl.graphs.build import _collect, _run, _units
from cgrl.models.policy import ActorCritic
from cgrl.rl.evaluate import rollout_covers

torch.set_num_threads(4)
P = ROOT / "data" / "cgrl-pools"
SEEDS = range(20)


def grid0_eval():
    cfg = load_configs()
    spec = {"generator": "grid_deleted", "params": {"delete_frac": 0.0}}
    ev, _ = _collect(_run(_units("eval", {"GRID_d0.0": (spec, 100)}, cfg), 4, set()), "eval")
    return GraphPool.from_arrays("GRID_d0.0", ev["GRID_d0.0"], 60)


def rule(name, gen=None):
    def f(x, R, valid, mask):
        rdeg = R.sum(-1).float()
        if name == "random":
            s = torch.rand(rdeg.shape, generator=gen)
        elif name == "greedy":                 # max residual degree, ties by lowest index
            s = rdeg
        elif name == "min_degree":
            s = -rdeg
        elif name == "leaf_greedy":            # neighbour of a residual leaf first, then max degree
            leaf = (rdeg == 1).float()
            s = 1000.0 * (R.float() @ leaf.unsqueeze(-1)).squeeze(-1) + rdeg
        return torch.where(mask, s, torch.full_like(s, -1e9))
    return f


def p_of(pool, sizes):
    return float((pool.opt.float() / sizes.float()).mean())


def agreement(pol, pool):
    """Per step, how often an untrained policy picks a max-residual-degree node / a leaf neighbour."""
    from cgrl.env.mvc_batched import BatchedMVCEnv
    env = BatchedMVCEnv(len(pool), pool.n_max); env.load(pool.A, pool.n)
    g = l = tot = 0
    with torch.no_grad():
        for _ in range(pool.n_max):
            x, R, v, m = env.observe()
            act = env.active
            if not bool(act.any()):
                break
            a = pol(x, R, v, m)[0].argmax(-1)
            rdeg = R.sum(-1)
            leafn = (R.float() @ (rdeg == 1).float().unsqueeze(-1)).squeeze(-1) > 0
            ra = rdeg.gather(1, a[:, None]).squeeze(1)
            g += int(((ra == rdeg.masked_fill(~m, -1).max(-1).values) & act).sum())
            has_leaf = (leafn & m).any(-1)
            l += int((leafn.gather(1, a[:, None]).squeeze(1) & has_leaf & act).sum())
            tot += int(act.sum())
            env.step(a)
    return g / tot, l / tot


def main():
    names = {"main": ["ER", "BA", "WS", "SBM", "GRID"], "tuning": ["RGG", "PLC", "RoC"],
             "density_ER": ["ER_d2", "ER_d3", "ER", "ER_d6", "ER_d8"], "BA_m": ["BA_m1", "BA", "BA_m3", "BA_m4", "BA_m5"],
             "SBM_r": ["SBM_r0.05", "SBM", "SBM_r0.3", "SBM_r0.6", "SBM_r1.0"],
             "WS_beta": ["WS_b0.0", "WS", "WS_b0.3", "WS_b0.6", "WS_b1.0"],
             "size_ER": ["ER_n20_30", "ER_n50_60", "ER_n80", "ER_n160"], "other": ["RR4", "INTACT", "REPAIR"]}
    out, t0 = {}, time.time()
    pools = {}
    for grp, ns in names.items():
        for n in ns:
            if n in pools:
                continue
            nm = 160 if n.endswith(("n80", "n160")) else 60
            pools[n] = GraphPool.load(P, "eval", n, n_max=nm)
    pools["GRID_d0.0"] = grid0_eval()
    names["fallback"] = ["WS_b0.0", "GRID_d0.0"]
    for n, pool in pools.items():
        r = {"n_graphs": len(pool), "mean_n": float(pool.n.float().mean()),
             "mean_degree": float(pool.A.float().sum((1, 2)).mean() / pool.n.float().mean())}
        r["greedy_precomputed"] = float((pool.opt.float() / pool.greedy.float()).mean())
        for rl in ("greedy", "min_degree", "leaf_greedy"):
            r[rl] = p_of(pool, rollout_covers(None, pool.A, pool.n, score_fn=rule(rl)))
        r["random_legal"] = float(np.mean([p_of(pool, rollout_covers(None, pool.A, pool.n,
                                  score_fn=rule("random", torch.Generator().manual_seed(s)))) for s in range(5)]))
        for enc in ("gin_dense", "mlp_node"):
            ps = []
            for s in SEEDS:
                torch.manual_seed(s)
                ps.append(p_of(pool, rollout_covers(ActorCritic(enc), pool.A, pool.n)))
            ps = np.array(ps)
            r[enc] = {"median": float(np.median(ps)), "max": float(ps.max()), "min": float(ps.min()),
                      "best_seed": int(ps.argmax()), "frac_ge_greedy": float((ps >= r["greedy_precomputed"] - 1e-9).mean()),
                      "frac_ge_0.95": float((ps >= 0.95).mean()), "all": [round(float(v), 4) for v in ps]}
        out[n] = r
        print(f"[{time.time()-t0:5.0f}s] {n:10s} deg {r['mean_degree']:.2f} | random {r['random_legal']:.3f} "
              f"min_deg {r['min_degree']:.3f} greedy {r['greedy_precomputed']:.3f} leaf {r['leaf_greedy']:.3f} | "
              f"GIN med {r['gin_dense']['median']:.3f} max {r['gin_dense']['max']:.3f} (>=greedy {r['gin_dense']['frac_ge_greedy']:.2f}) | "
              f"MLP med {r['mlp_node']['median']:.3f} max {r['mlp_node']['max']:.3f}", flush=True)
    # what the best untrained GIN does, step by step, on the main families
    torch.manual_seed(int(np.argmax(out["ER"]["gin_dense"]["all"])))
    best = ActorCritic("gin_dense")
    out["_best_init_agreement"] = {n: dict(zip(("picks_max_residual_degree", "picks_leaf_neighbour_when_one_exists"),
                                               agreement(best, pools[n]))) for n in names["main"] + ["GRID_d0.0"]}
    print(json.dumps(out["_best_init_agreement"], indent=1))
    out["_groups"] = names
    (Path(__file__).parent / "diag_random.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
