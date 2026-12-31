"""Checks of pre-registration Amendment 17 and 18 (post hoc, no training).

python -m cgrl.analysis.audit17 replay|gen|stats|memory|c1   (writes results/audit17/*.json)
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "audit17"
ROOT = REPO / "data" / "cgrl-pools"
FAMS = ["ER", "BA", "WS", "SBM", "GRID"]
SIZES = {"n40_120": (40, 120), "n80_250": (80, 250), "n160_500": (160, 500)}
PER_UPDATE, STEP, U = 370, 16 * 512, 61


# ---------------------------------------------------------------- detector replays
_SIG = {}


def _pool(name):
    """A GraphPool that carries signatures only (the detector reads nothing else)."""
    import torch
    from ..env.streams import GraphPool
    if name not in _SIG:
        src = OUT / "sig" / f"{name}.npy"
        s = np.load(src) if src.exists() else np.load(ROOT / "train" / f"{name}.npz")["sig"]
        k = len(s)
        _SIG[name] = GraphPool(name, torch.zeros(k, 1, 1, dtype=torch.bool), torch.ones(k, dtype=torch.long),
                               torch.from_numpy(s.astype(np.float32)), clust=torch.zeros(k, 1))
    return _SIG[name]


FLOOR = 1 / 60                       # Amendment 18


def _fast_mmd(X, Y, bw):
    """Same biased MMD^2 as cl.sgbc.mmd2_rbf for two (n, d) sets, by matrix products."""
    import torch
    g = -0.5 / bw ** 2
    x2, y2 = X.pow(2).sum(1), Y.pow(2).sum(1)
    k = lambda a, b, a2, b2: torch.exp(((a2[:, None] + b2[None]) - 2 * a @ b.T).clamp_(min=0).mul_(g)).mean()
    return k(X, X, x2, x2) + k(Y, Y, y2, y2) - 2 * k(X, Y, x2, y2)


def _fast_class(floor):
    import torch
    from ..cl import sgbc

    class Fast(sgbc.SGBC):
        @torch.no_grad()
        def calibrate(self, n_cal):
            S = self._raw(self.cal_gid[:n_cal])
            if self.mu is None:
                self.mu, self.sd = S.mean(0), S.std(0) + 1e-6
                if floor:
                    self.sd = self.sd.clamp(min=floor)
            S = (S - self.mu) / self.sd
            sub = S[torch.randperm(len(S), generator=self.gen)[:2000]]
            d = torch.cdist(sub, sub)
            self.bw = float(d[torch.triu(torch.ones_like(d, dtype=torch.bool), 1)].median().clamp(min=1e-6))
            half = min(self.W, len(S) // 2)
            s2 = S.pow(2).sum(1)
            K = torch.exp((s2[:, None] + s2[None] - 2 * S @ S.T).clamp_(min=0).mul_(-0.5 / self.bw ** 2))
            v = []
            for _ in range(self.cal_draws):                 # u' K u with +1 / -1 weights = n^2 MMD^2
                q = torch.randperm(len(S), generator=self.gen)[:2 * half]
                u = torch.zeros(len(S)); u[q[:half]] = 1.0; u[q[half:]] = -1.0
                v.append(u)
            V = torch.stack(v)
            self.tau = float(torch.quantile(((V @ K) * V).sum(1) / half ** 2, self.q))
            self.protos[0] = S[:self.W].clone()
            if self.sig_mean is None:
                last = S[max(0, n_cal - self.W):n_cal]
                self.win[:len(last)] = last
                self.count.fill_(len(last))
            self._update_weights()
    return Fast


def _detector(variant, cal_t, seed, pools, weights=None, exact=False):
    import torch
    from ..cl import sgbc
    if exact:
        SGBC = sgbc.SGBC
    else:
        sgbc.mmd2_rbf = _fast_mmd
        SGBC = _fast_class(FLOOR if variant == "calibration+floor" else 0)
    from ..env.streams import GraphStream
    z = np.load(ROOT / "sig_norm.npz")
    kw = dict(sig_mean=z["mean"], sig_std=z["std"]) if variant == "frozen" else {}
    m = SGBC(seed=seed, calibration_transitions=cal_t, **kw)
    tr = type("Tr", (), {})()
    tr.dev, tr.transitions, tr.policy = torch.device("cpu"), 0, None
    tr.env = type("E", (), {})()
    tr.env.B, tr.env.N, tr.env.stream = 512, 60, GraphStream(pools, seed=seed, weights=weights)
    m.bind(tr)
    return m, tr


def _feed(m, tr):
    import torch
    ids = tr.env.stream.sample(PER_UPDATE)[3]
    tr.transitions += STEP
    m.on_episode_end(torch.ones(PER_UPDATE, dtype=torch.bool), ids, None, tr.transitions)
    m.on_update_end({})


def replay(job):
    import torch
    torch.set_num_threads(1)
    from ..cl.runner import build_schedule
    from ..config import load_configs
    from .metrics import detection_quality
    kind, variant, cal_t, order, seed = job["kind"], job["variant"], job["cal_t"], job["order"], job["seed"]
    cfg = load_configs()
    orders = cfg["protocols"]["P1"]["orders"]
    if kind in ("P1", "P2", "P3", "P4"):
        steps = [(s.pools, s.weights) for s in build_schedule(kind, order, cfg, U)]
    elif kind == "LONG":
        steps = [((f,), None) for _ in range(5) for f in orders[order] for _ in range(U)]
    elif kind.startswith("SIZE_"):
        steps = [((f"{f}_{kind[5:]}",), None) for f in orders[order] for _ in range(U)]
    elif kind.startswith("STAT_"):
        steps = [((kind[5:],), None)] * (5 * U)
    m = tr = prev = None
    changes = []
    for p, w in steps:
        if m is None:
            m, tr = _detector(variant, cal_t, seed, [_pool(n) for n in p], w, job.get("exact", False))
        elif (p, w) != prev:
            tr.env.stream.set_pools([_pool(n) for n in p], w)
            if kind != "P3":
                changes.append(tr.transitions)
        prev = (p, w)
        _feed(m, tr)
    r = dict(job, tau=m.tau, bw=m.bw, detections=list(m.detections), changes=changes, total=tr.transitions,
             n_protos=len(m.protos))
    if kind != "P3":
        r.update(detection_quality(changes, m.detections, tr.transitions))
    return r


def run_replays(workers=7):
    J = lambda k, v, c, o, s: dict(kind=k, variant=v, cal_t=c, order=o, seed=s)
    jobs = []
    for v in ("frozen", "calibration", "calibration+floor"):
        for s in range(5):
            jobs += [J(k, v, 100_000, o, s) for o in range(3)
                     for k in ["P1", "P2", "P3", "P4", "LONG"] + [f"SIZE_{z}" for z in SIZES]]
            jobs += [J("P3", v, 40_000, o, s) for o in range(3)]
            jobs += [J(f"STAT_{f}", v, 100_000, 0, s) for f in FAMS]
    jobs.sort(key=lambda j: j["kind"] != "LONG")
    print(len(jobs), "jobs", flush=True)
    t = time.time()
    with Pool(workers) as p:
        res = p.map(replay, jobs, chunksize=1)
    (OUT / "replay.json").write_text(json.dumps({"seconds": time.time() - t, "runs": res}))
    print(len(res), "replays", round(time.time() - t), "s")


# ---------------------------------------------------------------- larger graphs
def _gen(a):
    import networkx as nx
    from ..config import load_configs
    from ..graphs.generators import generate
    from ..graphs.signatures import signature
    fam, size, chunk, k = a
    spec = dict(load_configs()["families"]["main"][fam], n_range=list(SIZES[size]))
    rng = np.random.default_rng([20261223, FAMS.index(fam), list(SIZES).index(size), chunk])
    out, sec, ns = [], 0.0, []
    for _ in range(k):
        G = generate(spec, rng)
        A = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes())) > 0
        t = time.perf_counter(); out.append(signature(A)); sec += time.perf_counter() - t; ns.append(len(A))
    return fam, size, chunk, np.stack(out), sec, ns


def run_gen(workers=7):
    (OUT / "sig").mkdir(parents=True, exist_ok=True)
    jobs = [(f, z, c, 100) for z in reversed(SIZES) for f in FAMS for c in range(15)]
    with Pool(workers) as p:
        res = p.map(_gen, jobs, chunksize=1)
    rep = {}
    for z in SIZES:
        rs = [r for r in res if r[1] == z]
        rep[z] = {"ms_per_signature": 1000 * sum(r[4] for r in rs) / (100 * len(rs)),
                  "mean_n": float(np.mean([n for r in rs for n in r[5]]))}
        for f in FAMS:
            np.save(OUT / "sig" / f"{f}_{z}.npy", np.concatenate([r[3] for r in sorted(rs, key=lambda r: r[2]) if r[0] == f]))
    (OUT / "sizes.json").write_text(json.dumps(rep, indent=1)); print(rep)


# ---------------------------------------------------------------- statistics
def run_stats():
    from scipy import stats
    from .stage2 import diff_ci, holm
    per = json.loads((REPO / "results/phase8/final_analysis.json").read_text())["per_run"]
    keys = [(o, s) for o in range(3) for s in range(5)]
    get = lambda m, p, q: np.array([per[f"{m}|{p}|o{o}|s{s}"][q] for o, s in keys])
    PR = ["P1", "P2", "P3", "P4", "C1"]

    def seed_level(a, b):
        d = (a - b).reshape(3, 5).mean(0)
        sd = float(d.std(ddof=1)); h = stats.t.ppf(0.975, 4) * sd / 5 ** 0.5
        return {"mean": float(d.mean()), "ci": [float(d.mean() - h), float(d.mean() + h)], "sd": sd,
                "p": float(stats.ttest_1samp(d, 0).pvalue)}

    ni = []
    for m, ref, ps in [("M11", "M7", PR), ("M11", "M9", PR), ("M11", "A2", ["P1", "P3"]),
                       ("M11-L1", "M7", ["P1", "P3", "C1"]), ("M11-L1", "M9", ["P1", "P3", "C1"])]:
        for p in ps:
            a, b = get(m, p, "AP"), get(ref, p, "AP")
            d, lo, hi = diff_ci(a, b, keys); s = seed_level(a, b)
            ni.append({"m": m, "ref": ref, "p": p, "boot": [d, lo, hi], "seed": s,
                       "margin_boot": max(0.0, -lo), "margin_seed": max(0.0, -s["ci"][0])})
    comp = {}
    refs = [f"M{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14)]
    for q in ("AP", "AF"):
        rows = [dict(ref=r, proto=p, **seed_level(get("M11", p, q), get(r, p, q))) for r in refs for p in PR]
        for r, h in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = h
            better = r["mean"] > 0 if q == "AP" else r["mean"] < 0
            r["ci_sign"] = 0 if r["ci"][0] <= 0 <= r["ci"][1] else (1 if better else -1)
        comp[q] = rows

    def power(delta, sd, n):
        nc, tc = delta / (sd / n ** 0.5), stats.t.ppf(0.975, n - 1)
        return stats.nct.sf(tc, n - 1, nc) + stats.nct.cdf(-tc, n - 1, nc)

    def mdd(sd, n=5):
        lo, hi = 0.0, 20 * sd
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if power(mid, sd, n) >= 0.8 else (mid, hi)
        return hi
    sens = {}
    for p in PR:
        sds = {r["ref"]: r["sd"] for r in comp["AP"] if r["proto"] == p and r["ref"] != "M2"}
        med = float(np.median(list(sds.values())))
        need = {str(d): next((n for n in range(3, 2001) if power(d, med, n) >= 0.8), None) for d in (0.002, 0.005)}
        sens[p] = {"median_sd_gnn": med, "mdd80_n5": mdd(med), "mdd80_vs_M7": mdd(sds["M7"]), "mdd80_vs_M9": mdd(sds["M9"]),
                   "seeds_needed": need}
    (OUT / "stats.json").write_text(json.dumps({"noninferiority": ni, "seed_level": comp, "sensitivity": sens}, indent=1))


# ---------------------------------------------------------------- memory
def _bytes(x):
    import torch
    if torch.is_tensor(x):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_bytes(v) for k, v in x.items() if k != "gen")
    if isinstance(x, (list, tuple)):
        return sum(_bytes(v) for v in x)
    return 0


def run_memory():
    import torch
    from ..cl.methods import make_method
    from ..config import load_configs
    from ..env.mvc_batched import BatchedMVCEnv
    from ..env.streams import GraphPool, GraphStream
    from ..models.policy import ActorCritic
    from ..rl.ppo import PPOTrainer
    cfg = load_configs(); z = np.load(ROOT / "sig_norm.npz"); out = {}
    pools = [GraphPool.load(ROOT, "train", f, limit=2000) for f in FAMS]
    for mid in ("M3", "M7", "M9", "M11", "M13"):
        torch.manual_seed(0)
        m, enc, ov = make_method(mid, cfg, 0, sig_norm=z)
        env = BatchedMVCEnv(512, 60, stream=GraphStream([pools[0]], seed=0))
        tr = PPOTrainer(ActorCritic(enc), env, dict(cfg["ppo"]["ppo"], **ov), m, seed=0)
        rows = []
        for k in range(5):
            env.stream.set_pools([pools[k]])
            info = {"name": FAMS[k], "updates": U, "n_regimes": 5, "transitions": k * U * STEP}
            if m.uses_boundaries == "oracle":
                m.on_regime_start(k, info)
            elif k > 0:                               # same storage path as after a detection
                m.close(m.cur); m.cur = k; m.res[k] = m._new_res(k)
                if mid == "M11":
                    m.protos[k] = m.window().clone()
            for i in range(200):                      # 102,400 states: every reservoir is full
                gid = env.stream.sample(512)[3]; sel = torch.rand(512, 60) < 0.2
                m.on_rollout_step({"gid": gid, "sel": sel, "t": (k + 1) * U * STEP - 1, "logits": torch.randn(512, 60)})
                if mid == "M11":
                    m.on_episode_end(torch.ones(512, dtype=torch.bool), gid, None, 0)
            if mid == "M11" and k == 0:
                m.calibrate(100_000)
            st = m.state_dict()
            parts = {a: _bytes(b) for a, b in st.items() if a != "gen" and _bytes(b)}
            rows.append({"closed": k, "bytes": sum(parts.values()), "parts": parts})
        out[mid] = rows
        print(mid, [round(r["bytes"] / 1024) for r in rows], rows[-1]["parts"])
    out["network_bytes"] = sum(p.numel() * p.element_size() for p in ActorCritic("gin_dense").parameters())
    tr = np.load(ROOT / "train" / "ER.npz")
    out["M10_pool_bytes_per_regime"] = int(tr["adj"].nbytes + tr["n"].nbytes)
    out["graph_bytes"] = int(tr["adj"][0].nbytes)
    print(out["network_bytes"], out["M10_pool_bytes_per_regime"], out["graph_bytes"])
    (OUT / "memory.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- C1
def run_c1():
    d = json.loads((REPO / "results/diagnosis/conflict_test.json").read_text())
    R, L = d["regimes"], np.array(d["loss"])
    C = [i for i, r in enumerate(R) if "|" in r]
    grp = {"only costs differ": [], "only topology differs": [], "both differ": []}
    for i in C:
        for j in C:
            if i != j:
                (ti, ci), (tj, cj) = R[i].split("|"), R[j].split("|")
                grp["only costs differ" if ti == tj else "only topology differs" if ci == cj else "both differ"].append(L[i, j])
    c1 = ["ER|community", "BA|heavy", "WS|random", "SBM|heavy", "GRID|hub_expensive"]
    ix = [R.index(r) for r in c1]
    grp["C1 pairs"] = [L[i, j] for i in ix for j in ix if i != j]
    pure = [R.index(r) for r in FAMS]
    grp["unit cost, topology differs"] = [L[i, j] for i in pure for j in pure if i != j]
    out = {k: {"pairs": len(v), "share_ge_0.03": float(np.mean(np.array(v) >= 0.03)), "n_ge_0.03": int(np.sum(np.array(v) >= 0.03)),
               "mean_loss": float(np.mean(v)), "max_loss": float(np.max(v))} for k, v in grp.items()}
    out["C1 matrix"] = {f"{R[i]}->{R[j]}": round(float(L[i, j]), 4) for i in ix for j in ix if i != j}
    (OUT / "c1.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"replay": run_replays, "gen": run_gen, "stats": run_stats, "memory": run_memory, "c1": run_c1}[sys.argv[1]]()
