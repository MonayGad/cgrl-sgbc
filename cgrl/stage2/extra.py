"""Runs of pre-registration Amendments 19 and 20 (notebooks N12A to N12E).

x_tune   M15 (always-on cloning) on the tuning sequence, same rule as Phase 7.
x_run    one arm through one protocol from scratch, saved like a Phase 8 run.

Arms: M1-LR, M7-W, M9-W, M15, M15-W, M11-C, and M1-LR / M7 / M11 / M15 on the longer sequence LC1
(Amendment 19). Amendment 20 adds seeds 5-9; XC1, the C1 regimes on graphs with 80-120 nodes; and D1, the
P1 orders with Minimum Dominating Set instead of vertex cover. Amendment 21 splits everything into five
notebooks of equal estimated time. Parts A and E hold the runs of M15; both tune it first, with the same 8 runs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ..analysis.metrics import average_forgetting, average_performance
from ..cl.base import Method
from ..cl.memory import Reservoir, bc_loss_states, sel_to_bits
from ..cl.methods import make_method
from ..cl.runner import ProtocolRun
from ..config import load_configs
from ..stage1.runs import _finite, _pools, _sync
from ..tuning.plan import EXT, select
from .runs import _base_cfg, _save_ckpts, eval_names

SEEDS, NEW_SEEDS, ORDERS = range(5), range(5, 10), range(3)
WEAK = {"bc.lambda0": 0.01}
FT_LR = {"ppo.lr": 3e-4}
SIG_FLOOR = 1 / 60                       # Amendment 18
ALWAYS_CAP = 10_000
GRID = [0.1, 1.0, 10.0]                  # that of every other cloning method
CYCLES = 3
ARMS = {                                 # arm -> (base method, values)
    "M1-LR": ("M1", FT_LR), "M7-W": ("M7", WEAK), "M9-W": ("M9", WEAK), "M7": ("M7", {}), "M9": ("M9", {}), "M11": ("M11", {}),
    "M11-C": ("M11", {}), "M15": (None, {}), "M15-W": (None, WEAK),
}
# Phase 8 values of the two repeated runs (results/phase8/final_analysis.json, per_run)
REPEATS = {("M11", "C1", 0, 0): {"AP": 0.9775510430335999, "AF": -2.396106719970703e-05},
           ("M7", "C1", 0, 0): {"AP": 0.9525641679763794, "AF": 0.0003500431776046753}}
LONG_TIMEOUT_S = 2 * 3600
XL_TIMEOUT_S = 3 * 3600
XL_NMAX = 120
XL_VALUE_SCALE = 120.0                   # value_scale = n_max, as in the main study (60 for 60 nodes)
PARTS, TUNING_PARTS = "ABCDE", "AE"


# ------------------------------------------------------------------ the always-on baseline
class AlwaysBC(Method):
    """M15: one uniform reservoir over every visited state with its decision-time action
    distribution; forward KL to these distributions in every PPO minibatch. No boundaries."""
    name = "BC-Always"
    uses_boundaries = "none"

    def __init__(self, lambda0=1.0, c=1.0, capacity=ALWAYS_CAP, minibatch=512, seed=0):
        self.lam0, self.c, self.cap, self.mb, self.seed = lambda0, c, capacity, minibatch, seed

    def bind(self, trainer):
        super().bind(trainer)
        self.dev, self.stream = trainer.dev, trainer.env.stream
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(self.seed * 7 + 19)
        self.res = Reservoir(self.cap, seed=self.seed * 1000 + 777, device=self.dev, extra_shape=(trainer.env.N,))

    def on_rollout_step(self, step):
        self.res.add(step["gid"], sel_to_bits(step["sel"]), step["t"], extra=torch.softmax(step["logits"], -1))

    def extra_loss(self, mb):
        gid, bits, _, P = self.res.items()
        if len(gid) == 0:
            return None
        pick = torch.randint(len(gid), (self.mb,), generator=self.gen, device=self.dev)
        w = torch.full((self.mb,), self.lam0, device=self.dev)
        return self.c * bc_loss_states(self.trainer.policy, self.stream, gid[pick], bits[pick], P[pick], w)

    def state_dict(self):
        return {"res": self.res.state_dict(), "gen": self.gen.get_state()}

    def load_state_dict(self, st):
        self.res.load_state_dict(st["res"])
        self.gen.set_state(st["gen"])


def _always(cfg, seed, lam):
    bc = cfg["ppo"]["bc"]
    return AlwaysBC(lambda0=float(lam), c=bc["loss_scale_c"], minibatch=bc["minibatch"], seed=seed)


def build(arm, cfg, seed, sig_norm, lam15=None):
    """(method, encoder, ppo overrides) of an arm."""
    base, values = ARMS[arm]
    if base is None:
        lam = values.get("bc.lambda0", lam15)
        assert lam is not None, "M15 needs its tuned lambda0"
        return _always(cfg, seed, lam), "gin_dense", {}
    m, enc, ov = make_method(base, cfg, seed, values=dict(values), sig_norm=None if arm == "M11-C" else sig_norm)
    if arm == "M11-C":
        m.sig_floor = SIG_FLOOR
    return m, enc, ov


# ------------------------------------------------------------------ protocols
def with_lc1(cfg):
    cfg["protocols"]["LC1"] = {"type": "abrupt", "orders": [eval_names("C1", o, cfg) * CYCLES for o in ORDERS]}
    return cfg


def with_new(cfg):
    """LC1, XC1 and D1."""
    with_lc1(cfg)
    cfg["protocols"]["XC1"] = {"type": "abrupt", "orders": [eval_names("C1", o, cfg) for o in ORDERS]}
    cfg["protocols"]["D1"] = {"type": "abrupt", "orders": [eval_names("P1", o, cfg) for o in ORDERS]}
    return cfg


def names_of(protocol, order, cfg):
    return eval_names({"LC1": "C1", "XC1": "C1", "D1": "P1"}.get(protocol, protocol), order, cfg)


class XLPools:
    """The larger graphs of Amendment 20. Same regime names as C1, other graphs and costs."""

    def __init__(self, root, dev):
        self.root, self.dev, self.cache = Path(root), dev, {}

    def __call__(self, name, split="train", limit=None):
        from ..env.costs import parse_c1, pool_costs
        from ..env.streams import GraphPool
        from ..graphs.pools import load_pool, unpack
        key = (name, split, limit)
        if key not in self.cache:
            topo, pattern = parse_c1(name)
            arr = load_pool(self.root / split / f"{topo if split == 'train' else name}.npz")
            arr = {k: v[:limit] for k, v in arr.items()}
            if split == "train":
                arr["w"] = pool_costs(unpack(arr["adj"], XL_NMAX), arr["n"], topo, pattern, "xl-train")
            self.cache[key] = GraphPool.from_arrays(name, arr, XL_NMAX, device=self.dev)
        return self.cache[key]


class MDSPools:
    """Minimum Dominating Set on the frozen graphs: training pools of the main study, evaluation pools with
    the exact optimum of the new problem (Amendment 20)."""

    def __init__(self, root, dev, main):
        self.root, self.dev, self.main, self.cache = Path(root), dev, main, {}

    def __call__(self, name, split="train", limit=None):
        from dataclasses import replace
        from ..env.streams import GraphPool
        key = (name, split, limit)
        if key not in self.cache:
            p = self.main(name, limit=limit) if split == "train" else GraphPool.load(self.root, split, name, device=self.dev, limit=limit)
            self.cache[key] = replace(p, problem="mds")
        return self.cache[key]


def _new_pools(cls, root, dev, *a):
    """One set of these pools per worker process (its tensors stay on the GPU between jobs)."""
    cache, key = _new_pools.__dict__.setdefault("cache", {}), (cls.__name__, str(root), str(dev))
    if key not in cache:
        cache.clear()
        cache[key] = cls(root, dev, *a)
    return cache[key]


# ------------------------------------------------------------------ job kinds
def x_run(job, dev):
    """job: method (arm), protocol, order, seed, lam15, roots, ckpt, [data], [test options of runs.s2]."""
    t0 = time.time()
    cfg = with_new(_base_cfg(job))
    P = _pools(job, dev)
    m, enc, ov = build(job["method"], cfg, job["seed"], P.sig_norm(), job.get("lam15"))
    if job["protocol"] == "XC1":
        P, ov = _new_pools(XLPools, job["data"], dev), dict(ov, value_scale=XL_VALUE_SCALE)
    elif job["protocol"] == "D1":
        P = _new_pools(MDSPools, job["data"], dev, P)
    names = names_of(job["protocol"], job["order"], cfg)
    evs = {n: P(n, "eval", limit=job.get("eval_limit")) for n in names}
    run = ProtocolRun(m, enc, job["protocol"], job["order"], cfg, job["seed"], lambda n: P(n, limit=job.get("limit")),
                      evs, device=dev, ppo_overrides=ov, n_envs=job.get("n_envs"), rollout_len=job.get("rollout_len"),
                      budget=job.get("budget"))
    run.run(); _sync(dev)
    res = run.result()
    meta = {"method_id": job["method"], "protocol": job["protocol"], "order": job["order"], "seed": job["seed"],
            "encoder": enc, "eval_names": names}
    res.update(meta, lr=run.trainer.opt.param_groups[0]["lr"], c=getattr(m, "c", None), lambda0=getattr(m, "lam0", None),
               g=getattr(m, "g_mode", None), sig_floor=getattr(m, "sig_floor", None), finite=_finite(run.policy), U=run.U,
               ckpt=_save_ckpts(run, job, meta), seconds=time.time() - t0, torch=torch.__version__)
    for k in ("tau", "bw"):
        if hasattr(m, k):
            v = getattr(m, k)
            res[k] = None if v is None else float(v)
    return res


def x_tune(job, dev):
    """M15 with one lambda0 on the Phase 7 tuning sequence (same metric)."""
    t0 = time.time()
    cfg = _base_cfg(job)
    P = _pools(job, dev)
    order = cfg["protocols"]["TUNING"]["orders"][0]
    m = _always(cfg, job["seed"], job["value"])
    evs = {n: P(n, "eval", limit=job.get("eval_limit")) for n in dict.fromkeys(order)}
    run = ProtocolRun(m, "gin_dense", "TUNING", 0, cfg, job["seed"], lambda n: P(n, limit=job.get("limit")), evs, device=dev,
                      n_envs=job.get("n_envs"), rollout_len=job.get("rollout_len"), budget=job.get("budget"))
    run.run(); _sync(dev)
    Pm = run.p_matrix(order)
    return {"method": "M15", "value": job["value"], "seed": job["seed"], "AP": average_performance(Pm),
            "AF": average_forgetting(Pm), "P": Pm, "finite": _finite(run.policy), "seconds": time.time() - t0,
            "torch": torch.__version__}


KINDS = {"x_run": x_run, "x_tune": x_tune}


# ------------------------------------------------------------------ job lists
def _run(arm, proto, o, s, out, roots, tag="x12"):
    jid = f"{tag}__{arm}__{proto}__{o}__s{s}"
    return {"id": jid, "kind": "x_run", "method": arm, "protocol": proto, "order": o, "seed": s,
            "roots": [str(r) for r in roots], "ckpt": str(Path(out) / "ckpts" / f"{jid}.pt"), "deps": []}


def _grid(arm, protos, out, roots):
    return [_run(arm, p, o, s, out, roots) for p in protos for o in ORDERS for s in SEEDS]


def tune_job(v, s, roots):
    return {"id": f"x12_tune__M15__{float(v)!r}__s{s}", "kind": "x_tune", "method": "M15", "value": float(v), "seed": int(s),
            "protocol": "TUNING", "order": 0, "roots": [str(r) for r in roots], "deps": []}


def tuning_step(done: dict, cfg, roots):
    """done: job id -> AP. Returns ("jobs", list) while runs are missing, else ("value", lambda0, table).
    The rule of TUNING_SPEC.md: three values, one extension step, highest mean AP."""
    seeds = cfg["protocols"]["tuning_seeds"]

    def table(vs):
        return {v: [done.get(tune_job(v, s, roots)["id"]) for s in seeds] for v in vs}
    r1 = table(GRID)
    need = [tune_job(v, s, roots) for v in GRID for s in seeds if done.get(tune_job(v, s, roots)["id"]) is None]
    if need:
        return "jobs", need
    best = select(r1, GRID)
    lo, hi = EXT["bc.lambda0"]
    if best == GRID[0]:
        ext = lo
    elif best == GRID[-1]:
        ext = hi
    else:
        ext = lo if np.mean(r1[GRID[0]]) > np.mean(r1[GRID[-1]]) else hi
    r2 = table([ext])
    need = [tune_job(ext, s, roots) for s in seeds if r2[ext][seeds.index(s)] is None]
    if need:
        return "jobs", need
    full = {**r1, **r2}
    return "value", select(full, GRID), full


def data_root(protocol):
    """The pools shipped with the code for XC1 and D1."""
    return str(Path(__file__).resolve().parents[2] / "data" / {"XC1": "xl-pools", "D1": "mds-pools"}[protocol])


def groups(lam15, out, roots):
    """Every run, in the order in which a session takes them: (queue, runs). lam15 None: without M15."""
    g = lambda arm, protos, seeds: [_run(arm, p, o, s, out, roots) for p in protos for o in ORDERS for s in seeds]
    main = ["C1", "P1", "P2", "P3", "P4"]
    short = [_run(m, p, o, s, out, roots, tag="x12_repeat") for (m, p, o, s) in REPEATS]
    for seeds in (SEEDS, NEW_SEEDS):
        new = seeds is NEW_SEEDS
        short += g("M1-LR", ["C1", "P1"], seeds) + g("M7-W", ["C1"], seeds) + g("M9-W", ["C1"], seeds)
        if lam15 is not None:
            short += g("M15", ["C1", "P1", "P3", "P4"], seeds)
            if float(lam15) != WEAK["bc.lambda0"]:
                short += g("M15-W", ["C1"], seeds)
        short += g("M11-C", ["C1", "P1", "P4"], seeds)
        if new:                                            # seeds 0-4 of these are Phase 8 runs
            short += g("M11", main, seeds) + g("M7", main, seeds) + g("M9", main, seeds)
        if not new:
            short += [_run(a, "D1", o, s, out, roots) for s in seeds for o in ORDERS for a in ("M11", "M15", "M7", "M9", "M1-LR")
                      if a != "M15" or lam15 is not None]
    arms = [a for a in ("M11", "M15", "M7", "M1-LR") if a != "M15" or lam15 is not None]
    by_seed = lambda proto: [_run(a, proto, o, s, out, roots) for s in SEEDS for o in ORDERS for a in arms]
    out_ = [("short", short), ("LC1", by_seed("LC1")), ("XC1", by_seed("XC1"))]
    for _, js in out_:
        for x in js:
            if x["method"] == "M15":
                x["lam15"] = float(lam15)
            if x["protocol"] in ("XC1", "D1"):
                x["data"] = data_root(x["protocol"])
    return out_


COST = {"M1": 515.0, "M7": 630.0, "M9": 630.0, "M11": 640.0, None: 630.0}   # seconds, Phase 8 (configs/frozen/phase8_shards.json)
COST_X = {"LC1": 3.0, "XC1": 4.0}        # LC1: three times the regimes; XC1: a guess, larger matrices


def cost(j):
    return COST[ARMS[j["method"]][0]] * COST_X.get(j["protocol"], 1.0)


def part_of(out="out", roots=("x",)):
    """{job id: part}. M15 runs go to the parts that tune it; the rest is dealt so that all parts end at about
    the same time. Independent of the tuned value (M15-W is counted, whether it runs or not)."""
    where, load = {}, {p: 8 * COST[None] if p in TUNING_PARTS else 0.0 for p in PARTS}
    gs = groups(1.0, out, roots)
    for _, js in gs:
        for j in js:
            if ARMS[j["method"]][0] is None:
                k = min(TUNING_PARTS, key=lambda x: (load[x], x))
                where[j["id"]] = k; load[k] += cost(j)
    for _, js in gs:
        for j in js:
            if j["id"] not in where:
                k = min(PARTS, key=lambda x: (load[x], x))
                where[j["id"]] = k; load[k] += cost(j)
    return where


def part_groups(part, lam15, out, roots):
    """The runs of one notebook. part None: everything in one notebook."""
    where = part_of()
    return [(q, [j for j in js if part is None or where[j["id"]] == part]) for q, js in groups(lam15, out, roots)]


def all_jobs(lam15, out, roots, part=None):
    js = [j for _, x in part_groups(part, lam15, out, roots) for j in x]
    assert len({j["id"] for j in js}) == len(js)
    return js


def required(cfg):
    """(split, name) of every pool file these jobs read."""
    from ..env.costs import parse_c1
    need = {(s, n) for n in cfg["protocols"]["TUNING"]["orders"][0] for s in ("train", "eval")}
    from ..cl.runner import build_schedule
    for p in ("P1", "P3", "P4", "C1"):
        for o in ORDERS:
            need |= {("eval", n) for n in eval_names(p, o, cfg)}
            for st in build_schedule(p, o, cfg, 13):
                for n in st.pools:
                    c1 = parse_c1(n)
                    need.add(("train", c1[0] if c1 else n))
    return need


def preflight(cfg, roots):
    from ..pilot.jobs import Pools
    P, missing = Pools(roots, "cpu"), []
    need = required(cfg)
    for split, name in sorted(need):
        try:
            P.path(split, name)
        except FileNotFoundError:
            missing.append(f"{split}/{name}.npz")
    if not (Path(roots[0]) / "sig_norm.npz").exists():
        missing.append("sig_norm.npz")
    from ..graphs.xlpools import digests
    k = len(need)
    for proto, f in (("XC1", "xl_pools.json"), ("D1", "mds_pools.json")):
        man = json.loads((Path(__file__).resolve().parents[2] / "configs" / "frozen" / f).read_text())
        now = digests(data_root(proto)); k += len(man["digests"])
        missing += [f"{proto}: {x}" for x, v in man["digests"].items() if now.get(x) != v]
    return {"files_needed": k, "missing": missing, "ok": not missing}


def check_repeats(records):
    """Amendment 19, item 3."""
    from ..analysis.stage2 import run_metrics
    out = {}
    for (m, p, o, s), want in REPEATS.items():
        r = records.get(f"x12_repeat__{m}__{p}__{o}__s{s}")
        if r and r.get("ok"):
            got = run_metrics(r["result"])
            out[f"{m}|{p}|o{o}|s{s}"] = {"phase8": want, "now": got,
                                         "identical": all(abs(got[k] - want[k]) < 1e-12 for k in want)}
    return out


# ------------------------------------------------------------------ session
def session(cfg, out, roots, part=None, previous=None, deadline_s=10 * 3600, hard_stop_s=11 * 3600, commit=None, log=print,
            job_extra=None, **qkw):
    """One notebook's runs as one resumable flow. Returns a summary; "complete" when nothing is left."""
    from ..stage1 import queue as Q
    out, t0 = Path(out), time.time()
    prev = previous

    def go(js, timeout):
        nonlocal prev
        s = Q.run_queue([dict(j, commit=commit, threads=1, **(job_extra or {})) for j in js], out, previous=prev,
                        deadline_s=max(0, deadline_s - (time.time() - t0)), hard_stop_s=max(1, hard_stop_s - (time.time() - t0)),
                        job_timeout_s=timeout, log=log, **qkw)
        prev = None
        return s

    def aps():
        r = {}
        for p in (out / "done").glob("x12_tune__*.json"):
            d = json.loads(p.read_text())
            if d.get("ok") and d["result"].get("finite"):
                r[p.stem] = d["result"]["AP"]
        return r

    Q.import_previous(out, prev); (out / "done").mkdir(parents=True, exist_ok=True)
    lam = None
    if part is None or part in TUNING_PARTS:
        fill = [j for j in part_groups(part, None, out, roots)[0][1]]      # keeps the GPUs busy beside the tuning runs
        fill = [fill[:14], fill[14:28]]
        k = 0
        while True:
            step = tuning_step(aps(), cfg, roots)
            if step[0] == "value":
                break
            s = go(step[1] + (fill[k] if k < len(fill) else []), 3600)
            k += 1
            done = aps()
            if any(j["id"] not in done for j in step[1]):       # deadline, or a tuning run failed twice
                return {"complete": False, "part": part, "stage": "tuning", "remaining": None, "failed": s["failed"], "lam15": None}
        lam, table = step[1], {repr(v): a for v, a in step[2].items()}
        (out / "m15_tuning.json").write_text(json.dumps({"lambda0": lam, "scores": table}, indent=1))
        log(f"M15: tuned lambda0 = {lam} | scores {table}")
    timeout = {"short": 3600, "LC1": LONG_TIMEOUT_S, "XC1": XL_TIMEOUT_S}      # the timeout is per queue call
    gs = part_groups(part, lam, out, roots)
    failed = set()
    for q, js in gs:
        if js:
            failed |= set(go(js, timeout[q])["failed"])
    js = [j for _, x in gs for j in x]
    have = {p.stem for p in (out / "done").glob("*.json")}
    left = [j["id"] for j in js if j["id"] not in have]
    return {"complete": not left, "part": part, "stage": "all", "jobs": len(js), "remaining": len(left),
            "failed": sorted(failed & set(left)), "lam15": lam}


def final_jobs(cfg, out, roots, part=None):
    """All runs of a notebook once M15 is tuned, or those that do not need it while the tuning is open."""
    seeds = cfg["protocols"]["tuning_seeds"]
    if part is not None and part not in TUNING_PARTS:
        return all_jobs(None, out, roots, part)
    f = Path(out) / "m15_tuning.json"
    if not f.exists():
        return all_jobs(None, out, roots, part) + [tune_job(v, s, roots) for v in GRID for s in seeds]
    d = json.loads(f.read_text())
    return all_jobs(d["lambda0"], out, roots, part) + [tune_job(float(v), s, roots) for v in d["scores"] for s in seeds]


def pack(cfg, out, roots, path, part=None):
    """Finished records in one small gzip file, without the paths of the machine that ran them."""
    import gzip
    jobs, recs = final_jobs(cfg, out, roots, part), {}
    for j in jobs:
        p = Path(out) / "done" / f"{j['id']}.json"
        if p.exists():
            r = json.loads(p.read_text())
            r["job"] = {k: v for k, v in r["job"].items() if k not in ("roots", "ckpt", "data")}
            recs[j["id"]] = r
    with gzip.open(path, "wt", encoding="utf-8") as g:
        json.dump({"records": recs}, g)
    return recs, jobs
