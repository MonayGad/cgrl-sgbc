"""Write the Kaggle notebooks as .ipynb files from plain cell lists (no nbformat needed).

    python kaggle/notebooks.py      -> kaggle/N01_pools.ipynb, kaggle/N02_pilot.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

FIND_CODE = r'''# Locate the attached code dataset (cgrl-code) and make it importable.
import glob, os, shutil, sys
hits = glob.glob("/kaggle/input/**/cgrl-code/COMMIT", recursive=True)
assert hits, "Attach the dataset 'cgrl-code' (Add Input -> Your Datasets) and re-run."
SRC = os.path.dirname(hits[0])
CODE = "/kaggle/tmp/cgrl-code"            # outside /kaggle/working, so it is not part of the output
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(SRC, CODE)
sys.path.insert(0, CODE)
os.chdir(CODE)
print("code commit:", open("COMMIT").read().strip())
'''


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}}}


N01 = [
    ("markdown", r'''
# N01 — Graph pools (Phase 1)

Builds every graph pool the project uses, once, with fixed seeds:
training pools, supervised pools and evaluation pools with **exact** Minimum Vertex Cover (CP-SAT),
greedy and 2-approximation baselines, structural signatures and the checks in `checks.json`.

**Session settings:** Accelerator **None** (CPU only, saves GPU quota) · Internet **On** ·
Input: dataset **cgrl-code**.

**After it finishes:** *Save Version → Save & Run All*, then from the version's *Output* tab,
*New Dataset* named **cgrl-pools**. Every later notebook uses that dataset; never rebuild it.
'''),
    ("code", FIND_CODE),
    ("code", r'''
# ortools is not preinstalled on Kaggle. Pin the version the code was tested with.
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ortools==9.15.6755"], capture_output=True, text=True)
if r.returncode:
    print("pinned ortools not available for this Python, installing the latest:", r.stderr[-300:])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ortools"], check=True)
import importlib, ortools; importlib.reload(ortools); print("ortools", ortools.__version__)
'''),
    ("code", r'''
# Unit tests first (about 15 s): generators, signatures, exact MVC vs brute force, job counts.
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                   capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert r.returncode == 0, "tests failed: do not build pools from this code"
'''),
    ("code", r'''
# Full build: ~495k training graphs, 20k supervised and ~3.9k evaluation graphs with exact MVC.
# Expected well under 2 h on 4 CPUs (measured locally: 1% scale in 45 s). Progress is printed.
import os, time
OUT = "/kaggle/working/cgrl-pools"
t = time.time()
r = subprocess.run([sys.executable, "-m", "cgrl.graphs.build", "--out", OUT, "--workers", str(os.cpu_count())])
print(f"exit code {r.returncode}, {(time.time() - t) / 60:.1f} min")
'''),
    ("code", r'''
# Results of the checks. The build exits with an error if any hard check fails.
import json
checks = json.load(open(f"{OUT}/checks.json"))
man = json.load(open(f"{OUT}/manifest.json"))
print("code commit :", man["code_commit"])
print("config hash :", man["config_hash"])
print("versions    :", man["versions"])
print("hard failures:", checks["hard_failures"] or "none")
print("eval graphs also in training (leakage):", checks["eval_overlap_with_training"])
print("regimes with too few distinct graphs:", checks["regimes_with_unavoidable_overlap"])
print()
import pandas as pd
rows = []
for name, c in checks["regimes"].items():
    ev = c.get("eval") or {}
    rows.append({"regime": name, "train": c.get("train_count"), "mean_degree": c.get("mean_degree"),
                 "n_min": c.get("n_min"), "n_max": c.get("n_max"), "eval": ev.get("count"),
                 "eval_mean_opt": ev.get("mean_opt"), "eval_opt/greedy": ev.get("mean_greedy_ratio"),
                 "eval_not_proven_optimal": ev.get("non_optimal_large")})
pd.set_option("display.max_rows", 200)
display(pd.DataFrame(rows).set_index("regime"))
assert not checks["hard_failures"]
'''),
    ("code", r'''
# Size of the output dataset.
import subprocess
print(subprocess.run(["du", "-sh", OUT], capture_output=True, text=True).stdout)
'''),
]


N02 = [
    ("markdown", r"""
# N02 — Pilot (Phase 4) and feasibility check (pre-registration Amendments 1–2)

1. Pool check, then the whole test suite **on the GPU** (gate G1).
2. Throughput, end to end (G1: aggregate ≥ 10k transitions/s).
3. Budget per regime (decision rule 1, tuning families only), then the BC scale c (rule 5).
4. `pilot_report.json`, with every runtime recomputed (plan, Section 11).
5. Feasibility check: run 1 (FT-GNN) and run 2 (SGBC-GNN) on P1 order 1 with seed 900; run 3
   (FT-GNN on the G2 fallback families) is **sealed**. Its numbers are written to
   `sealed/run3_fallback.json`, never printed, and read only if run 1 shows no forgetting
   (Amendment 2). **Do not open that file yourself.**
6. Positive-control track C1 (Amendment 3): runs 4 (FT-GNN) and 5 (SGBC-GNN) on C1 order 1,
   seed 900, minimum-weight vertex cover. Decides whether C1 runs in Stage 2. Run 6
   (Amendment 4): A5, SGBC with the cost-aware descriptor, on the same C1 sequence; it is
   reported beside run 5 (exploratory) and decides nothing.

**Session settings:** Accelerator **GPU T4 ×2** · Internet **On** ·
Inputs: datasets **cgrl-code** (new version, from `dist/cgrl-code.zip`) and **cgrl-pools**.

**After it finishes:** *Save Version → Save & Run All* is not needed if this interactive run
completes; download the output folder (`/kaggle/working`) as a zip and send it back.
"""),
    ("code", FIND_CODE),
    ("code", r"""
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ortools==9.15.6755"], capture_output=True, text=True)
if r.returncode:
    print("pinned ortools not available, installing the latest:", r.stderr[-300:])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ortools"], check=True)
# torch_geometric: only for the test that checks DenseGIN against PyG's GINConv (G1 allows no skips).
# Pure-Python package, no CUDA extensions needed.
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric==2.8.1"], capture_output=True, text=True)
if r.returncode:
    print("pinned torch_geometric not available, installing the latest:", r.stderr[-300:])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], check=True)
import torch, torch_geometric
print("torch_geometric", torch_geometric.__version__)
print("torch", torch.__version__, "| CUDA devices:", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 1, "no GPU: set Accelerator to GPU T4 x2"
"""),
    ("code", r"""
# 1. The pools are exactly the frozen dataset (configs/frozen/pools.json), file by file.
import glob, hashlib, json, os
from pathlib import Path
hits = glob.glob("/kaggle/input/**/cgrl-pools/manifest.json", recursive=True) or \
       glob.glob("/kaggle/input/**/manifest.json", recursive=True)
hits = [h for h in hits if os.path.exists(os.path.join(os.path.dirname(h), "sig_norm.npz"))]
assert hits, "Attach the dataset 'cgrl-pools'"
POOLS = os.path.dirname(hits[0])
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
frozen = json.load(open("configs/frozen/pools.json"))
assert sha(f"{POOLS}/manifest.json") == frozen["manifest_sha256"], "manifest differs from the frozen pools"
man = json.load(open(f"{POOLS}/manifest.json"))
bad = [f for f, h in man["files"].items() if sha(f"{POOLS}/{f}") != h]
assert not bad, f"files differ from the manifest: {bad[:5]}"
print("pools:", POOLS, "| files verified:", len(man["files"]), "| pool code commit:", man["code_commit"][:12])
os.environ["CGRL_POOLS"] = POOLS
os.environ["CGRL_REQUIRE_POOLS"] = "1"
OUT = Path("/kaggle/working"); (OUT / "sealed").mkdir(parents=True, exist_ok=True)
"""),
    ("code", r"""
# Extra pools, built on CPU with fixed seeds (a few minutes):
#  * GRID (0% deletion) for run 3 (Amendment 2): Phase 1 build code and seed rule;
#  * C1 evaluation pools (Amendment 3): costs, exact minimum-weight covers (must be proven optimal).
import time
from cgrl.pilot.grid0 import build
from cgrl.pilot import c1pools
EXTRA = OUT / "extra-pools"
t = time.time()
gman = build(EXTRA, workers=os.cpu_count())
c1man = c1pools.build(POOLS, EXTRA, workers=os.cpu_count())
print(json.dumps(gman["checks"], indent=1), json.dumps(c1man["checks"], indent=1), f"\n{(time.time() - t) / 60:.1f} min")
ROOTS = [POOLS, str(EXTRA)]
os.environ["CGRL_C1_POOLS"] = str(EXTRA)
"""),
    ("code", r"""
# 2. Every test, on this GPU machine. Pool tests must not be skipped, CUDA tests must run.
t = time.time()
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests"],
                   capture_output=True, text=True, env=dict(os.environ))
print(r.stdout[-3000:], r.stderr[-2000:])
print(f"{(time.time() - t) / 60:.1f} min")
(OUT / "tests_gpu.txt").write_text(r.stdout + r.stderr)
assert r.returncode == 0, "G1 FAILED: a test fails on the GPU. Stop here and send tests_gpu.txt"
assert " skipped" not in r.stdout.splitlines()[-1], "some tests were skipped: G1 needs all of them"
"""),
    ("code", r"""
# 3. Throughput: 1 worker per method, then 4 workers (2 per GPU). 48 updates each, BC active.
from cgrl.pilot.launch import run_parallel
from cgrl.pilot import analysis as A
base = dict(roots=ROOTS, threads=1)
single = run_parallel([dict(base, kind="throughput", method=m) for m in ("M1", "M2", "M7", "M11")],
                      OUT / "work/tp1", gpus=[0], per_gpu=1)
multi = {}
for m in ("M1", "M11"):
    multi[f"{m} x4"] = [o["result"] for o in run_parallel([dict(base, kind="throughput", method=m, seed=s)
                                                           for s in range(4)], OUT / f"work/tp4_{m}", per_gpu=2)]
TP = A.summarize_throughput([o["result"] for o in single], multi)
print(json.dumps(TP, indent=1))
AGG = TP["multi_worker"]["M1 x4"]["aggregate_tps"]
print(f"G1 throughput: {AGG:,.0f} transitions/s aggregate ->", "PASS" if AGG >= 10_000 else "FAIL (report, do not start Stage 1)")
"""),
    ("code", r"""
# 4. Decision rule 1: budget on the tuning families (FT-GNN from scratch, 2M transitions, seed 100).
bres = run_parallel([dict(base, kind="budget", family=f, seed=100) for f in ("RGG", "PLC", "RoC")],
                    OUT / "work/budget", per_gpu=2)
BUD = A.decide_budget([o["result"] for o in bres])
print(json.dumps(BUD, indent=1))
BUDGET = BUD["budget_per_regime"]
"""),
    ("code", r"""
# 5. Decision rule 5: BC scale c (BC-Oracle, RGG -> PLC, tuning seed 100, the budget above).
cres = run_parallel([dict(base, kind="cscale", regimes=["RGG", "PLC"], seed=100, budget=BUDGET, probe=10)],
                    OUT / "work/cscale", gpus=[0])[0]["result"]
C = cres["c"]
print("median |PPO loss| / median BC loss =", round(cres["ratio_ppo_over_bc"], 4), "-> c =", C)
"""),
    ("code", r"""
# pilot_report.json: everything the later notebooks need, plus the recomputed runtimes.
RT = A.recompute_runtime(AGG, TP["overhead_vs_ft_gnn"], BUDGET)
pilot = {"code_commit": open("COMMIT").read().strip(), "pools_manifest_sha256": frozen["manifest_sha256"],
         "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
         "G1": {"tests": "pass", "aggregate_tps": AGG, "throughput_pass": AGG >= 10_000},
         "throughput": TP, "budget": BUD, "budget_per_regime": BUDGET, "c": C, "cscale": cres,
         "runtime": RT, "grid0_manifest": gman, "c1_manifest": c1man}
(OUT / "pilot_report.json").write_text(json.dumps(pilot, indent=1, default=float))
print(json.dumps(RT, indent=1))
"""),
    ("code", r"""
# 6. Feasibility checks: runs 1-3 (Amendments 1-2) and runs 4-5 (C1, Amendment 3), in parallel.
#    Run 6 = A5 on C1 (Amendment 4). 6 runs on 4 slots (2 GPUs x 2): two waves, as with 5 runs.
#    Run 3 goes straight to sealed/.
chk = dict(base, kind="check", seed=900, budget=BUDGET, c=C)
runs = run_parallel([dict(chk, method="M1"), dict(chk, method="M11"),
                     dict(chk, method="M1", p1_order=["ER", "BA", "WS_b0.0", "SBM", "GRID_d0.0"]),
                     dict(chk, method="M1", protocol="C1"), dict(chk, method="M11", protocol="C1"),
                     dict(chk, method="A5", protocol="C1")],
                    OUT / "work/check", per_gpu=2)
(OUT / "sealed/run3_fallback.json").write_text(json.dumps(runs[2], default=float))
runs[2] = None                                     # sealed: not kept in memory, not printed
for name, o in (("run1_M1.json", runs[0]), ("run2_M11.json", runs[1]),
                ("run4_C1_M1.json", runs[3]), ("run5_C1_M11.json", runs[4]), ("run6_C1_A5.json", runs[5])):
    (OUT / name).write_text(json.dumps(o, default=float))
print("runs 1, 2, 4, 5 saved; run 3 sealed;", [round(o["result"]["seconds"] / 60, 1) for o in runs if o], "min")
"""),
    ("code", r"""
# 7. Report (Amendment 1) and decision (Amendment 2). Run 3 is read only if run 1 shows no forgetting.
import pandas as pd
from cgrl.config import load_configs
from cgrl.pilot.jobs import Pools
pp = Pools(ROOTS, "cpu")
path = lambda n: pp.path("eval", n)
ppo = load_configs()["ppo"]["ppo"]
REP = A.check_report(runs[0]["result"], runs[1]["result"], path, ppo["value_coef"], ppo["entropy_coef"])
(OUT / "check_report.json").write_text(json.dumps(REP, indent=1, default=float))
cols = ["name", "p_peak", "p_final", "p_greedy", "p_2approx", "delta", "delta_ci95", "forgetting",
        "gap_to_greedy_final", "final_below_greedy", "headroom_lost"]
print("Run 1, FT-GNN"); display(pd.DataFrame(REP["run1_M1"])[cols].round(4))
print("Run 2, SGBC-GNN"); display(pd.DataFrame(REP["run2_M11"])[cols].round(4))
print("Trigger:", json.dumps(REP["trigger_M11"], indent=1))
print("BC interference:", json.dumps(REP["interference"], indent=1))
DEC = A.decide(REP, OUT / "sealed/run3_fallback.json", path)
if DEC["case"] == "C":       # Amendment 3: case C no longer stops the project
    DEC["action"] = "main track runs in full; the absence of forgetting is reported (Amendment 3)"
print("\nDECISION, main track (Amendments 2-3): case", DEC["case"], "-", DEC["action"])

# C1 (Amendment 3): runs 4-5, same report, own decision
REP1 = A.check_report(runs[3]["result"], runs[4]["result"], path, ppo["value_coef"], ppo["entropy_coef"])
(OUT / "check_report_c1.json").write_text(json.dumps(REP1, indent=1, default=float))
print("\nRun 4, FT-GNN, C1"); display(pd.DataFrame(REP1["run1_M1"])[cols].round(4))
print("Run 5, SGBC-GNN, C1"); display(pd.DataFrame(REP1["run2_M11"])[cols].round(4))
print("Trigger (C1):", json.dumps(REP1["trigger_M11"], indent=1))
# Run 6, A5 (Amendment 4): exploratory, decides nothing
REP1["run6_A5"] = A.regime_table(runs[5]["result"], path)
REP1["trigger_A5"] = A.trigger_report(runs[5]["result"])
(OUT / "check_report_c1.json").write_text(json.dumps(REP1, indent=1, default=float))
print("Run 6, A5 SGBC-cost-desc, C1 (exploratory)"); display(pd.DataFrame(REP1["run6_A5"])[cols].round(4))
print("Trigger (A5):", json.dumps(REP1["trigger_A5"], indent=1))
DEC["C1"] = A.decide_c1(REP1)
(OUT / "decision.json").write_text(json.dumps(DEC, indent=1, default=float))
print("\nDECISION, C1 (Amendment 3):", DEC["C1"])
"""),
    ("code", r"""
import shutil
shutil.rmtree(OUT / "extra-pools", ignore_errors=True)   # rebuilt deterministically when needed; hashes kept in pilot_report
print(subprocess.run(["du", "-sh", str(OUT)], capture_output=True, text=True).stdout)
print(sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file() and "work" not in p.parts))
"""),
]


# ------------------------------------------------------------------------------------- N03
# Shared cells: code, installs, frozen-pool check, the whole test suite on the GPU.
_SETUP, _POOLS = N02[2], N02[3]
_EXTRA = N02[4]          # GRID0 and C1 evaluation pools: the test suite needs them (CGRL_REQUIRE_POOLS)
_TESTS = N02[5]

_ENV = ("code", r"""
# Every job records the code commit and the torch version (Amendment 5: all N03 jobs must match).
import time, platform
COMMIT = open("COMMIT").read().strip()
ENV = {"commit": COMMIT, "torch": torch.__version__, "cuda": torch.version.cuda,
       "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
       "python": platform.python_version()}
print(json.dumps(ENV, indent=1))
ROOTS = [POOLS]
from cgrl.config import load_configs
from cgrl.stage1 import queue as Q
CFG = load_configs()
""")

N03_PILOT = [
    ("markdown", r"""
# N03-pilot — Stage 1 feasibility (pre-registration Amendment 5)

**Feasibility only.** Seed 900 (not an experiment seed). Nothing here enters any result. It decides
nothing about the design: only a bug may change code; anything else is a new amendment before N03.
**G2 is not decided here** (only by N03) and the G2 fallback cannot be activated from here.

1. Pool check and the whole test suite on the GPU.
2. 18 jobs, full budget (500k each), 4 workers: experts ER and WS x {GNN, MLP}, P4 reference
   INTACT (GNN), the 3 committed pairs (ER->SBM, WS->WS_b1.0, WS->WS_b0.0) x 4 conditions, and a
   repeat of WS->WS_b0.0 (GNN trainable) to measure CUDA nondeterminism.
3. Report: time per job and the projected N03 time, experts vs greedy (information only),
   expert artifacts, pairs start from their expert, repeat-run difference, queue resume.

**Session settings:** Accelerator **GPU T4 x2** · Internet **On** · Inputs: **cgrl-code** (new
version) and **cgrl-pools**. Run with *Save Version → Save & Run All*. When it finishes, download
the output as a zip and send it back.
"""),
    ("code", FIND_CODE), _SETUP, _POOLS, _EXTRA, _TESTS, _ENV,
    ("code", r"""
# 2. The 18 pilot jobs (Amendment 5, item 2), pairs as committed in results/stage1/.
S1 = OUT / "s1pilot"
pairs = json.load(open("results/stage1/distances_and_pilot_pairs.json"))["pilot_pairs"]
print("pilot pairs:", pairs)
jobs = Q.pilot_jobs(CFG, S1, ROOTS, pairs)
for j in jobs:
    j.update(commit=COMMIT, threads=1)
t = time.time()
SUM = Q.run_queue(jobs, S1, deadline_s=3 * 3600, per_gpu=2)
print(f"{(time.time() - t) / 60:.1f} min")
assert SUM["all_done"], "some pilot jobs failed: send the output folder"
"""),
    ("code", r"""
# 3. Pilot report.
import numpy as np, torch
C = Q.collect(S1, jobs)
R = C["records"]
ex = {k: r for k, r in R.items() if r["job"]["kind"] == "s1_expert"}
pa = {k: r for k, r in R.items() if r["job"]["kind"] == "s1_pair" and not k.endswith("__repeat")}
wall = {"expert": [r["wall_seconds"] for r in ex.values()], "pair": [r["wall_seconds"] for r in pa.values()]}
slots = max(1, 2 * torch.cuda.device_count())
proj_h = (110 * np.mean(wall["expert"]) + 800 * np.mean(wall["pair"])) / slots / 3600
experts = [{"job": k, "p": r["result"]["p"], "p_greedy": r["result"]["p_greedy"],
            "p >= greedy - 0.05 (information only, not G2)": r["result"]["reaches_greedy_minus_0.05"],
            "reservoir": r["result"]["reservoir_states"], "last_window": r["result"]["last_window_states"],
            "returns_logged": len(r["result"]["returns"]), "U": r["result"]["U"]} for k, r in ex.items()]
art_ok = {}
for k, r in ex.items():
    a = torch.load(r["job"]["artifact"], map_location="cpu", weights_only=False)
    art_ok[k] = (a["run"]["u"] == a["meta"]["U"] and len(a["reservoir"]["gid"]) == 10_000
                 and len(a["last_window"]["gid"]) >= 50_000 and len(a["returns"]) == a["meta"]["U"])
rep_id = [k for k in R if k.endswith("__repeat")][0]
orig = R[rep_id.replace("__repeat", "")]["result"]; rep = R[rep_id]["result"]
repeat = {m: abs(orig[m] - rep[m]) for m in ("p_A_after", "p_B_final", "forgetting", "p_B_zero_shot")}
repeat["curve_max_abs_diff"] = max(abs(a[1] - b[1]) for a, b in zip(orig["p_B_curve"], rep["p_B_curve"]))
# queue resume: a second session over the same jobs must import everything and run nothing
S1b = OUT / "s1pilot_resume_check"
SUMb = Q.run_queue(Q.pilot_jobs(CFG, S1b, ROOTS, pairs), S1b, previous=[S1], deadline_s=600, per_gpu=2)
resume_ok = SUMb["all_done"] and SUMb["finished_this_session"] == 0
shutil_ok = __import__("shutil").rmtree(S1b, ignore_errors=True)
PILOT = {"env": ENV, "queue": SUM,
         "seconds_per_job": {k: {"mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in wall.items()},
         "projected_N03_hours_training": round(proj_h, 2), "slots": slots,
         "experts": experts, "artifacts_complete": art_ok,
         "pairs_start_from_their_expert": all(r["result"]["start_minus_expert"] == 0.0 for r in pa.values()),
         "repeat_run_abs_diff": repeat, "resume_check_ok": resume_ok,
         "torch_versions": C["torch_versions"], "commits": C["commits"], "non_finite": C["non_finite"],
         "note": "Feasibility only (Amendment 5). Not a result; does not decide G2."}
(OUT / "pilot_s1_report.json").write_text(json.dumps(PILOT, indent=1, default=float))
import pandas as pd
display(pd.DataFrame(experts))
print(json.dumps({k: v for k, v in PILOT.items() if k not in ("experts", "queue", "env")}, indent=1, default=float))
print(f"\nProjected N03 training time: {proj_h:.2f} h on {slots} workers "
      f"(+ about 15 min per session for installs and tests)")
"""),
    ("code", r"""
print(subprocess.run(["du", "-sh", str(OUT)], capture_output=True, text=True).stdout)
"""),
]

N03 = [
    ("markdown", r"""
# N03 — Stage 1 (plan Phase 5; pre-registration Amendment 5, item 4)

The 910 pre-registered Stage 1 jobs (60 experts, 50 P4 references, 800 pairs; seeds 0–4), run
in **sessions of 5 h**. **Run this notebook again until it prints `ALL DONE`** (about 2 sessions).

* Each session copies the jobs finished in the earlier sessions from its input, skips them, runs
  the rest (experts first), starts no new job after 5 h and saves everything to its output.
* An interrupted job restarts from its beginning with the same seed. Nothing else is resumed.
* Every session must use the **same cgrl-code version** (the notebook stops otherwise).

**Session settings:** Accelerator **GPU T4 x2** · Internet **On** · Inputs: **cgrl-code**,
**cgrl-pools**, and from the 2nd session on **the output of the previous N03 session** (Add Input →
*Your Work* → this notebook, or a dataset made from that output). Run with *Save Version → Save &
Run All*.
"""),
    ("code", FIND_CODE), _SETUP, _POOLS, _EXTRA, _TESTS, _ENV,
    ("code", r"""
# Earlier sessions: the newest input that holds Stage 1 done-markers.
S1 = OUT / "s1"
prev = sorted({Path(p).parent.parent for p in glob.glob("/kaggle/input/**/s1/done/*.json", recursive=True)},
              key=lambda d: len(list((d / "done").glob("*.json"))))
PREV = prev[-1:]
if PREV:
    old = [json.loads(f.read_text()) for f in list((PREV[0] / "done").glob("*.json"))[:50]]
    assert {r["job"].get("commit") for r in old} == {COMMIT}, \
        "the previous session used another cgrl-code version: attach the same version (Amendment 5)"
    assert {r["result"].get("torch") for r in old} == {torch.__version__}, \
        "the previous session used another torch version: pin the notebook's environment (Amendment 5)"
    print("previous session:", PREV[0], "|", len(list((PREV[0] / 'done').glob('*.json'))), "jobs done there")
else:
    print("first session")
jobs = Q.n03_jobs(CFG, S1, ROOTS)
for j in jobs:
    j.update(commit=COMMIT, threads=1)
t = time.time()
SUM = Q.run_queue(jobs, S1, previous=PREV, deadline_s=5 * 3600, per_gpu=2)
print(f"session: {(time.time() - t) / 3600:.2f} h")
"""),
    ("code", r"""
# Completion checks (Amendment 5): every job exactly once, one commit, one torch version, finite.
if SUM["all_done"]:
    C = Q.collect(S1, jobs)
    assert C["complete"] and not C["failed"] and C["commits"] == [COMMIT] and C["torch_versions"] == [torch.__version__], \
        {k: v for k, v in C.items() if k != "records"}
    from cgrl.stage1.distance import distance_table
    import numpy as np, pandas as pd
    z = np.load(f"{POOLS}/sig_norm.npz")
    D = distance_table(POOLS, CFG, {"mean": z["mean"], "std": z["std"]})
    pd.DataFrame(D).to_csv(S1 / "distances.csv", index=False)
    rows = []
    for k, r in C["records"].items():
        if r["job"]["kind"] == "s1_pair":
            x = r["result"]
            rows.append({k2: x[k2] for k2 in ("A", "B", "encoder", "frozen", "seed", "p_A_before", "p_A_after",
                                               "forgetting", "p_B_zero_shot", "p_B_final", "p_B_greedy")} | {"job": k})
    pd.DataFrame(rows).to_csv(S1 / "pairs.csv", index=False)
    (S1 / "stage1_complete.json").write_text(json.dumps({"env": ENV, "jobs": len(jobs), "non_finite": C["non_finite"]}, indent=1))
    print(f"ALL DONE: {len(jobs)}/{len(jobs)} jobs. Download the output and send it back.")
else:
    print(f"RUN AGAIN: {SUM['remaining']} jobs remain. Next session: attach this session's output as input.")
print(subprocess.run(["du", "-sh", str(OUT)], capture_output=True, text=True).stdout)
"""),
]


# ------------------------------------------------------------------------------------- N05
N05 = [
    ("markdown", r"""
# N05 — Equal-budget tuning (plan Phase 7; `results/tuning/TUNING_SPEC.md`)

Every method's 3-value grid × seeds 100, 101 on the held-out sequence RGG → PLC → RoC → RGG → PLC
(84 runs, from scratch), then the grid-edge rule G3 (one extra value for **every** method, 28 runs)
if any method's best value is at a grid edge. The rounds are decided by `cgrl/tuning/plan.py`
from the finished runs; nobody chooses anything by hand.

**Run this notebook again until it prints `TUNING DONE`** (estimated 1–2 sessions; not measured).

**Session settings:** Accelerator **GPU T4 x2** · Internet **On** · Inputs: **cgrl-code** (the new
version), **cgrl-pools**, and from the 2nd session on **the output of the previous N05 session**.
Run with *Save Version → Save & Run All*. The output is small (JSON only): download it all.
"""),
    ("code", FIND_CODE), _SETUP, _POOLS, _EXTRA, _TESTS, _ENV,
    ("code", r"""
# Frozen inputs: pilot decisions (c, budget) and g from Phase 6 must be there; tuned values must not.
assert os.path.exists("configs/frozen/pilot.yaml") and os.path.exists("configs/frozen/sgbc_g.yaml")
assert not os.path.exists("configs/frozen/tuned.yaml"), "tuned.yaml exists: tuning is already frozen"
print("c =", CFG["ppo"]["bc"]["loss_scale_c"], "| g =", CFG["ppo"]["sgbc"]["g"], "| budget =", CFG["ppo"]["budget_per_regime"])
assert CFG["ppo"]["bc"]["loss_scale_c"] == 10.0 and CFG["ppo"]["sgbc"]["g"] == "one"
from cgrl.tuning import session as TS
T = OUT / "tuning"
prev = sorted({Path(p).parent.parent for p in glob.glob("/kaggle/input/**/tuning/done/*.json", recursive=True)},
              key=lambda d: len(list((d / "done").glob("*.json"))))
PREV = prev[-1:]
if PREV:
    old = [json.loads(f.read_text()) for f in (PREV[0] / "done").glob("*.json")]
    assert {r["job"].get("commit") for r in old} == {COMMIT}, "the previous session used another cgrl-code version"
    assert {r["result"].get("torch") for r in old} == {torch.__version__}, "the previous session used another torch version"
    print("previous session:", PREV[0], "|", len(old), "runs done there")
else:
    print("first session")
t = time.time()
R = TS.run_session(CFG, T, ROOTS, previous=PREV, deadline_s=5 * 3600, commit=COMMIT, per_gpu=2)
print(f"session: {(time.time() - t) / 3600:.2f} h")
"""),
    ("code", r"""
if R["done"]:
    rows = TS.write_outputs(CFG, T, R["plan"], T / "tuned.yaml", COMMIT)
    assert {r["commit"] for r in rows} == {COMMIT} and {r["torch"] for r in rows} == {torch.__version__}
    (T / "tuning_env.json").write_text(json.dumps(ENV, indent=1))
    print(open(T / "tuned.yaml").read())
    print("G3 triggered:", R["plan"]["g3_triggered"])
    print(f"TUNING DONE: {len(rows)} runs. Download the output and send it back.")
else:
    print(f"RUN AGAIN: stopped in {R['stage']} with {R['remaining']} runs left. "
          "Next session: attach this session's output as input.")
shutil.rmtree(OUT / "extra-pools", ignore_errors=True)
print(subprocess.run(["du", "-sh", str(OUT)], capture_output=True, text=True).stdout)
"""),
]


# ------------------------------------------------------------------------------------- N08
_FROZEN8 = ("code", r"""
# Frozen inputs (Amendments 6-8): pilot decisions, g, tuned values. Nothing here may differ.
for f in ("configs/frozen/pilot.yaml", "configs/frozen/sgbc_g.yaml", "configs/frozen/tuned.yaml"):
    assert os.path.exists(f), f"missing {f}: wrong cgrl-code version"
assert CFG["ppo"]["bc"]["loss_scale_c"] == 10.0 and CFG["ppo"]["sgbc"]["g"] == "one"
assert CFG["tuned"]["M11"] == {"bc.lambda0": 0.01} and CFG["tuned"]["M7"] == {"bc.lambda0": 1.0}
print("c = 10 | g = one | tuned values loaded for", len(CFG["tuned"]), "methods")
from cgrl.stage2 import jobs as J8, session as S8
from cgrl.stage2.runs import preflight, c1_digests, C1_EXPECTED
# Phase 8 reads the frozen pools AND the C1 pools built above (N08-pilot v1 lost the second root).
ROOTS = [POOLS, str(EXTRA)]
DIG = c1_digests(EXTRA)
print("C1 pool digests match the pinned values:", DIG == C1_EXPECTED)
""")

N08_PILOT = [
    ("markdown", r"""
# N08-pilot — Phase 8 pilot (PREREGISTRATION Amendment 8, item 7)

Seed **900**; nothing from this notebook is ever part of a result. It checks, on this GPU machine,
everything the 6 Phase 8 accounts will do:

* (a) the whole test suite;
* (b) every job kind on every protocol it runs in (the 14 methods, M11-L1, A1–A5, joint, Sup-GNN:
  90 combinations), short budget;
* (c) one full-budget job per cost class: the measured times set the split into 6 shards (Amendment 9);
* (d) a resume test; (e) disk and output size;
* (f) a CUDA MPS trial (Amendment 10): Phase 8 uses MPS only if it starts, changes no result
  (bit-identical) and is at least 1.15x faster; otherwise it runs exactly as before.

**Session settings:** Accelerator **GPU T4 x2** · Internet **On** · Inputs: **cgrl-code** (new
version) and **cgrl-pools**. Run with *Save Version → Save & Run All* (about 2 h, estimate).
At the end it prints `PILOT OK` or `PILOT FAILED`. Download the output (small) and send it back.
"""),
    ("code", FIND_CODE), _SETUP, _POOLS, _EXTRA, _TESTS, _ENV, _FROZEN8,
    ("code", r"""
# (b) every job kind on every protocol, short budget; (c) timing jobs, full budget.
PL = OUT / "pilot8"
short, timing = S8.pilot_jobs(CFG, PL, ROOTS)
for j in short + timing:
    j.update(commit=COMMIT, threads=1)
PRE = preflight(short + timing + J8.phase8_jobs(CFG, OUT / "phase8", ROOTS), CFG, ROOTS)
print("preflight:", PRE)
assert PRE["ok"], f"missing pool files: {PRE['missing']}"
t = time.time()
SB = Q.run_queue(short, PL, deadline_s=3 * 3600, per_gpu=2, job_timeout_s=1800, hard_stop_s=3.5 * 3600)
print(f"(b) short jobs: {(time.time() - t) / 60:.1f} min")
t = time.time()
TB = Q.run_queue(timing, PL, deadline_s=3 * 3600, per_gpu=2, job_timeout_s=3600, hard_stop_s=3.5 * 3600)
print(f"(c) timing jobs: {(time.time() - t) / 60:.1f} min")
"""),
    ("code", r"""
# Check every short job: finished, finite, every regime evaluated, a checkpoint per regime.
import torch as _t
bad = []
for j in short:
    p = PL / "done" / f"{j['id']}.json"
    if not p.exists():
        bad.append((j["id"], "not done")); continue
    r = json.loads(p.read_text())
    if not r["ok"] or not r["result"].get("finite", False):
        bad.append((j["id"], "failed or non-finite")); continue
    ck = _t.load(PL / "ckpts" / f"{j['id']}.pt", weights_only=False)
    if len(ck["ckpts"]) != len(r["result"]["rows"]):
        bad.append((j["id"], "checkpoints != regimes"))
print("short jobs with problems:", bad or "none")
COSTS, MISSING_T = S8.measured_costs(PL, timing)
print(json.dumps(COSTS, indent=1), "| timing jobs missing:", MISSING_T or "none")
"""),
    ("code", r"""
# (d) resume test, (e) disk; then the shard split from the measured costs.
RES = S8.resume_test(CFG, OUT / "resume8", ROOTS, COMMIT)
print("resume:", RES)
DISK = S8.disk_report(OUT)
print("disk:", DISK)
def code_digest(root="."):
    # hash of the code jobs execute: cgrl/**/*.py and configs/ without the shard file (committed after
    # the pilot); line endings normalized. Equal digests: the pilot tested exactly this code.
    import hashlib
    root = Path(root)
    files = sorted(root.glob("cgrl/**/*.py")) + sorted(p for p in root.glob("configs/**/*")
                                                       if p.is_file() and p.name != "phase8_shards.json")
    h = hashlib.sha256()
    for p in files:
        if "__pycache__" not in p.parts:
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
# (f) CUDA MPS trial (Amendment 10): the same 12 short jobs without MPS, then with MPS (2 and 3 per GPU).
from cgrl.stage2 import mps as MPS
mjobs = [dict(j, id=j["id"].replace("pilot_short", "pilot_mps")) for j in short
         if j["protocol"] == "P1" and j["kind"] == "s2"][:12]
MPSR = MPS.trial(mjobs, OUT / "mps8")
print("MPS trial:", json.dumps(MPSR, indent=1))
RUN = {"mps": MPSR["use"], "per_gpu": MPSR["per_gpu"]}
jobs8 = J8.phase8_jobs(CFG, OUT / "phase8", ROOTS)
SH, proj = None, None
if not MISSING_T:
    SH = J8.write_shards(jobs8, COSTS, OUT / "phase8_shards.json", extra={"run": RUN, "pilot_env": ENV,
                                                                            "pilot_code_digest": code_digest(".")})
    slots = max(1, 2 * torch.cuda.device_count())
    speed = MPSR["speedup"] if MPSR["use"] else 1.0
    proj = [round(s["est_seconds"] / slots / speed / 3600 + 0.6, 2) for s in SH["shards"]]   # + setup and tests
    print("projected hours per shard (one account each):", proj, "| block-1 jobs per shard:",
          [s["block1_jobs"] for s in SH["shards"]])
ckpt_mb = sum(p.stat().st_size for p in (PL / "ckpts").glob("*.pt")) / max(1, len(list((PL / "ckpts").glob("*.pt")))) / 1e6
REPORT = {"env": ENV, "preflight": PRE, "c1_digests": DIG, "c1_digests_match": DIG == C1_EXPECTED,
          "short_problems": bad, "timing_missing": MISSING_T, "costs_seconds": COSTS, "resume": RES, "disk": DISK,
          "projected_hours_per_shard": proj, "ckpt_mb_per_job": round(ckpt_mb, 3),
          "projected_output_mb_per_shard": round(ckpt_mb * len(jobs8) / 6 + 20, 0),
          "shards_sha256_job_ids": SH and SH["sha256_job_ids"], "mps_trial": MPSR, "run": RUN}
# time is reported, not a failure: a shard longer than one session resumes in a second one
REPORT["sessions_per_shard"] = proj and [int(-(-h // 9.5)) for h in proj]
ok = (not bad and not MISSING_T and RES["ok"] and DISK["free_gb"] > 5 and DIG == C1_EXPECTED and PRE["ok"])
REPORT["ok"] = ok
(OUT / "pilot8_report.json").write_text(json.dumps(REPORT, indent=1))
shutil.rmtree(OUT / "extra-pools", ignore_errors=True)
shutil.rmtree(OUT / "resume8", ignore_errors=True)
shutil.rmtree(OUT / "mps8", ignore_errors=True)
print(json.dumps(REPORT, indent=1))
print("PILOT OK: send pilot8_report.json and phase8_shards.json" if ok else "PILOT FAILED: send pilot8_report.json")
"""),
]


_TESTS8 = ("code", r"""
# 2. Tests (Amendment 10). The pilot ran the whole suite with this exact code on this machine type.
# Same code (hash of cgrl/ and configs/), torch, CUDA, GPUs and Python as the pilot: the GPU tests and
# the Phase 8 checks only.
# Anything different: the whole suite, as in every earlier notebook.
SHD0 = json.loads(open(S8.SHARDS_FILE).read())
PILOT_ENV = SHD0.get("pilot_env") or {}
KEYS = ("torch", "cuda", "gpus", "python")
def code_digest(root="."):
    # hash of the code jobs execute: cgrl/**/*.py and configs/ without the shard file (committed after
    # the pilot); line endings normalized. Equal digests: the pilot tested exactly this code.
    import hashlib
    root = Path(root)
    files = sorted(root.glob("cgrl/**/*.py")) + sorted(p for p in root.glob("configs/**/*")
                                                       if p.is_file() and p.name != "phase8_shards.json")
    h = hashlib.sha256()
    for p in files:
        if "__pycache__" not in p.parts:
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
cur = {**{k2: ENV[k2] for k2 in KEYS}, "code": code_digest(".")}
ref = {**{k2: PILOT_ENV.get(k2) for k2 in KEYS}, "code": SHD0.get("pilot_code_digest")}
same = cur == ref
print("same code, torch, CUDA, GPUs and Python as the pilot:", same, "" if same else f"| now {cur} | pilot {ref}")
if same:
    args = ["tests/test_gpu.py", "tests/test_stage2.py", "tests/test_configs.py", "-k", "not one_short and not end_to_end"]
else:
    print("differs from the pilot:", PILOT_ENV, "-> the whole test suite")
    args = ["tests"]
t = time.time()
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *args],
                   capture_output=True, text=True, env=dict(os.environ))
print(r.stdout[-3000:], r.stderr[-2000:])
print(f"{(time.time() - t) / 60:.1f} min")
(OUT / "tests_gpu.txt").write_text(r.stdout + r.stderr)
assert r.returncode == 0, "a test fails on the GPU. Stop here and send tests_gpu.txt"
if torch.cuda.is_available():
    assert " skipped" not in r.stdout.splitlines()[-1], "some tests were skipped: send tests_gpu.txt"
""")


def n08_shard(k):
    return [
        ("markdown", rf"""
# N08 — Phase 8, shard {k} of 6 (PREREGISTRATION Amendments 6-11)

This account runs **shard {k}** only, in two sessions (Amendment 11):

1. **Session 1** (no earlier output attached): only this shard's **block-1** jobs (about 2.5 h). It prints
   `BLOCK 1 DONE`. Download `phase8_shard{k}_results.json.gz` and send it.
2. **Session 2** (attach session 1's output): everything that is left. **Run again until it prints
   `SHARD {k} DONE`.**

* A session starts no new job after 10 h and saves everything. The next session takes the previous
  session's output as input and skips every finished job.
* A failed job is retried once at the end of the queue; the other jobs go on.
* Every session must use the **same cgrl-code version** (the notebook stops otherwise).

**Session settings:** Accelerator **GPU T4 x2** · Internet **On** · Inputs: **cgrl-code**, **cgrl-pools**,
and from the 2nd session on **the output of the previous session of this notebook**.
Run with *Save Version → Save & Run All*.
"""),
        ("code", FIND_CODE), _SETUP, _POOLS, _EXTRA, _ENV, _FROZEN8, _TESTS8,
        ("code", rf"""
SHARD = {k}
P8 = OUT / "phase8"
assert os.path.exists(S8.SHARDS_FILE), "configs/frozen/phase8_shards.json missing: wrong cgrl-code version"
jobs, SHD = S8.shard_jobs(CFG, SHARD, P8, ROOTS)
print(f"shard {{SHARD}}: {{len(jobs)}} jobs, {{SHD['shards'][SHARD]['block1_jobs']}} in block 1")
assert DIG == C1_EXPECTED, f"C1 pools differ from the pinned build: {{DIG}}"
PRE = preflight(jobs, CFG, ROOTS)
print("preflight:", PRE)
assert PRE["ok"], f"missing pool files: {{PRE['missing']}}"
prev = sorted({{Path(p).parent.parent for p in glob.glob("/kaggle/input/**/phase8/done/*.json", recursive=True)}},
              key=lambda d: len(list((d / "done").glob("*.json"))))
PREV = prev[-1:]
if PREV:
    old = [json.loads(f.read_text()) for f in (PREV[0] / "done").glob("*.json")]
    ids = {{j["id"] for j in jobs}}
    assert all(r["job"]["id"] in ids for r in old), "the attached output belongs to another shard"
    assert {{r["job"].get("commit") for r in old}} == {{COMMIT}}, "the previous session used another cgrl-code version"
    assert {{r["result"].get("torch") for r in old if r.get("ok")}} <= {{torch.__version__}}, "another torch version"
    print("previous session:", PREV[0], "|", len(old), "jobs done there")
else:
    print("first session of this shard")
for j in jobs:
    j.update(commit=COMMIT, threads=1)
# Amendment 11: the first session runs this shard's block-1 jobs only; later sessions run everything left.
FIRST = not PREV
RUNJOBS = [j for j in jobs if j["phase8_block"] == 1] if FIRST else jobs
print("this session:", "block 1 only" if FIRST else "everything left", "|", len(RUNJOBS), "jobs in its queue")
t = time.time()
# Amendment 10: MPS only if the pilot chose it; a daemon that does not start means no MPS, 2 per GPU.
RUN = SHD.get("run", {{"mps": False, "per_gpu": 2}})
from cgrl.stage2 import mps as MPS
MPSS = MPS.start(OUT / "mps") if RUN["mps"] else {{"started": False, "why": "not chosen by the pilot"}}
PER_GPU = RUN["per_gpu"] if MPSS["started"] else 2
print("MPS:", MPSS["started"], "|", MPSS.get("why", ""), "| workers per GPU:", PER_GPU)
try:
    SUM = Q.run_queue(RUNJOBS, P8, previous=PREV, deadline_s=S8.DEADLINE_S, per_gpu=PER_GPU,
                      job_timeout_s=S8.JOB_TIMEOUT_S, hard_stop_s=S8.HARD_STOP_S)
finally:
    if MPSS["started"]:
        MPS.stop()
print(f"session: {{(time.time() - t) / 3600:.2f}} h")
"""),
        ("code", rf"""
n = S8.pack(P8, jobs, OUT / "phase8_shard{k}_results.json.gz")
print("records packed:", n, "of", len(jobs))
if FIRST and SUM["all_done"]:
    print("BLOCK 1 DONE (shard {k}): download phase8_shard{k}_results.json.gz and send it back. "
          "Then run this notebook again with THIS session's output attached as input.")
elif FIRST:
    print(f"BLOCK 1 NOT FINISHED: {{SUM['remaining']}} block-1 jobs remain (failed twice: {{SUM['failed']}}). "
          "Run again with this session's output attached; send phase8_shard{k}_results.json.gz and this log.")
elif SUM["all_done"]:
    C = S8.check_complete(P8, jobs, COMMIT, torch.__version__)
    print(json.dumps({{k2: v for k2, v in C.items() if k2 != "missing_ckpts"}}, indent=1), "missing ckpts:", len(C["missing_ckpts"]))
    assert C["ok"], "completion checks failed: send phase8_shard{k}_results.json.gz and this log"
    (OUT / "phase8_shard{k}_complete.json").write_text(json.dumps({{"env": ENV, **C}}, indent=1))
    print("SHARD {k} DONE: download phase8_shard{k}_results.json.gz and send it back.")
elif SUM["failed"] and SUM["remaining"] == len(SUM["failed"]):
    print("SHARD {k}: only twice-failed jobs remain:", SUM["failed"], "- send phase8_shard{k}_results.json.gz and this log")
else:
    print(f"RUN AGAIN: {{SUM['remaining']}} jobs remain. Next session: attach this session's output as input.")
shutil.rmtree(OUT / "extra-pools", ignore_errors=True)
print("disk:", S8.disk_report(OUT))
"""),
    ]


# ------------------------------------------------------------------------------------- N09
def n09_shard(k):
    return [
        ("markdown", rf"""
# N09 — Phase 9, shard {k} of 6: robustness and generalization (PREREGISTRATION Amendment 14)

Evaluation only, no training. It evaluates the end-of-regime checkpoints of every Phase 8 run of
**shard {k}** (the runs this account trained) on 12 test sets: ER and BA at n = 80 and 160, random
regular graphs, Topology Zoo (in range and larger), and the 5 main families with structural noise.

Each checkpoint is first checked: it must reproduce a p value recorded during Phase 8 training.

**Session settings:** Accelerator **GPU T4 x2** · Internet **On** · Inputs:
* **cgrl-code** (the new version, with Phase 9),
* **cgrl-pools**,
* the output of **this account's last N08_shard{k} session** (*Add Input → Notebook Output Files*; the
  version that printed `SHARD {k} DONE`).

Run with *Save Version → Save & Run All*. It prints `PHASE 9 SHARD {k} DONE`; download
`phase9_shard{k}_results.json.gz` and send it. If it prints `RUN AGAIN`, run once more with this
session's output attached as well.
"""),
        ("code", FIND_CODE), _SETUP, _POOLS, _EXTRA, _ENV,
        ("code", r"""
# Phase 9 inputs: frozen pools, C1 pools (the reproduction check of C1 runs) and the Phase 9 pools
# shipped in cgrl-code (Topology Zoo, noise), each checked against the digests pinned in the code.
from cgrl.stage2 import jobs as J8, session as S8, robust as R9
from cgrl.stage2.runs import c1_digests, C1_EXPECTED
P9ROOT = os.path.join(os.getcwd(), "data", "p9-pools")
ROOTS = [POOLS, str(EXTRA), P9ROOT]
os.environ["CGRL_P9_POOLS"] = P9ROOT
DIG = c1_digests(EXTRA)
DIG9 = R9.p9_digests([P9ROOT])
print("C1 pools match:", DIG == C1_EXPECTED, "| Phase 9 pools match:", DIG9 == R9.P9_EXPECTED)
assert DIG == C1_EXPECTED and DIG9 == R9.P9_EXPECTED, "pools differ from the pinned build"
"""),
        ("code", r"""
# Tests: the GPU checks, the Phase 8 checks and the Phase 9 tests (a short real run of every model
# kind, then its Phase 9 evaluation, which must reproduce the recorded p exactly).
t = time.time()
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests/test_gpu.py",
                    "tests/test_p9.py", "tests/test_stage2.py", "-k", "not one_short and not end_to_end"],
                   capture_output=True, text=True, env=dict(os.environ))
print(r.stdout[-3000:], r.stderr[-2000:])
print(f"{(time.time() - t) / 60:.1f} min")
(OUT / "tests_gpu.txt").write_text(r.stdout + r.stderr)
assert r.returncode == 0, "a test fails on the GPU. Stop here and send tests_gpu.txt"
if torch.cuda.is_available():
    assert " skipped" not in r.stdout.splitlines()[-1], "some tests were skipped: send tests_gpu.txt"
"""),
        ("code", rf"""
SHARD = {k}
P9 = OUT / "phase9"
SHD = json.loads(open(S8.SHARDS_FILE).read())
ids8 = set(SHD["shards"][SHARD]["jobs"])
jobs8 = J8.phase8_jobs(CFG, OUT / "phase8", ROOTS)
# the attached Phase 8 output of this shard: the folder with the most finished records
src = sorted({{Path(p).parent.parent for p in glob.glob("/kaggle/input/**/phase8/done/*.json", recursive=True)}},
             key=lambda d: len(list((d / "done").glob("*.json"))))
assert src, "attach the output of this account's last N08_shard{k} session (Add Input -> Notebook Output Files)"
SRC8 = src[-1]
recs = [json.loads(f.read_text()) for f in (SRC8 / "done").glob("*.json")]
assert {{r["job"]["id"] for r in recs}} == ids8, "the attached Phase 8 output is not shard {k}, or it is incomplete"
print("Phase 8 output:", SRC8, "|", len(recs), "runs |", len(list((SRC8 / "ckpts").glob("*.pt"))), "checkpoint files")
jobs = R9.p9_jobs(jobs8, [SRC8], P9, ROOTS, shard_ids=ids8)
for j in jobs:
    j.update(commit=COMMIT, threads=1)
prev = sorted({{Path(p).parent.parent for p in glob.glob("/kaggle/input/**/phase9/done/*.json", recursive=True)}},
              key=lambda d: len(list((d / "done").glob("*.json"))))
PREV = prev[-1:]
if PREV:
    old = [json.loads(f.read_text()) for f in (PREV[0] / "done").glob("*.json")]
    assert {{r["job"].get("commit") for r in old}} == {{COMMIT}}, "the previous session used another cgrl-code version"
    print("previous Phase 9 session:", PREV[0], "|", len(old), "jobs done there")
print("this session:", len(jobs), "jobs (one per Phase 8 run)")
t = time.time()
SUM = Q.run_queue(jobs, P9, previous=PREV, deadline_s=S8.DEADLINE_S, per_gpu=2,
                  job_timeout_s=S8.JOB_TIMEOUT_S, hard_stop_s=S8.HARD_STOP_S)
print(f"session: {{(time.time() - t) / 3600:.2f}} h")
"""),
        ("code", rf"""
n = S8.pack(P9, jobs, OUT / "phase9_shard{k}_results.json.gz")
print("records packed:", n, "of", len(jobs))
done = [json.loads((P9 / "done" / f"{{j['id']}}.json").read_text()) for j in jobs if (P9 / "done" / f"{{j['id']}}.json").exists()]
okr = [d["result"] for d in done if d.get("ok")]
not_repro = [r["phase8_id"] for r in okr if not r["repro_ok"]]
print("checkpoints evaluated:", sum(len(r["checkpoints"]) for r in okr),
      "| runs whose checkpoints do not reproduce training:", len(not_repro), not_repro[:5],
      "| largest difference:", max([r["repro_max_diff"] for r in okr], default=None))
if SUM["all_done"]:
    print("PHASE 9 SHARD {k} DONE: download phase9_shard{k}_results.json.gz and send it back.")
elif SUM["failed"] and SUM["remaining"] == len(SUM["failed"]):
    print("PHASE 9 SHARD {k}: only twice-failed jobs remain:", SUM["failed"], "- send the results file and this log")
else:
    print(f"RUN AGAIN: {{SUM['remaining']}} jobs remain. Next session: attach this session's output too.")
shutil.rmtree(OUT / "extra-pools", ignore_errors=True)
print("disk:", S8.disk_report(OUT))
"""),
    ]


# ------------------------------------------------------------------------------------- N12
def n12(part):
    first = ("this notebook tunes the always-on baseline first (8 runs; the code picks the value) and holds half of its runs"
             if part in "AE" else "no tuning in this notebook")
    fill = lambda t: t.replace("@PART@", part).replace("@FIRST@", first)
    return [
    ("markdown", fill(r"""
# N12@PART@ — review runs, part @PART@ of A, B, C, D, E (PREREGISTRATION Amendments 19 to 21)

The five notebooks are independent: run them on different accounts at the same time, or one after the other.
Each needs about 10 h of GPU time (an estimate): one session, and a short second one if the log asks for it.

1. **Session 1:** inputs **cgrl-code** (new version) and **cgrl-pools** only.
2. **Session 2**, if the log says `RUN AGAIN`: the same inputs **plus the output of session 1 of THIS notebook**
   (*Add Input → Notebook Output Files*).

Part @PART@: @FIRST@. Order: five-regime runs with seeds 0-4 (with the second problem), seeds 5-9, the longer sequence,
the larger graphs. No new run starts after 10 h; finished runs are kept and never repeated.

**Session settings:** Accelerator **GPU T4 x2** · Internet **On** · run with *Save Version → Save & Run All*.
**At the end of every session** download `review_runs_@PART@_results.json.gz` (small) and send it.
""")),
    ("code", FIND_CODE), _SETUP, _POOLS, _EXTRA, _ENV, _FROZEN8,
    ("code", r"""
# Tests of the code that runs below, on this GPU (a few minutes). Any failure or skip stops the notebook.
# The slow CPU-only tests (short runs, stop and resume of a whole session) passed before the bundle was made.
t = time.time()
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests/test_extra.py", "tests/test_gpu.py",
                    "tests/test_configs.py", "-k", "not whole_session and not short_run and not same_run"],
                   capture_output=True, text=True, env=dict(os.environ))
print(r.stdout[-3000:], r.stderr[-2000:])
print(f"{(time.time() - t) / 60:.1f} min")
(OUT / "tests_gpu.txt").write_text(r.stdout + r.stderr)
assert r.returncode == 0, "a test fails on the GPU. Stop here and send tests_gpu.txt"
if torch.cuda.is_available():
    assert " skipped" not in r.stdout.splitlines()[-1], "some tests were skipped: send tests_gpu.txt"
"""),
    ("code", fill(r"""
from cgrl.stage2 import extra as X
PART = "@PART@"
R12 = OUT / "review12"
assert DIG == C1_EXPECTED, f"C1 pools differ from the pinned build: {DIG}"
PRE = X.preflight(CFG, ROOTS)
print("preflight:", PRE)
assert PRE["ok"], f"missing or changed pool files: {PRE['missing']}"
prev = sorted({Path(p).parent.parent for p in glob.glob("/kaggle/input/**/review12/done/*.json", recursive=True)},
              key=lambda d: len(list((d / "done").glob("*.json"))))
if prev:
    old = [json.loads(f.read_text()) for d in prev for f in (d / "done").glob("*.json")]
    mine = {j["id"] for j in X.all_jobs(1.0, R12, ROOTS, PART)}
    assert all(r["job"]["id"] in mine or r["job"]["kind"] == "x_tune" and PART in X.TUNING_PARTS for r in old), \
        "the attached output belongs to another part (A to E)"
    assert {r["job"].get("commit") for r in old} == {COMMIT}, "the previous session used another cgrl-code version"
    assert {r["result"].get("torch") for r in old if r.get("ok")} <= {torch.__version__}, "another torch version than the previous session"
    print("previous sessions:", len({r["job"]["id"] for r in old}), "runs done there")
else:
    print("first session of part", PART)
t = time.time()
SUM = X.session(CFG, R12, ROOTS, part=PART, previous=prev, commit=COMMIT, per_gpu=2)
print(json.dumps(SUM, indent=1), f"\n{(time.time() - t) / 3600:.2f} h")
""")),
    ("code", fill(r"""
recs, jobs = X.pack(CFG, R12, ROOTS, OUT / "review_runs_@PART@_results.json.gz", PART)
REP = X.check_repeats(recs)
if REP:
    print("repeated Phase 8 runs:", json.dumps(REP, indent=1))
(OUT / "review_runs_@PART@_summary.json").write_text(json.dumps({"env": ENV, "summary": SUM, "repeats": REP}, indent=1))
print("runs packed:", len(recs))
shutil.rmtree(OUT / "extra-pools", ignore_errors=True)
print("disk:", S8.disk_report(OUT))
if SUM["complete"]:
    bad = [i for i, r in recs.items() if not r["ok"] or not r["result"]["finite"] or r["job"]["commit"] != COMMIT]
    assert not bad and len(recs) == len(jobs), f"completion checks failed: {bad[:5]}"
    print("PART @PART@ DONE: download review_runs_@PART@_results.json.gz and review_runs_@PART@_summary.json and send them.")
elif SUM["failed"]:
    print("SOME RUNS FAILED TWICE:", SUM["failed"], "- send review_runs_@PART@_results.json.gz and this log")
else:
    print("RUN AGAIN: attach THIS session's output as input and run the same notebook once more.",
          f"Runs left: {SUM['remaining']}")
""")),
    ]


def main():
    for name, cells in (("N01_pools.ipynb", N01), ("N02_pilot.ipynb", N02),
                        ("N03_pilot.ipynb", N03_PILOT), ("N03_stage1.ipynb", N03), ("N05_tuning.ipynb", N05), ("N08_pilot.ipynb", N08_PILOT), *[(f"N08_shard{k}.ipynb", n08_shard(k)) for k in range(6)],
                        *[(f"N09_shard{k}.ipynb", n09_shard(k)) for k in range(6)],
                        *[(f"N12{p}_review_runs.ipynb", n12(p)) for p in "ABCDE"]):
        path = HERE / name
        path.write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
