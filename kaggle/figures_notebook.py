"""Build kaggle/N11_figures.ipynb and its input dataset dist/cgrl-figures.zip.

    python kaggle/figures_notebook.py <data folder made by cgrl.analysis.paper_data>

Refuses to run with uncommitted changes, so the COMMIT file in the zip describes the code exactly.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_bundle import ROOT, git

MD = """# N11 — Figures for the paper (IEEE sizes)

Draws all figures of the paper as vector PDF, plus a PNG preview of each. No result is changed.

**Inputs (Add Input → Your Datasets):**
1. **cgrl-figures**: the new dataset (upload `cgrl-figures.zip`).
2. **cgrl-pools**: the graph pools used in every earlier notebook. Needed for figure 9 only.

**Settings:** Accelerator **GPU T4 x2**. Internet can stay off.

**Run:** *Save Version → Save & Run All*. About 15 minutes (estimate). Figure 9 needs two training runs of
about 11 minutes each, which run at the same time, one per GPU (PREREGISTRATION, Amendment 16). Everything
else is drawn from saved results.

**At the end** it prints `FIGURES DONE`. Download `cgrl_paper_figures.zip` from the output and send it.
"""

FIND = r'''# 1. Find the attached data and code.
import glob, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
IN, WORK, TMP = "/kaggle/input", Path("/kaggle/working"), Path("/kaggle/tmp")
hits = glob.glob(f"{IN}/**/cgrl-figures/COMMIT", recursive=True)
assert hits, "Attach the dataset 'cgrl-figures' (Add Input -> Your Datasets) and run again."
SRC = Path(hits[0]).parent
CODE = TMP / "cgrl-figures"
shutil.rmtree(CODE, ignore_errors=True); shutil.copytree(SRC, CODE)
os.chdir(CODE); sys.path.insert(0, str(CODE))
DATA = CODE / "figdata"
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
man = json.loads(Path("MANIFEST.json").read_text())
bad = [f for f, h in man.items() if not Path(f).exists() or sha(f) != h]
assert not bad, f"files missing or changed in the upload: {bad[:5]}"
print("code commit:", Path("COMMIT").read_text().strip(), "| files verified:", len(man))
import matplotlib, networkx, numpy, torch
GPUS = torch.cuda.device_count()
print("torch", torch.__version__, "| matplotlib", matplotlib.__version__, "| GPUs:", GPUS)'''

START = r'''# 2. Start the two runs of figure 9 (one per GPU). If something is missing, the other figures are still drawn.
TR = WORK / "traces"; TR.mkdir(parents=True, exist_ok=True)
procs, why = {}, None
cand = [os.path.dirname(h) for h in glob.glob(f"{IN}/**/manifest.json", recursive=True)]
cand = [c for c in cand if os.path.exists(f"{c}/sig_norm.npz")]
if not cand:
    why = "the dataset 'cgrl-pools' is not attached"
elif GPUS == 0:
    why = "no GPU: set Accelerator to GPU T4 x2"
else:
    frozen = json.loads(Path("configs/frozen/pools.json").read_text())
    POOLS = next((c for c in cand if sha(f"{c}/manifest.json") == frozen["manifest_sha256"]), cand[0])
    need = ["sig_norm.npz"] + [f"{s}/{n}.npz" for s in ("train", "eval") for n in
            ("ER", "BA", "WS", "SBM", "GRID", "INTACT", "LOCAL10", "LOCAL20", "LOCAL30", "REPAIR")]
    files = json.load(open(f"{POOLS}/manifest.json"))["files"]
    if sha(f"{POOLS}/manifest.json") != frozen["manifest_sha256"] or any(files[f] != sha(f"{POOLS}/{f}") for f in need):
        why = "the attached cgrl-pools is not the frozen version"
if why is None:
    for i, p in enumerate(("P1", "P4")):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % GPUS), PYTHONPATH=str(CODE))
        log = open(TR / f"log_{p}.txt", "w")
        procs[p] = subprocess.Popen([sys.executable, "-m", "cgrl.analysis.trace_run", "--protocol", p, "--pools", POOLS,
                                     "--record", str(DATA / "runs.json"), "--out", str(TR / f"trace_{p}.json")],
                                    env=env, cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
    print("figure 9 runs started:", list(procs))
else:
    print("FIGURE 9 WILL BE MISSING:", why)'''

WAIT = r'''# 3. Wait for the two runs and compare each with its Phase 8 record.
t0 = time.time()
while any(q.poll() is None for q in procs.values()):
    if time.time() - t0 > 3600:
        [q.kill() for q in procs.values() if q.poll() is None]; print("stopped after 60 minutes"); break
    time.sleep(20)
    if int(time.time() - t0) % 120 < 20:
        print(f"{(time.time() - t0) / 60:.0f} min |", {p: "running" if q.poll() is None else "finished" for p, q in procs.items()}, flush=True)
for p in procs:
    print(p, "|", (TR / f"log_{p}.txt").read_text()[-1500:].strip())'''

DRAW = r'''# 4. Draw every figure.
from cgrl.analysis.paper_figures import make_all
OUT = WORK / "figures"; shutil.rmtree(OUT, ignore_errors=True)
names = make_all(DATA, OUT, TR)
print(len(names), "figures:", *names, sep="\n  ")'''

SHOW = r'''# 5. Preview.
from IPython.display import Image, Markdown, display
CAP = json.loads((OUT / "captions.json").read_text(encoding="utf-8"))
for n in names:
    display(Markdown(f"**{n}.** {CAP[n]}")); display(Image(str(OUT / f"{n}.png"), width=900))'''

ZIP = r'''# 6. Pack the output.
import zipfile
Z = WORK / "cgrl_paper_figures.zip"
with zipfile.ZipFile(Z, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.iterdir()):
        z.write(f, f"figures/{f.name}")
    for f in sorted(TR.iterdir()):
        z.write(f, f"traces/{f.name}")
    z.write("COMMIT", "COMMIT")
print(f"{Z.name}: {Z.stat().st_size / 1e6:.1f} MB")
print("FIGURES DONE" if "fig09_trigger_trace" in names else "FIGURES DONE, BUT FIGURE 9 IS MISSING (see step 2 or 3)")'''


def notebook():
    cells = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(True)}]
    for i, c in enumerate((FIND, START, WAIT, DRAW, SHOW, ZIP)):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(True)})
    for i, c in enumerate(cells):
        c["id"] = f"c{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def bundle(data: Path):
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        sys.exit(f"uncommitted changes, commit first:\n{dirty}")
    files = {}
    for item in ("cgrl", "configs"):
        for f in sorted((ROOT / item).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                files[f.relative_to(ROOT).as_posix()] = f.read_bytes()
    files["PREREGISTRATION.md"] = (ROOT / "PREREGISTRATION.md").read_bytes()
    for f in sorted(data.rglob("*")):
        if f.is_file():
            files["figdata/" + f.relative_to(data).as_posix()] = f.read_bytes()
    man = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["MANIFEST.json"] = json.dumps(man, indent=0).encode()
    files["COMMIT"] = (git("rev-parse", "HEAD") + "\n").encode()
    out = ROOT / "dist" / "cgrl-figures.zip"; out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr("cgrl-figures/" + k, v)
    print(f"{out} ({len(files)} files, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    if sys.argv[1] == "--notebook":
        (ROOT / "kaggle" / "N11_figures.ipynb").write_text(json.dumps(notebook(), indent=1, ensure_ascii=False), encoding="utf-8")
    else:
        bundle(Path(sys.argv[1]))
