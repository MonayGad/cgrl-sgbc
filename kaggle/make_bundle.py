"""Zip the code for the private Kaggle dataset `cgrl-code`.

    python kaggle/make_bundle.py            -> dist/cgrl-code.zip

The zip holds cgrl/, configs/, tests/, kaggle/, pyproject.toml and a COMMIT file with the
git commit hash, which every notebook prints. Refuses to run with uncommitted changes,
so the hash in COMMIT always describes the code exactly.
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["cgrl", "configs", "tests", "kaggle", "pyproject.toml", "README.md", "PREREGISTRATION.md",
           "results/diagnosis/conflict_test.py",    # test_costs checks C1 costs against it
           "results/stage1/distances_and_pilot_pairs.json",   # N03-pilot pairs (Amendment 5)
           "results/stage1/distances.csv",                    # test_stage1_analysis uses the real d table
           "data/p9-pools",                                   # Phase 9 test pools (Amendment 14), 0.7 MB
           "data/xl-pools", "data/mds-pools"]                 # Amendment 20, checked against configs/frozen/{xl,mds}_pools.json


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty and "--allow-dirty" not in sys.argv:
        sys.exit(f"uncommitted changes, commit first:\n{dirty}")
    commit = git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    out = ROOT / "dist" / "cgrl-code.zip"
    out.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("cgrl-code/COMMIT", commit + "\n")
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if "__pycache__" in f.parts or f.suffix in (".pyc", ".ipynb_checkpoints"):
                    continue
                z.write(f, "cgrl-code/" + f.relative_to(ROOT).as_posix())
                n += 1
    print(f"{out}  ({n} files, commit {commit[:12]})")


if __name__ == "__main__":
    main()
