"""Conflict test for Minimum Dominating Set without training (pre-registration Amendment 20, item 3).

python -m cgrl.analysis.mds_conflict   -> results/diagnosis/mds_conflict.json"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from ..graphs.pools import load_pool, unpack

REPO = Path(__file__).resolve().parents[2]
FAMS = ["ER", "BA", "WS", "SBM", "GRID"]
RULES = list(product((-1, -0.5, -0.2, 0, 0.2, 0.5), (-1, -0.5, 0, 0.5), (0, 1, 3, 10)))        # a, b, c


@torch.no_grad()
def sizes(A, n, rules):
    """(rules, graphs) sizes of the sets that the rules build. Ties: lowest index."""
    G, N = A.shape[:2]
    P = torch.tensor(rules, dtype=torch.float)
    out = []
    for a, b, c in P:
        valid = torch.arange(N)[None] < n[:, None]
        deg, sel = A.sum(-1).float(), torch.zeros(G, N, dtype=torch.bool)
        w = 1 / (1 + deg)
        for _ in range(N):
            und = valid & ~(sel | (A & sel.unsqueeze(1)).any(-1))
            act = und.any(1)
            if not act.any():
                break
            uf = und.float()
            u = torch.bmm(A.float(), uf.unsqueeze(-1)).squeeze(-1) + uf
            s = torch.bmm(A.float(), (uf * w).unsqueeze(-1)).squeeze(-1) + uf * w
            score = u + a * deg + b * (valid & ~und).float() + c * s
            v = score.masked_fill(~(valid & (u > 0)), -1e9).argmax(1)
            sel[torch.arange(G), v] |= act
        out.append(sel.sum(1))
    return torch.stack(out).numpy()


def main():
    best, own, ev = {}, {}, {}
    for f in FAMS:
        t = load_pool(REPO / "data" / "cgrl-pools" / "train" / f"{f}.npz")
        A, n = torch.from_numpy(unpack(t["adj"][:200], 60)), torch.from_numpy(t["n"][:200].astype(np.int64))
        m = sizes(A, n, RULES).mean(1)                 # mean size: the optimum of training graphs is not known
        best[f] = int(m.argmin())
    for f in FAMS:
        e = load_pool(REPO / "data" / "mds-pools" / "eval" / f"{f}.npz")
        A, n = torch.from_numpy(unpack(e["adj"], 60)), torch.from_numpy(e["n"].astype(np.int64))
        s = sizes(A, n, [RULES[best[g]] for g in FAMS])
        ev[f] = {g: float((e["opt"] / s[i]).mean()) for i, g in enumerate(FAMS)}
    loss = {f"{g} rule on {f}": round(ev[f][f] - ev[f][g], 4) for f in FAMS for g in FAMS if f != g}
    v = np.array(list(loss.values()))
    out = {"criteria": "Amendment 20, item 3", "best_rule_a_b_c": {f: RULES[best[f]] for f in FAMS}, "p_own_rule": {f: round(ev[f][f], 4) for f in FAMS},
           "loss": loss, "pairs_ge_0.03": int((v >= 0.03).sum()), "pairs": len(v), "mean_loss": float(v.mean()), "max_loss": float(v.max())}
    (REPO / "results" / "diagnosis" / "mds_conflict.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
