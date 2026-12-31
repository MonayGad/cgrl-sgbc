"""Phase 7 tuning plan: rounds, selection, grid-edge rule (G3), frozen output.

Exactly results/tuning/TUNING_SPEC.md. Everything here is a pure function of the config and the
finished results, so any session recomputes the same rounds and decisions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

WAVE2 = {"M9": ("bc.lambda0", "M7"), "M14": ("frog.head_lr", "M6")}   # dependency param, source method
EXT = {"ppo.lr": (3e-5, 3e-3), "frog.head_lr": (3e-5, 3e-3), "ewc.lambda": (10.0, 1e5),
       "snp.alpha": (0.95, 0.3), "upgd.sigma": (1e-4, 1.0), "bc.lambda0": (0.01, 100.0),
       "detector.threshold_sigma": (1.0, 5.0)}
TIE = 1e-9


def _fmt(v):
    return repr(float(v))


def job_id(mid, param, v, seed, dep=None):
    jid = f"tuning__{mid}__TUNING__0__s{seed}__{param}__{_fmt(v)}"
    if dep is not None:
        jid += f"__{dep[0]}__{_fmt(dep[1])}"
    return jid


def make_job(cfg, mid, v, seed, roots, dep=None):
    m = cfg["methods"]["methods"][mid]
    param = m["tune"]["param"]
    values = {param: float(v)}
    if dep is not None:
        values[dep[0]] = float(dep[1])
    return {"id": job_id(mid, param, v, seed, dep), "kind": "tune", "block": "tuning", "method": mid,
            "param": param, "value": float(v), "dep": None if dep is None else [dep[0], float(dep[1])],
            "values": values, "seed": int(seed), "roots": [str(r) for r in roots], "deps": []}


def select(scores: dict, grid: list) -> float:
    """scores: value -> list of AP (one per seed). Highest mean; ties -> nearest the original grid
    middle, then the smaller value."""
    mid = grid[len(grid) // 2]
    means = {v: float(np.mean(s)) for v, s in scores.items()}
    best = max(means.values())
    cands = [v for v, m in means.items() if m >= best - TIE]
    return sorted(cands, key=lambda v: (abs(np.log(v) - np.log(mid)) if v > 0 and mid > 0 else abs(v - mid), v))[0]


class Planner:
    """Given finished results {job id: AP or None}, say which jobs to run next, or the final values."""

    def __init__(self, cfg, roots):
        self.cfg, self.roots = cfg, roots
        self.meth = cfg["methods"]["methods"]
        self.seeds = cfg["protocols"]["tuning_seeds"]
        self.wave1 = [m for m in self.meth if m not in WAVE2]

    def grid(self, mid):
        return list(self.meth[mid]["tune"]["grid"])

    def _scores(self, mid, values, done, dep=None):
        out = {}
        for v in values:
            aps = [done.get(job_id(mid, self.meth[mid]["tune"]["param"], v, s, dep)) for s in self.seeds]
            if any(a is None for a in aps):
                return None
            out[v] = aps
        return out

    def _jobs(self, mid, values, dep=None):
        return [make_job(self.cfg, mid, v, s, self.roots, dep) for v in values for s in self.seeds]

    def _ext_value(self, mid, scores):
        g = self.grid(mid)
        best = select(scores, g)
        lo, hi = EXT[self.meth[mid]["tune"]["param"]]
        if best == g[0]:
            return lo, "edge-first"
        if best == g[-1]:
            return hi, "edge-last"
        m0, m1 = np.mean(scores[g[0]]), np.mean(scores[g[-1]])
        return (lo, "interior-towards-first") if m0 > m1 else (hi, "interior-towards-last")

    def step(self, done: dict) -> dict:
        """Returns {"jobs": [...], "stage": str} while work remains, or {"final": {...}, ...} when done."""
        # round 1
        r1 = {m: self._scores(m, self.grid(m), done) for m in self.wave1}
        need = [j for m in self.wave1 if r1[m] is None for j in self._jobs(m, self.grid(m)) if j["id"] not in done]
        if need:
            return {"stage": "round 1", "jobs": need}
        sel1 = {m: select(r1[m], self.grid(m)) for m in self.wave1}
        # round 2 (dependencies from round 1)
        dep1 = {m: (p, sel1[src]) for m, (p, src) in WAVE2.items()}
        r2 = {m: self._scores(m, self.grid(m), done, dep1[m]) for m in WAVE2}
        need = [j for m in WAVE2 if r2[m] is None for j in self._jobs(m, self.grid(m), dep1[m]) if j["id"] not in done]
        if need:
            return {"stage": "round 2", "jobs": need}
        sel = dict(sel1)
        sel.update({m: select(r2[m], self.grid(m)) for m in WAVE2})
        scores = dict(r1)
        scores.update(r2)
        at_edge = {m: sel[m] in (self.grid(m)[0], self.grid(m)[-1]) for m in self.meth}
        g3 = any(at_edge.values())
        ext, ext_reason = {}, {}
        final_scores, final_dep = dict(scores), dict(dep1)
        if g3:
            # round 3: one extra value for every method (wave 1 first; wave 2 at its final dependency)
            for m in self.wave1:
                ext[m], ext_reason[m] = self._ext_value(m, scores[m])
            r3 = {m: self._scores(m, [ext[m]], done) for m in self.wave1}
            need = [j for m in self.wave1 if r3[m] is None for j in self._jobs(m, [ext[m]]) if j["id"] not in done]
            if need:
                return {"stage": "round 3 (G3 extension, wave 1)", "jobs": need}
            for m in self.wave1:
                final_scores[m] = {**scores[m], **r3[m]}
                sel[m] = select(final_scores[m], self.grid(m))
            for m, (p, src) in WAVE2.items():
                final_dep[m] = (p, sel[src])
                base = r2[m] if final_dep[m] == dep1[m] else self._scores(m, self.grid(m), done, final_dep[m])
                ext[m], ext_reason[m] = self._ext_value(m, base) if base is not None else (None, None)
                if base is None:                          # dependency changed: rerun the original grid first
                    need = [j for j in self._jobs(m, self.grid(m), final_dep[m]) if j["id"] not in done]
                    return {"stage": f"round 4 ({m} rerun: {src} changed)", "jobs": need}
                r = self._scores(m, [ext[m]], done, final_dep[m])
                if r is None:
                    need = [j for j in self._jobs(m, [ext[m]], final_dep[m]) if j["id"] not in done]
                    return {"stage": f"round 4 ({m} extension)", "jobs": need}
                final_scores[m] = {**base, **r}
                sel[m] = select(final_scores[m], self.grid(m))
        values = {}
        for m in self.meth:
            values[m] = {self.meth[m]["tune"]["param"]: float(sel[m])}
            if m in WAVE2:
                values[m][final_dep[m][0]] = float(final_dep[m][1])
        still_edge = {}
        if g3:
            for m in self.meth:
                vs = sorted(final_scores[m])
                still_edge[m] = sel[m] == ext[m] if ext.get(m) is not None else False
        return {"stage": "done", "final": values, "g3_triggered": g3, "at_edge_before_extension": at_edge,
                "extension": {m: {"value": ext.get(m), "reason": ext_reason.get(m)} for m in ext},
                "selected_at_new_edge_after_extension": still_edge,
                "scores": {m: {_fmt(v): [float(a) for a in s] for v, s in final_scores[m].items()} for m in self.meth}}


def write_tuned(final: dict, path, commit=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc = {"values": final["final"], "g3_triggered": final["g3_triggered"],
           "decided_by": "cgrl/tuning/plan.py (Phase 7, results/tuning/TUNING_SPEC.md)",
           "ablations": "A1-A5 inherit M11's bc.lambda0", "code_commit": commit}
    Path(path).write_text("# Written by the Phase 7 tuning code. Read-only for the rest of the project.\n"
                          + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
