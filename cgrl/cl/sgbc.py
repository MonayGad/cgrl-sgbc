"""SGBC: Shift-Gated Behaviour Consolidation (M11 with GIN, M12 with the per-node MLP; A1-A4).

1. Every finished graph's precomputed signature enters a sliding window W of the last 512 graphs.
2. Calibration (no tuning), first 100k transitions of the run: kernel bandwidth = median pairwise
   distance of the standardized signatures; tau = 99th percentile of MMD^2 between random disjoint
   pairs of 512-graph windows drawn from the graphs finished in that period. Prototype of
   regime 0 = its first 512 finished graphs.
3. After every PPO update: shift score = MMD^2(W, P_current). After m = 3 consecutive scores above
   tau the current regime is closed: buffered states stamped before the first exceedance's
   window start are kept (later ones may already come from the new regime), and BC targets
   are cached. W is then compared with every stored prototype: the nearest one below tau is
   re-activated (recurrence); otherwise a new regime opens with prototype W.
4. BC weight of each closed regime k: lambda_k = lambda0 * g(d_k), d_k = MMD^2(P_k, P_current).
   g is fixed in Phase 6 by the pre-registered rule: "one" (g = 1) or "ratio"
   (g = clip(d / median(d), 0.25, 4), median over the closed regimes' current distances).
"""
from __future__ import annotations

import torch

from ..graphs.signatures import DESCRIPTORS, DIM, SLICES
from .bc_methods import BCMethod


def mmd2_rbf(X: torch.Tensor, Y: torch.Tensor, bw: float) -> torch.Tensor:
    """Biased (V-statistic) MMD^2 with an RBF kernel; X, Y may carry a leading batch dimension."""
    k = lambda a, b: torch.exp(-torch.cdist(a, b).pow(2) / (2 * bw ** 2))
    return k(X, X).mean((-1, -2)) + k(Y, Y).mean((-1, -2)) - 2 * k(X, Y).mean((-1, -2))


def descriptor_index(descriptor: str) -> torch.Tensor:
    return torch.cat([torch.arange(DIM)[SLICES[p]] for p in DESCRIPTORS[descriptor]])


class SGBC(BCMethod):
    name = "SGBC"
    uses_boundaries = "detected_structural"

    def __init__(self, window=512, calibration_transitions=100_000, tau_quantile=0.99, consecutive=3,
                 max_regimes=10, descriptor="combined", g="one", weighting="distance_g",
                 boundaries="detected", sig_mean=None, sig_std=None, cal_draws=1000,
                 cost_desc=False, cost_norm=None, sig_floor=0.0, **kw):
        super().__init__(**kw)
        self.W, self.cal_t, self.q, self.m = window, calibration_transitions, tau_quantile, consecutive
        self.max_regimes, self.g_mode, self.wmode = max_regimes, g, weighting
        self.cols = descriptor_index(descriptor)
        self.sig_mean, self.sig_std = sig_mean, sig_std
        self.cal_draws = cal_draws
        self.sig_floor = float(sig_floor)               # Amendment 19, arm M11-C only (0 = off)
        # ablation A5 (Amendment 4): + 3 cost statistics, standardized with fixed reference values
        # and scaled by sqrt(topology dims / 3) so both blocks carry the same total weight
        self.cost_desc = bool(cost_desc)
        if self.cost_desc:
            assert cost_norm is not None, "A5 needs sgbc.cost_norm"
            self.cost_mu = torch.as_tensor(cost_norm["mean"], dtype=torch.float)
            self.cost_sd = torch.as_tensor(cost_norm["std"], dtype=torch.float) / (len(self.cols) / 3) ** 0.5
        if boundaries == "oracle":                       # ablation A2: weights only
            self.uses_boundaries = "oracle"
        self.tau = self.bw = None
        self.exceed, self.first_cut = 0, None
        self.protos: dict[int, torch.Tensor] = {}
        self.next_key = 1
        self.scores: list[tuple[int, float]] = []
        self.weights_cache: dict[int, float] = {}
        self.proto_pending_from = None                  # A2: count at which the new regime began
        self.detect_pending_from = None                 # count at the last trigger (clean window pending)
        self.provisional = None

    def bind(self, trainer):
        super().bind(trainer)
        d = len(self.cols) + (3 if self.cost_desc else 0)
        if self.cost_desc:
            assert self.stream.has_costs, "A5 runs on cost pools (C1) only"
        self.win = torch.zeros(self.W + 1, d, device=self.dev)       # last row: write sink
        self.win_t = torch.zeros(self.W + 1, dtype=torch.long, device=self.dev)
        self.count = torch.zeros((), dtype=torch.long, device=self.dev)
        cap = self.cal_t + 1
        self.cal_gid = torch.zeros(cap + 1, dtype=torch.long, device=self.dev)
        if self.sig_mean is not None:
            self.mu = torch.as_tensor(self.sig_mean, dtype=torch.float, device=self.dev)[self.cols]
            self.sd = torch.as_tensor(self.sig_std, dtype=torch.float, device=self.dev)[self.cols]
            if self.cost_desc:
                self.mu = torch.cat([self.mu, self.cost_mu.to(self.dev)])
                self.sd = torch.cat([self.sd, self.cost_sd.to(self.dev)])
        else:
            self.mu = self.sd = None

    # ------------------------------------------------------------------ signatures
    def _raw(self, ids):
        sig = self.stream.signatures(ids)[..., self.cols.to(self.dev)]
        if self.cost_desc:
            sig = torch.cat([sig, self.stream.cost_signatures(ids)], -1)
        return sig

    def _std(self, sig):
        return sig if self.mu is None else (sig - self.mu) / self.sd

    def on_episode_end(self, done, graph_ids, lengths, transitions):
        sig = self._std(self._raw(graph_ids))
        rank = torch.cumsum(done.long(), 0) - 1
        pos = torch.where(done, (self.count + rank) % self.W, torch.full_like(rank, self.W))
        self.win.index_copy_(0, pos, sig)
        self.win_t.index_copy_(0, pos, torch.full_like(pos, transitions))
        if self.tau is None:                              # log graph ids for calibration
            cpos = torch.where(done, (self.count + rank).clamp(max=self.cal_t), torch.full_like(rank, self.cal_t + 1))
            self.cal_gid.index_copy_(0, cpos, graph_ids)
        self.count += done.sum()

    def window(self):
        return self.win[:self.W]

    # ------------------------------------------------------------------ calibration
    @torch.no_grad()
    def calibrate(self, n_cal: int):
        S = self._raw(self.cal_gid[:n_cal])
        if self.mu is None:                               # no pool statistics given: use calibration's
            self.mu, self.sd = S.mean(0), S.std(0) + 1e-6
            if self.sig_floor:
                self.sd = self.sd.clamp(min=self.sig_floor)
            if self.cost_desc:                            # the cost block always uses the fixed reference
                self.mu[-3:], self.sd[-3:] = self.cost_mu.to(self.dev), self.cost_sd.to(self.dev)
        S = (S - self.mu) / self.sd
        g = self.gen
        sub = S[torch.randperm(len(S), generator=g, device=self.dev)[:2000]]
        d = torch.cdist(sub, sub)
        self.bw = float(d[torch.triu(torch.ones_like(d, dtype=torch.bool), 1)].median().clamp(min=1e-6))
        half = min(self.W, len(S) // 2)
        vals = []
        for i in range(0, self.cal_draws, 50):
            nb = min(50, self.cal_draws - i)
            perms = torch.stack([torch.randperm(len(S), generator=g, device=self.dev)[:2 * half] for _ in range(nb)])
            X, Y = S[perms[:, :half]], S[perms[:, half:]]
            vals.append(mmd2_rbf(X, Y, self.bw))
        self.tau = float(torch.quantile(torch.cat(vals), self.q))
        self.protos[0] = S[:self.W].clone()
        # the live window holds raw-standardized signatures only if pool statistics were given;
        # otherwise rebuild it from the last W calibration graphs
        if self.sig_mean is None:
            last = S[max(0, n_cal - self.W):n_cal]
            self.win[:len(last)] = last
            self.count.fill_(len(last))
        self._update_weights()

    # ------------------------------------------------------------------ detection
    def _proto_cur(self):
        return self.protos.get(self.cur, self.window())

    @torch.no_grad()
    def on_update_end(self, stats):
        n = int(self.count)                               # one host sync per update
        t = self.trainer.transitions
        if self.tau is None:
            if t >= self.cal_t and n >= 2 * min(self.W, 64):
                self.calibrate(min(n, self.cal_t))
            return
        if self.proto_pending_from is not None and n - self.proto_pending_from >= self.W:
            self.protos[self.cur] = self.window().clone()
            self.proto_pending_from = None
        if self.uses_boundaries == "oracle":
            self._update_weights()
            return
        if self.detect_pending_from is not None:
            if n - self.detect_pending_from >= self.W:
                self._resolve_pending()
            self._update_weights()
            return
        score = float(mmd2_rbf(self.window(), self._proto_cur(), self.bw))
        self.scores.append((t, score))
        stats["shift_score"] = score
        if score > self.tau:
            self.exceed += 1
            if self.exceed == 1:
                self.first_cut = int(self.win_t[:self.W].min())
        else:
            self.exceed = 0
        if self.exceed >= self.m:
            self._trigger(t)
        self._update_weights()

    def _trigger(self, t):
        self.detections.append(t)
        self.close(self.cur, cutoff=self.first_cut)
        prov = self.next_key
        self.next_key += 1
        self.cur, self.provisional = prov, prov
        self.res[prov] = self._new_res(prov)
        self.detect_pending_from = int(self.count)
        self.exceed, self.first_cut = 0, None

    def _resolve_pending(self):
        """The window now holds only graphs finished after the trigger: recurrence or new regime."""
        W = self.window()
        prov = self.provisional
        best, best_d = None, None
        for k, P in self.protos.items():
            if k == prov:
                continue
            d = float(mmd2_rbf(W, P, self.bw))
            if best_d is None or d < best_d:
                best, best_d = k, d
        if best is not None and best_d < self.tau:
            self.res.pop(prov, None)                       # recurrence: re-activate `best`
            self.cur = best
        else:
            self.protos[prov] = W.clone()
            self._enforce_max()
        self.detect_pending_from, self.provisional = None, None

    def _enforce_max(self):
        while len(self.protos) > self.max_regimes:
            keys = [k for k in self.protos if k != self.cur]
            best = None
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    d = float(mmd2_rbf(self.protos[a], self.protos[b], self.bw))
                    if best is None or d < best[0]:
                        best = (d, a, b)
            _, a, b = best
            newer = max(a, b)                             # keep the older buffer, evict the newer
            self.protos.pop(newer); self.res.pop(newer, None); self.bank.drop(newer)

    def on_regime_start(self, k, info):                  # used only by ablation A2 (oracle)
        if k == 0:
            return
        self.close(self.cur)
        self.cur = k
        self.res[k] = self._new_res(k)
        self.proto_pending_from = int(self.count)
        self.protos.pop(k, None)

    # ------------------------------------------------------------------ weights
    def _update_weights(self):
        closed = [k for k in self.bank.regimes if k != self.cur]
        if not closed or self.bw is None:
            self.weights_cache = {k: self.lam0 for k in closed}
            return
        if self.wmode == "uniform" or self.g_mode == "one":
            self.weights_cache = {k: self.lam0 for k in closed}
            return
        P = self._proto_cur()
        d = {k: float(mmd2_rbf(self.protos[k], P, self.bw)) for k in closed if k in self.protos}
        med = float(torch.tensor(list(d.values())).median()) if d else 1.0
        g = lambda x: min(4.0, max(0.25, x / med)) if med > 0 else 1.0
        self.weights_cache = {k: self.lam0 * g(d.get(k, med)) for k in closed}

    def bc_weights(self):
        return {k: w for k, w in self.weights_cache.items() if k != self.cur}

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self):
        st = super().state_dict()
        st.update(win=self.win.clone(), win_t=self.win_t.clone(), count=self.count.clone(),
                  cal_gid=self.cal_gid.clone(), tau=self.tau, bw=self.bw, exceed=self.exceed,
                  first_cut=self.first_cut, protos={k: v.clone() for k, v in self.protos.items()},
                  next_key=self.next_key, scores=list(self.scores), weights_cache=dict(self.weights_cache),
                  proto_pending_from=self.proto_pending_from,
                  detect_pending_from=self.detect_pending_from, provisional=self.provisional,
                  mu=None if self.mu is None else self.mu.clone(), sd=None if self.sd is None else self.sd.clone())
        return st

    def load_state_dict(self, st):
        super().load_state_dict(st)
        for k in ("tau", "bw", "exceed", "first_cut", "next_key", "proto_pending_from",
                  "detect_pending_from", "provisional"):
            setattr(self, k, st[k])
        self.win, self.win_t, self.count, self.cal_gid = (st[k].clone().to(self.dev) for k in ("win", "win_t", "count", "cal_gid"))
        self.protos = {k: v.clone().to(self.dev) for k, v in st["protos"].items()}
        self.scores, self.weights_cache = list(st["scores"]), dict(st["weights_cache"])
        self.mu = None if st["mu"] is None else st["mu"].to(self.dev)
        self.sd = None if st["sd"] is None else st["sd"].to(self.dev)
