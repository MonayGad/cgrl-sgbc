"""Phase 2 sanity run: PPO on ER only. Pass: final greedy-decoded p >= greedy heuristic p - 0.05
and training episode length (= cover size) decreases.

    python -m cgrl.rl.sanity --pools data/cgrl-pools --transitions 200000 --envs 64 --device cpu
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ..config import load_configs
from ..env.mvc_batched import BatchedMVCEnv
from ..env.streams import GraphPool, GraphStream
from ..models.policy import ActorCritic
from .evaluate import evaluate_pool, heuristic_p
from .ppo import PPOTrainer


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--regime", default="ER")
    ap.add_argument("--transitions", type=int, default=200_000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--encoder", default="gin_dense")
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    torch.set_num_threads(max(1, torch.get_num_threads()))
    cfg = load_configs()["ppo"]
    torch.manual_seed(a.seed)
    train = GraphPool.load(a.pools, "train", a.regime, device=a.device)
    ev = GraphPool.load(a.pools, "eval", a.regime, device=a.device)
    env = BatchedMVCEnv(a.envs, 60, a.device, GraphStream([train], seed=a.seed, device=a.device))
    pol = ActorCritic(a.encoder, cfg["model"]["hidden"], cfg["model"]["layers"]).to(a.device)
    tr = PPOTrainer(pol, env, cfg["ppo"], seed=a.seed, device=a.device)
    greedy = heuristic_p(ev)["p"]
    log = {"greedy_p": greedy, "evals": [], "updates": []}
    t0 = time.time()
    next_eval = 0

    def cb(trainer, s):
        nonlocal next_eval
        log["updates"].append({k: s[k] for k in ("transitions", "mean_episode_len", "pg", "vf", "ent", "kl")})
        if trainer.transitions >= next_eval:
            p = evaluate_pool(pol, ev, a.device)["p"]
            log["evals"].append({"transitions": trainer.transitions, "p": p, "sec": round(time.time() - t0, 1)})
            print(f"{trainer.transitions:>8d} transitions  p={p:.4f}  (greedy {greedy:.4f})  "
                  f"ep_len={s['mean_episode_len']:.2f}  {time.time() - t0:6.0f}s", flush=True)
            next_eval += a.eval_every

    p0 = evaluate_pool(pol, ev, a.device)["p"]
    log["evals"].append({"transitions": 0, "p": p0, "sec": 0.0})
    print(f"       0 transitions  p={p0:.4f}  (greedy {greedy:.4f})", flush=True)
    next_eval = a.eval_every
    tr.train(a.transitions, cb)
    p_final = evaluate_pool(pol, ev, a.device)["p"]
    lens = [u["mean_episode_len"] for u in log["updates"] if np.isfinite(u["mean_episode_len"])]
    q = max(1, len(lens) // 5)
    log.update(p_final=p_final, seconds=round(time.time() - t0, 1),
               transitions_per_sec=round(tr.transitions / (time.time() - t0), 1),
               ep_len_first_fifth=float(np.mean(lens[:q])), ep_len_last_fifth=float(np.mean(lens[-q:])))
    log["pass_p"] = p_final >= greedy - 0.05
    log["pass_improves"] = log["ep_len_last_fifth"] < log["ep_len_first_fifth"]
    print(json.dumps({k: v for k, v in log.items() if k not in ("evals", "updates")}, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
