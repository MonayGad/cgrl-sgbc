# CGRL: Continual Graph Reinforcement Learning for Evolving Networks

A policy that acts on a network has to keep learning while the network changes, and it can forget what earlier networks required. This repository studies whether such a policy **needs to know when the network changes**. It contains the code, the pre-registered plan, and the results.

**SGBC (Shift-Gated Behaviour Consolidation)** detects a change from structural statistics of the graphs it sees, without labels, and then protects the learned behaviour by cloning the policy on stored states.

- **Tasks:** Minimum Vertex Cover (MVC) and Minimum Dominating Set (MDS), scored against optimal solutions
- **Agent:** PPO with a dense GIN encoder (34,053 parameters)
- **Plan:** [PREREGISTRATION.md](PREREGISTRATION.md), with every later change recorded as a dated amendment

## Main findings

1. **Detection works.** In the follow-up runs SGBC missed none of the 570 abrupt changes. On the local edits of P4, the reward-based detector missed 24 of 60.
2. **Knowing the time of a change did not measurably improve performance.** On C1, at the same consolidation strength, SGBC, the true change times, and the reward-based detector were on par.
3. **Cloning all the time is a strong baseline.** BC-Always uses no detector. It scored significantly higher than SGBC on P1 and P4, and never significantly lower.
4. **Consolidation strength matters.** On C1, weak cloning improved the methods by 0.7 to 0.9 points.
5. **SGBC forgets less than fine-tuning** at the same learning rate on C1, and its average performance there is 1.4 points higher.
6. **Structural distance between graph families did not reliably predict forgetting** (910 runs).

Average performance (AP, interquartile mean; higher is better) in the follow-up runs:

| Method | P1 | P2 | P3 | P4 | C1 | LC1 | XC1 | D1 |
|---|---|---|---|---|---|---|---|---|
| SGBC (ours) | 0.9816 | **0.9850** | 0.9842 | 0.9852 | 0.9709 | 0.9772 | 0.9566 | 0.9571 |
| BC-Oracle, λ₀ = 1 | 0.9810 | 0.9826 | 0.9812 | 0.9839 | 0.9583 | 0.9617 | 0.9426 | 0.9442 |
| BC-Oracle, λ₀ = 0.01 | – | – | – | – | 0.9673 | – | – | – |
| BC-Reward, λ₀ = 1 | 0.9830 | 0.9838 | 0.9835 | 0.9840 | 0.9647 | – | – | 0.9422 |
| BC-Reward, λ₀ = 0.01 | – | – | – | – | 0.9712 | – | – | – |
| BC-Always | **0.9847** | – | **0.9843** | **0.9889** | **0.9747** | **0.9795** | 0.9603 | 0.9590 |
| Fine-tuning, same learning rate | 0.9799 | – | – | – | 0.9595 | 0.9611 | **0.9636** | **0.9592** |

P1–C1 use 30 runs (3 orders × 10 seeds); LC1, XC1 and D1 use 15 runs (5 seeds). A dash means the arm was not run. Bold marks the best value of a column, not a significant difference. Tests and confidence intervals are in [results/review/analysis.json](results/review/analysis.json).

**Protocols:** P1–P4 are sequences of graph regimes, and P4 consists of local edits. C1 adds node costs that make the regimes conflict. LC1 is a longer C1 sequence with 15 regimes. XC1 uses graphs with 80–120 nodes. D1 uses the P1 orders with MDS.

## Repository layout

| Path | Content |
|---|---|
| `cgrl/graphs`, `cgrl/env`, `cgrl/models`, `cgrl/rl` | Graph pools, batched environments, GIN and MLP encoders, PPO |
| `cgrl/cl` | The continual-learning methods, the memory, the change detectors and SGBC |
| `cgrl/stage1`, `cgrl/tuning`, `cgrl/stage2` | Shift–forgetting study, tuning, main comparison and follow-up runs |
| `cgrl/analysis` | Statistics, tables and figures |
| `configs/` | Graph families, protocols, PPO settings, methods; `configs/frozen/` holds the values fixed before the main runs |
| `kaggle/` | The notebooks that ran the experiments, with step-by-step notes |
| `results/` | Result files and analyses |
| `tests/` | Test suite |

## Install and test

Python 3.10 or newer. Install PyTorch first; it is not installed by the command below.

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`. The GPU tests need CUDA, and many tests need the graph pools. Both groups are skipped when these are missing: a fresh clone without them gives 142 passed and 126 skipped.

## Reproduce

The follow-up analysis can be recomputed from the stored runs, without training:

```bash
python -m cgrl.analysis.review results/review/raw
```

It rewrites `results/review/integrity.json` and `results/review/analysis.json`.

To repeat the training, run the notebooks in `kaggle/` in this order. Each one uses the output of earlier ones.

| Notebook | Purpose |
|---|---|
| `N01_pools` | Generate the graph pools |
| `N02_pilot`, `N03_pilot`, `N08_pilot` | Pilots |
| `N03_stage1` | Shift–forgetting study |
| `N05_tuning` | Tuning, one parameter per method |
| `N08_shard0`–`5` | Main comparison ([steps](kaggle/PHASE8_STEPS.md)) |
| `N09_shard0`–`5` | Robustness ([steps](kaggle/PHASE9_STEPS.md)) |
| `N11_figures` | Data for some figures |
| `N12A`–`E` | Follow-up runs ([steps](kaggle/N12_STEPS.md)) |

The runs used Kaggle notebooks with two T4 GPUs; versions are in [configs/kaggle_env.txt](configs/kaggle_env.txt). `python -m cgrl.jobs` lists the originally planned runs.

## What is not included

- **Graph pools:** `N01_pools` generates them; checksums are in `configs/frozen/pools.json`.
- **Raw per-run files of the main comparison and model checkpoints:** only their analyses are in `results/phase8` and `results/phase9`.
- **Development history:** this repository is an export of the development repository at commit `0c87632`. Commit hashes in the result files refer to that repository. A Kaggle account name in stored file paths was replaced by `USER`; nothing else in the results was changed.

## Attribution

The SGBC idea and the experimental design are documented in the pre-registration. The LLR-BC-style baseline (M13) is adapted from Pei et al., ICLR 2026 (github.com/PeiJY/LLR-BC).

## Maintainer

[MonayGad](https://github.com/MonayGad)
