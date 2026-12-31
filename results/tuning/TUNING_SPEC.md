# Phase 7 tuning: implementation details

**Written on 2026-12-18, before any tuning run.** This file adds nothing to the design. It fixes
the details that PREREGISTRATION.md (Section 4, rule 3; gate G3) and the plan (Phase 7) leave
open, so that tuning cannot be adjusted after its results are seen.

The code is in `cgrl/tuning/`. The notebook is `kaggle/N05_tuning.ipynb`.

## 1. Runs

* **Sequence:** the held-out tuning sequence RGG → PLC → RoC → RGG → PLC (`protocols.yaml`, TUNING), 500k transitions per segment. Each run trains from scratch and reuses no Stage 1 checkpoint. No main-protocol family is touched.
* **Seeds:** 100 and 101 (`tuning_seeds`).
* **Grids:** each of the 14 methods tunes the single parameter and the 3 values in `methods.yaml`.
* **Fixed settings:**
  * c = 10 (pilot decision rule 5; frozen in `configs/frozen/pilot.yaml`, read by `load_configs`);
  * g = one (Phase 6; `configs/frozen/sgbc_g.yaml`);
  * every other setting is the configured default.
* **Code path:** the same as Stage 2. Each run is one `ProtocolRun` with the method from `make_method`, on the GPU, with the same PPO, environments and evaluation schedule.

## 2. Selection (rule 3)

* **Metric.** AP on the tuning sequence = the mean of the last row of the 5 × 5 matrix P[i, j] (plan Section 10.2). The columns are the 5 segments' regimes; a regime that appears twice is counted twice, as the definition reads.
* **Aggregation over seeds.** IQM over the 2 seeds. The IQM of 2 values is their mean, so the mean is used.
* **Choice.** The value with the highest metric. On an exact tie (within 1e-9), the value closest to the middle of the original grid wins, then the smaller value.

## 3. Dependencies (`methods.yaml`)

* **M9 (BC-Reward)** uses M7's selected λ₀ (`lambda0_from: M7`) and tunes only its detector threshold.
* **M14 (FROG+BC)** uses M6's selected head_lr (`head_lr_from: M6`) and tunes only its λ₀.
* **Order of the rounds:**
  * **Round 1:** the 12 other methods × 3 values × 2 seeds = 72 runs.
  * **Round 2:** M9 and M14 × 3 values × 2 seeds = 12 runs, with M7's and M6's values selected in round 1.

## 4. Gate G3: the grid-edge rule

* **When it triggers.** After rounds 1 and 2, if any of the 14 methods selected a value at an edge of its grid (the first or last value), the extension below runs.
* **What the extension is.** Every method gets exactly **one** extra value, run with the same 2 seeds (28 runs), so the budget stays equal.
  * A method whose selection is at an edge is extended beyond that edge.
  * A method whose selection is in the middle is extended beyond the better of its two edge values. On a tie, beyond the last value.
* **The extra value for each parameter** (beyond the first value, beyond the last value of the grid):

  | Parameter | Grid | Beyond first | Beyond last |
  |---|---|---|---|
  | ppo.lr, frog.head_lr | 1e-4, 3e-4, 1e-3 | 3e-5 | 3e-3 |
  | ewc.lambda | 100, 1000, 10000 | 10 | 100000 |
  | snp.alpha | 0.9, 0.7, 0.5 | 0.95 (α must stay below 1) | 0.3 |
  | upgd.sigma | 1e-3, 1e-2, 1e-1 | 1e-4 | 1 |
  | bc.lambda0 | 0.1, 1, 10 | 0.01 | 100 |
  | detector.threshold_sigma | 2, 3, 4 | 1 | 5 |

* **One round only.** The rule says "one step", so there is a single extension round. If a method's best value is again at the new edge, this is reported as a limitation, and its grid is not extended further.
* **Dependencies after the extension.** If the extension changes M7's selected λ₀ or M6's selected head_lr, all of M9's (or M14's) values, including its extra value, are rerun with the new dependency value. Only those runs are used, so M9 and M14 still have 4 values × 2 seeds at their final dependency.
* **Final selection.** The final value is selected among all values run for the method.

## 5. Outputs and freezing

* **`configs/frozen/tuned.yaml`** holds, for each method, its selected value, together with M9's λ₀ (= M7's), M14's head_lr (= M6's) and the code commit. The ablations A1–A5 inherit M11's λ₀ (plan Phase 7).
  * The selection code writes this file, not a person.
  * `load_configs` reads it, and `make_method` uses these values instead of the grid middles.
* **`results/tuning/`** holds every run's AP, AF and P matrix, the selection tables, and whether G3 triggered and what it ran.

## 6. Sessions

* **Queue.** N05 uses the Stage 1 queue: persistent workers, one done-marker per job, 5 h sessions, and a retry once on NaN (Section 6).
* **Deciding what to run.** The jobs of each round are computed from the finished results by `cgrl/tuning/plan.py`, so a later session reaches the same rounds and decisions from the same results.
* **Sessions.** The notebook is run again, with the previous output as input, until it prints `TUNING DONE`.
