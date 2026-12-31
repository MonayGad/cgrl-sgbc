# Pre-registration

**Project:** Continual Graph RL for Evolving Networks (Project 7) + Shift-Gated Behaviour Consolidation (SGBC)
**Status:** frozen before any Stage 1 or Stage 2 result exists. The Git commit that adds this file is cited in the report. Later changes are allowed only as a new, dated section at the end ("Amendments"), with the reason stated. The original text is never edited.

---

## 1. Research question

In continual GNN-based RL over evolving network topologies:
1. Does a cheap, label-free measure of structural shift between graph regimes predict forgetting and zero-shot transfer?
2. Does using that measure to trigger and weight behaviour-cloning consolidation improve the stability–plasticity trade-off over:
   * constant-strength BC with oracle boundaries,
   * reward-triggered detection,
   * a frozen encoder,
   * the closest peer-reviewed consolidation method (LLR-BC-style),
   at negligible compute and memory overhead?

## 2. Hypotheses

* **H1 (shift predicts forgetting).** For trainable GNN policies, average forgetting of regime A after training on regime B increases with the structural distance d(A, B) computed with the combined descriptor: Spearman ρ(AF, d) > 0.
* **H2 (encoder).** At matched d, GNN policies forget less than per-node MLP policies (negative coefficient of the GNN indicator on AF in the Stage 1 mixed-effects model).
* **H3 (SGBC).**
  * (a) In P3 (gradual drift, no boundaries), SGBC-GNN (M11) achieves higher AP and lower AF than BC-Reward (M9).
  * (b) In P1, M11's AP is within the 95% CI of, or above, BC-Oracle (M7), although M11 receives no boundary information.
* **H4 (exploratory, not confirmatory).** M11 versus LLR-BC-style (M13) and FROG+BC (M14), on every protocol.

H1–H3 are confirmatory. Everything else is exploratory and is labelled so in the report.

## 3. Primary endpoints and statistics

* **Primary metrics:** AP and AF (definitions in the implementation plan, Section 10.2; AF is positive when the agent forgets). Normalized score per graph: p = OPT / |cover|.
* **Stage 1 (H1, H2):**
  * Spearman ρ with 95% bootstrap CI over pairs (seeds averaged);
  * mixed-effects regression AF ~ d × encoder × frozen + (1 | seed) + (1 | pair type);
  * Holm correction across the 5 descriptors.
  * The combined descriptor is primary; the single descriptors are secondary.
* **Stage 2 (H3):**
  * IQM with 95% stratified-bootstrap CIs over 15 runs (5 seeds × 3 orders), via rliable;
  * probability of improvement;
  * paired Wilcoxon signed-rank tests on matched (seed, order), Holm-corrected within each hypothesis.
  * A hypothesis is "confirmed" only if the CI-based criterion and the corrected test agree.
* Mean ± std is also reported for every number (assignment requirement).

## 4. Decision rules fixed in advance

1. **Budget per regime (pilot, Phase 4).** On the tuning families only: the smallest of {250k, 500k, 1M} transitions at which a scratch FT-GNN's greedy score is within 1% of its 2M-transition score. If that is ≤ 500k, use 500k; if it is 1M, use 1M. The same budget applies to every method and every run.
2. **Shape of g in SGBC (Phase 6).** If the 95% CI of ρ(AF, d_combined) for trainable GNN lies entirely above 0, use g(d) = clip(d / median(d), 0.25, 4); otherwise use g ≡ 1. The analysis script writes this choice automatically. No other Stage 1 quantity configures Stage 2.
3. **Tuning (Phase 7).**
   * Selection: AP on the held-out tuning sequence (RGG → PLC → RoC → RGG → PLC), IQM over 2 seeds.
   * Budget: one parameter per method, 3 values.
   * Grid edges: if a method's best value is at the edge of its grid, every method's grid is extended by one step in the same way.
   * Tuning never uses the main families.
4. **SGBC threshold.** τ is the 99th percentile of within-regime shift scores during the first 100k transitions of regime 1, with m = 3 consecutive exceedances. It is calibrated, not tuned.
5. **BC loss scale c.** Set once in the pilot so that, at initialization, the BC and PPO losses have the same order of magnitude. Shared by all BC-type methods.

## 5. Gates and pre-planned fallbacks

* **G1 (pilot).**
  * All equivalence tests pass on the Kaggle GPU.
  * Aggregate throughput ≥ 10k transitions/s.
  * Otherwise the code is fixed before any experiment. The scope is never reduced.
* **G2 (Stage 1).**
  * Every expert reaches p ≥ p_greedy − 0.05 on its own regime.
  * FT-GNN shows AF > 0 (CI excluding 0) in at least one cross-family pair.
  * **Fallback if no forgetting appears anywhere:** raise the structural contrast of P1 by replacing WS (β = 0.1) with WS (β = 0.0) and GRID (10% deletion) with GRID (0% deletion). Re-run Stage 1 once and report the change. Tuning and robustness families stay untouched.
* **G3 (tuning).** Grid-edge rule above.
* **G4 (Stage 2).** All 980 Stage 2 runs complete, each exactly once.

## 6. Exclusions

* A run that produces NaN is re-run once with the same seed, and the failure is reported. No other run is excluded.
* Partial shards are completed with resume notebooks, never by re-running with different settings.

## 7. Scope that will not be reduced

* 5 seeds.
* 14 methods.
* 4 protocols.
* 3 task orders.
* 4 ablations on P1 and P3.
* n ∈ [20, 60] for training.
* Equal tuning budget.
* Robustness tests.

If time runs out, the schedule moves. The scope does not.

---

## Amendments

### Amendment 1 — 2026-12-15: feasibility check in N02, after the pilot

**Added before any Stage 1 or Stage 2 run, and before any learned policy has been trained.**

**Reason.** The Phase 1 pools show that greedy max-degree already reaches 91–99.7% of the
optimum on the evaluation pools (OPT / greedy = 0.912 on GRID up to 0.997 on BA_m1). The room
between a good policy and greedy is therefore small, so forgetting could be real but hard to see.
Before the expensive stages we check, on one small run, that forgetting is visible, that the
structural trigger fires where the regime changes, and that the BC loss does not stop learning.

**When.** In notebook N02, directly after the pilot. It uses the per-regime budget and the BC
scale c that the pilot fixed (decision rules 1 and 5).

**Runs (2 runs, outside the 1,974 runs of the plan).**
* P1, order 1: ER → BA → WS → SBM → GRID.
* One seed: **900**. This seed is not in the main seeds (0–4) or the tuning seeds (100, 101), so
  no confirmatory run is repeated or previewed.
* M1 FT-GNN against M11 SGBC-GNN, with their default (untuned) values from `methods.yaml`.
* SGBC uses **g ≡ 1** here, because the shape of g is decided only in Phase 6 (decision rule 2).
  τ is calibrated exactly as in decision rule 4.

**What is measured.** All on the evaluation pools; p = OPT / |cover| per graph; 95% bootstrap CIs
over the 100 evaluation graphs of each regime.

1. **Where a forgetting agent falls relative to greedy.** For each regime i that is not the last:
   * p_i^peak: score on regime i at the end of its own training;
   * p_i^final: score on regime i at the end of the sequence;
   * p_i^greedy and p_i^2-approx on the same graphs.

   Reported per regime:
   * the drop Δ_i = p_i^peak − p_i^final, with its CI;
   * the gap to greedy before and after: p_i^peak − p_i^greedy and p_i^final − p_i^greedy;
   * whether p_i^final is below greedy (CI entirely below p_i^greedy);
   * the fraction of the headroom lost: Δ_i / (1 − p_i^greedy).
2. **Forgetting is visible.** M1 has Δ_i > 0 with the CI excluding 0 for at least one regime i,
   and the size of Δ_i compared with the CI half-width (the resolution of the measurement).
3. **The trigger fires in the right place.** For M11, the transitions at which the trigger fires,
   compared with the 4 true switch points:
   * the delay of each detection;
   * missed switches;
   * false alarms inside a regime.
4. **BC does not stop learning.**
   * M11's p on each regime at the end of its own training, compared with M1's (plasticity);
   * the ratio of BC loss to PPO loss over training;
   * no NaN or exploding values.

**How the result is used.**
* These two runs and their numbers are **not reported as results in the paper**. They may be
  mentioned only as a pipeline sanity check, in the appendix, labelled as such.
* They **change no setting, hypothesis, gate or decision rule.** In particular:
  * a check that shows no forgetting does **not** activate the G2 fallback early; G2 is decided
    only in Stage 1 by its own rule;
  * no method's values are tuned on them.
* The only exception is a **bug**: behaviour the code is not meant to have (for example a wrong
  sign, a buffer that is never filled, a trigger that reads the wrong statistic). A bug is fixed,
  the pilot equivalence tests are re-run, the check is re-run, and the fix is recorded in a further
  amendment that describes the bug, the commit of the fix and why it is a bug rather than a design
  change.
* Compute: 2 runs × 5 regimes × the per-regime budget (5M transitions at 500k), well below 1% of
  the total. The scope of Section 7 is unchanged.


### Amendment 2 — 2026-12-17: decision rule for the feasibility check; fallback check in the same notebook

**Added before N02 has been run. No result of the feasibility check exists.**

**Reason.** During development (Phase 3), a small CPU run on P1 order 1 showed almost no
forgetting: SGBC-GNN, seed 900, 128 environments, 82k transitions per regime (about one sixth of
the budget). p on all five evaluation families stayed between 0.978 and 0.994 through the whole
sequence; after training on ER alone it was already ≥ 0.98 on every family. That run is not a
result: it is small, it is one run, and it is SGBC rather than FT. Its seed (900) is the seed
Amendment 1 reserved; that run used a different number of environments and a different budget,
so it is not a preview of the check, and none of its numbers enter the check. It does show that
"no forgetting" is a realistic outcome. What follows from each outcome is therefore fixed now,
before the check is run.

**Change to Amendment 1.** This amendment replaces one clause of Amendment 1: "a check that shows
no forgetting does not activate the G2 fallback early". Everything else in Amendment 1 is
unchanged: runs 1 and 2, their settings, what is measured, the bug exception, and the rule that
these numbers are not reported as results.

**Run 3 (added; outside the plan's runs).**
* M1 FT-GNN, seed 900, default values, the same budget and evaluation as runs 1 and 2.
* P1 order 1 with exactly the substitutions of the G2 fallback (Section 5):
  ER → BA → **WS (β = 0.0)** → SBM → **GRID (0% deletion)**.
* WS (β = 0.0) is the Phase 1 pool `WS_b0.0`. It has one graph per n (41 distinct graphs), so
  its evaluation graphs also occur in training. This is flagged as in Phase 1 and is a property
  of the fallback itself, not of this check.
* GRID (0% deletion) is the same generator as GRID with `delete_frac = 0.0`. Because every graph
  has exactly n nodes (n uniform in [20, 60]), it is a ⌊√n⌋ × ⌈n/⌊√n⌋⌉ grid with fewer than one
  row of nodes removed. It is not in the frozen pools v1. N02 builds it with the Phase 1 build
  code and seed rule: 20,000 training graphs and 100 evaluation graphs with exact OPT, disjoint
  from training where the generator allows; overlap is flagged as for `WS_b0.0`. Its manifest
  and hashes are saved with the N02 output.
* Run 3 runs after runs 1 and 2 and shares nothing with them, so runs 1 and 2 are exactly what
  Amendment 1 describes.
* **Run 3 is sealed.** N02 writes its numbers to a separate file and prints none of them. They
  are read only if case A below fails. In case A they are never read, and the check is reported
  as "fallback run made, not used".

**The rule.** The forgetting criterion is the one in Amendment 1 (item 2), on M1: Δ_i > 0 with
the 95% bootstrap CI excluding 0 for at least one regime i that is not the last.

* **Case A: run 1 meets the criterion.** The plan continues unchanged. Run 3 is not read.
* **Case B: run 1 fails it, run 3 meets it.** The G2 fallback is adopted for P1 before Stage 1,
  exactly as Section 5 defines it; nothing else changes. Tuning and robustness families are
  untouched. G2 is still checked in Stage 1 by its own criteria. If Stage 1 still fails G2, case
  C applies.
* **Case C: both fail.** No Stage 1 or Stage 2 run is started. The next step is decided with the
  supervisor and recorded in Amendment 3 before any further run. Options considered then include
  harder families, another problem (only through that amendment), or reporting the absence of
  forgetting as the finding. None is chosen in advance. Whatever is chosen, the absence of
  forgetting is reported.

**Not changed.** The bug exception of Amendment 1 also covers run 3: a bug is fixed, the check
is re-run, and the rule is applied to the re-run. Measures, settings, seeds, budgets and the
scope of Section 7 are unchanged. Compute added: run 3 (5 regimes × the per-regime budget, about
2.5M transitions) plus the GRID (0%) pool, under 1% of the total.

### Amendment 3 — 2026-12-17: decision after the diagnosis and the conflict test

**Added before N02 has been run. No result of the feasibility check exists.**

**Evidence.**
* **Diagnosis** (plan Section 3.6; commit `f247661`; no training). One simple rule reaches 0.97–1.00 of the optimum on every main family and 0.95–0.97 on the G2 fallback families. The rule: take a neighbour of a node with one uncovered edge, otherwise the node with the most uncovered edges.
* **Conflict test** (rules, grid and thresholds committed in `f3b9098` before the run; results in `dae109b`).
  * With unit costs, no family loses a clear amount (≥ 3 points of p) when run with another family's best rule; the largest loss is 1.2 points.
  * With node costs (25 regimes: 5 topologies × 5 cost patterns), 11.7% of ordered pairs show a clear loss: "weak conflict" by the fixed rule. Almost all of it involves the heavy-tailed cost pattern; pairs without it: 1.6%.

So under topology shift alone, MVC policies have little or nothing to forget. Conflict appears when the node costs differ between regimes.

**Decision.**

**1. Main track: unchanged.** Families, protocols P1–P4, Stage 1, Stage 2, the 14 methods, the 4 ablations, orders, seeds, budgets, hypotheses H1–H4 and their statistics stay exactly as pre-registered. Amendments 1 and 2 still apply, with one change: in Amendment 2, **case C no longer stops the project**. If neither run 1 nor run 3 shows forgetting, the main track runs in full and the absence of forgetting under topology shift is reported as a result, together with the diagnosis and the conflict test. Cases A and B are unchanged.

**2. Positive-control track C1: added.** Nothing is removed to make room for it.
* **Purpose:** test the methods where regimes do conflict, so the study can say whether consolidation, and SGBC in particular, helps when there is something to forget.
* **Task:** minimum-weight vertex cover. Reward = −(cost of the chosen node). One extra node feature, w / mean(w) of the graph, for both encoders. This applies to C1 only; the main track keeps its features. Score per graph: p = OPT_w / (cost of the cover). OPT_w is exact (CP-SAT, proven optimal) on 100 evaluation graphs per regime.
* **Regimes:** the main topologies with the cost patterns defined in `results/diagnosis/conflict_test.py` (commit `f3b9098`):
  * ER | community
  * BA | heavy
  * WS | random
  * SBM | heavy
  * GRID | hub_expensive

  They were chosen **after** the conflict test, by a rule applied to its results: among the 3,125 ways to give each topology one pattern, the most ordered pairs with a clear loss (8 of 20); then the most distinct patterns (4); then the largest total loss. This selection is reported. Costs are drawn per graph from (pattern, topology, split, graph id), as in that script; graphs come from the frozen pools v1.
* **Protocol:** P1 only, with its 3 orders applied by topology (order k visits the topologies in the order P1 order k does), 5 seeds (0–4), all 14 methods. The per-regime budget and c come from the pilot. Method values are those frozen by the main-track tuning (Phase 7); C1 has no tuning of its own. SGBC is unchanged: same topology descriptor, τ calibration and g. Topology changes at every C1 boundary, so the trigger sees every switch; the BC targets then protect cost-dependent behaviour.
* **H5 (secondary, pre-specified):**
  * (a) FT-GNN (M1) forgets in C1: AF > 0 with the 95% CI excluding 0;
  * (b) SGBC-GNN (M11) has lower AF than M1 and AP within the 95% CI of, or above, BC-Oracle (M7).

  Same statistics as H3. Reported separately from H1–H3, as a secondary hypothesis.
* **Feasibility check for C1 (N02):** runs 4 and 5, M1 and M11 (g ≡ 1), seed 900, C1 order 1, the same measures as Amendment 1.
  * If run 4 meets the Amendment 1 forgetting criterion, C1 runs in Stage 2.
  * If it does not, C1 is reported as "no forgetting even with cost conflict" and is not run further.

  Runs 4–5 are not reported as results, like runs 1–2.

**Limits stated in advance.** The C1 regimes were chosen using the conflict test. C1's conflict comes mainly from the spread of node costs, not from where costs sit in the structure. So C1 tests consolidation when regimes conflict; it does not show that structural shift alone causes forgetting.

**Compute.** C1 in Stage 2 is 14 methods × 3 orders × 5 seeds × 5 regimes × the per-regime budget (about 525M transitions at 500k), roughly +19% of Stage 2. The feasibility runs add about 5M. The pilot recomputes all runtimes. The scope of Section 7 is unchanged.

### Amendment 4 — 2026-12-17: cost-aware SGBC variant (ablation A5) in C1

**Added before N02 has been run. No result of any feasibility check exists.**

**Reason.** SGBC's descriptor is built from topology only (degree, clustering, WL and spectral features). A change of node costs on unchanged topology is therefore invisible to its trigger. In C1 every boundary also changes topology, so SGBC still fires there; but it fires because the topology changed, while C1's conflict comes mainly from costs (Amendment 3). This was found after Amendment 3, by reasoning about the descriptor, not from any result. The report states it in those words: **SGBC as pre-registered detects structural change only; A5 was added after this was noticed.**

**What is added. Nothing is changed or removed.** M11, M12, A1–A4 and every other method stay exactly as they are.

* **A5, SGBC-cost-desc.**
  * M11 with a descriptor of 113 dimensions: the 110 topology dimensions plus 3 cost statistics per graph, computed over its nodes:
    * the mean of log cost;
    * the standard deviation of log cost;
    * the Pearson correlation between degree and cost (0 when either is constant).
  * The cost statistics are standardized with fixed reference statistics, as the topology dimensions are with the pool statistics. Reference: their mean and standard deviation over training graphs of the 5 main topologies × the 6 cost patterns (unit, hub_cheap, hub_expensive, community, random, heavy), the first 2,000 graphs of each, computed once and stored in `configs/ppo.yaml` (`sgbc.cost_norm`).
  * The cost block is then multiplied by sqrt(110 / 3), so that it carries the same total weight as the topology block. Without this, 3 dimensions out of 113 would barely move the kernel distance.
  * Everything else is M11's: window, τ calibration (decision rule 4), m = 3, prototypes, recurrence, weights, g (decision rule 2), the BC machinery and its values.
* **Where it runs:** C1 only. In Stage 2's C1 shard: 3 orders × 5 seeds (0–4), the same as every C1 method. No other protocol.
* **Tuning:** like A1–A4, A5 takes M11's tuned values (Phase 7: tuning seeds 100 and 101, the same tuning budget). A separate tuning on weighted sequences would give A5 alone a cost-aware tuning that no other C1 method gets, so it is not done.
* **N02:** run 6, A5 on C1 order 1, seed 900, beside runs 4–5. Like them, it is not reported as a result. It runs in the same parallel batch as runs 1–5, so the extra wall time is small.
* **Reporting:** the A5 vs M11 comparison in C1 is **exploratory** (not part of H1–H5).

**Cost-only detection test** (CPU, no training; `tests/test_cost_trigger.py`; thresholds fixed here before it runs).
* **Streams.** For each of ER and GRID, a sequence of 5 cost patterns on the same topology: random → heavy → community → hub_expensive → hub_cheap. Each pattern lasts 30 PPO updates of 8,192 transitions, with about 370 finished graphs per update fed straight to the detector, as in the Phase 3 detector tests. That gives 4 cost-only switches per topology, 8 in total.
* **Pass criteria, all required:**
  1. M11 detects **none** of the 8 cost-only switches. A detection counts if it falls within 3 checks of a switch.
  2. A5 detects **all 8** within 3 checks.
  3. A5 on a stationary stream (ER, random costs, about 2M transitions) raises ≤ 1 false alarm per 10⁶ transitions (SGBC's own standard).
  4. A5 still detects a topology switch (ER → BA, random costs on both) within 3 checks.
* The numbers are recorded whether the test passes or fails. If A5 fails criterion 2 or 3, A5 is still run as specified and the failure is reported. A5 is not redesigned after seeing the result.

**Compute.** Stage 2: + 15 runs (C1 shard, about +4% of Stage 2). N02: + 1 run in the same parallel batch. Seeds, baselines, protocols and orders are unchanged.

### Amendment 5 — 2026-12-18: Stage 1 feasibility pilot (N03-pilot) and how N03 runs

**Added before any Stage 1 run, of the pilot or of N03.** Nothing in the design changes. This amendment fixes a small feasibility run and how N03 is executed.

**1. What N03-pilot is: a feasibility check only.**
* It uses seed **900**, which is not one of the experiment seeds 0–4. Its numbers are never part of any result, table, figure or test of H1–H5, and they are never pooled with N03.
* **It decides nothing about the design.**
  * Only a bug may change code because of it.
  * Any other change it prompts is written as a new amendment and committed before N03 starts.
* **G2 is decided only by N03** (the experts with seeds 0–4), by the criteria of Section 5. The pilot shows the experts' p next to greedy for information. It can neither pass nor fail G2, and it cannot activate the G2 fallback.

**2. Pilot runs.** Every run uses the full budget (500k transitions), so the timing is real.
* **Experts:** families ER and WS × {GNN, MLP}, 4 runs.
* **P4 reference:** INTACT with GNN, 1 run. It exercises the P4 path.
* **Pairs:** 3 pairs × the 4 conditions (GNN / MLP, trainable / frozen after A), 12 runs. The pairs are chosen by this rule:
  * Candidates: the 16 Stage 1 pairs whose source A is ER or WS (8 cross-family, 8 graded).
  * Distance: the combined-descriptor d(A, B) defined below, computed on CPU before the pilot.
  * Chosen: the candidates with the smallest, the 8th smallest (the lower median) and the largest d.
  * The choice is committed before the pilot runs.
* **Repeat run:** the largest-d pair, GNN trainable, is run a second time with the same seed. The difference between the two copies measures the CUDA floating-point nondeterminism. It is reported with N03 as the reproducibility tolerance of GPU runs.
* **Pilot report:**
  * wall time per job kind, and the projected N03 time;
  * each expert's p, its p_greedy, and whether p ≥ p_greedy − 0.05 (for information);
  * that the expert artifact is complete and loads;
  * that every pair starts from its expert's exact state (p_A at the start of the pair equals the expert's final p_A);
  * the repeat-run difference;
  * that the queue resumes correctly (item 4).

**3. Distance d(A, B)** (Phase 5, task 5; also used to pick the pilot pairs).
* Sampling: 500 training graphs drawn from each of the two pools, without replacement, with `numpy.random.default_rng(crc32("dist|A|B"))`.
* Standardization: their signatures, restricted to the descriptor's dimensions, are standardized with the frozen pools' `sig_norm`.
* Bandwidth: the median of the pairwise Euclidean distances among the 1,000 pooled signatures (the median rule SGBC uses).
* d(A, B) = biased MMD² with an RBF kernel, computed for each descriptor: degree, clustering, wl, spectral and combined.

**4. How N03 runs: in sessions, with resume at the job level.**
* **Jobs.** Exactly the 910 Stage 1 jobs of `cgrl.jobs.enumerate_jobs` (60 experts, 50 P4 references, 800 pairs), seeds 0–4, 500k transitions each.
* **Order.**
  * A pair starts only after the expert it starts from has finished.
  * Experts and P4 references are queued first.
* **One session.**
  * Each N03 session runs jobs until its time budget (5 h) is spent, then starts no new job, waits for the running ones, and saves.
  * Every finished job writes its output and a completion marker at once.
* **The next session** takes the earlier sessions' outputs as input and skips every job that has a marker. A job that was interrupted has no marker and restarts **from its beginning with the same seed**.
  * There is no resume from the middle of a job: on the GPU it would not be bit-identical, and a job takes only minutes.
* **N03 is complete when all 910 jobs have a marker.** It is then checked that:
  * every job ran exactly once;
  * every job ran on the same code commit and torch version as the others;
  * no output contains a NaN.
* A job that produces NaN is re-run once (Section 6). No other job is excluded.

**Compute.** The pilot takes about 17 transitions-runs × 500k = 8.5M transitions plus one repeat (about 10 min of training) and the test suite. N03 is unchanged.

### Amendment 6 — 2026-12-19: order of the Phase 8 runs (written before any Phase 8 run)

**What changes: only the order in which the Phase 8 runs are queued.** The set of runs, the methods, protocols, orders, seeds, budgets, frozen values (`configs/frozen/pilot.yaml`, `sgbc_g.yaml`, `tuned.yaml`), hypotheses and statistics are unchanged. No run is added, removed or shortened.

**Why.** Phase 8 is about 31 GPU hours (estimate from N02 and N03, not measured). The confirmatory and secondary hypotheses (H3, H5) need only a subset of the runs. Running that subset first gives their answer early, while the rest still runs in full.

**1. Block 1 (first): the runs that decide H3 and H5, plus the strongest replay baseline.**
* **Methods:**
  * M11 SGBC-GNN;
  * M1 FT-GNN;
  * M7 BC-Oracle;
  * M9 BC-Reward;
  * M13 LLR-BC-style. It is included because the plan (Section 3.1, written before any result) names it the closest peer-reviewed method to SGBC and the stronger replay baseline.
* **Protocols:** P1 and P3 (H3), and C1 (H5).
* **Runs:** all 3 orders × all 5 seeds (0–4), exactly as `cgrl.jobs.enumerate_jobs` defines them. That is 225 runs, about 6 GPU hours (estimate).

**2. Block 2 (after block 1): every other Phase 8 run.**
* the other 9 methods on P1, P3 and C1;
* all 14 methods on P2 and P4;
* ablations A1–A4 (P1, P3) and A5 (C1);
* the joint references.

**3. Rules for the block-1 results.**
* H3 and H5 may be computed and looked at when block 1 is complete.
* **Block 2 runs in full whatever block 1 shows.** There is no stopping rule and no condition under which block 2 is cut, shortened or changed.
* Nothing is re-tuned or changed after block 1: not SGBC, not any baseline, not any setting.
* H3 and H5 are computed again on the final data. The final data contain exactly the block-1 runs, so the result cannot change; this second computation only checks that it reproduces.
* H4 and every comparison involving block-2 methods are computed only when block 2 is complete.

**4. How it runs.**
* **Sharding.** The runs are split over Kaggle accounts in sessions, as in Amendment 5, item 4: job-level resume, a done-marker per job, retry once on NaN.
  * Every account runs its share of block 1 before any of its block-2 runs.
  * The split is made by a fixed rule from the job ids and each job's estimated cost. It is computed and committed before the first session, so every job belongs to exactly one shard.
* **Consistency.** All shards must use the same code commit and the same torch version.
  * The notebook stops if either differs from what the earlier sessions recorded.
  * At the end, a check confirms that every Phase 8 job ran exactly once, on that commit and that torch version.
* **Regime-1 checkpoints.** Where the plan reuses a Stage 1 checkpoint for regime 1 (Section 8.3), it is read from the N03 artifacts, checked against their recorded SHA-256. A missing or mismatched artifact stops the session; it is never silently replaced by retraining.

*Correction to Amendment 6, item 4 (2026-12-19, same day, before any Phase 8 run).* The N03 records hold no SHA-256 of the artifacts, so "checked against their recorded SHA-256" cannot be done as written. It is replaced by two checks:
1. A manifest of the artifacts' SHA-256 is computed once, when the N03 artifacts are packaged as the dataset that Phase 8 reads, and is committed before the first Phase 8 session. Every session checks the artifacts against it.
2. Each reused regime-1 policy, evaluated on its regime's evaluation pool, must reproduce the expert's recorded final p within the GPU tolerance measured in N03 (repeat difference 0.0). Stage 1 used the same check (start_minus_expert = 0 for all 800 pairs).

A failure in either check stops the session.

### Amendment 7 — 2026-12-19: an extra, exploratory SGBC experiment at matched BC strength (written before any Phase 8 run)

**What is added:** one extra experiment arm, **M11-L1** = SGBC-GNN (M11) with λ₀ = 1.0. Everything else about it is identical to M11:
* the same trigger, τ calibration, descriptor and g = one;
* the same c = 10, buffer and minibatch;
* the same PPO settings and budgets;
* the same Stage 1 checkpoint reuse for regime 1 (Section 8.3). Regime 1 has no consolidation, so λ₀ does not affect it.

**What does not change:**
* M11 keeps its frozen value λ₀ = 0.01 (`configs/frozen/tuned.yaml`).
* H1–H5, their statistics and their verdicts use M11 only. M11-L1 is not part of any confirmatory or secondary hypothesis.
* No other method, value, run or setting changes.

**Why.**
* On the held-out tuning sequence, nearly every value gave AP ≈ 0.99 and AF ≈ 0. M11's selected value (0.01, the extension value) won by 0.0006 AP, often less than the spread between the two seeds. So the selection says little about how much consolidation helps where forgetting occurs.
* M7 (BC-Oracle) has the frozen λ₀ = 1, and M9 (BC-Reward) inherits it. M11-L1 therefore compares the three BC methods at the **same** BC strength. Only the boundary information differs:
  * M7 is given the true boundaries;
  * M9 detects them from the reward;
  * M11-L1 detects them from graph structure.
* **Disclosure.** This arm was decided after the Phase 7 tuning results were seen, and before any Phase 8 result. That is how it is reported.

**Runs.**
* **Protocols and runs:** P1, P3 and C1, all 3 orders × all 5 seeds (0–4). That is 45 runs, about 1.2 GPU hours (estimate).
* **Block:** block 1 of Amendment 6, together with M1, M7, M9, M11 and M13.
* **Analysis:** the same as H3 and H5, run for M11-L1 against M1, M7 and M9:
  * IQM with 95% stratified-bootstrap CIs;
  * probability of improvement;
  * paired Wilcoxon tests with Holm correction within this exploratory family.

**Reporting.**
* Results are labelled **exploratory (matched-strength comparison)** and are shown next to the confirmatory M11 results, never instead of them.
* The report states:
  * the reason for the arm;
  * when it was decided;
  * that the confirmatory verdicts are those of M11 (λ₀ = 0.01).

### Amendment 8 — 2026-12-19: how Phase 8 runs (written before any Phase 8 run)

**1. No regime-1 checkpoint reuse.**
* **The change.** Every Phase 8 run trains all of its regimes itself, with exactly 500k transitions per regime. This applies to P1–P4, C1, the ablations and M11-L1.
* **What it replaces.**
  * Plan Section 8.3 (start regime 1 from a Stage 1 checkpoint) is dropped.
  * Amendment 6, item 4's artifact checks and their correction no longer apply, because no artifact is read.
* **Why.** Exact reuse would need new code that rebuilds each method's regime-1 state (BC buffers, Fisher, reward statistics, end-of-regime windows) from the expert artifact. Even then it would not be identical to training regime 1, because the recorder and the methods sample their buffers with different random streams. Training regime 1 is simpler and leaves nothing to verify.
* **Cost.** About 3.7 extra GPU hours (estimate). The per-regime budget does not change. Methods with the same seed still start from the same initial network.

**2. Checkpoints for Phase 9.** Every run saves its policy weights (fp32) at the end of every regime. In P3 that means the end of every segment. Phase 9 evaluates these files without training.

**3. Joint multi-task reference** (plan Section 3.1; `methods.yaml` references.joint). The plan does not define it in detail, so it is fixed here:
* GNN PPO trained on a uniform mixture of the union of the protocol's regimes:
  * P1, P2 and P3: the 5 main families;
  * P4: its 5 regimes.
* Total budget: the protocol's number of segments × 500k = 2.5M transitions.
* Evaluated at the end on every regime's evaluation pool.
* Default PPO settings, nothing tuned. 4 protocols × 5 seeds (0–4) = 20 runs.

**4. Supervised GNN reference** (plan Section 10.3: the "GNN-based non-RL baseline"; `methods.yaml` references.supervised). It is also fixed here:
* **Model and data.** The `SupGNN` model (the same DenseGIN as the policy), trained with BCE on the Phase 1 supervised pools. Those pools exist for P1 and P4 regimes only, so it runs on P1 and P4.
* **Training.** 10 epochs per regime, batch 128, AdamW (lr 1e-3, weight decay 1e-4). These are the code defaults; nothing is tuned.
* **Variants.**
  * *Sequential:* the regimes of each order in turn, keeping the optimizer state. Evaluated after each regime on all of the protocol's evaluation pools.
  * *Joint:* the union of the protocol's regimes for the same total number of steps. Evaluated at the end.
* **Runs.** P1 and P4 × (3 orders sequential + 1 joint) × 5 seeds = 40 runs.
* **Block.** Block 2.

**5. Failures.**
* A failed job or a job with non-finite parameters is retried once, at the end of the session's queue.
* A second failure is recorded in `failed/` and reported. The session continues with the other jobs either way.

**6. Sessions.**
* Each account runs its shard in sessions with job-level resume (as in Amendment 5, item 4).
* A session starts no new job after 10 h, so it ends within Kaggle's 12 h limit.

**7. Pilot before Phase 8 (N08-pilot).** It uses seed 900, one GPU session, and its numbers are never part of any result. It checks:
* (a) the whole test suite on the GPU;
* (b) one short job (reduced budget) for every job kind on every protocol it runs in: the 14 methods, M11-L1, A1–A5, joint and Sup-GNN;
* (c) full-budget timing jobs for the costliest kinds: M11 on P3, M7 on C1, M5 on P1, M10 on P2, joint on P4;
* (d) a resume test: a session stopped after its first jobs, then restarted, finishes without rerunning finished jobs;
* (e) the output size and the free disk.

**How the pilot's timing is used.** The shard split (Amendment 6, item 4) is computed from the pilot's measured job times and committed before the first Phase 8 session. The split rule:
* jobs are sorted by block, then by id;
* each block is dealt to the 5 shards greedily by measured cost, so the shards finish at about the same time.

### Amendment 9 — 2026-12-19: 6 accounts instead of 5 (written before any Phase 8 run)

**Why.** The first N08-pilot session measured full-budget job times on the Kaggle GPU (seed 900; not a result):
* about 490–620 s per job, with 4 jobs running at once;
* about 49 machine hours for the 1,290 Phase 8 jobs.

On 5 accounts that is about 10.4 h per account, close to the 10 h session cut-off (Amendment 8, item 6). The pilot also showed a notebook bug. The jobs of the C1 track were not given the C1 pools, so they failed before training. It is fixed, and the pilot is run again before any Phase 8 session. No Phase 8 result exists. This change uses only run times, never any performance number.

**Change.** Amendment 8, item 7 and Amendment 6, item 4: the jobs are dealt to **6 shards** (one Kaggle account each) instead of 5, by the same rule:
* block 1 first;
* greedy by measured cost.

Expected: about 8.8 h per account, one session each (estimate until the pilot is rerun).

**Unchanged.**
* Every method, ablation, reference, protocol, order and seed. Nothing is removed.
* Every frozen value.
* No change to how jobs run. In particular, no CUDA MPS, no mixed precision, no compilation.
* The full test suite still runs at the start of every session.

### Amendment 10 — 2026-12-19: CUDA MPS trial, shorter test step, hung-job protection (written before any Phase 8 run)

These are engineering changes only. No method, setting, budget, seed, order or protocol changes, and no job is removed. Each item either cannot change a result or is used only if the pilot shows it does not.

**1. CUDA MPS, tried in the pilot only.**
* **What it is.** MPS lets the worker processes on one GPU run their kernels at the same time instead of taking turns. Each process runs the same kernels in the same order.
* **The trial.** N08-pilot runs the same 12 short jobs (seed 900) three times:
  * without MPS, 2 per GPU;
  * with MPS, 2 per GPU;
  * with MPS, 3 per GPU.
* **The rule, fixed now.** Phase 8 uses MPS only if all of these hold:
  * the daemon starts and a CUDA process works on every GPU;
  * every trial job finishes in every configuration;
  * every job's p matrices, per-graph p and end-of-regime weights are bit-identical with and without MPS;
  * the fastest identical MPS configuration is at least 1.15× faster.
  
  Its worker count (2 or 3 per GPU) is the faster one. Otherwise Phase 8 runs exactly as before (no MPS, 2 per GPU).
* **Recording.** The decision is written with the shard split (`configs/frozen/phase8_shards.json`, key `run`) and committed before the first shard session.
* **Fallback in a shard session.** If the daemon does not start there, the session runs without MPS, 2 per GPU.

**2. Test step in shard sessions.** The pilot runs the whole suite on the GPU, as before. A shard session first compares its environment with the pilot's (code commit, torch, CUDA, GPU models, Python), which is stored with the split.
* **Equal:** it runs the GPU tests and the Phase 8 checks (`tests/test_gpu.py`, `tests/test_stage2.py`, `tests/test_configs.py`, without the long CPU runs).
* **Anything different:** it runs the whole suite, as before. Any failure still stops the session before any job.

**3. Hung jobs and the 12 h limit** (protects Amendment 8, items 5 and 6).
* **Per-job limit.** A job still running after 1 h (about 6× the longest measured job) is killed. It counts as a failed attempt and is retried once at the end of the queue.
* **Hard stop.** The queue stops 11 h after it started. Finished jobs are kept, and abandoned jobs stay in the queue for the next session. So a session always saves its output before Kaggle's 12 h limit.
* **Fix found by the new tests.** A worker that died (for example out of memory) made the queue lose track of its job and stop. Now the job is recorded as a failed attempt and the queue goes on.

### Amendment 11 — 2026-12-19: block 1 in its own first session (written before any Phase 8 run)

**What.** Each account's first session runs only its shard's block-1 jobs (Amendment 6), about 2.5 h, and saves them. A second session, with the first session's output attached, runs everything left (Amendment 10's resume). Its jobs are queued block 1 first, so any unfinished block-1 job comes first.

**Why.** Kaggle saves a session's output only when the session ends. With one long session, the block-1 results would arrive with everything else. This way they arrive after about 2.5 h, and the team can start writing up the decisive comparison earlier.

**What it does not change.**
* No job, setting, seed, order or split changes. The shard split is the one committed from the pilot.
* As Amendment 6 already fixes, block 2 runs in full whatever block 1 shows.
* Nothing in block 2 or in the analysis is changed after seeing block-1 results: no re-tuning, no change to SGBC, no dropped baseline.
* The only cost is one extra setup per account (about 25 min).

### Amendment 12 — 2026-12-19: how the H3 and H5 criteria are computed (written after the block-1 result files arrived, before any AP, AF or statistic was computed from them)

**Why.** Section 3 says a hypothesis is "confirmed" only if "the CI-based criterion and the corrected test agree", but it does not say which CI or which test direction. This amendment fixes that, in code (`cgrl/analysis/stage2.py`, tested in `tests/test_stage2_analysis.py`), before the block-1 statistics are computed.

**Disclosure.** To write the code, the record format was inspected: the field names, and the evaluation rows of two runs (M11, seed 0, order 0, on P1 and P3). These show p values near 0.98–0.99. No AP, AF, IQM, test or comparison between methods was computed before this amendment was committed.

**Per-run metrics (plan, Section 10.2).**
* **P1 and C1:** the 5 × 5 p matrix; rows at the end of each regime, columns in visiting order. AP and AF as in Section 10.2.
* **P3:**
  * rows at the anchor times 625k, 1.25M, 1.875M and 2.5M (anchors 1–4 reached); columns are the 5 anchors;
  * AP = mean of the last row;
  * AF = mean over anchors j = 0–3 of (max of p on anchor j over the rows from anchor max(j, 1) up to the row before the last) − (p on anchor j in the last row).
  * No row exists at time 0 (untrained policy), so for anchor 0 the maximum starts at the first row.

**Statistics.** 15 runs per method and protocol, matched by (order, seed).
* **IQM and CIs:** IQM = 25% trimmed mean. 95% percentile bootstrap, 20,000 resamples, stratified by order (the 5 seeds are resampled within each order).
* **Probability of improvement:** rliable's definition (ties count ½), with a bootstrap CI.
* **Wilcoxon tests:** one-sided paired Wilcoxon signed-rank tests on the 15 matched runs.
* **Holm correction:** applied within each hypothesis part (H3a: 2 tests; H3b: 1; H5a: 1; H5b: 2).
* **Significance level:** α = 0.05.

**Criteria.**
* **"Higher AP / lower AF than X"** (H3a; the AF part of H5b):
  * CI criterion: the 95% bootstrap CI of IQM(M11) − IQM(X), on the same resampled runs, excludes 0 in the hypothesized direction;
  * test: the one-sided Wilcoxon test in that direction is significant after Holm.
* **"AP within the 95% CI of, or above, M7"** (H3b; the AP part of H5b):
  * CI criterion: IQM(M11) ≥ the lower end of M7's IQM 95% CI;
  * test: the one-sided Wilcoxon test of M11 < M7 is **not** significant after Holm.
* **"M1 forgets"** (H5a):
  * CI criterion: the lower end of the 95% CI of M1's AF IQM is > 0;
  * test: the one-sided Wilcoxon signed-rank test of AF > 0 is significant.
* **Verdicts:**
  * A part passes when both its criteria pass.
  * A hypothesis is confirmed when all its parts pass.
  * When the CI criterion and the test disagree, the part is not confirmed, and the disagreement is reported.
* **M11-L1 (Amendment 7):** the same computation with M11-L1 in place of M11, labelled exploratory.
* **H4 (M11 vs M13, M14):** not computed until block 2 is complete (Amendment 6).

### Amendment 13 — 2026-12-20: metrics for P2 and the references, and how H4 is computed (written after all Phase 8 result files arrived, before any number was computed from block 2)

**Why.** Section 10.2 of the plan defines AP and AF for one visit per regime (and P3 separately). It says nothing about:
* P2, which visits regimes again (A, B, A, C, B);
* the joint references, which have a single evaluation at the end;
* how the exploratory H4 is computed.

This amendment fixes all three before computing. It is in code (`cgrl/analysis/stage2.py`) and tested.

**Disclosure.** Only the record layout was inspected: the field names and the row and column counts (P2 has 5 rows and 3 columns; joint and SupGNN-joint have 1 row). All 1,290 runs completed on commit `deca270`, torch 2.11.0+cu130, each in one attempt.

**Metrics.**
* **Sequential protocols** (P1, P2, P4, C1, and SupGNN-seq):
  * AP = mean of the last row over the distinct regimes;
  * AF = mean, over every regime except the one trained last, of (max of p on that regime from its first visit up to the row before the last) − (p in the last row).
  * Without repeats this is exactly plan 10.2's AF (tested). P3 keeps Amendment 12.
* **Joint and SupGNN-joint:**
  * AP = mean over the protocol's regimes of the single final row (for P2, the 3 distinct regimes);
  * AF is not defined and is not reported.
  * They have 5 runs (seeds), no orders, and are not paired with the sequential methods.

**H4 (exploratory).**
* **Comparisons:** M11 vs M13 and M11 vs M14, on P1, P2, P3, P4 and C1, for AP and AF (20 comparisons).
* **Each comparison:**
  * the 95% bootstrap CI of the IQM difference, as in Amendment 12;
  * the probability of improvement with its CI;
  * a **two-sided** paired Wilcoxon test (H4 states no direction);
  * Holm correction across all 20 comparisons.
* **Reading:** a difference is reported only where the CI excludes 0 **and** the Holm-corrected p < 0.05.

**Plan 10.1 table (descriptive).** For every other method on every protocol, M11 is compared on AP and AF: the IQM difference with its CI and the probability of improvement. No tests and no verdicts. This includes A5 vs M11 on C1 (Amendment 4: exploratory).

**H3 and H5 on the final data.** They are recomputed with the Amendment 12 code and checked to reproduce the block-1 result exactly (Amendment 6).

### Amendment 14 — 2026-12-20: how Phase 9 (robustness and generalization) runs (written before any Phase 9 evaluation)

**Context.** All Phase 8 results had been computed (Amendments 12–13) when this was written. No checkpoint had been evaluated on any Phase 9 test set. Phase 9 has no hypothesis: its results are **exploratory** and reported descriptively.

**1. What is evaluated.** Every end-of-regime checkpoint of all 1,290 Phase 8 runs, with greedy decoding and no training. The last checkpoint is the final one.
* P3 runs: 4 checkpoints, one per segment end.
* Joint and SupGNN-joint: 1 checkpoint.
* About 6,000 checkpoints in total.

**2. Test sets (12).**
* **Larger graphs:** ER and BA at n = 80 and n = 160, and random regular graphs RR4 (d = 4). These are the frozen Phase 1 pools, 100 graphs each.
* **Topology Zoo:** two sets, built from the Topology Zoo GraphML files, which are on the dataset author's GitHub mirror (`github.com/sk2/topologyzoo`, commit `e278b1b`).
  * The mirror was used because topology-zoo.org was unreachable on 2026-12-20. The archive's terms state no formal license and ask users to cite Knight et al., IEEE JSAC 2011. The report cites it.
  * Each graph is made undirected and simple and reduced to its largest connected component.
  * Graphs identical up to WL hash (dated versions of one network) are kept once.
  * **TZOO_in** has 20–60 nodes (134 graphs); **TZOO_large** has 61–160 nodes (32 graphs). The 73 graphs with fewer than 20 nodes and the 2 with more than 160 are not used.
* **Structural noise:** the 100 evaluation graphs of each main family (ER, BA, WS, SBM, GRID), each with k = round(m/10) edge flips. Each flip removes a uniformly chosen edge or adds a uniformly chosen non-edge, decided by a fair coin, seeded per graph.
  * The plan says noise is applied "at evaluation time". Here the noisy graphs are drawn once and stored, with exact optima, so every checkpoint sees the same graphs and comparisons are paired.
* **Pinned and shipped.** The new pools are pinned by content digest in `cgrl/stage2/robust.py` and shipped in `cgrl-code`.

**3. Scores.**
* p = OPT / |cover| per graph, averaged over the set.
* Where CP-SAT did not prove optimality (only for graphs with more than 60 nodes), OPT is the best solution found. Both ends of the interval are reported: p (with the best solution) and p_lb (with the lower bound).
* The number of graphs on which a policy beats the best known solution is also reported.
* C1 policies read a node-cost feature, so on these unweighted sets they are given unit costs. Their score is then the plain cover size, the same task as the main track.

**4. Checks.**
* Before scoring, each checkpoint must reproduce the p value recorded during its Phase 8 training, on the run's first evaluation regime. Tolerance: 1e-6; N03 measured a repeat difference of 0.0.
* Runs that do not reproduce are listed and reported, not dropped.
* A run without its record or checkpoint stops the session.

**5. How it runs.**
* Each account evaluates its own Phase 8 shard (the outputs are private to the account): notebook N09_shard*k*, with that account's last N08_shard*k* output attached.
* The queue, resume, retry, timeouts and deadlines are those of Phase 8.

**6. Reporting.**
* Per method, protocol and test set: IQM of the final-checkpoint score over the 15 runs, with the stratified bootstrap CI of Amendment 12, and mean ± std.
* Per-regime checkpoints are used for figures only.
* There are no tests and no verdicts.

### Amendment 15 — 2026-12-20: how the secondary metrics of plan Section 10.2 are computed (written before any of them was computed)

**Context.** All primary results (AP and AF; H3, H4, H5; Phase 9) are already computed. The secondary metrics below are **exploratory**: no tests and no verdicts. They are reported with the IQM and bootstrap CI of Amendment 12 and with mean ± std. The code is `cgrl/analysis/secondary.py`.

**Segments.** Each trained segment, in time order, is one regime visit. P2 has 5 visits over 3 regimes. P3 has no true regimes, so none of these metrics is computed for P3 (plan, Section 10.2). Joint and supervised references are not sequential and are excluded.

**Metrics.**
* **APl:** the mean over visits of p on the visited regime at the end of that visit.
* **AG:** the mean over visits j ≥ 1 of p on regime j at the end of visit j − 1.
* **AMF:** the mean over every visit except the last of the largest drop below its end-of-visit p, taken over all later evaluation points (a visit that never drops contributes 0).
* **Online average:** the mean, over all evaluation points after t = 0, of p on the regime being trained at that time.
* **FT and adaptation speed:** P1, P2 and P4 only, because C1 has no scratch reference.
  * The scratch reference is the Stage 1 expert of the same regime and seed: GNN experts for GNN methods, MLP experts for M2 and M12 (N03, commit `393c973`, same budget). FT uses the expert's AUC over its 500k transitions.
  * AUC_j is computed over visit j's own training interval, from all of the run's evaluation points; FT is averaged over visits j ≥ 1.
  * Adaptation speed is the transitions after the change until p ≥ 0.9 × the expert's final p, capped at 500k. It is reported together with the AUC of the first 200k.
* **Detection quality:** M9, M11, M12 and A1 on P1, P2 and P4, with `detection_quality` in `cgrl/analysis/metrics.py`. The first detection in [c_k, c_{k+1}) detects change k; every other detection is a false alarm. Reported: mean delay, false alarms per 10⁶ transitions, missed changes.
* **Efficiency:**
  * wall-clock seconds per 10⁶ transitions, from each run's own timer;
  * the ratio of medians to M1 on the same protocol.
  * Four jobs shared each machine, so only the ratio is meaningful.
* **Not recorded in Phase 8, therefore not reported:** peak GPU memory, buffer bytes, extra parameters, signature time, and the plasticity diagnostics (dormant units, effective rank, weight norm). The report says so.

### Amendment 16 — 2026-12-22: figures for the paper, and two repeated runs that record the shift score (written before either run and before the new descriptive curves were computed)

**Context.** All results of Phases 5–10 are computed. The paper needs a figure of SGBC's shift score over time. Phase 8 saved only the detection times, tau and the kernel bandwidth, not the score itself.

**1. What is repeated.** Two Phase 8 runs, with the same method, seed, order, frozen settings and pools: `stage2__M11__P1__0__s0` (abrupt switches) and `stage2__M11__P4__0__s0` (local damage and repair). They were chosen as the first order and first seed of each protocol, before any score series was seen. The training code is unchanged: the score list that SGBC already keeps in memory is written out at the end.

**2. What they are used for.** One figure. No table, test, metric or verdict uses them, and they do not replace the Phase 8 records.

**3. Reproduction check.** Each repeat is compared with its Phase 8 record: detection times, tau, and p at the end of every regime. The result is saved next to the scores. If a repeat differs from its record, the figure caption says that it shows a repeat run that differs, and the run is not repeated until it matches.

**4. Descriptive figures.** All other figures use existing result files. The only new computations are:
* learning curves: the mean over the 15 runs of a method (3 orders × 5 seeds), with a 95% bootstrap interval of the mean, stratified by order (2,000 resamples);
* degree and clustering distributions of the 100 frozen evaluation graphs of each main family;
* the mean forgetting of each of the 20 cross-family pairs of Stage 1 over its 5 seeds.

There are no new tests and no verdicts.

### Amendment 17 — 2026-12-23: checks requested in an internal review (written before any of them was computed)

**Context.** All results of Phases 5–10 are computed and known. A review of the manuscript asked about (i) information leakage through the signature standardisation, (ii) the calibration period of P3, which overlaps the start of the drift, (iii) non-inferiority, (iv) the small number of seeds, (v) size and length, (vi) memory, and (vii) confounding in C1. The checks below need **no training**. All of them are **post hoc**: they change no hypothesis, no verdict, no setting and no Phase 8 number. Their results are reported whatever they show. Code: `cgrl/analysis/audit17.py`; output: `results/audit17/`.

**1. Detector replays (no policy).** Graphs are drawn from the frozen pools with the schedules of P1–P4 (3 orders × seeds 0–4) and given straight to the SGBC detector, 370 finished graphs per PPO update, as in the detector tests of Phase 3. All detector settings are the frozen ones. Limitation, to be stated: the real order in which graphs finish depends on the policy and is not reproduced.
* Variant *frozen*: standardisation with `sig_norm.npz` (statistics of all five main families), as in Phase 8.
* Variant *calibration*: mean and std of the calibration period only (`sig_mean=None`, existing code path).
* Reported for P1, P2, P4: detected changes, mean delay, false alarms per 10⁶ transitions (Amendment 15's rule: the first detection in [c_k, c_{k+1}) detects change k, every other one is a false alarm). For P3: number and times of the triggers.
* Stationary streams: each main family alone, 2.5M transitions, both variants: false alarms per 10⁶ transitions.

**2. P3 calibration.** With both variants, the P3 replays are repeated with a calibration of 40k transitions, which ends before the first drift step. As a reference, tau is also computed on a stationary stream of the first family with the same seed (100k transitions). Reported: the ratio of the three tau values, and the triggers.

**3. Length and size, detector only.**
* Length: the P1 orders repeated five times (25 visits, 24 changes, 12.5M transitions).
* Size: the five main families with n in [40, 120], [80, 250] and [160, 500], 1,500 new graphs per family and size, P1 orders, both variants; also the CPU time of one signature.
These say nothing about the policy at that length or size.

**4. Statistics on the existing Phase 8 per-run values.**
* Non-inferiority in AP: M11 against M7 and M9 (all protocols) and A2 (P1, P3); M11-L1 against M7 and M9 (P1, P3, C1). Reported: the lower end of the two-sided 95% CI, by (a) the stratified bootstrap of Amendment 12 and (b) a t interval over the five seed means (each the mean over the three orders), because runs that share a seed are not independent. The smallest margin for which non-inferiority would hold is −min(0, lower end). No margin was fixed before the results were known; 0.005 is shown as a reference only.
* Seed-level check of all M11-vs-other comparisons in AP and AF: paired t interval over the five seed means, and Holm over the 55 comparisons of each metric with M1–M9, M13, M14.
* Sensitivity: the smallest true difference detectable with 80% power (two-sided 5%, paired t, n = 5 seeds), and the number of seeds needed for differences of 0.002 and 0.005, from the observed standard deviation of the seed-level differences.

**5. Memory.** Bytes of every tensor that a method keeps between updates, beyond the network and its optimiser, measured on filled buffers after 1–4 closed regimes, for M3, M7, M9, M11 and M13; for M10, the bytes of the packed training graphs it needs.

**6. C1 confounding.** From the existing `results/diagnosis/conflict_test.json`, the 600 ordered pairs of cost regimes are split into *only the costs differ*, *only the topology differs* and *both differ*. Reported per group: the share of pairs with a loss of at least 0.03, and the mean loss; and the same for the 20 pairs of C1.

### Amendment 18 — 2026-12-23: a third standardisation variant for the detector replays of Amendment 17

**Context.** Written after seeing one replay per variant (P1, order 0, seed 0): *frozen* gave 2 false alarms, *calibration* gave 12. Likely cause: histogram bins that never vary in the first regime get a standard deviation of 10⁻⁶, so any later graph that uses such a bin dominates the kernel. No other replay had been run.

**Added.** Variant *calibration+floor*: as *calibration*, with every standard deviation raised to at least 1/60, the change that one node causes in a histogram of a graph with 60 nodes (the largest training size). This one value is fixed here and is not tuned; the replays are not repeated with other values. It runs on every stream of Amendment 17, items 1–3. All three variants are reported. It is a detector-only check: no policy was trained with it.

**Speed.** The replays compute the same kernel means with precomputed kernel matrices. The detections are compared with the original code on the two replays above.

### Amendment 19 — 2026-12-23: control runs, an always-on baseline, SGBC without pooled statistics, and a longer sequence (written before any of these runs)

**Context.** All results of Phases 5–10 and of Amendments 17 and 18 are known. An internal review asked for the runs below. They are **post hoc**: they change no hypothesis, verdict, frozen setting or Phase 8 number, and SGBC itself is neither changed nor retuned. They are reported whatever they show. Code: `cgrl/stage2/extra.py`; notebook: `kaggle/N12_review_runs.ipynb`.

**1. Runs.** Orders 0–2 and seeds 0–4 everywhere, 500k transitions per regime, the frozen settings of Phase 8 unless stated.

| Arm | What it is | Protocols | Runs |
|---|---|---|---|
| M1-LR | FT-GNN with learning rate 3e-4 (that of SGBC) | P1, C1 | 30 |
| M7-W | BC-Oracle with lambda0 = 0.01 (that of SGBC) | C1 | 15 |
| M9-W | BC-Reward with lambda0 = 0.01, threshold as in Phase 8 | C1 | 15 |
| M15 | always-on cloning (item 2), tuned lambda0 | P1, P3, P4, C1 | 60 |
| M15-W | M15 with lambda0 = 0.01; not run if the tuned value is 0.01 | C1 | 15 |
| M11-C | SGBC with the *calibration+floor* standardisation of Amendment 18: no statistics of families the agent has not met | P1, P4, C1 | 45 |
| M1-LR, M7, M11, M15 | longer sequence LC1: the C1 orders repeated three times (15 regimes, 7.5M transitions) | LC1 | 60 |

**2. The always-on baseline (M15).** Label-free and without a detector, in the style of CLEAR's behaviour cloning (Rolnick et al., 2019): one uniform reservoir over every state visited since the start, each with the action distribution of the policy at the time it was visited; forward KL to these distributions on 512 states in every PPO minibatch, with the same loss scale c = 10. The reservoir holds 10,000 states on every protocol, the total that the other cloning methods hold after five regimes. CLEAR's off-policy replay (V-trace) and value cloning are not included, and the paper says so.
* **Tuning.** lambda0 is tuned like every other method (TUNING_SPEC.md): the held-out sequence, seeds 100 and 101, grid 0.1, 1, 10, one extension by the same rule, the same selection function. These 8 runs are done first in the same notebook, and the code picks the value.

**3. Environment check.** Two Phase 8 runs (M11 and M7 on C1, order 0, seed 0) are repeated. Whether their AP and AF equal the Phase 8 values is reported. If they do not, the comparisons between new and Phase 8 runs are still made, because no comparison relies on identical random numbers, and the paper says that the environments differ.

**4. Comparisons.** Metrics AP and AF as defined before (for LC1 the rule of Amendment 13 for repeated regimes). Primary analysis: paired differences averaged over the three orders, t interval over the five seeds. The stratified bootstrap of Amendment 12 is also reported.
* SGBC against M1-LR (P1, C1): does H5b hold at the same learning rate?
* SGBC against M7-W and M9-W (C1): does the lead of SGBC on C1 remain at the same strength?
* SGBC against M15 (P1, P3, P4, C1) and M15-W (C1): is a trigger needed at all?
* M11-C against SGBC, M7 and M9 (P1, P4, C1), with its detections, false alarms and missed changes.
* LC1: SGBC against the other three.
* Holm correction over all AP comparisons of this list together, and separately over all AF comparisons.
* **Non-inferiority margin: 0.005 in AP**, fixed here before the runs, for every AP comparison above.

**5. How results will be read.** If M15 or M7-W matches or beats SGBC, the paper says that the trigger, or knowing when to consolidate, brought no gain in performance there, in the abstract as well. If M1-LR does not forget on C1, H5b is described as an effect of the learning rate.

**6. Item 2 of Amendment 17** showed that the overlap of the P3 calibration with the drift raises tau by about 1% on average, so no training run is spent on it.

**7. Execution.** One account, T4 x2, 2 workers per GPU, the Phase 8 queue with its timeouts (no new job after 10 h). A longer job of LC1 may take up to 2 h before it counts as hung. Later sessions take the previous output as input.

### Amendment 20 — 2026-12-25: more seeds, larger graphs, a second problem, four notebooks (written before any of these runs)

**Context.** The runs of Amendment 19 have not been started. All results of Phases 5–10 are known. The additions answer three remarks of the internal review: five seeds are few, all training graphs have at most 60 nodes, and only one problem was studied. They are **post hoc** and change no hypothesis, verdict, frozen setting or Phase 8 number. They are reported whatever they show. Everything in Amendment 19 stands except its sentence that all arms use seeds 0–4 only, and its notebook.

**1. Seeds 5–9.** Five new seeds, the same three orders, the same frozen settings:
* M11 (SGBC), M7 (BC-Oracle) and M9 (BC-Reward) on P1, P2, P3, P4 and C1 (225 runs);
* the arms of Amendment 19 on the protocols given there: M1-LR, M7-W, M9-W, M15, M15-W, M11-C (up to 180 runs).
* LC1, XC1, D1 and the other methods of Phase 8 keep five seeds.

**The number is fixed now.** No further seed is added after these results are seen. For the comparisons of these arms the primary analysis uses **ten seeds** (paired differences averaged over the three orders, t interval over the seeds, n = 10). Two views are always given with it: seeds 0–4 alone, and **seeds 5–9 alone**, which for M11 against M7 and M9 is an independent replication of the Phase 8 comparison. If the new seeds disagree with the old ones, the paper says so. The non-inferiority margin stays 0.005. The Holm families of Amendment 19 now also contain M11 against M7 and M9 on the five protocols.

**2. Larger graphs (XC1).** The C1 regimes and orders on graphs with **80–120 nodes** instead of 20–60: the same generators and cost patterns, 10,000 new training graphs per family, 100 new evaluation graphs per family. No evaluation graph is in the training pool (hash). The reference is the exact minimum-weight cover, solved as an integer program and proven optimal for every evaluation graph. Pools: `cgrl/graphs/xlpools.py`, digests in `configs/frozen/xl_pools.json`.
* Arms: M11, M7, M15 (its tuned lambda0) and M1-LR, seeds 0–4, 60 runs.
* All settings are those of C1, with one exception: `value_scale` is 120, because it is the maximum number of nodes in the main study as well. 500k transitions per regime are kept, so an agent finishes fewer graphs per regime than on C1. Nothing is tuned for this size.
* SGBC standardises with the same `sig_norm.npz` (graphs with 20–60 nodes).
* Comparisons: M11 against M7, M15 and M1-LR in AP and AF, margin 0.005, inside the Holm families above. Detections, false alarms and missed changes of M11 are reported.
* This is one larger size, not a scaling study, and the paper says so.

**3. A second problem (D1): Minimum Dominating Set.** The smallest set of nodes such that every node is in the set or next to a node of it. Unit costs, the P1 orders, the frozen training and evaluation graphs of the main study; the optimum of every evaluation graph is solved as an integer program and proven (`cgrl/graphs/mdspools.py`, `configs/frozen/mds_pools.json`).
* The network, PPO, the number of transitions, the buffers and the detector are those of the main study. Only the meaning of two node features (0: dominated; 1: undominated nodes in the closed neighbourhood / 16), the edges used for message passing (those that touch an undominated node) and the legal actions (nodes that dominate something new) follow the problem.
* Arms: M11, M7, M9, M15 and M1-LR, seeds 0–4, 75 runs. **Nothing is tuned for this problem**; all methods keep the values tuned on vertex cover.
* Comparisons: M11 against the other four in AP and AF, margin 0.005, inside the Holm families above. An optimum has about 10 nodes, so one node more costs about 0.1 in p on a graph, and larger spreads than for vertex cover are expected.
* Conflict test without training, as for vertex cover (Amendment 3): for a grid of simple rules, the best rule of each family (on 200 training graphs) is applied to the evaluation graphs of the other families. Rule: take the legal node with the largest u + a·deg + b·dominated + c·s, where u is the number of undominated nodes in its closed neighbourhood and s the sum of 1 / (1 + deg) over them; a in {−1, −0.5, −0.2, 0, 0.2, 0.5}, b in {−1, −0.5, 0, 0.5}, c in {0, 1, 3, 10}. Reported: the loss of each of the 20 ordered pairs and the share with a loss of at least 0.03. It decides nothing: D1 runs whatever it shows.

**4. Four notebooks.** `N12A` to `N12D` replace the notebook of Amendment 19; any number of accounts can be used. N12A holds every run of M15, because it tunes M15 first; the other runs are dealt by estimated time (`cgrl/stage2/extra.py`, `part_of`), a rule that does not look at any result. The order within a notebook is: 5-regime runs with seeds 0–4 (D1 included), then seeds 5–9, then LC1, then XC1.

**5. Early stop.** If the GPU quota ends before every run is done, only comparisons whose runs are complete for all planned seeds and orders are analysed, and the paper names the runs that are missing.

### Amendment 21 — 2026-12-25: five notebooks instead of four (written before any of these runs)

**Context.** No run of Amendments 19 and 20 has been started. Only the division of the same runs into notebooks changes, so that each fits into about one Kaggle session. This replaces item 4 of Amendment 20; the runs, arms, seeds, comparisons and margins stay as they are.

* `N12A` to `N12E`. The runs of M15 are divided between N12A and N12E. Both tune M15 first, with the same 8 runs (same seeds, same code), and select its value by the same rule.
* The value selected in N12A is the tuned value. If N12E selects another one, this is reported, and the M15 runs of N12E are repeated with the value of N12A before any comparison with M15 is made.
* The other runs are dealt by estimated time (`part_of`), without looking at any result. The order within a notebook is unchanged.
