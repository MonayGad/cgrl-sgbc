# Stage 1 analysis: implementation details (Phase 6)

**Written and committed on 2026-12-18, before any Stage 1 analysis was computed.** Before this
file existed, only the N03 integrity fields had been read: job counts, attempts, commit, torch
version, finiteness, U, transitions, start-from-expert, artifact sizes, and the distance match.
The structure of one pair record (one value) was also seen while checking field names.

This file adds no new hypothesis or test. It only fixes the details that PREREGISTRATION.md
(Sections 3–5) and the plan (Phase 6) leave open, so that the analysis cannot be adjusted after
the numbers are seen. The code is `cgrl/stage1/analysis.py`; it reads only
`results/stage1/n03_results.json.gz` and `results/stage1/distances.csv`.

## 1. Quantities

* One Stage 1 pair run is a two-regime sequence [A, B], so (plan Section 10.2, N = 2):
  * **AF** = p_A at the end of A − p_A after training on B. This is the recorded `forgetting`. Positive means the agent forgot.
  * **AG** = p_B before any training on B (zero-shot), the recorded `p_B_zero_shot`.
* p is the mean over the 100 evaluation graphs of the regime.
* **Conditions:** encoder ∈ {GNN (`gin_dense`), MLP (`mlp_node`)} × {trainable, frozen after A}. "FT-GNN" means GNN, trainable.
* **Pair type** (the random effect "pair type"): `cross` for the 20 cross-family pairs; for the graded pairs, the graded group: `WS_beta`, `SBM_ratio`, `ER_degree`, `BA_m`, `ER_size`. That gives 6 levels.
* **d(A, B):** `results/stage1/distances.csv` (Amendment 5, item 3), for each of the 5 descriptors. Combined is primary; the other 4 are secondary.

## 2. Spearman ρ (H1 and the g rule)

* **Data:** the 40 pairs. For each pair and condition, AF and AG are averaged over the 5 seeds.
* **ρ:** `scipy.stats.spearmanr` between d and the seed-averaged AF (and AG), for every descriptor × condition.
* **95% CI:** percentile bootstrap over pairs. 10,000 resamples of the 40 pairs with replacement, `numpy.random.default_rng(0)`, the same resample indices for every descriptor and condition. A resample in which ρ is undefined (constant input) is dropped, and the number dropped is reported.
* **p-values:** for AF, one-sided (H1 predicts ρ > 0, `alternative="greater"`). For AG, two-sided.
* **Holm:** across the 5 descriptors, separately for each (outcome, condition).

## 3. Mixed-effects model (H1, H2)

* **Data:** all 800 pair runs (40 pairs × 4 conditions × 5 seeds), not averaged.
* **Model:** `AF ~ dz * gnn * frozen` with crossed random intercepts for seed and pair type. In statsmodels MixedLM this is one constant group, `vc_formula = {"seed": "0 + C(seed)", "ptype": "0 + C(ptype)"}`, `re_formula = "0"`, fitted by REML.
  * dz is d standardized over the 40 pairs: (d − mean) / sd, with ddof = 0.
  * gnn = 1 for GNN, 0 for MLP.
  * frozen = 1 for frozen after A, 0 for trainable.
  * The optimizer is tried in this order: lbfgs, then powell, then nm. The first one that converges is used, and which one is reported.
  * The same model is fitted with AG as the outcome.
* **Standardized slopes:** the slope of AF per 1 SD of d (in units of p), for each condition, as linear combinations of the coefficients:
  * MLP trainable: b_dz;
  * GNN trainable: b_dz + b_dz:gnn;
  * MLP frozen: b_dz + b_dz:frozen;
  * GNN frozen: the sum of all four d-terms.

  Each slope has a Wald 95% CI from the fitted covariance. The slope is also reported divided by the SD of AF over the 800 runs.
* **H2 coefficient:** b_gnn, the GNN − MLP difference in AF at the mean d, for trainable policies (the reference level of frozen).
* **Holm across the 5 descriptors** for:
  * the GNN-trainable slope (one-sided, > 0);
  * b_gnn (one-sided, < 0).

## 4. Verdicts (primary: the combined descriptor)

* **H1** is confirmed if, for GNN trainable with d_combined, the bootstrap CI of ρ(AF, d) lies entirely above 0 **and** the Holm-corrected one-sided Spearman p < 0.05. The mixed-model slope is reported beside it as supporting evidence. Otherwise H1 is not confirmed.
* **H2** is confirmed if b_gnn < 0 with its Wald 95% CI entirely below 0 **and** its Holm-corrected one-sided p < 0.05 (combined descriptor). Otherwise H2 is not confirmed.
* Single descriptors are secondary: they are reported with Holm-corrected p-values and do not change a verdict.

## 5. Gate G2 (Section 5)

* **(a) Experts:** each of the 60 experts (6 regimes × 2 encoders × 5 seeds) must have p ≥ p_greedy − 0.05 on its own regime, both computed on its 100 evaluation graphs. The 50 P4 references are reported in the same way but are not part of the gate.
* **(b) Forgetting:** for each of the 20 cross-family pairs, under FT-GNN:
  * take the per-graph AF (p_graph before − p_graph after), averaged over the 5 seeds;
  * compute its mean over the 100 evaluation graphs of A;
  * compute a 95% percentile bootstrap CI over those graphs (10,000 resamples, `default_rng(0)`, the same rule as the N02 check).

  G2(b) passes if at least one pair has its CI entirely above 0.
* **G2** passes if (a), (b) and the completeness checks already done all pass. If G2(b) fails, the fallback of Section 5 applies, together with Amendments 2 and 3.

## 6. Decision rule 2 (shape of g)

* The input is Section 2's CI of ρ(AF, d_combined) for GNN trainable.
  * If the CI lies entirely above 0: `g: distance`, that is g(d) = clip(d / median(d), 0.25, 4), as implemented in `cgrl/cl/sgbc.py`.
  * Otherwise: `g: one`.
* The script writes `configs/frozen/sgbc_g.yaml`. `load_configs` reads that file and sets `ppo.sgbc.g`. No other Stage 1 quantity is used to configure Stage 2.

## 7. Outputs

`results/stage1/analysis/`:
* `g2.json`;
* `spearman.csv`;
* `mixed_models.json`;
* `verdicts.json`;
* `pair_table.csv` (seed-averaged);
* scatter plots of d_combined against AF and against AG, one panel per encoder × condition.

## Addendum A — 2026-12-18, before the analysis was run on the N03 data

While testing the script on synthetic data, MixedLM reported "converged" for fits whose fixed-effect
covariance had negative or non-finite variances (a variance component at its boundary of 0).
Section 3 is made precise: **a fit counts as converged only if the optimizer reports convergence
and every fixed-effect variance is finite and positive.** Otherwise the next optimizer is tried; if
none qualifies, the model is reported as not converged and its verdict as "not available". No real
Stage 1 number had been computed when this was added.
