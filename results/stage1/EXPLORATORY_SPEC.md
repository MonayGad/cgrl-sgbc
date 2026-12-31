# Stage 1 exploratory analysis (not pre-registered)

**Written and committed on 2026-12-18, after the confirmatory Phase 6 analysis and before any of the
numbers below were computed.** This analysis is **exploratory**. It was prompted by the Phase 6
results: H1 not confirmed, and forgetting that looked concentrated on some target regimes and
asymmetric between directions.

**Rules for using it:**
* It confirms no hypothesis.
* It changes nothing in Stage 2. Decision rule 2 (g) is final, and PREREGISTRATION.md Section 4 states that no other Stage 1 quantity configures Stage 2.
* The report labels every number from it "exploratory".

The code is `cgrl/stage1/exploratory.py`. Its input is the same as Phase 6: the 800 pair runs, seed-averaged to 40 pairs × 4 conditions.

## E1. Does the need to adapt predict forgetting better than structural distance?

* **Predictors** (per pair and condition, averaged over the 5 seeds):
  * **AG** = p_B zero-shot (the A policy on B before any training on B);
  * **adaptation gain** = p_B final − p_B zero-shot: how much the policy had to change to master B.
* **Statistic:** Spearman ρ between AF and each predictor, for each of the 4 conditions (40 pairs).
* **CI:** 95% percentile bootstrap over pairs, 10,000 resamples, `default_rng(0)`, two-sided p. These are the same settings as Phase 6.
* **Comparison with the structural distance:** ρ(AF, adaptation gain) − ρ(AF, d_combined), with a paired bootstrap CI (the same resamples for both).

## E2. Is forgetting driven by the source, the target or the direction?

* **Data:** the 20 cross-family pairs, seed-averaged, for each of the 4 conditions.
* **Share of variance:** of AF explained by the target B and by the source A, each as a one-way η². Each gets a permutation p-value: 10,000 permutations of the B (or A) labels across the 20 pairs, `default_rng(0)`.
* **Direction:** the 10 unordered pairs {A, B}.
  * The Spearman ρ between AF(A→B) and AF(B→A). This is positive if forgetting were symmetric.
  * The mean of |AF(A→B) − AF(B→A)|.
  * Because d_combined is nearly symmetric (d(A, B) ≈ d(B, A)), any asymmetry in AF cannot come from d. The maximum relative asymmetry of d over the 10 pairs is reported to show this.
* **Per-target table:** the mean AF of FT-GNN by target regime B, with a bootstrap CI over the 4 sources × 5 seeds (20 runs, 10,000 resamples, `default_rng(0)`).

## Outputs

`results/stage1/exploratory/`:
* `e1_predictors.csv`;
* `e2_source_target.json`;
* `e2_by_target.csv`;
* `scatter_adaptation_vs_AF.png`.
