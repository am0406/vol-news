# Phase 4 summary: R3 (dictionary), R4 (tf-idf ridge, elastic net), placebo, Q1; plus R10 / R10b

Note (later on 2026-11-24): the text-rung numbers below are from before the masking fix (decisions.md
Section C). The rerun numbers, and both side by side, are in notes/phase6_summary.md.
Q1 as decided by the student after the fix: "tf-idf adds a statistically significant but economically tiny gain over R2 (0.039% of squared error; Clark-West t 4.20). Against 20 within-firm placebos it ranks 1st of 21 on gain but 3rd on the Clark-West t, so the evidence for a timely-news component is weak; much of the signal reflects each firm's usual vocabulary."

Date: 2026-11-24. Same walk_forward and evaluate as R1 / R2; test years 2019-2023, 128,350 firm-weeks.

## Q1: does classic text (R4, tf-idf) add to news volume (R2)?
Barely, and not clearly from the news itself. R4 beats R2 by 0.051% of R2's mean squared error
(R2_OOS 0.3831 vs 0.3828), Clark-West t 4.38 (one-sided p < 0.001). But the placebo, which shuffles
each firm's tf-idf rows among its own news weeks (keeping the firm, breaking the timing), gets nearly
as much: the real gain ranks 2nd of 21 (one placebo of 20 gains more, 0.054%), and its CW t ranks 3rd
(placebo t's run 1.6-5.6, most of them "significant" against R2 alone). So most of what tf-idf adds over
R2 looks like each firm's typical vocabulary acting as a firm effect, not what that week's news says.
By year the gain is positive in 4 of 5 years (2019 +0.137%, 2021 +0.026%, 2022 +0.018%, 2023
+0.230%) and negative in 2020 (-0.116%). The elastic net (robustness) agrees: +0.045%, CW t 4.64.
Placebo distribution (results/p4_placebo_R4*.csv): mean -0.006%, max +0.054%; permutation k used seed
[35137, k]; one permutation run alone reproduced its parallel run bit for bit (forecasts and tuning rows).

## R3 (Loughran-McDonald Negative and Uncertainty shares)
Gain vs R2 -0.100% pooled (CW t -1.66): negative in 2019 and 2020, zero after. The validation curve is
flat (two features): c sits at the bottom edge (1e-6 after widening) in the 2019 and 2020 fits and at
maximum shrinkage in 2021-2023. The dictionary adds no usable signal in the 2021-2023 fits.

## R4 details
Tuning log: c = 10 (2019, 2020, 2023) and 1000 (2021, 2022), never at a grid edge. Elastic net: alpha
1e-4 or 1e-3, l1_ratio 0.1 (0.5 in 2021), one non-converged fit per year (the smallest alpha; logged).
Text blocks (jobs/build_text_blocks.py): tf-idf 362,177 x 30,000, vocabulary and idf from 224,707
firm-weeks of 2010-2018; LM shares on news rows average 1.98% Negative, 0.17% Uncertainty.
Solver: the faster preconditioned CG did not reproduce the current R4 forecasts to 1e-8 (max difference
2.4e-5 in 2019, the current solver's own tolerance), so scikit-learn's sparse_cg was kept.

## R10b and R10 (neural network, Tier 2; rerun with the edge rule after the audit)
R10b (network on R2's features only) beats R2 by 3.52% pooled, positive every year (2.24%-4.93%): the
flexible benchmark finds non-linear signal that R2's OLS misses. R10 (plus embeddings) gains only 1.13%
over R2 (CW t 7.92; 2020 -0.33%) and is worse than R10b (Diebold-Mariano t -3.86): adding the embedding
block to the network hurts out of sample. Text gain R10 vs R10b: negative. Hidden (64, 32) is chosen
every year. The L2 alpha is widened at edges (Section C): R10b picks 1 (top_still) in 2019-2020, 1e-4
(bottom) in 2021, 1e-3 in 2022, 1e-5 (bottom, after widening) in 2023; R10 picks 1 (top_still) in 2019,
2020 and 2023, 0.1 (top) in 2021, 1e-4 (bottom) in 2022. "top_still" means even alpha = 1 was the best:
the validation data want the network heavily shrunk. The first runs (fixed grid, superseded) gave R10b
3.54% and R10 1.28%: the edge rule changed little.

## Checks
Canaries (vol.ipynb section 3): ALL CANARIES PASS (max change 0 at both cutoffs): the lm block and
the tf-idf block fingerprint (added after the audit), the forecasts of R3, R4 and R4en (rebuilt from
scratch on 60 firms, tf-idf vocabulary refit each time) and of R10b / R10 (jobs/nn_canary.py, commit
eb969ca, code unchanged since).
leak_lint 0 blocking; pytest 131 passed, 1 skipped (plus the new audit-fix tests in test_r10 and
test_phase4, all passing).
Leakage auditor, first run: VERDICT: ISSUES FOUND (no look-ahead): the network's L2 grid was never
widened at an edge (Section B), and the lm / tfidf blocks had no block-level canary. Both fixed
(Section C, 2026-11-24; R10 / R10b rerun; block canaries pass).
Leakage auditor, second run: **VERDICT: ISSUES FOUND**: one issue, outside Phase 4's results: R6 and
R8 (no LLM) had already been run (Phase 5, started early while the machine was free) without a forecast
canary. No Phase 4 number depends on them, and none of their numbers is in results/*.csv. Their
canary is the first step of Phase 5, which must audit CLEAN before R6 / R8 are reported.

## For the student
- Q1 reading above: a statistically significant but placebo-matched gain. Worth deciding how to word it.
- R8 (no LLM) stacks R3 + R4 + R6 with each block rescaled to the same average squared column size and
  one c (Section B's "same relative shrinkage" rationale; Section C). The alternative is one c on the
  unrescaled stack, which would shrink tf-idf about 25,000 times harder than the dense blocks.
- The network often wants the largest penalty even after widening (top_still at alpha = 1): a still
  wider grid would be a further design change (not made).
- Elastic-net grid (auditor's note): Section B's Estimation row fixes it (alpha in logspace(-5, 1),
  read as 7 points, one per decade), while "Tuning and refits" says grids are widened at edges. No
  effect so far (R4en never chose an edge alpha). Decide which rule holds for the elastic net.
