# Phase 4 summary: R3 (dictionary), R4 (tf-idf ridge, elastic net), placebo, Q1; plus R10 / R10b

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

## R10b and R10 (neural network, Tier 2)
R10b (network on R2's features only) beats R2 by 3.54% pooled, positive every year (2.2%-5.8%): the
flexible benchmark finds non-linear signal R2's OLS misses. R10 (plus embeddings) gains only 1.28% over
R2 (CW t 9.37) and is worse than R10b (Diebold-Mariano t -3.51): adding the embedding block to the
network hurts out of sample (in-sample R2 0.52-0.56 vs 0.44-0.49 for R10b: overfitting). Text gain
R10 vs R10b: negative. Networks: hidden (64, 32) chosen every year; L2 alpha at a grid edge in 9 of 10
rung-years (6 at the top, 1e-2; 3 at the bottom, 1e-4), logged.

## Checks
Canaries (vol.ipynb section 3): forecasts of R3, R4, R4en (rebuilt from scratch on 60 firms, tf-idf
vocabulary refit each time) and of R10b / R10 (jobs/nn_canary.py, commit 7c51ec8): CANARY_RESULT.
leak_lint 0 blocking; pytest 131 passed, 1 skipped. Leakage auditor: VERDICT_PLACEHOLDER

## For the student
- Q1 reading above: a statistically significant but placebo-matched gain. Worth deciding how to word it.
- R8 (no LLM) stacks R3 + R4 + R6 with each block rescaled to the same average squared column size and
  one c (Section B's "same relative shrinkage" rationale; Section C). The alternative is one c on the
  unrescaled stack, which would shrink tf-idf about 25,000 times harder than the dense blocks.
- R10's L2 penalty often sits at the top of its grid (1e-2); a wider grid is a design change (not made).
