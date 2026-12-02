# Phase 5 summary (without the LLM): R6 (embeddings), R8 (no LLM), MiniLM cutoff check

> **Superseded numbers.** The figures below are from before the masking fix (decisions.md Section C, 2026-11-24).
> After the fix: R6 +0.017% (Clark-West t 1.04), R8 (no LLM) +0.013% (t 2.90). Final numbers: results/*.csv and the paper.

Date: 2026-11-24. No LLM run was started: R7 / R7u wait for the API key, the Console spend limit and the
student's hand labels (deadline Sat Nov 28; otherwise the frozen API-fallback rule applies).

## Results (results/p4_text_metrics.csv now includes R6 and R8; p5_minilm_cutoff.csv)
- R6 (all-MiniLM-L6-v2 sentence embeddings, mean over the week's masked headlines, residual ridge on
  R2): gain vs R2 +0.020% pooled, Clark-West t 1.15 (p 0.12): not significant. The validation data chose
  maximum shrinkage in the 2019-2022 fits (c = 1e6 after widening: R6 = R2 in those years), and c = 1 in
  the 2023 fit, which gives +0.099% in 2023.
- R8 (no LLM) = R3 + R4 + R6 stacked (each block rescaled to the same average squared column size on the
  train rows, one c; Section C): +0.018% pooled, CW t 3.00 (p 0.001); c = 1000 or 10, never at an edge.
  Less than R4 alone (+0.051%): stacking the dictionary and the embeddings onto tf-idf adds nothing.
- MiniLM cutoff check (the model was trained around 2021; a diagnostic chosen before R6 was run,
  Section C): R6's gain is 0.000% (CW t -0.08) in 2019-2021 and +0.054% (CW t 1.18) in 2022-2023. The
  check cannot inform this time: R6 equals R2 in the 2019-2022 fits (maximum shrinkage), so the
  2019-2021 gain is zero by construction, whatever the model memorized.

## Checks
Canary on the R6 and R8 (no LLM) forecasts (vol.ipynb 3.5, 60 firms, from scratch, emb block rows
after the cutoff scrambled): PASS at both cutoffs (2,471 and 5,710 rows, max change 0); ALL CANARIES
PASS. leak_lint 0 blocking; pytest (test_phase5 covers R8 stacking,
its canary, and the report helpers) passes. Leakage auditor, first run: VERDICT: ISSUES FOUND (no forecast leak): the network-canary check
compared two commits instead of the working tree (fixed; network canary rerun on 8562c33, "code
unchanged since that commit: True"), and the MiniLM split lacked a Section C entry and was over-read in
this summary (logged; reworded). Second run: **VERDICT: CLEAN**.

## For the student
- R8's block rescaling (Section C, 2026-11-24) is my implementation choice where Section B is silent;
  the alternative (one c on the unrescaled stack) would let the dense blocks dominate.
- The LLM version of R8 (R3 + R4 + R6 + R7) runs only if the full LLM runs happen; otherwise R8 = R3 +
  R4 + R6 per the frozen API-fallback rule, i.e. this R8 (no LLM).
