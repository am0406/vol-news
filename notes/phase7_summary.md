# Phase 7 summary: LLM labels (R7, R8, R10llm) and the TA's volatility benchmarks

Details and every number with its file: notes/overnight_summary.md. Decisions: decisions.md Section C
(2026-11-24 and 2026-11-25 entries).

## What was done
- **Prompt v2 and its pilot.** v2 adds two clarifications to the system prompt: insider trades
  and routine filings are routine_other; 8-K alerts are classified by their stated subject. The
  pilot reran H0 only, on the same 1,000 firm-weeks.
- **Gates.** All six pass, with the cost gate at $38.
- **Full R7 run.** H0, names hidden, 342,958 firm-weeks; labels in data/blocks/llm_m.parquet.
- **Rungs fit:** R7, R8 (R3 + R4 + R6 + R7) and R10llm (network + embeddings + labels), plus the
  20-permutation R7 placebo. R7, R8 and R7 shock weeks were added to the subsamples. R7u was not
  run: R7 shows no gain.
- **TA request:** HAR, GARCH(1,1) raw and calibrated, R2 + GARCH, R4 and R7 on that base
  (results/p8_*).

## Key numbers (results/metrics.csv, significance.csv, p7_*, p8_*)
- **Q2, R7 vs R2:** gain +0.002%, Clark-West t 0.58. Q3, R7 vs R4: Diebold-Mariano t -0.45.
- **R7 placebo rank:** 15 of 21 on gain, 20 of 21 on t.
- **R8:** +0.011% (t 2.85).
- **R10llm:** +1.67% over R2; DM t 0.90 vs R10 and -3.30 vs R10b.
- **R2_OOS:** HAR 0.292, GARCH raw 0.153, GARCH calibrated 0.240; R1 0.383.
- **R2 + GARCH:** +0.38% over R2 (t 1.36). R4 on that base: -0.029% vs R2 + GARCH.
- **LLM spend:** $37.38 in total, $37.02 for the full run (sums of cost_usd in the job ledger
  results/logs/llm_cost.csv. Not in results/*.csv, so audit_prep lists these two as untraced.)

## Checks
- Lint: 0 blocking. Canary: ALL CANARIES PASS (vol.ipynb section 3; network canary at ea1eeed).
  Tests pass.
- Auditor: VERDICT: CLEAN
- Fresh-folder test (results freeze, 2026-11-26): vol.ipynb from commit c493546 in .fresh/20261126-102749
  (vol.ipynb, src/, checks/ and a link to data/): 106 cells, 0 errors, ALL CANARIES PASS, 33 minutes. All 54
  results/*.csv files the notebook writes are identical to the committed ones. tuning_log.csv holds only the
  notebook's own 25 rows (R1, R2, HAR, GARCHcal, R2g), identical to those rows in the committed log; the other rows
  come from the jobs.
- The canary caught one leak in the first GARCH version (the recursion's starting variance for
  recent listings). It was fixed before any result was reported.

## Open questions for the student
- Settled 2026-11-26 (Section C): the GARCH choices are kept and stated in the paper's methods; results frozen
  (tag results-freeze).
- Hand labels remain optional. If they arrive, they are a post-freeze validation addendum
  (`report --n-hand N`, no API call) that changes no forecast or result.
