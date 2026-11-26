# Overnight summary (Nov 25-26, 2026)

(Earlier summaries: notes/overnight_summary_nov24_night.md, the gate failure at $35.17; and
notes/overnight_summary_nov24_morning.md.)

**Bottom line.**
- **The full LLM run ran and is done.** All 342,958 news firm-weeks were labelled with prompt v2,
  H0, names hidden.
- **The LLM labels add nothing over R2** (Q2: +0.002% of R2's squared error, Clark-West t 0.58,
  p 0.28).
- **R7u was not run.** Your rules: R7 shows no gain, and R7u never runs without you.
- **None of the standard volatility models reaches R1.** These are the TA's HAR and GARCH
  benchmarks.
- **Status:** all canaries pass, the auditor verdict is CLEAN, and nothing is tagged
  results-freeze.

## What passed or failed
- **Prompt v2 pilot** (H0 only, same 1,000 firm-weeks, $0.11). Every gate passed with the cost
  gate at $38 (results/p7_llm_gate.csv):
  - truncated + unparseable 0%;
  - projected cost $37.15;
  - 13 event types, uncertainty 0-4, top identical label 9.6%;
  - probe 42.5% (v1 result, which stands).
- **What v2 changed:**
  - management_change tagged in 16.0% of pilot firm-weeks (v1: 25.2%), routine_other 85% (v1: 75%);
  - v2 vs v1 H0 events micro-F1 0.85;
  - the new spot check (results/private/spot_check_v2.md: 20 weeks outside H001-H100 and outside
    the v1 spot check) still shows 2 of 20 weeks tagging routine insider trades or CEO pay as
    management_change (S01, S05). A residual error, now in the limitations.
- **Full run.**
  - 342,958 firm-weeks, of which 1,000 are reused v2 pilot answers; 341,958 sent in 4 waves.
  - 342,929 answers ok, 28 truncated, 1 refused: 29 flagged with llm_missing = 1.
  - Block: data/blocks/llm_m.parquet (jobs/llm_block.py). Aggregates:
    results/p7_llm_missing_m.csv and p7_llm_label_shares_m.csv.
- **Canaries: ALL PASS in vol.ipynb.** Both cutoffs, every block and forecast, including the new
  ones:
  - the GARCH feature;
  - HAR / GARCH calibrated / R2g / R4g;
  - the R7 block join;
  - R7, R8, R7g;
  - the network canary on R10b / R10 / R10llm (data/interim/nn/canary.txt, commit ea1eeed).
- **Leakage auditor:** VERDICT: CLEAN (phase 7 bundle since e15010e). It also flagged one cell reading a results file written by a job (breaks the fresh-folder rule); fixed by computing that table in the notebook from the block.
- **Tests:** full suite passed (165 passed, 1 skipped: the opt-in live smoke test).

## The LLM results in plain words
| Result | Value |
|---|---|
| Q2, R7 vs R2 | +0.002% of R2's squared error, Clark-West t 0.58 (p 0.28) |
| Q3, R7 vs R4 | Diebold-Mariano t −0.45 |
| R7 placebo rank (21 values) | 15th on gain, 20th on Clark-West t |
| R8 = R3 + R4 + R6 + R7 | +0.011% (t 2.85); R8 without the LLM +0.013% |
| R10llm vs R2 | +1.67% |
| R10llm vs R10 (embeddings only) | DM t 0.90 |
| R10llm vs R10b (no text) | DM t −3.30 |

- **Q2 (does LLM reading add to R2?): no.** Validation chose maximum shrinkage in 3 of 5 test
  years (2020-2022), so R7 equals R2 there. In 2019 and 2023 the gain is about 0. The label
  coefficients are essentially zero (results/p7_r7_coefficients.csv).
- **Q3 (LLM vs tf-idf): no evidence either is better.**
- **Placebo:** shuffling each firm's labels across its own news weeks does better than the real
  timing; the best placebo gains +0.015%, with t 4.30. Like tf-idf, what little signal the labels
  carry is the firm's usual news profile, not timely news.
- **R8:** the labels add nothing to the stacked model.
- **R10llm:** the network with embeddings and labels is no better than with embeddings only, and
  is worse than the network without text, as before.
- **Probe and R7u:** the model names the masked firm in 42.5% of pilot weeks. Since R7 shows no
  gain, look-ahead from pretraining can't be inflating anything, so R7u wasn't needed under the
  pre-set rule.

## TA request: HAR and GARCH (results/p8_*; Section C 2026-11-25)
Same 128,350 test firm-weeks as the main results.

| Rung | R²_OOS | Gain vs R2 | Test |
|---|---|---|---|
| R1 (reference) | 0.383 | | |
| HAR | 0.292 | | DM vs R1: t −3.68 (descriptive: HAR is nested in R1) |
| GARCH(1,1) raw | 0.153 | | DM vs R1: t −9.44 |
| GARCH(1,1) calibrated | 0.240 | | DM vs R1: t −4.51 |
| R2 + GARCH (R2g) | | +0.38% | Clark-West vs R2: t 1.36, p 0.087 |
| R4 on R2 + GARCH (R4g) | | −0.029% vs R2g | Clark-West vs R2g: t 2.28; 2020 −0.23% |
| R7 on R2 + GARCH (R7g) | | −0.066% vs R2g | Clark-West vs R2g: t −1.43 |

- **GARCH calibrated:** slope 0.86-0.93 by year. GARCH targets the log of expected variance, which
  sits above mean log realized volatility.
- **R2 + GARCH:** about ten times tf-idf's gain, but not significant.
- **R4 on R2 + GARCH:** tf-idf's pooled gain disappears on the stronger base.
- **R7g:** its 2020 fit is at the bottom edge of the widened grid (logged).
- **Implementation choices I made** (Section C; please check):
  - zero-mean GARCH, normal errors;
  - median fallback pooled over the previous year's panel firms;
  - 2010 rows have no GARCH forecast (no firm has 500 returns by the end of 2009), so the
    GARCH-based rungs train from 2011.
- **The canary caught a leak in my first GARCH version.** The recursion's starting variance used a
  recent listing's first 75 returns, some dated after W. Fixed, with a test, and logged in
  Section C. Everything was rebuilt after the fix.

## Money
| Item | Cost |
|---|---|
| v1 pilot | $0.25 |
| Smoke test (Nov 24) | $0.0009 |
| v2 pilot | $0.11 |
| Full R7 run | $37.02 |
| **Total (results/logs/llm_cost.csv)** | **$37.38** of the $100 cap |

R7u was not run. No other API call.

## Problems hit and fixed tonight
- **GARCH look-ahead** (above): caught by the canary, fixed, test added.
- **Account limit on batch requests in flight** (about 91k; the config assumed 200k). HTTP 429 now
  makes `waves` wait and collect instead of crashing. Nothing was resent.
- **A quadratic filter in submit** made the second wave hang before any API call. Fixed.
- **Placebo workers raced on a shared scratch file.** R7's first placebo run crashed; each worker
  now has its own file. Rerun cleanly.
- **The ledger now records the prompt version**, so v1 and v2 tokens aren't mixed in projections.

## Waiting for you
1. **The GARCH implementation choices** above. Changing any of them means a rebuild, about
   30 minutes with no API cost.
2. **Hand labels** are still deferred. If you label H001-H100,
   `python jobs/llm_pilot.py report --n-hand 100` computes agreement for the v2 H0 answers from the
   cache, with no API call. The hand-label sheet shows the v2 system prompt if regenerated.
3. **The results-freeze tag**, when you're happy with the write-up. The fresh-folder test is due at
   that milestone.
4. **Paper (9 pages) and slides:**
   - no LLM placeholders remain;
   - R7u reads "not run (R7 shows no gain)";
   - the probe is in the limitations;
   - the HAR/GARCH rows are in the scorecard's lower panel (Corsi 2009, Bollerslev 1986 cited).
