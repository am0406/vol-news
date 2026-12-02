# Exploratory: the results without 2020, and without 2020 and 2021

**Post hoc, after the results freeze.** The student chose this check after seeing every result, including that
the text rungs did worst in 2020. It is exploratory, not a headline result, and logged in notes/decisions.md
Section C (2026-12-02). No model was refit: everything comes from the saved test-period forecasts.

**Full notebook run deferred.** The student stopped the full `vol.ipynb` run for this task. The numbers here were
computed directly from `results/weekly_losses.csv` (the weekly aggregates that `evaluate` wrote from the saved
test-period forecasts). The code behind them (`vn.report.years_table`, config `EXCLUDING_COVID`, `vol.ipynb`
section 7.8) is still in the working tree and not yet committed. The notebook's saved outputs therefore do not
show this table yet.

## What was computed
Two sets of test years, every rung, on the saved forecasts:
- **(a) excluding 2020** (2019, 2021, 2022, 2023): the pre-specified subsample. Its numbers in
  `results/p6_subsamples.csv` are reused: recomputing them gives the same n, R2_OOS, gain and Clark-West t (largest
  difference 5e-14). R4-EN and R10 (codes R4en, R10llm) were not in that table and are added here.
- **(b) excluding 2020 and 2021** (2019, 2022, 2023): new.

Per rung and set: n, R2_OOS vs R0 and gain vs R2. The tests are the full period's: Clark-West t vs R2 (one-sided)
for the text rungs, and for the networks Diebold-Mariano t vs R2 (two-sided) plus, for the networks with text,
Diebold-Mariano t vs the network without text (R8). Newey-West lags: 4 in both sets. A sanity check: run on all five
test years, the same code gives back the frozen Clark-West and Diebold-Mariano t values and gains exactly.

File: `results/p9_excluding_covid.csv`, one row per rung x set, with the internal code (`rung`) and the display
label (`label`, as in the paper: code R6 is shown as R5, and so on).

## Results (gain vs R2, test statistic in parentheses)

| Rung (code) | All 5 test years | Excluding 2020 | Excluding 2020 and 2021 |
|---|---|---|---|
| R1 (R1) | +0.031% | +0.123% | +0.082% |
| R3 (R3) | -0.098% (CW -1.64) | -0.015% (CW +0.04) | -0.020% (CW +0.04) |
| R4 (R4) | +0.039% (CW +4.20) | +0.097% (CW +4.13) | +0.122% (CW +4.31) |
| R4-EN (R4en) | +0.042% (CW +4.51) | +0.095% (CW +4.68) | +0.111% (CW +4.89) |
| R5 (R6) | +0.017% (CW +1.04) | +0.023% (CW +1.04) | +0.030% (CW +1.05) |
| R6 (R7) | +0.002% (CW +0.58) | +0.002% (CW +0.58) | +0.003% (CW +0.58) |
| R7 (no LLM) (R8noLLM) | +0.013% (CW +2.90) | +0.075% (CW +2.98) | +0.090% (CW +2.92) |
| R7 (R8) | +0.011% (CW +2.85) | +0.076% (CW +2.91) | +0.092% (CW +2.85) |
| R8 (R10b) | +3.52% (DM vs R2 +4.67) | +3.05% (DM vs R2 +4.73) | +3.15% (DM vs R2 +4.47) |
| R9 (R10) | +1.35% (DM vs R2 +1.60; vs R8 -3.55) | +1.88% (DM vs R2 +3.21; vs R8 -2.11) | +2.71% (DM vs R2 +4.45; vs R8 -0.82) |
| R10 (R10llm) | +1.67% (DM vs R2 +2.24; vs R8 -3.30) | +2.40% (DM vs R2 +4.28; vs R8 -1.48) | +3.01% (DM vs R2 +5.20; vs R8 -0.32) |

| | All 5 test years | Excluding 2020 | Excluding 2020 and 2021 |
|---|---|---|---|
| n (firm-weeks) | 128,350 | 102,684 | 76,980 |
| weeks | 260 | 208 | 156 |
| R2's R2_OOS vs R0 | 0.383 | 0.239 | 0.263 |

R1's gain is R1 vs R2, so a positive number means adding news volume made the forecast slightly worse. The
all-years column is the frozen result. Its DM-vs-R2 numbers for R9 and R10 were not reported before; they come from
the same code.

## In plain words
- **The benchmark looks weaker without 2020.** R2 removes 38% of R0's squared error over all five years but about
  24-26% without the COVID years. R0 (each firm's own average) badly misses the 2020 spike, while past volatility
  tracks it (R2's R2_OOS is 0.61 in 2020 alone). This changes the scale of R2_OOS, not the comparisons with R2.
- **Classic text gains more in size, but not in strength.** tf-idf's gain over R2 goes from 0.039% to 0.097% (no 2020)
  and 0.122% (no 2020 or 2021). Its Clark-West t barely moves (4.20, 4.13, 4.31). The gain is still about a tenth of
  a percent of R2's squared error. The stacked text model (R7) behaves the same way. 2020 is where text hurt most,
  so dropping it helps text by construction.
- **Embeddings and LLM labels still add nothing reliable.** R5 stays at about +0.02-0.03% (t about 1.0), R6 (LLM)
  at about +0.002% (t 0.58), and the dictionary (R3) at about zero.
- **The network without text still leads.** R8 gains about 3.1% in both sets (3.5% over all five years).
- **The cost of adding text to the network is concentrated in 2020-2021.** R9 vs R8: Diebold-Mariano t of -3.55 over
  all years, -2.11 without 2020 (p 0.035), and -0.82 without 2020 and 2021 (p 0.41). R10 vs R8: -3.30, -1.48, -0.32.
  Without the COVID years, text no longer makes the network significantly worse, but it still doesn't make it better.

## Caveats
- Post hoc: the years were dropped after seeing them, so this is no evidence on its own. It only says where the
  pooled numbers come from.
- No placebo and no power check for these sets. Whether tf-idf's larger gain beats shuffled text here is unknown.
- R3's Clark-West t is the same (0.04) in both sets because R3 is at maximum shrinkage in the 2021-2023 fits
  (c = 1e6 in results/tuning_log.csv). It is almost equal to R2 in 2021, so dropping 2021 barely changes its t.
- Q3 (R6 vs R4, Diebold-Mariano) was not part of this request and is not in the file.
