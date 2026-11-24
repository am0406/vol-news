# Phase 3 summary: walk-forward on real data (R0, R1, R2), forecast canary, power check

Date: 2026-11-24. Test years 2019-2023, one OLS fit per year on weeks through Y-3 (no refit).

## Key numbers (results/p3_metrics.csv, metrics.csv; 128,350 test firm-weeks over 260 weeks)
| period | R2_OOS R1 | R2_OOS R2 | gain R2 vs R1 |
|---|---|---|---|
| pooled | 0.3829 | 0.3828 | -0.0003 |
| 2019 | 0.1921 | 0.1883 | -0.0048 |
| 2020 | 0.6049 | 0.6058 | 0.0025 |
| 2021 | 0.1605 | 0.1584 | -0.0024 |
| 2022 | 0.4007 | 0.4025 | 0.0031 |
| 2023 | 0.1716 | 0.1714 | -0.0003 |
- R1 beats R0 widely every year. R2 (R1 + news_rel + no_news) adds nothing out of sample on balance:
  -0.03% pooled, its sign changes from year to year. Reported only; no test was pre-specified for R2 vs R1.
  The text rungs are judged against R2, so this is the baseline they must beat.
- Coverage (p3_coverage.csv): 128,893 test-year panel rows, 128,350 with a forecast; 543 lack rv_y
  (fewer than 200 trading days of history), a handful lack rv_w / rv_m / turnover. Dropped, never filled.
- Coefficients (p3_coefficients.csv): stable across the five fits; earn_next about +0.47 to +0.51,
  log_vix +0.33 to +0.37, rv_w / rv_m / rv_y about 0.18 / 0.27 / 0.28. Worth a look: in the 2023
  fit (train through 2020) ret_w_neg turns from about +1.0 to -0.42 and ret_w from about -1.9 to -1.1.

## Sanity checks (p3_sanity.csv): all PASS
- R1 vs R0: pooled R2_OOS 0.3829, lowest year 0.1605 (rule used: pooled >= 0.10 and > 0 every year).
- In-sample vs out-of-sample R2 (each vs its own sample's mean; p3_in_vs_out.csv): pooled 0.3995 vs
  0.3476 for R1 (0.3998 vs 0.3474 for R2). One year is above: 2020 (out-of-sample 0.4495 vs 0.3998),
  when the spread of volatility exploded and past volatility and VIX explain more of it; 2020's
  out-of-sample MSE (0.2852) is the highest of the five years, so the forecasts were not too good, the
  year was more predictable in relative terms. Against the train mean of y, 2020 and 2022 are above
  (level shifts), which is why the check uses each sample's own mean, judged pooled.
- corr(y, rv_w) 0.4932 (years 0.3015-0.6433); mean y higher in earnings weeks every year (by >= 0.2471).

## Look-ahead tests (vol.ipynb section 3): ALL CANARIES PASS
Forecast canary on R0, R1 and R2 (panel rebuilt from scratch, 60 firms): 2,471 rows dated <= 2020-06-01
and 5,710 <= 2022-03-07, max change 0. A leaky negative control (R2 plus 0.1 x week W's y) fails in
the tests. Earlier canaries unchanged (panel, R7 / R7u documents, embeddings, block join).
Tuning log: 10 rows (R1, R2 x 5 years), train and validation dates in order, no c (OLS rungs).

## Power check (diagnostic, decisions.md Section C; p3_power*.csv)
Calibration on R2's 2017-2018 validation errors (fit through 2016; no test-year outcome): weekly
common part sd 0.197, AR(1) -0.01; firm part sd 0.455, AR(1) -0.07; mean 0.096. Layout: the 128,350
evaluation firm-weeks (579 firms, 260 weeks, news share 0.902). 500 simulations per point.
- Size (pure-noise forecast): rejection rate 0.052 at the 5% level.
- Smallest gain vs R2 detected 80% of the time (one-sided, 5%):
  | signal | oracle forecast | noisy forecast |
  |---|---|---|
  | independent across firms and weeks | 0.0052% | 0.0050% |
  | persistent (phi_s 0.5) | 0.0047% | 0.0051% |
  | a quarter common within the week (rho_s 0.25) | 0.1050% | 0.0577% |
  So the test can see very small gains if the text signal is firm-specific; if part of it moves with the
  whole market in a week, the threshold rises about 10-20 times, to roughly 0.06%-0.1% of R2's MSE.
  Scale check (no choice depends on it): the calibration errors' sd (0.496) is close to R2's
  test-year error (MSE 0.2273, sd 0.477), so the noise level is not understated. What the thresholds
  do depend on is how much of a real text signal is common to all firms in a week, which is unknown.

## Checks
leak_lint 0 blocking; pytest 114 passed, 1 skipped (live LLM test: no key); audit_prep no mechanical
findings. Leakage auditor: **VERDICT: CLEAN** (no issues). Its notes: every Phase 3 number traces to a
results file (audit_prep: 0 of 64 untraced); the text-rung half of walk_forward (scaler, penalty grid,
edge rule) and of the forecast canary has not run on real data yet, so it is checked when R3-R7 first
run; Compustat-only announcements dated on a weekend could never set earn_next (only earn_last), but
none exists in the sample (175 Compustat-only announcements in 2010-2023, 0 on a weekend).
Fresh-folder test: not a milestone for this phase (next: the results freeze). vol.ipynb runs in about
8 minutes (the embedding canaries account for most of it).

## For the student
- The ret_w / ret_w_neg sign change in the 2023 fit (COVID weeks enter the training window).
- The in-sample vs out-of-sample reading for 2020 above.
- Phase 2b part 2 still waits for the key, the spend limit and your 100 hand labels (deadline Nov 28).
