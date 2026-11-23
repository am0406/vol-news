# Pre-data summary: the Phase 3 harness, built and tested on synthetic data

Date: 2026-11-23. No WRDS data exists yet; nothing here read or fit real data.

## What exists
| File | What it does |
|---|---|
| `src/vn/config.py` | Every setting in one `SPEC` dict, copied from decisions.md Section B. **PROPOSED, not frozen**; the design freeze edits only this file. |
| `src/vn/synth.py` | `make_synthetic(seed, spec, signal_block=...)`: 100 firms (20 enter late, 14 leave early), 730 Mondays 2010-01-04..2023-12-25, 66,718 firm-weeks; features (R1 + R2 columns), target y, and three blocks: tfidf (150 sparse, L2-normalized), emb (32 dense), llm_m (8 labels in -2..2). In news weeks y gets beta*s with s independent of every R2 feature; only `signal_block` holds a noisy copy of s. `synth_panel` / `synth_blocks` stand in for build_panel / build_block. |
| `src/vn/walk.py` | `walk_forward(rung, panel, blocks, scheme, log_path, label=None)`. For test year Y: OLS on the base columns over years <= Y-3; ridge (no intercept) on the text block fit to the OLS residuals; c chosen by validation MSE on Y-2..Y-1; forecast Y with the train fit, no refit. Writes the tuning log to `log_path` in the CLAUDE.md format: one row per rung and test year with rung, test_year, train_first, train_last, val_first, val_last (ISO dates of the rows used), c, alpha, at_grid_edge (`no`, `top`, `bottom`, `bottom_still`; `n/a` for OLS rungs), max_shrinkage (True/False). Returns forecasts (`yhat_base`, `yhat_text`, `yhat`) and per-year fits. |
| `src/vn/evaluate.py` | R0, R2_OOS, gain vs R2 (pooled and by year) on one common sample; `weekly_losses.csv`; Clark-West vs R2 (one-sided) and Diebold-Mariano (two-sided), Newey-West with floor(4(T/100)^(2/9)) = 4 lags at T = 260. |
| `src/vn/placebo.py` | `permute_block`: within firm, among news weeks, separately in 2010-2018 and 2019-2023; no-news rows stay 0. |
| `src/vn/subsample.py` | `firm_subsample`: the fixed 60-firm canary subsample (seed 35137). |
| `tests/test_harness.py` | 14 pytest tests (below). `conftest.py` adds the paths and the pandas 3 guard. |
| `checks/audit_prep.py` | Tuning-log check now compares ISO dates (`train_last < val_first`, `val_last < "<test_year>-01-01"`) and lists max_shrinkage=True rows separately from other grid-edge rows (changed at the student's request; adapted to the one-row-per-rung-year log columns in CLAUDE.md). |

Two design rows were added to decisions.md Section B as **PROPOSED** (confirm at the freeze):
"Text-block scaling and no-news rows" and "Ridge penalty grid" (alpha = c * mean(diag(X'X)),
c in logspace(-4, 4, 9), one widening per edge; z of Lecture 2 = c * mean(diag(X'X)) / T). The
Estimation row now points to them instead of the old logspace(-3, 6) alpha grid.

## Test results (`.venv/bin/python -m pytest tests/ -v -s`): 14 passed
Full output, the source of every number below: `notes/predata_test_output.txt`.
Thresholds were fixed before the first run: planted CW t > 4 and gain > 0; noise |gain| < 0.005
and CW t < 2.33; a placebo keeps < 20% of the real gain and has CW t < 2.33.

| Planted in | R4 tfidf gain / CW t | R6 emb gain / CW t | R7 llm_m gain / CW t |
|---|---|---|---|
| tfidf | **+0.0966 / 40.86** | -0.0001 / -1.26 | -0.0001 / -1.08 |
| emb | +0.0000 / 0.76 | **+0.0553 / 31.41** | -0.0001 / -1.08 |
| llm_m | +0.0000 / 0.76 | -0.0001 / -1.26 | **+0.0469 / 33.00** |

- Benchmark never penalized: inside R4, R6 and R7 the OLS coefficients equal an independent
  scikit-learn `LinearRegression` on the same train rows each year, and `yhat_base` equals R2's
  forecast exactly.
- No-news weeks: every text rung's forecast equals R2's exactly on the 3,855 no-news test rows.
- Tuning log: one row per rung and test year (25 rows); every row has train_last < val_first <=
  val_last < Jan 1 of the test year, train ends in Y-3, validation spans Y-2..Y-1.
- Grid edges: a noise block on a narrow grid (1e-4..1e-2) is widened once to 1e0, stays at the top
  and is logged at_grid_edge = top, max_shrinkage = True; the planted block on a heavy-shrinkage grid
  (1e3..1e5) is widened down to 1e1 and flagged (bottom / bottom_still).
- Canary on the forecasts (yhat of R0, R1, R2, R4, R6, R7), 60 firms, cutoffs 2020-06-01 and 2022-03-07; target timing ('week_start','ge',0), features
  and blocks ('week_start','gt',0)): **PASS** at both, max change = 0 over 29,501 and 34,657 rows.
  Negative control: with this week's y copied into rv_w, the canary **FAILS** at both cutoffs
  (max change 30.5 and 26.9).
- Placebo (3 permutations of the planted emb block; the study uses 20): gains -0.0000, -0.0000,
  -0.0001 against the real +0.0553; CW t -1.65, 0.49, -0.88.
- R0 matches a brute-force hand computation (with a missing week and a late-entering firm);
  Newey-West t matches statsmodels HAC (no small-sample correction) to 1e-10; DM rebuilt from
  firm-level losses equals DM from the weekly aggregates.
- Sanity on synthetic data: R1 R2_OOS 0.560 vs R0; corr(y, rv_w) 0.674; mean y -3.631 in earnings
  weeks vs -3.927 otherwise; in-sample R2 above out-of-sample every year.

Other checks: `leak_lint` 0 blocking (4 "check" items, all `list.append`); `checks/selftest.py`
ALL CHECKS PASSED after the audit_prep change; `audit_prep` mechanical findings: none left (a nested
helper in `choose_c` that read enclosing variables was flattened into `validation_path`).
Leakage auditor, first run: "VERDICT: ISSUES FOUND (one reproducibility defect; no look-ahead leak
found in the changed units)". The defect: `evaluate` wrote `weekly_losses.csv` without `prefix`, so a
placebo call would overwrite the main run's file. Fixed (`{prefix}weekly_losses.csv`; main run keeps
prefix ''), and the placebo test now uses `prefix='placebo_'` and asserts it evaluates the same
23,903 firm-weeks as the real run.
Leakage auditor, second run (after the fix): "VERDICT: CLEAN".
After the second run, the design chat's commit 80238df (pulled before pushing) set the tuning-log
columns in CLAUDE.md to one row per rung-year with c, alpha, at_grid_edge, max_shrinkage; walk.py,
audit_prep.py and the tests were switched from the earlier param/value rows to that format.
Leakage auditor, third run (after the log change): "VERDICT: CLEAN". Its "needs check" notes:
the canary's build_fn returns the forecast columns only (yhat of R0, R1, R2, R4, R6, R7; never y);
the "tuning log columns differ from CLAUDE.md" note refers to the old wording, and CLAUDE.md
(80238df) now specifies exactly these columns; on real data, confirm the 60 canary firms are panel
firms, not news-only permnos.

## What Phase 3 still needs on real data
1. `build_panel` (prices, VIX, earnings, news counts -> R1/R2 features and y) and `build_block`, run
   through the same `walk_forward` and `evaluate`.
2. vol.ipynb (sections 0-5) and the real canary in section 3 on the panel features and the R2
   forecasts, 60-firm subsample, both cutoffs.
3. R0, R1, R2 on real data and the CLAUDE.md sanity checks; results/tuning_log.csv,
   weekly_losses.csv and p3_*.csv (pass `prefix='p3_'` to `evaluate`).
4. R8 (several blocks at once) and the R4 elastic net are not implemented yet (Phases 4-5).
5. `write_tuning_log` replaces only the rung being rerun, so a rung dropped from the run would keep
   stale rows: the final full run should start from a deleted results/tuning_log.csv (auditor note).

## What the student should check
- The two new PROPOSED rows in decisions.md (scaling; c grid and edge rule) before the freeze.
- The synthetic effect is large on purpose (gains of 5-10%) so the tests are about correctness, not
  power. Real text gains will be far smaller.
- On synthetic data the planted dense block often chooses the bottom of the grid (R6 hit
  `bottom_still` at c = 1e-6 in 2020 and 2023 in a scratch run of the default grid; rerun
  `walk_forward('R6', ...)` with verbose=True on `make_synthetic(35137, SPEC)` to see it): with ~30,000 train rows and 32
  columns, a strong signal needs almost no shrinkage. On real data a `bottom_still` flag on a small
  dense block (R3, R7) means ridge is close to OLS, not necessarily a bug; the rule stops at one
  widening as decided.
- Signature change: `make_synthetic(seed, spec)` takes the spec because pipeline code may not read
  config globals, and dates live only in config.py.
