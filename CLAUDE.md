# BUSN 35137 final project: can financial news improve short-horizon stock volatility forecasts?

## Scope and context
- Builder: Aabir. Group reviewers: Alan Rodal, Jashith Sachdeva, Julien L'Her (they read the repo; they
  do not build). Paper due Thu Dec 3 2026 (HW4 is due the same day). In-class presentation: ______.
- Question: does what recent news says about a company predict its stock volatility next week, beyond
  a strong benchmark (past volatility, size, industry, VIX, earnings timing) and beyond how much news
  there is? The proposal is reference/ML_Project_Proposal_v3.docx. AI use is encouraged in this course.
- Lecture slides are in reference/ (Lecture 2: Gu-Kelly-Xiu train/validate/test; Lecture 5: text
  methods). When a method has a lecture version, implement the lecture's version and say where
  library defaults differ (e.g. scikit-learn's Ridge penalty scaling).
- Design decisions are made by the STUDENT in the Claude.ai design chat and recorded in
  notes/decisions.md. Never change one without asking: propose the change and say why.
- The student must defend every line. Simple, readable, commented code; print shapes; functions of
  about 30 lines; one step per notebook cell.

## Environment
- Never read, print, copy or echo ~/.pgpass or .env. Code loads them itself (the WRDS driver reads
  ~/.pgpass, python-dotenv reads .env).
- Python 3.12 in .venv, created with uv. Not 3.13: the wrds package supports Python 3.8-3.12.
  Exact versions are in requirements.lock (written in Phase 0). No new package without asking.
- requirements.txt pins wrds>=3.5 and numpy<2.5: older wrds needs SQLAlchemy < 2, which pandas 3
  rejects, and numpy 2.5 floods pandas 2.2 with deprecation warnings.
- Seed 35137 everywhere (numpy, scikit-learn, samples, placebo draws).
- pandas 3 traps: no df.append (pd.concat), no fillna(method=) (.ffill()), no iteritems (.items()),
  no normalize= in linear models (StandardScaler in a Pipeline), never inplace=True.
- The wrds package pins pandas to 2.2.x, so the venv runs pandas 2.2 with copy-on-write switched on
  (pandas 3 behaviour). The notebook setup cell and every job start with
  `pd.options.mode.copy_on_write = True` and then, AFTER any warnings filter,
  `warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)`.
- Secrets: ANTHROPIC_API_KEY in .env (python-dotenv); the WRDS password in ~/.pgpass. Never in code.
- Heavy one-time work (data build, embeddings, LLM batches) lives in jobs/: resumable, logs to
  results/logs/, caches outputs under data/.

## Data (licensed: never commit, never push, never paste into notes)
- WRDS extracts (CRSP, RavenPack, IBES) go to data/raw/ under the names in notes/data_checklist.md.
  jobs/build_data.py turns them into data/clean/*.parquet. VIX comes from FRED (VIXCLS).
- Firm-level data (returns, headlines, firm-week features or forecasts) never goes to GitHub or into
  notes. results/*.csv holds aggregates only (by year, rung, subsample, or weekly cross-sectional
  averages). Headline examples go to results/private/ (git-ignored).

## Architecture (mandatory)
data dict -> build_panel(data, spec) -> build_block(name, data, panel, spec) ->
walk_forward(rung, panel, blocks, scheme) -> forecast table indexed (week_start, permno) ->
evaluate(forecasts, panel) -> metrics.
- Pipeline functions live in src/vn/ and are PURE: they take their inputs as arguments and never read
  globals. vol.ipynb runs them top to bottom. Every rung goes through the SAME walk_forward and evaluate.
- Data-dict frames and timing columns: prices (date), vix (date), news (ts, New York time),
  earn (date, scheduled), weekly blocks llm_m, llm_u, emb (week_start). Static frames: info, members.
  Every non-static frame keeps its timing column as a column, never as the index.
- The row dated W (a Monday) holds what is used to forecast week W: everything known before Monday
  00:00 New York time.
- Sample dates and test years are defined once, in src/vn/config.py, copied from decisions.md.

## NON-NEGOTIABLE: no look-ahead
- Prices and VIX: trading days strictly before W. News: timestamps in [W - 7 days, W), New York time.
- Target y: log realized volatility over the trading days of W only. It never enters a feature.
- Earnings dates are treated as scheduled: known through the end of week W (disclosed). Nothing
  further ahead enters a feature.
- Text fitting: tf-idf vocabulary/IDF, CountVectorizer and LDA are fit on 2010-2018 news weeks only.
  Scalers are fit inside each fit window. Embeddings and LLM labels are per-document transforms.
- Tuning: for test year Y, fit on weeks through Y-3, choose hyper-parameters by validation MSE on
  Y-2..Y-1, forecast Y with the training fit (no refit; Gu-Kelly-Xiu convention). Never KFold,
  train_test_split, shuffled CV, RidgeCV/LassoCV built-in CV, or selection on test results.
  walk_forward writes results/tuning_log.csv: rung, test_year, train_first, train_last, val_first,
  val_last (ISO dates of the rows actually used), c, alpha, at_grid_edge, max_shrinkage, extra
  (elastic net l1_ratio, network architecture and passes; empty otherwise). The grid
  and the edge rule are in decisions.md Section B.
- Residual approach: OLS on the R2 features first; the penalized text model fits its residuals; the
  benchmark is never penalized. Forecast = R2 forecast + text forecast.
- Universe: point-in-time S&P 500 membership at W; one permno per permco (largest market cap on the
  last trading day before W). No filter that uses later information.
- Missing values: ffill or drop only. No bfill, interpolation or full-sample fills.
- Masking: the focal firm's names and tickers become [FIRM] in every text a model or LLM sees (the
  R7u diagnostic is the only exception). No dates inside LLM prompt text.
- Metrics: R2_OOS = 1 - SSE(model)/SSE(R0), R0 = each firm's expanding mean of y through W - 1
  (pooled expanding mean until the firm has 26 weeks); gain vs R2 = 1 - SSE(model)/SSE(R2). Test
  years only. Never sklearn r2_score for OOS.

## Automatic and required checks
- A PostToolUse hook runs checks/leak_lint.py on every .py/.ipynb you edit and BLOCKS fatal patterns.
  Fix them; never disable the hook. A flagged line that is genuinely safe may carry
  `# lint-ok: <reason>`; the auditor reviews every lint-ok.
- checks/canary.py must PASS on (a) the panel features, (b) every text block, (c) the R2 forecasts
  and every text rung's forecasts, at Monday cutoffs in at least two test years (2020-06-01 and
  2022-03-07), on a fixed 60-firm subsample (seed 35137). Show the output in vol.ipynb's
  "Look-ahead test" section. The canary calls the same functions that write results/*.csv; the
  forecast canary uses forecast columns only, never y.
- The canary cannot reliably catch tuning on the test year (a chosen value may not move). The tuning
  log and the auditor cover that.
- Sanity: R1 beats R0 by a wide margin; in-sample R2 > out-of-sample R2; corr(y, rv_w) between 0.3
  and 0.9; mean y higher in earnings weeks. A failure means a bug until shown otherwise.
- After any change to timing, features, text fitting, tuning or evaluation: rerun lint, the canary
  and the leakage-auditor subagent.
- Before every leakage-auditor run: python checks/audit_prep.py (add --since <commit> when the work is
  already committed). Fix every mechanical finding first. Invoke the auditor with one line,
  'Audit phase N; bundle in audit/', and nothing else. Copy its VERDICT line into
  notes/phaseN_summary.md.

## Evidence standards
- Significance: Clark-West test of each text rung against R2 (nested models). Each week's adjusted
  loss differential is averaged across firms, then a one-sided Newey-West t is taken on the weekly
  series (lags floor(4(T/100)^(2/9)) = 4 for T of about 260).
- Placebo distribution: 20 within-firm permutations of each text block (among news weeks, separately
  within 2010-2018 and 2019-2023). Report where the real gain ranks.
- LLM look-ahead diagnostic: R7 (names masked) vs R7u (names shown).
- evaluate writes results/weekly_losses.csv (week_start, rung, n_firms, sse_R0, sse_R2, sse_model,
  cw_adj_mean, dm_diff_mean), so a reviewer can recompute every test from aggregates alone.
- Pre-specified subsamples only (decisions.md). Interpretation: top tf-idf words, LLM label
  coefficients, topic names, narrative examples.
- Negative results reported plainly. Log EVERY experiment, including failures, in notes/results_log.md.

## LLM and API rules
- Model, prompt and schema are frozen in notes/llm_prompt_v1.md. Any change makes v2, needs a new pilot,
  and is logged.
- Pilot before any full run, show the projected cost, and wait for the student's sign-off.
- Cache every response under data/llm/ keyed by custom_id; never resend a cached request.

## Workflow and hand-off (reviewers read the GitHub repo)
- Phases are defined in notes/decisions.md Section A. Show the plan before coding each phase.
- End of every phase, in this order: run full lint; run the canary (once a pipeline exists); execute
  vol.ipynb top to bottom (.venv/bin/jupyter nbconvert --to notebook --execute --inplace vol.ipynb) so
  outputs are saved; write aggregate tables to results/*.csv; write notes/phaseN_summary.md (one page:
  what was done, key numbers, open questions, what the student should check); git commit with a
  descriptive message; git push. Then STOP. Do not start the next phase.
- Fresh-folder test only at milestones: the end of Phase 1b, the results freeze, and the final paper.
  It takes as long as a full notebook run, so start it in the background when the student is away and
  record its result in the phase summary (a follow-up commit is fine).
- Fresh-folder test: execute vol.ipynb in a new folder holding only vol.ipynb, src/, checks/ and a
  symlink to data/ (which must already hold the files the jobs build, e.g. data/clean/panel.parquet),
  and require zero errors. No cell may read a results/ file the same run has not
  written earlier.
  `D=.fresh/$(date +%Y%m%d-%H%M%S) && mkdir -p $D && cp -R vol.ipynb src checks $D/ && ln -s "$PWD/data" $D/data && .venv/bin/jupyter nbconvert --to notebook --execute --inplace $D/vol.ipynb`
- data/, reference/ and results/private/ are never committed or pushed.

## Notebook (vol.ipynb)
Sections: 0 Setup (imports, guard, seed, DATA_DIR, sys.path to src/) | 1 Data dict | 2 Panel and data
diagnosis | 3 Look-ahead test | 4 Walk-forward rungs | 5 Evaluation and significance | 6 Placebos and
robustness | 7 Interpretation. The notebook only calls src/vn functions and shows their output.
Heavy steps run once in jobs/ and the notebook loads their parquet files: jobs/build_features.py
builds the weekly documents (masking) and the full panel into data/clean/. The canary in section 3
still rebuilds everything from scratch, on the 60-firm subsample only.
