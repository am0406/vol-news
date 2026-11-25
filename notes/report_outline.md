# Paper outline (5-10 pages): Can financial news improve short-horizon stock volatility forecasts?

Every number below is an aggregate from results/*.csv (traced in Phase 7's number map). [LLM] marks
placeholders that are filled only if the full LLM runs happen; otherwise they read "not run (no API
access)" per the frozen API-fallback rule.

## 1. Introduction (0.75 page)
- Question: does what recent news says about a company predict its stock volatility next week, beyond a
  strong benchmark (past volatility, size, industry, VIX, earnings timing) and beyond how much news there
  is?
- Answer in one paragraph: the benchmark already cuts the squared forecast error of each firm's
  historical average by 38% out of sample (R2_OOS 0.383); every text representation adds at most about 0.04% of the
  benchmark's mean squared error. Q1: "tf-idf adds a statistically significant but economically tiny gain over R2 (0.039% of squared error; Clark-West t 4.20). Against 20 within-firm placebos it ranks 1st of 21 on gain but 3rd on the Clark-West t, so the evidence for a timely-news component is weak; much of the signal reflects each firm's usual vocabulary." (Before the masking fix: +0.051%, Clark-West t 4.38, 2nd of 21 on gain and 3rd on the t.) It also fails exactly in earnings weeks and 2020. [LLM: Q2,
  Q3 sentence.] A flexible network on the benchmark's own features gains far more (3.5%) than any text.
- Contribution: one ladder from word counts to sentence embeddings [and LLM reading], every rung on top
  of the same benchmark, the same walk-forward and the same tests, with placebos and a look-ahead canary.

## 2. Data (1 page)
- S&P 500 point-in-time members, 2010-2023 (about 496 firms per week, 362,177 firm-weeks); CRSP daily
  returns; IBES / Compustat earnings dates; VIX (FRED).
- RavenPack Dow Jones headlines (relevance >= 90, company entities, novelty rule R1, exact duplicates
  dropped): 4.79M headlines in 342,958 firm-weeks; firm names, tickers, years and dates masked.
- Target: log realized volatility over week W's trading days (>= 3 returns).
- Figure/table: firms per week, headlines per firm-week, no-news share by year (results/p1_*).

## 3. Method (1.5 pages)
- Timing: the row dated W uses only information before Monday 00:00 New York time; the canary test
  scrambles everything after a cutoff and requires forecasts dated before it to stay identical (passes
  for every block and every rung, max change 0).
- Rungs: R0 firm mean; R1 benchmark (HAR volatility, returns, size, turnover, industry, VIX, earnings);
  R2 = R1 + news volume; R3 dictionary (Loughran-McDonald); R4 tf-idf (Lecture 5 formulas, fit on
  2010-2018); R6 MiniLM embeddings; [LLM: R7 labels, R7u unmasked]; R8 all blocks (no LLM: R3 + R4 + R6);
  R10 / R10b network with and without embeddings.
- Residual approach: OLS on R2's features, penalized text model on its residuals (forecast = R2 + text);
  annual walk-forward, train through Y-3, choose penalty on Y-2..Y-1, forecast Y with no refit.
- Evaluation: R2_OOS vs R0, gain vs R2; Clark-West (nested) with a weekly cross-firm average and
  Newey-West (4 lags); 20-permutation placebo (within firm, among news weeks); power check.

## 4. Results (2.5 pages)
- Table 1: R2_OOS and gain vs R2, pooled and by test year, every rung (results/metrics.csv,
  p4_text_metrics.csv). Figure 1: gain by rung (results/figures/gain_by_rung.png).
- Benchmark: R1 0.3829; news volume adds nothing (R2 vs R1 -0.03%).
- Q1 (tf-idf): +0.039%, CW t 4.20; ranks 1st of 21 against its placebo on gain, 3rd on CW t (Figure 3,
  placebo_R4.png). Before the masking fix: +0.051%, rank 2nd of 21 (leftover company names acted as
  firm markers).
- Dictionary R3: -0.10%; embeddings R6: +0.017% (n.s.; maximum shrinkage in 2019-2022); R8 (no LLM): +0.013%.
- [LLM: Q2 R7 vs R2, Q3 R7 vs R4 (Diebold-Mariano), R7u vs R7 look-ahead diagnostic, R7 placebo.]
- Network (Figure 1b, gain_nn.png, on its own scale): R10b +3.52% over R2 (no text), R10 +1.35% (embeddings
  hurt: DM t -3.55 vs R10b).
- Figure 2: gain by test year (gain_by_year.png); 2020 is the year text hurts most.
- Power: the test detects gains of about 0.005% of R2's MSE (firm-specific signal) to 0.1% (partly
  market-wide), so the small text gains are measured, not missed.

## 5. Robustness and interpretation (1.5 pages)
- Pre-specified subsamples (p6_subsamples.csv): tf-idf's gain is positive in news weeks (+0.044%),
  other weeks (+0.093%), every size third and excluding 2020 (+0.097%), but negative in earnings weeks
  (-0.431%) and 2020 (-0.135%): text helps least when volatility news matters most. No-news weeks equal
  R2 by construction. R10b beats R2 in every subsample (+12.5% in earnings weeks).
- Elastic net for R4 (+0.042%; never an edge alpha).
- Masking fix (Section C): before vs after table (p6_masking_fix_rungs.csv); leftover own-firm name
  headlines 595,340 -> 1,557.
- EXPLORATORY (post hoc) shock weeks (p6_shock_weeks.csv): after a bottom-5% or top-5%-absolute prior-week
  return, tf-idf gains +0.48% / +0.51% (t 4.06 / 3.57), embeddings nothing; against the same 20 placebos
  it ranks 1st of 21 on gain and t in both (p6_shock_weeks_placebo_rank.csv); labelled exploratory.
- Top tf-idf terms of the last refit (Figure 4, top_terms_R4_last_fit.png): trading resumptions and
  target cuts raise predicted volatility; deals, "hot stock" and store sales lower it. After the masking
  fix the focal-firm names are gone; left are sources (MarketWatch, Barron's), two bare two-letter tickers
  (MU, WM) and initials (HJ) outside the frozen ticker rule (kept and disclosed: student decision).
- Slope on negative weekly returns by test year (p6_negative_return_slope.csv): the leverage effect,
  and the 2020 crash weeks entering the training window.
- MiniLM cutoff check: uninformative here (R6 = R2 in the 2019-2022 fits).

## 6. Limitations and conclusion (0.75 page)
- Remaining identity markers under the frozen short-ticker rule: bare two-letter tickers MU (Micron; 90%
  of its leftover headlines are Micron's own) and WM (Waste Management; 76%), and the initials HJ (H.J.
  Heinz; 92%), all among tf-idf's top terms. The within-firm placebo keeps each firm's vocabulary, so such
  identity effects are netted out of the placebo comparison.
- Masking was extended after the Phase 6 audit to short and fused company names (Micron, ExxonMobil;
  decisions.md Section C), with results before and after the fix reported (Section 5).
- From decisions.md "Known limitations": earnings dates as scheduled, weekly volatility from at most 5
  returns, S&P 500 only, delisting returns ignored, RavenPack coverage shifts (no-news 12-16% in
  2018-2021), product names not maskable, LLM pretraining overlap [LLM only].
- Masking is imperfect: even with names, tickers, years and dates hidden, distinctive events can be
  recognized from headline content. [LLM: recognition probe, share of 200 masked firm-weeks where the
  model names the hidden company.]
- LLM labels (if run) come from a closed API model (claude-haiku-5-5) that can be updated or retired, so
  they can't be exactly reproduced; open-weight models would avoid this.
- Look-ahead from pretraining can only inflate apparent text gains, so it cannot explain the null text
  results.
- Future work: a leak-free alternative not used here, chronologically consistent LLMs (ChronoBERT and
  ChronoGPT; He, Lv, Manela and Wu, Journal of Financial Economics 2026), trained only on text available
  at each date.
- The MiniLM before/after-2021 cutoff check is uninformative, because R6 equals R2 in the 2019-2022 fits.
- Conclusion: with a strong benchmark, what the headlines say adds little that survives a placebo;
  how much news there is adds nothing; non-linearity in the benchmark itself matters more.

## Appendix
- Specifications tried (decisions.md, with the count next to every table), tuning log summary, canary
  output, data checks.
