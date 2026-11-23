# Design decisions (pre-registration)

Decisions are made by the student (in the Claude.ai design chat) and recorded here WITH the reason.
Section B is frozen by a git commit and the tag `design-freeze` BEFORE any model is fit; that commit is
the evidence that the out-of-sample design was fixed in advance. No Section B choice may rest on a
2019-2023 relationship between text and volatility.

## A. Phases
| # | Phase | When | Status | Effort |
|---|---|---|---|---|
| 0 | Setup: venv, selftest, hook, private GitHub repo | Mon Nov 23 | todo | high |
| 1a | Link: CRSP membership and names + RavenPack mapping -> entity list for the RavenPack download | when WRDS access works | todo | high |
| 1b | Know your data: data/clean, panel, documents, masking, data diagnosis. No modelling | Tue Nov 24 | todo | high |
| 2 | Design freeze: Section B confirmed in the design chat, src/vn/config.py, tag `design-freeze` | Tue Nov 24 | todo | - |
| 2b | LLM labels (pilot, sign-off, full masked and unmasked batches) and embeddings | Wed Nov 25; runs over Thanksgiving | todo | high |
| 3 | Walk-forward harness, R0-R2, evaluation, Clark-West, forecast canary, auditor | Wed Nov 25 | todo | max |
| 4 | R3 dictionary, R4 tf-idf (+ elastic net), placebo distribution: Tier 1 complete | Fri-Sun Nov 27-29 | todo | xhigh |
| 5 | R6 embeddings, R7 LLM labels, R7u diagnostic, R8 all blocks | Sun Nov 29 | todo | xhigh |
| 6 | Subsamples, interpretation, Tier 3 only if time; results freeze | Mon Nov 30 | todo | xhigh |
| 7 | Write-up support (every number traced) and slides | Tue Dec 1 - Wed Dec 2 | todo | high |

## B. Design (PROPOSED: confirm each row in the design chat, then freeze before Phase 3)
| Decision | Choice | Why |
|---|---|---|
| Sample and test window | Weeks with week_start 2010-01-04 to 2023-12-25 (about 730). Test years 2019-2023 (about 260 weeks), one refit per year. | The first test year has 7 years of training and 2 of validation before it. The test window includes the 2020 crash and the 2022 inflation shock. |
| Universe | Point-in-time S&P 500 members at W; common stock (share codes 10/11 or the CIZ equivalent); one permno per permco, the largest market cap on the last trading day before W. | Liquid firms with dense news. Point-in-time membership avoids survivorship bias. |
| Week and timing | W = a Monday. Prices and VIX: trading days strictly before W. News: timestamps in [W - 7 days, W), New York time. Target: the trading days of W. | Everything used is known on the Sunday night before the target week. |
| Target | y = log(sqrt(mean of r_d^2 over the trading days of W)), CRSP total returns, uncentered. At least 3 trading days, else the row is dropped. If the mean is 0, floor it at 1e-8 and flag the row. | Log scale as in the proposal. Uncentered daily realized volatility is the standard choice with 5 returns. |
| Benchmark (R1) | rv_w, rv_m, rv_y (the target formula over the last 5, 21 and 252 trading days; rv_y needs 200+ days); ret_w and min(ret_w, 0); log market cap; Fama-French 12 industry dummies; log VIX; earn_next (announcement in [W, W + 4 days]); earn_last (previous week). OLS. | HAR-style persistence plus the leverage effect, size, industry, market volatility and earnings timing: the strong benchmark the proposal promises. |
| News volume (R2) | R1 + log(1 + n_headlines) + no_news. OLS. The reference model for every text comparison. | Separates what the news says from how much news there is. |
| News filters | Company entities; relevance >= 90; novel stories only (exact rule set in Phase 1 after reading the RavenPack field definitions); exact duplicate headlines dropped within a firm-week. | Drops passing mentions and syndicated repeats. Relevance >= 75 is a Tier 3 robustness check. |
| Masking | Focal-firm names (RavenPack entity_name and CRSP comnam, with and without legal suffixes) and tickers (whole word, with or without $) become [FIRM]. Aliases in data/interim/aliases.csv; 50 random documents spot-checked. | Stops text models and the LLM from recognizing the firm. Product names can't be masked; the placebo tests for leftover identity. |
| Text blocks | R3: Loughran-McDonald Negative and Uncertainty word shares. R4: tf-idf (unigrams and bigrams, min_df 20, max_df 0.5, 30,000 terms, sublinear tf), fit on 2010-2018 news weeks. R5 (Tier 3): LDA, 30 topics, fit on 2010-2018. R6: all-MiniLM-L6-v2 sentence embeddings, mean over the week's masked headlines. R7: LLM labels, notes/llm_prompt_v1.md. R7u: the same with names shown (diagnostic only). R8: all blocks. R9 (Tier 3): RavenPack's own sentiment and event-group counts. No-news rows are zero. | One ladder from word counts to LLM reading, each rung on top of R2, so every representation faces the same baseline. |
| Estimation | Residual approach: OLS on R2's features, then ridge on the text block fit to R2's residuals; forecast = R2 + text. Ridge penalty: see the "Ridge penalty grid" row (replaces the earlier logspace(-3, 6) on alpha). Elastic net for R4 as robustness: alpha in logspace(-5, 1), l1_ratio in {0.1, 0.5, 0.9}. Scaling: see the "Text-block scaling" row; tf-idf left unscaled (rows are L2-normalized). | One big penalized regression would shrink the benchmark too, and text could lose for that reason alone. |
| Text-block scaling and no-news rows (PROPOSED, added Nov 23 in the pre-data harness) | Dense blocks: the StandardScaler is fit on the NEWS rows of each fit window only; news rows are transformed, no-news rows stay exactly 0. The text ridge has fit_intercept=False. tf-idf: unscaled, no-news rows 0. | R2 contains an intercept and no_news, so its OLS residuals already average zero within news rows and within no-news rows: no text intercept is needed. With zero rows and no intercept, a text rung's forecast equals R2's exactly in no-news weeks, so text can only move forecasts in weeks that have text. (Standardizing over all rows would turn the zero rows into -mean/sd and let text shift no-news weeks.) |
| Ridge penalty grid (PROPOSED, added Nov 23 in the pre-data harness) | Scale-free: alpha = c * mean(diag(X'X)), computed on each fit window's (scaled) text block; c in logspace(-4, 4, 9), one point per decade. Edge rule: if the chosen c is at the top edge, widen by two decades once; if still at the top, record "max_shrinkage" (no text signal) and stop. At the bottom edge, widen down by two decades once and flag it. Both c and alpha are logged in results/tuning_log.csv. c relates to Lecture 2's z (beta = (X'X/T + zI)^-1 X'y/T) by z = c * mean(diag(X'X))/T, i.e. c is z in units of the average squared text feature. | The same c means the same relative shrinkage for every block and every fit window, although blocks differ in scale (standardized vs L2-normalized tf-idf) and the fit window grows each year. One point per decade keeps validation selection coarse and edges visible. |
| Tuning and refits | Annual. For test year Y: fit through Y-3, choose hyper-parameters by validation MSE on Y-2..Y-1, forecast Y with the training fit. No refit on training plus validation. Choices logged in results/tuning_log.csv; grids widened at edges. | Gu-Kelly-Xiu convention (Lecture 2). Tuning never sees the test year. |
| Benchmark R0 and metrics | R0: each firm's expanding mean of y through W - 1 (pooled expanding mean until the firm has 26 weeks). R2_OOS = 1 - SSE/SSE(R0); gain vs R2 = 1 - SSE/SSE(R2). Pooled over test firm-weeks, and by year. | R0 shows how strong the benchmark is. Gain vs R2 answers the research question. |
| Significance | Clark-West vs R2 for every text rung: the weekly mean across firms of the adjusted loss differential, one-sided Newey-West t with 4 lags (T of about 260). Diebold-Mariano (two-sided, same construction) for R7 vs R4, which are not nested. | Inference at the week level, since firms in a week share shocks. Clark-West is built for nested models. |
| Placebo | 20 permutations of each text block's rows within firm among news weeks, separately within 2010-2018 and 2019-2023; no-news rows stay zero. Run for R4 and R7. Report the real gain's rank. | Keeps firm identity and the news/no-news pattern, and breaks only the timing. A real effect must beat the placebo distribution. |
| LLM design | claude-haiku-5-5 on the Message Batches API with structured outputs. Prompt, schema and features in notes/llm_prompt_v1.md. Pilot on 1,000 firm-weeks from 2010-2018 (the first 300 also on claude-sonnet-5-5, plus 100 hand labels) before any full run. Full runs: masked (R7) and unmasked (R7u) on every news firm-week. Cost cap: $____. | Cheap enough to label the whole sample twice. The unmasked run measures how much the model relies on knowing the firm. |
| Pre-specified subsamples | Earnings weeks vs others; news weeks vs no-news weeks; size terciles (log market cap within the week); excluding 2020; calendar 2020; calendar 2022. | Fixed now so they can't be picked after seeing results. |
| Headline specifications | Q1: R4 vs R2 (does classic text add to news volume?). Q2: R7 vs R2 (does LLM reading add?). Q3: R7 vs R4 (which reading is better?). | Fixed before any fit, so the numbers reported first can't be chosen afterward. |
| Specifications tried | 1 R0, 2 R1, 3 R2, 4 R3, 5 R4 ridge (Q1), 6 R4 elastic net, 7 R6, 8 R7 (Q2), 9 R7u (diagnostic), 10 R8. Tier 3: 11 R5, 12 R9, 13 R4 at relevance >= 75. Placebos: 20 each for R4 and R7. All logged in notes/results_log.md. | Headline rows are judged on their own; the rest are read as a family, with the count reported next to every table. |
| Known limitations | Earnings dates treated as scheduled; LLM pretraining overlaps the sample (R7u measures it); weekly volatility from at most 5 returns is noisy; S&P 500 only. | Disclosed in the paper's limitations section. |

Frozen at commit: ________ (git tag `design-freeze`)

## C. Changes after the freeze
Date, what changed, why, and which results it affects. Empty until needed.
