# Pre-data part 2 summary: Phase 1b and 2b pieces on synthetic inputs

Date: 2026-11-23. Still no WRDS data; nothing here read or fit real data. Full test output, the
source of every number below: `notes/predata2_test_output.txt` (Phase 1b and 2b tests).

## What exists
| File | What it does |
|---|---|
| `src/vn/panel.py` | `build_panel(data, spec)`: universe (S&P 500 member on the last trading day before W, share code 10/11 in the name record valid that day, one permno per permco by largest market cap that day); y over W's trading days only (>= 3 returns, else the row drops; zero mean floored at 1e-8 and flagged); rv_w / rv_m / rv_y (min 3 of 5, 15 of 21, 200 of 252), ret_w, min(ret_w, 0), log market cap, FF12 dummies (Ken French's Siccodes12, checked against the downloaded file), log VIX (last FRED value before W), earn_next / earn_last, log1p(n_news), no_news. Refuses a week with no earlier trading day (position -1 would read the last, future row). |
| `src/vn/docs.py` | `build_docs(data, spec)`: relevance >= 90 and company entities (the novelty rule is a placeholder that raises until Phase 1b proposes it), week = first Monday 00:00 New York time strictly after the timestamp (local wall-clock, DST-safe; Monday 00:00:00 goes to the next week), exact duplicates dropped within firm-week, masking. Long format (one row per headline). `doc_features`: count, mean relevance, mean length, CRC32 of the masked text (for the canary). |
| `src/vn/masking.py` | `make_aliases` (CRSP comnam + RavenPack entity_name with and without legal suffixes, tickers, extras; each alias has a `valid_from`: CRSP namedt, or the first headline with that entity_name) and `mask`. Point in time: a week-W document uses only aliases dated before W, so a name or ticker the firm adopts later is never masked earlier. Six logged rules: name, name_stripped, name_capital (common-word stripped names, capital first letter only), ticker, ticker_dollar (1-2 letter or common-word tickers: only $T, (T), NYSE:/NASDAQ: T), extra. |
| `src/vn/synth.py` | `make_synthetic_raw(seed, spec)`: 80 firms of clean daily frames 2009-2023 with the edge cases listed in its block comment (share classes whose caps cross, share code 12, a name change, leave-and-rejoin, late joiners and early leavers, a never-member, missing returns, a 2-trading-day week, Target / IT / A naming traps, tz-aware news over all 7 days with Monday 00:00:00, Sunday 23:59:59 and Monday 08:30 headlines, relevance < 90, duplicates, other firms' names). |
| `src/vn/llm.py` | `WeekLabel`, the system prompt (a test checks it is byte-identical to llm_prompt_v1.md), the R7u prompt (one sentence changed), headline selection (40 cap: relevance, then earliest; time order), requests per pilot arm (H0 sends thinking disabled; H1 and S send no thinking field; Sonnet + disabled raises), parsing (case-insensitive events; ok / truncated / refusal / unparseable are final, errored / expired / canceled are retried), features, cost, and the pilot rule `choose_thinking_arm`. |
| `jobs/llm_label.py` | `submit / poll / collect / summary / smoke`; cache `data/llm/v1/<run>/batch_<id>.jsonl` + `state.json` (written after every batch); never resends a cached or in-flight custom_id; <= 100,000 requests and 200 MB per batch, <= 200,000 queued. |
| `src/vn/embed.py`, `jobs/embed.py` | all-MiniLM-L6-v2 on masked headlines, cache keyed by SHA-1 of the headline, mean per firm-week (week_start kept as a column). Model downloaded; revision pinned in config: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. |
| `src/vn/config.py` | New PROPOSED constants for all of the above (prices start, filters, rv windows, masking lists, LLM arms and batch prices, pilot rule, embedding model). |

Decisions recorded as PROPOSED rows in decisions.md Section B: rv_w / rv_m minimum observations,
masking of short or common-word tickers and names, R7u inputs. The thinking setting and its pilot
rule are a dated amendment in notes/llm_prompt_v1.md (stays v1: nothing labeled yet).

## Test results: 52 passed, 1 skipped (whole suite; Phase 1b + 2b: 38 passed, 1 skipped)
- On the full synthetic sample: news rows 148,256; after filters 123,412; after dropping exact
  duplicates 109,616; 47,757 firm-weeks. Alias rule firings: name 15,429, name_stripped 70,178,
  name_capital 801, ticker 30,086, ticker_dollar 669. Panel: 50,341 firm-weeks x 25 columns,
  78 permnos, 730 weeks.
- Canary (60-firm subsample, seed 35137; prices/VIX/news 'ge', earnings 'sched' 4 days, info /
  members / aliases static): **PASS** on the panel features (27,866 and 32,466 rows dated <= the
  cutoffs 2020-06-01 and 2022-03-07, max change 0) and on the document features (26,678 and 31,241
  rows, max change 0) and on the weekly embedding block (stand-in encoder; 26,678 and 31,241 rows,
  max change 0).
- Planted leaks **FAIL** as they should: price windows that include the target week (max change
  1.47 and 1.49); Monday-morning headlines in that Monday's document (max change 2.39e+09 and
  3.03e+09, missing-value pattern changed).
- y equals a direct computation on W's trading days; scrambling every return outside W leaves y
  unchanged; the 2-trading-day week and firm 5's 1-return week are dropped.
- Universe: every row is a member at W; share code 12 and the never-member never appear; at most one
  permno per permco per week; the larger share class is chosen every week, and both classes are
  chosen at some point; no rows in the rejoiner's gap.
- Point-in-time aliases: four weeks before firm 3's rename, "PRSM" and "Prism Platforms" stay
  visible while "Facet Networks" is masked; four weeks after, all three are masked.
- Masking cases (12): name variants, possessives, $TICK / TICK / TICKX, suffixes, a name change,
  "price target" kept while "Target" is masked, "IT spending" and "A look at" kept while "$IT",
  "(IT)", "$A" and "NYSE: A" are masked, other firms' names kept. Every rule fires and is counted.
- LLM (fake client, nothing sent): requests per arm, custom_ids valid and unique, schema present,
  template date-free, R7u differs only in that sentence; parsing statuses; the pilot rule picks H0 at
  +4 pp, H1 at +10 pp, and H1 when H0 truncates 2%; submit -> 3 batches, resubmit sends 0 while in
  flight, collect 30, only the 2 errored are resent, nothing else is ever resent; the queue limit
  stops at 12 of 30.
- Embeddings: each unique headline encoded once, the second pass is all cache hits, weekly means
  exact; the real model gives 384 dimensions and unit norm.
- **Live smoke test: skipped.** There is no .env, so no ANTHROPIC_API_KEY. When a key is added, run
  `.venv/bin/python -m pytest tests/test_phase2b.py -k live -s` (5 synthetic firm-weeks through H0
  and H1; prints tokens and cost).

Other checks: `leak_lint` 0 blocking (18 "check" items, all `list.append`); `checks/selftest.py` ALL
CHECKS PASSED; `audit_prep`: no mechanical findings left (in-function imports moved to the top of
the jobs, loggers renamed LOG, the closure in `mask` replaced by a loop).
Leakage auditor, first run: "VERDICT: ISSUES FOUND". Responses:
1. Years and dates inside headlines reach the LLM: open question 1 below, for the student, before
   any labeling.
2. Aliases included names and tickers a firm only takes on later (e.g. Dow's permno later trading as
   DD: masking "(DD)" in a 2015 merger headline reveals the outcome). **Fixed**: aliases are point in
   time (valid_from < W), with a test. My docstring claim that later names "cannot add information"
   was wrong.
3. build_panel keeps week W only if W has >= 3 returns (inner join on y): not changed. This is
   Section B's rule ("else the row is dropped"); the canary scrambles values rather than deleting
   rows, so row existence before the cutoff cannot change (it passed with max change 0). A missing
   return stays missing after scaling.
4. No canary on the embedding block: **added** (above). The canary output in vol.ipynb section 3
   comes with Phase 1b, when the notebook exists.
Its notes to check: earnings use the 'sched' rule (lead 4 days) and the canary compares the R2
feature columns only (never y, y_floored, n_days); the UTC -> New York conversion is for
jobs/build_data.py in Phase 1b (doc_week assumes correctly converted tz-aware timestamps).
Leakage auditor, second run (after the fixes): "VERDICT: ISSUES FOUND", one issue left: years and
dates inside headlines (open question 1, the student's decision before any labeling). Its notes,
checked: the canary compares the rows dated exactly at the cutoff Mondays (60-firm subsample: 50
panel rows and 49 / 46 document rows at 2020-06-01 / 2022-03-07); dropping firm-weeks with fewer than
3 returns in W selects on week-W information (delisting or halted weeks), identical for every rung
and R0, so acceptable but to be disclosed in the paper; the LLM label block joins the canary once
data/blocks exist; custom_ids carry no arm, so each pilot arm needs its own --run folder (as smoke()
does), or H1 would be skipped as cached.

## Open questions for the student (not decided here)
1. **Years and dates inside headlines.** llm_prompt_v1.md says "No dates anywhere in the prompt".
   The code adds none (`template_has_no_dates`), but RavenPack headlines can contain them
   ("raises 2019 outlook"), which tell the LLM when the week is. Options: replace them with
   [YEAR] / [DATE] before prompting, or keep them and rely on R7u vs R7 plus the placebo. Phase 1b
   should count how many headlines contain a year.
2. **The pilot rule's "agreement on events"** is implemented as exact agreement of the event SET
   (per-event agreement is also reported, but it is dominated by agreeing zeros). Confirm.
3. **Truncated / refused / unparseable answers are final**, not retried: resending the same request
   would fail the same way, and the H0 rule needs them counted. Errored / expired / canceled ones are
   retried. (A change from the plan, which said all of them would be retried.)

## What Phase 1b / 2b still need on real data
jobs/build_data.py (raw WRDS files -> data/clean), the novelty rule (proposed from the RavenPack
field definitions), data/interim/aliases.csv and the 50-document spot check (it must include
documents where name_capital and ticker_dollar fired), vol.ipynb sections 0-3 and the real canary;
then the pilot (1,000 firm-weeks, three arms, 100 hand labels), sign-off, the full runs, and
data/blocks/emb.parquet.
