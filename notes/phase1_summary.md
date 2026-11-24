# Phase 1b summary: know your data

Date: 2026-11-23. Diagnosis only: nothing was modelled, and no relationship between text and
volatility was computed for any years. Numbers are from vol.ipynb (saved outputs) and results/p1_*.csv.

## After the design freeze (2026-11-23): numbers rebuilt with the frozen rules
Rebuilt with jobs/build_features.py and vol.ipynb under the frozen Section B: share codes 10/11/12/18,
novelty rule R1, relevance >= 90, news_rel in R2, effective earnings dates, turnover in R1, years masked
1990-2039. The Phase 1b numbers further down describe the data before these choices; they trace to the
notebook outputs and results/p1_*.csv at commit 868b9a8 ("Phase 1b: know your data"). Per-week figures
are quotients of the counts given (e.g. 362,177 / 730 = 496.1).
- Documents: after filters (relevance, company, R1) 6,513,050 rows; after exact duplicates 4,785,653
  headlines in 342,958 firm-weeks (R1 keeps 79.1% of headlines, 99.5% of news firm-weeks). Exact
  duplicates now remove 21.2%-32.9% of filtered rows per year. Masking rule firings: name 598,190;
  name_stripped 2,117,326; name_capital 91,396; ticker 887,105; ticker_dollar 33,930; year 515,522;
  date 292,000.
- Panel: 362,177 firm-weeks, 772 permnos, 496.1 firms per week (451.0 before adding share codes 12 and
  18). No-news share by year 2010-2023: 8.1, 5.4, 2.1, 2.1, 1.9, 1.8, 1.5, 5.2, 15.3, 15.8, 15.8, 12.4,
  2.4, 2.8 (%). Headlines per firm-week: median 3-7, 99th percentile 104-151 by year.
- New features: log_turn_w mean -4.860 (sd 0.603), log_turn_m -4.829 (0.562); news_rel mean 0.000
  (sd 0.988, by construction zero within each week's universe); earn_next and earn_last 7.7% of rows.
- Target checks: corr(y, rv_w) 0.4932 overall, 0.3015-0.6433 by year (lowest 2023, still inside the
  0.3-0.9 sanity range); mean y higher in earnings weeks every year (by 0.247-0.614).
- Years and dates: 7.9%-11.6% of headlines per year have a year masked, 2.7%-11.0% a date. Accepted
  leftovers (share of headlines, worst year): years 2040+ 0.09%, day-first dates 0.06%, "FY 19"-style
  0.01%, lowercase month dates 0.01%, decades 0.01%.
- **Correction to Phase 1b (earnings timing):** the first count of "effective date in a different week:
  1.95%" and "non-trading day: 1.85%" wrongly included the 602 IBES announcements dated after the last
  trading day pulled (2024), which the old code clamped onto 2023-12-29. On the 38,140 timed IBES
  announcements inside the calendar: after 16:00 41.6%, on a non-trading day 0.30%, effective date in a
  different week 0.40%. The panel's effective_dates keeps raw dates beyond the calendar, with a test.
- Look-ahead test on the frozen features (60 firms): panel features PASS (20,392 and 23,631 rows dated
  <= 2020-06-01 and 2022-03-07, max change 0); R7 and R7u document features PASS (19,597 and 22,397
  rows, 0). The panel canary covers turnover, news_rel and the effective earnings dates (all in r2_cols).
- Unchanged: link coverage, delisting count (140 member-weeks), the novelty-missing check, timestamps.

## Pulls (jobs/pull_wrds.py --phase1b; estimates shown before pulling matched exactly)
| Item | Source | Rows | File(s) |
|---|---|---|---|
| 4 CRSP daily | crsp.dsf (permno, permco, date, ret, prc, shrout, vol), 800 permnos, 2009-01-01..2023-12-31 | 2,488,538 | crsp_daily.csv.gz |
| 5 RavenPack | ravenpack_dj.rpa_djpr_equities_2009..2023, 787 entities, relevance >= 75, 2009-12-28..2023-12-31 UTC | 11,424,173 | rp_2009..rp_2023.csv.gz (~0.8 GB) |
| 6 IBES | ibes.act_epsus: EPS, quarterly, US, announced 2009-06-01..2024-03-31 | 322,741 | ibes_actuals.csv |
| 7 IBES-CRSP link | wrdsapps_link_crsp_ibes.ibcrsphist | 37,662 | ibes_crsp_link.csv |
| fallback | comp.fundq rdq (INDL/STD/D/C) and crsp.ccmxpf_lnkhist | 473,407 / 123,388 | comp_rdq.csv, ccm_link.csv |
| 8 VIX | FRED VIXCLS (public CSV) | 3,911 | vix_fred.csv |
**Last available dates:** CRSP daily (crsp.dsf) ends 2024-12-31; RavenPack (Dow Jones edition) runs to
2026-10-31. The sample end stays 2023-12-31. Because CRSP daily ends 2024-12-31, a test period after
the LLM's training cutoff is not possible with this data (R7u vs R7 remains the look-ahead diagnostic).

## Link fixes found by the leakage auditor (Phase 1a code, rebuilt here)
1. Among several links covering week W, the entity was picked by link length, which depends on dates
   after W. Now: CUSIP before ticker, then the earliest link_start, then the entity id (information at
   W only). Effect on the data: 0 member-weeks changed entity (no firm ever has two CUSIP entities at
   once), but the rule can no longer look ahead.
2. The link map tested membership on Monday W, the panel on the last trading day before W, so a firm
   leaving the index on that Friday kept its panel row but lost its news (no_news = 1 by mistake). The
   map now covers any permno that is a member on some day in [W - 7, W] (308 more member-weeks); match
   rates are still computed on members on W (unchanged). 14 entities used only in such exit weeks had not
   been pulled: `jobs/pull_wrds.py --extra-entities` pulled them (rp_extra_1.csv.gz, 20,706 rows) and
   records every pulled entity in data/interim/rp_entity_ids_pulled.txt.
3. (Second audit run) The ticker name check accepted a RavenPack name from any date, so a name the
   entity took only later could validate an earlier week (6 of 1,761 ticker links passed only that way).
   Now a name row counts only where its own date range overlaps the link, and the link is cut to that
   overlap. Effect on the data: link_weekly.parquet is identical before and after (367,418 rows), so
   news, documents and panel are unchanged.

## Clean data (jobs/build_data.py -> data/clean)
prices 2,488,538 rows; news **10,052,902** rows on member-weeks (RavenPack timestamps localized as UTC
and converted to New York time; permno through link_weekly.parquet, the one entity used per
member-week); earn 38,925 announcements (38,742 IBES + 183 Compustat-only; a first version duplicated
38,000 IBES dates because the IBES permno was a float, fixed); data/interim/aliases.csv 139,786 aliases.
Synthetic data and tests now use CRSP's real column names (nameenddt, ending), as decided.

## Documents and panel (jobs/build_features.py -> data/clean/docs.parquet, panel.parquet)
The weekly documents (masking) and the full panel are now built once by jobs/build_features.py with
the same functions and loaded by vol.ipynb; the canary still rebuilds both on the 60-firm subsample.
Results unchanged: before (notebook building them in place) and after (loaded from the job's files),
the panel has 329,249 rows, 706 permnos, 730 weeks; mean y -4.339 (sd 0.632), mean log1p_n_news 2.088,
no_news share 0.059, mean log_mcap 16.897; documents 6,053,871 headlines in 344,639 firm-weeks and
identical masking rule counts (name 753,435, name_stripped 2,797,618, name_capital 125,265, ticker
1,096,714, ticker_dollar 38,289, year 618,316, date 312,189).
- News funnel: after filters (relevance >= 90, company) 9,371,046 rows; after exact-duplicate removal
  6,053,871 headlines in 344,639 firm-weeks. Relevance 75-89 is 4.7%-9.9% of rows per year; exact
  duplicates remove 29.2%-40.6% of filtered rows (RavenPack repeats a story once per detected event).
- Panel: 329,249 firm-weeks, 706 permnos, 730 weeks, 451 firms per week on average. From S&P members to
  panel (rows): members 367,114 (502.9/week) -> share code 10/11 331,435 (454.0/week; dropped: share
  code 12 foreign-incorporated 17,106, 18 REITs 15,831, 48 and 72 2,715) -> price on the last day before
  W 331,434 -> one permno per permco 329,327 -> y needs >= 3 returns 329,249.
- Headlines per firm-week (incl. zeros): median 4-9, 99th percentile 139-239 by year; one firm-week has
  about 2,300.
- **No-news share by year: 1.2%-8.0% in 2010-2017 and 2022-2023, but 13.3%, 14.2%, 14.2%, 11.1% in
  2018-2021.** Checked: not an outage (only two holiday weeks have < 50% of members with news), not
  the link (in no no-news member-week does any other candidate entity of the firm have news), not one
  source disappearing. The Dow Jones edition simply carries no relevance >= 75 story for those
  firm-weeks. News volume also jumps in 2022-2023 (MarketWatch rows roughly triple).

## Data checks
- Target: corr(y, rv_w) 0.49 overall, 0.31-0.64 by year (sanity range 0.3-0.9); mean y higher in
  earnings weeks every year (by 0.26-0.62 log points). No zero-mean (floored) weeks.
- Prices: zero-return weeks 0-1 per year; member-weeks with < 3 returns 2-9 per year; member trading
  days without a return 8-48 per year. **Delisting returns ignored** (as agreed): 140 member-weeks over
  2010-2023 hold a firm's last CRSP trading day while it is a member.
- Timestamps: UTC offsets -5 / -4 (DST handled); no row is stamped exactly 00:00:00 UTC in any year
  (no date-only stamps that would land on the previous New York evening); exact New York midnights
  <= 0.03% of rows; whole-minute stamps
  1.6% in 2009, about 0% from 2015; weekend rows 0%-3.5%; hour peaks 07:00-09:00 and 16:00 New York; a
  02:00 cluster of 2.4%-7.9% of rows (largest from 2016).
- Earnings (report only): **anntims is Eastern time** (46% of IBES announcements at 06:00-08:59, 36% at
  16:00-16:59; UTC would put the peaks at 11-13 and 20-21). After 16:00: 41.6%. (The non-trading-day and
  different-week shares first reported here, 1.85% and 1.95%, were wrong: see the correction above;
  the right values are 0.30% and 0.40%.)
- Years and dates masked: 7.2%-11.3% of headlines have a year masked and 2.5%-8.8% a date, by year.
  Forms the rule still misses (share of headlines, worst year): years 2030+ 0.35% (2021; e.g. targets
  "by 2030"), day-first dates 0.05%, "FY 19"-style 0.01%, lowercase month dates 0.01%, decades 0.01%.
  Product or event names with years also stay (seen in the spot check: "Kscope21").
- Masking rule firings: name 753,435; name_stripped 2,797,618; name_capital 125,265; ticker 1,096,714;
  ticker_dollar 38,289; year 618,316; date 312,189. 50 documents for the student in
  results/private/masking_check.md (15 where name_capital fired, 15 where ticker_dollar fired, 20 random).
- **entity_name changes over time** in this data (99 of 779 entities carry 2+ names, e.g. Facebook ->
  Meta Platforms in 2021, BB&T -> Truist in 2020, United Technologies -> Raytheon Technologies -> RTX):
  WRDS does not backfill the current name, so dating aliases by first headline (point in time) is valid.
- **Novelty.** RavenPack Analytics User Guide v1.0 (May 18, 2020): event_similarity_days is "the number of
  days since a story with a similar event was detected over the last 365 days ... A value of 365 means
  that the most recent story with a similar event may have occurred 365 or more days in the past. The
  value 0.00000 means a story with a similar event occurred at the exact same timestamp." Small = repeat,
  365 = novel. The guide does not define a missing value; in the data it is missing in 39.8% of filtered
  rows, **exactly the rows with no event_similarity_key and no category** (no event detected), so missing
  means "no event", not "novel". Candidate rules (not chosen), over 2010-2023:

  | rule | rows | headlines | news firm-weeks |
  |---|---|---|---|
  | R0 exact duplicates only | 9,371,046 | 6,053,871 | 344,639 |
  | R1 drop ESD < 1 day, keep missing (frozen at the design freeze) | 6,513,050 | 4,785,653 | 342,958 |
  | R2 drop ESD < 7 days, keep missing | 6,108,813 | 4,474,974 | 336,164 |
  | R3 drop ESD < 1 day and missing | 2,782,966 | 2,102,462 | 329,809 |
  | R4 drop ESD < 7 days and missing | 2,378,729 | 1,789,190 | 315,452 |
  | R5 drop ESD < 30 days, keep missing | 5,764,326 | 4,203,975 | 320,523 |
  By year in results/p1_novelty_options.csv.

## Look-ahead test (vol.ipynb section 3; 60 panel firms, seed 35137)
Panel features: PASS at 2020-06-01 (19,928 rows dated <= cutoff, max change 0) and 2022-03-07 (22,885
rows, 0). Document features (R7 text): PASS (19,371 and 22,032 rows, 0). R7u text: PASS (19,371 and
22,032 rows, 0). (A log1p warning in that section comes from canary-scrambled future returns below -100%.)

## Checks
- leak_lint: 0 blocking (src/vn, jobs, tests, vol.ipynb). pytest: 92 passed, 1 skipped (live LLM smoke
  test: no API key). audit_prep: two mechanical findings fixed (path constants defined by tuple
  unpacking, an import inside a function); none left.
- vol.ipynb executed top to bottom in place: 5.8 minutes now that jobs/build_features.py builds the
  documents and panel (17 minutes before, peak memory 8.6 GB). No cell reads a results/ file it did not
  write in the same run.
- Fresh-folder test (milestone: end of Phase 1b): **PASSED**, run by the student in
  .fresh/20261123-182457 (vol.ipynb, src, checks, data symlink): all 20 code cells executed, zero errors,
  and the same canary results as the in-place run (panel 19,928 and 22,885 rows, R7 and R7u documents
  19,371 and 22,032 rows, max change 0 at both cutoffs; ALL CANARIES PASS).
- Aggregates: results/p1_{link_coverage, panel_overview, news_funnel, target_checks, price_checks,
  timestamps, earnings_timing, earnings_hours, year_masking, masking_leftovers, entity_names,
  novelty_missing, novelty_options}.csv. Firm-level files only in results/private/ (masking_check.md,
  entity_name_history.csv).
- Leakage auditor (items 1-4, 8, 12, 14; the link's point-in-time logic under 12). First run: "VERDICT:
  ISSUES FOUND" (tie-break by link length; membership tested on different days): fixed. Second run:
  "VERDICT: ISSUES FOUND" (ticker names from any date): fixed. Third run: **VERDICT: CLEAN**. Its notes:
  RavenPack's mapping dates and entity names are used as records made at the time, which code cannot
  verify (data vintage); the canary cannot scramble the link map or the alias table (news.parquet
  already carries permno, aliases are static), so those two rest on code review and the tests in
  tests/test_link.py and tests/test_phase1b.py.

## Open questions for the design freeze (all decided on 2026-11-23: see decisions.md Section B)
1. **Share codes.** Section B keeps 10/11, which drops about 49 S&P members per week (share code 12
   foreign-incorporated ~23, 18 REITs ~22). Keep, or add 12 and/or 18?
2. **Novelty rule** (table above), and what to do with no-event rows (39.8% of filtered rows).
3. **Relevance 90 vs 75** (75-89 is 4.7%-9.9% of rows).
4. **News coverage shift.** No-news share 13%-14% in 2018-2021 vs about 2% around it, and more news in
   2022-2023 (two test years). log1p(n_news) and no_news absorb the level only within each fit window;
   consider whether text features should be scaled relative to a firm's own trailing news volume.
5. **Earnings timing.** Use the effective date (next trading day if after 16:00 or on a non-trading day)
   for earn_next / earn_last? It moves 0.40% of timed announcements to another week (corrected).
   (Decided at the freeze: yes.)
6. **Turnover** (share volume vol is in prices.parquet): add a turnover feature to R1, or not.
7. **Leftover year forms** (years 2030+, day-first dates, product names with years): accept, or extend
   the rule.
8. **Very large firm-weeks** (99th percentile 139-239 headlines, maximum about 2,300): the LLM sees the
   top 40 anyway; does tf-idf / embedding averaging need a cap?
9. Delisting returns ignored (140 member-weeks); post-LLM-cutoff test not possible (CRSP daily ends
   2024-12-31). Both for the limitations row.
