# Phase 1a summary: link S&P 500 permnos to RavenPack entities

Date: 2026-11-23. Route A (WRDS account; password from ~/.pgpass through the driver, username
from .env through python-dotenv; neither file was read).

## WRDS tables actually used
| Checklist item | WRDS table | File in data/raw/ | Rows |
|---|---|---|---|
| 1 S&P 500 constituents | `crsp.dsp500list` (permno, start, ending) | crsp_sp500_members.csv | 2,064 |
| 2 CRSP names history | `crsp.stocknames` (permno, permco, namedt, nameenddt, ncusip, ticker, comnam, shrcd, exchcd, siccd, shrcls, cusip) | crsp_names.csv | 83,280 |
| 3 RavenPack entity mapping | `ravenpack_common.rpa_entity_mappings`, entity_type = COMP (rp_entity_id, entity_type, data_type, data_value, range_start, range_end) | rp_entity_map.csv.gz | 1,634,029 |

Legacy CRSP tables (not the `_v2` CIZ tables) because only they carry ncusip and shrcd; they run
through 2024-12-31, past the 2023 sample end. RavenPack identifier types for companies: COMPANY,
TICKER, NAME, LISTING, ISIN, COUNTRY, SEDOL, ENTITY_NAME, CUSIP (115,336 rows, 9 characters), MIC.
Empty range_end (51% of rows) means still valid. Pulled by `jobs/pull_wrds.py` (columns checked
with describe_table first; item 3 in 330 chunks, kept under data/raw/_parts_rp_map/).

## RavenPack check (account access confirmed)
- Libraries visible: ravenpack_common, ravenpack_dj, rpna, ravenpack_trial, rpnasamp.
- Equities with headline text: `ravenpack_dj.rpa_djpr_equities_YYYY`, one table per year, 2000-2026
  (Dow Jones edition, as the checklist asks; about 11.3 million rows in 2015). 1,000-row samples from
  2010 and 2023: headline non-null 100% (mean length 57 and 94 characters), relevance non-null 100%,
  every sampled row entity_type COMP.
- Novelty fields: `event_similarity_days` (non-null in 25% and 17% of the samples; empty probably
  means no similar earlier story) and `event_similarity_key`; no `ens` field in this edition. The
  novelty rule is proposed in Phase 1b, from RavenPack's field definitions.
- Other useful fields for Phase 1b: timestamp_utc, rp_story_id, rp_entity_id, entity_name,
  relevance, event_relevance, event_sentiment_score, topic, group, type, category, news_type,
  source_name.

## Link rule (src/vn/link.py, jobs/build_link.py)
1. Members: 811 spells, 800 permnos with any membership day in 2009-12-28..2023-12-31
   (config LINK_WINDOW); their 1,765 CRSP name records overlapping the window.
2. CUSIP: ncusip (8) = first 8 of RavenPack's 9-character CUSIP, date ranges overlapping. Every
   match is kept with its own dates, because one CUSIP can map to two entities over time (a firm
   re-registered by RavenPack around a merger: keeping one entity per name record left a 2-year hole
   for one large firm in a first version).
3. Ticker fallback: ticker + overlapping dates, **accepted only if the names agree** (name_key:
   parenthetical notes and legal suffixes removed, letters only, first 6, against any RavenPack NAME
   or ENTITY_NAME of the entity, so renamed firms still pass). Without the name check, ticker reuse
   across exchanges produced 4 wrong links among 9 ticker-linked pairs (e.g. a utility linked to a
   pharmacy chain); 2,003 ticker candidates are rejected by it.
4. Each member-week uses exactly one entity: among the links covering that Monday, CUSIP before
   ticker, then the longer link (`link_weekly.parquet`: this map assigns news to permnos).
Diagnostics: 1,762 of 1,765 name records have a CUSIP link; 1 record has no link at all; no permno
has two CUSIP entities at once; 7 entities cover two permnos at once, all 7 pairs share a permco
(share classes, resolved later by one permno per permco).

## Match rate by year (results/p1a_match_rates.csv; target 95%+)
| year | member firm-weeks | linked | by CUSIP | by ticker |
|---|---|---|---|---|
| 2010 | 25,999 | 99.43% | 99.42% | 0.01% |
| 2011 | 25,999 | 99.58% | 99.38% | 0.20% |
| 2012 | 26,499 | 99.69% | 99.52% | 0.17% |
| 2013 | 26,000 | 99.80% | 99.30% | 0.50% |
| 2014 | 26,060 | 99.99% | 99.60% | 0.39% |
| 2015 | 26,148 | 99.98% | 99.58% | 0.40% |
| 2016 | 26,247 | 99.95% | 99.56% | 0.40% |
| 2017 | 26,260 | 99.99% | 99.59% | 0.40% |
| 2018 | 26,767 | 99.99% | 99.78% | 0.21% |
| 2019 | 26,261 | 100.00% | 99.82% | 0.18% |
| 2020 | 26,260 | 99.98% | 99.98% | 0.00% |
| 2021 | 26,260 | 99.99% | 99.99% | 0.00% |
| 2022 | 26,192 | 99.99% | 99.99% | 0.00% |
| 2023 | 26,158 | 99.98% | 99.98% | 0.00% |
The six ticker-linked pairs left were each checked by name: all are the right firm. 429 member
firm-weeks (0.12%) in 34 permnos have no link.

## Spot check (firm-level table in results/private/p1a_spot_check.csv)
AAPL, MSFT, JPM, XOM, JNJ, WMT, BA, GE, META (found under FB before 2022) and GOOGL (and both GOOG
permnos): every one is linked by CUSIP in 100% of its member weeks, to exactly one entity.

## Written
- data/interim/link.parquet (3,526 candidate links), link_weekly.parquet (367,110 member-weeks)
- data/interim/permnos.txt: 800 permnos (all members in the window, for the CRSP daily pull)
- data/interim/rp_entity_ids.txt: 787 entities (those used in some member-week, for the RavenPack pull)
- results/p1a_match_rates.csv (aggregates only); tests/test_link.py (one CUSIP two entities over
  time, ticker fallback with a renamed firm, name check rejecting a foreign or unrelated ticker,
  match rates)
Checks: leak_lint 0 blocking; pytest 88 passed, 1 skipped (live LLM smoke test: no API key);
audit_prep: no mechanical findings. No leakage-auditor run: this phase touches no timing, feature,
text-fitting, tuning or evaluation code (CLAUDE.md).

## For the student
- Confirm the **name check on ticker links** (my addition to "ticker-plus-dates fallback").
- Phase 1b: the clean frames should follow CRSP's names (`nameenddt`, members' `ending`); the
  synthetic frames used `nameendt` and `end`. build_data.py or the synthetic generator must be
  aligned before build_panel runs on real data.
- Phase 1b: news is pulled for rp_entity_ids.txt and assigned to permnos through
  link_weekly.parquet (entity used that week), not through the raw link rows.
- Next pulls (items 4-7): CRSP daily for permnos.txt; ravenpack_dj.rpa_djpr_equities_2009..2023 for
  rp_entity_ids.txt (2009 only from 2009-12-28); IBES actuals and the IBES-CRSP link.
