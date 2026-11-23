# Data checklist (exact file names in data/raw/)

WRDS data is licensed: it stays in data/ (git-ignored) and is never uploaded anywhere else.
Menu names on WRDS may differ slightly from the ones below: pick the closest match and record what
you actually used in notes/phase1_summary.md. If a query is too large, split it by year.

## Route A: full WRDS account (Python)
Claude Code writes jobs/pull_wrds.py that produces the same files via SQL, after inspecting every
table with db.list_libraries(), db.list_tables() and db.describe_table(). Never guess names.

## Route B: WRDS Day Pass (website, about 24 hours)
Do items 1-3 first, run the Phase 1a prompt (a few minutes), then do items 4-7 with the code lists it
writes. Request the Day Pass when you can finish everything in one sitting.

| # | File in data/raw/ | WRDS dataset | Dates | Firms / filter | Variables |
|---|---|---|---|---|---|
| 1 | crsp_sp500_members.csv | CRSP, S&P 500 constituents (daily) | all | all | permno, start and end of membership |
| 2 | crsp_names.csv | CRSP, stock header / names history (stocknames) | all | all | permno, permco, name start and end dates, ncusip, ticker, comnam, shrcd, exchcd, siccd |
| 3 | rp_entity_map.csv | RavenPack, RPA 1.0 mapping files, entity mapping | all | companies | rp_entity_id, entity type, identifier type (CUSIP, ISIN, ticker), identifier value, valid-from and valid-to dates |
| 4 | crsp_daily.csv.gz | CRSP, daily stock file | 2009-01-01 to 2023-12-31 | upload data/interim/permnos.txt | permno, permco, date, return (ret), price (prc), shares outstanding (shrout) |
| 5 | rp_2009.csv.gz ... rp_2023.csv.gz (one per year) | RavenPack, RPA 1.0 equities (Dow Jones edition if listed separately) | 2009-12-28 to 2023-12-31 | upload data/interim/rp_entity_ids.txt; relevance >= 90 if the form allows | timestamp_utc, rp_entity_id, entity_type, entity_name, relevance, event_relevance, the novelty field (event_similarity_days or ens), event_sentiment_score, headline, rp_story_id, topic, group, type, category, news_type, source |
| 6 | ibes_actuals.csv | IBES, detail actuals, US, EPS, quarterly | announcements 2009-06-01 to 2024-03-31 | all US | ticker, cusip, oftic, pends, pdicity, anndats, anntims |
| 7 | ibes_crsp_link.csv | WRDS linking suite, IBES-CRSP link | all | all | ticker, permno, start and end dates, score |
| 8 | vix_fred.csv | FRED VIXCLS (not WRDS; Claude Code downloads it) | 2009-01-01 to 2023-12-31 | - | date, VIXCLS |

Fallback for 6-7 if IBES is unavailable: Compustat quarterly (gvkey, datadate, rdq) as comp_rdq.csv,
plus the CRSP-Compustat link table as ccm_link.csv.
