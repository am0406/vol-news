# Phase 2 summary: design freeze

Date: 2026-11-23. Every notes/decisions.md Section B row is CONFIRMED by the student; src/vn/config.py
holds the frozen dates and constants; frozen at commit 68c2270a05e9471466195d34095172969b2896e1 (git tag
`design-freeze`). No model has been fit.

## Decisions recorded (Section B)
1. Universe: share codes 10, 11, 12, 18 (48 and 72 out).
2. Novelty: rule R1 (drop event_similarity_days < 1; keep rows with no event), then exact duplicates.
3. Relevance >= 90 (75 is Tier 3).
4. R2 news volume: news_rel = log1p(n_headlines) minus the week's mean across the universe at W, plus
   no_news; results also reported by year.
5. earn_next / earn_last on the effective date (next trading day if after 16:00 Eastern or on a
   non-trading day; Compustat-only dates and dates beyond the trading calendar keep their raw date).
6. R1 turnover: log of average daily vol / (shrout * 1000) over the last 5 and 21 trading days.
7. Years masked 1990-2039; remaining leftovers accepted and disclosed.
8. No headline cap for tf-idf and embeddings; the LLM keeps 40.
9. Known limitations row extended (delisting returns, no post-cutoff test, coverage shifts).
10. API fallback (deadline Saturday Nov 28 2026): without the full LLM runs, Q2/Q3 "not run (no API
    access)" and R8 = R3 + R4 + R6.
11. All PROPOSED rows confirmed; added: LLM escalation (Sonnet +10 pp micro-F1 -> student decides),
    Tier 3 R10 / R10b (small feed-forward network with a same-architecture control); Benchmark,
    News volume, Universe, News filters, Years and dates, Text blocks and Specifications tried rows updated.

## Rebuilt under the frozen design (details: notes/phase1_summary.md, "After the design freeze")
Panel 362,177 firm-weeks (772 permnos, 496.1 per week); documents 4,785,653 headlines in 342,958
firm-weeks; corr(y, rv_w) 0.4932 overall (0.3015-0.6433 by year); mean y higher in earnings weeks every
year. Canary on the frozen features (turnover, news_rel, effective earnings dates are in r2_cols):
panel PASS (20,392 and 23,631 rows, max change 0), R7 and R7u documents PASS (19,597 and 22,397 rows, 0).
vol.ipynb runs in about 2 minutes.

## Corrections made on the way (reported, not hidden)
- Earnings timing in Phase 1b: "effective date in another week 1.95%" was wrong (2024 dates beyond the
  trading calendar were clamped onto 2023-12-29); the right value is 0.40% of timed IBES announcements.
  Section B and the Phase 1 summary carry the corrected number; effective_dates keeps raw dates beyond the
  calendar (tested).
- The novelty diagnostics briefly measured rules after the frozen R1 filter; they now use the filters
  without the novelty rule, and the frozen rule's row matches the rebuilt documents exactly.
- Synthetic data: new fields are drawn from separate random streams, so earlier synthetic results
  (pre-data tests) are unchanged.

## Checks
leak_lint 0 blocking; pytest 101 passed, 1 skipped (live LLM smoke test: no API key); selftest ALL CHECKS
PASSED; audit_prep no mechanical findings. Leakage auditor: **VERDICT: CLEAN**. The fresh-folder test is
not a milestone for this phase (next: the results freeze).

## Next
Phase 2b (LLM pilot, sign-off, full runs; embeddings) and Phase 3 (walk-forward on real data). The API
fallback deadline is Saturday Nov 28 2026.
