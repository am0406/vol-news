# Phase 2b summary: LLM labels and embeddings (IN PROGRESS: part 1 of 2)

Part 1, 2026-11-24 (no API key yet; nothing sent to the API). Sonnet was removed from the pilot the
same day (decisions.md Section C): the pilot runs H0 and H1 only. Part 2 (pilot, sign-off, full runs) waits
for the key in .env, the Console spend limit and the student's 100 hand labels.

## Done
- Jobs read the frozen documents (data/clean/docs.parquet) by default.
- Cost cap ($100, decisions.md "LLM design") confirmed in jobs/llm_label.py with tests: ledger
  (results/logs/llm_cost.csv), refusal of any batch whose projection would take spend + in-flight
  projections over the cap, hard stop on the usage-limit error (never retried; client max_retries=0).
  Added: an HTTP 402 billing error is the same hard stop (before, it was not retried but exited without
  reporting spend). Config batch prices match current pricing (claude-haiku-5-5: $0.05/$0.25 per million tokens,
  50% of standard).
- Embeddings (R6): Mac GPU (mps) with a cpu fallback. Timing on 10,000 headlines: mps 876/s, cpu 565/s.
  All 4,785,653 headlines (3,390,519 unique) embedded year by year (resumable per year; about 5 hours of
  wall time because the Mac slept during 2013, 2014 and 2016; about 6 minutes per year otherwise).
  data/blocks/emb.parquet: 342,958 firm-weeks x 384, no missing values, matches the panel's news rows
  exactly (0 news rows without a block row, 0 no-news rows with one).
- vn.blocks.build_block (architecture step): joins a weekly block (emb, later llm_m / llm_u) to the
  panel's rows, no-news rows exactly 0, error if a news row has no block row.
- Canary (vol.ipynb 3.1), 60 firms, cutoffs 2020-06-01 and 2022-03-07: embeddings from scratch PASS
  (19,597 / 22,397 rows, max change 0); block join with timing ('week_start', 'gt', 0) PASS
  (20,392 / 23,631 rows, 0). ALL CANARIES PASS. The notebook now runs in about 7 minutes.
- Pilot sample (jobs/llm_pilot.py sample, seed 35137): 1,000 news firm-weeks 2010-2018 (468 firms,
  14,355 headlines; 5.6% have more than 40 headlines, so the cap binds there); first 100 in the blind hand-label sheet results/private/hand_label_sheet.md (system prompt
  verbatim, then exactly the user message the LLM gets, under H001-H100 only; tested against the real
  requests; no permno, date or model output). Template results/private/hand_labels.csv; validate with
  python jobs/llm_pilot.py check-hand.
- Checks: leak_lint 0 blocking; pytest 108 passed, 1 skipped (live LLM test: no key). The leakage
  auditor runs at the end of Phase 3 over everything since the design freeze.

## For the student
- Rough cost before the pilot (characters / 3-4 per token, output 60-200 tokens): two full H0 runs
  about $35-70. Two full Sonnet runs would be about $1,700 (the reason Sonnet was removed); H1 could
  be tight if it thinks a lot. The pilot measures the real numbers.
- To do: the 100 hand labels; the key in .env; the Console spend limit. Deadline for the full runs:
  Saturday Nov 28 2026 (API fallback).
