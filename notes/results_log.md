# Results log: every experiment, including failures

| Date | Phase | Spec # (decisions.md) | What was run | Key numbers | Kept, dropped or diagnostic | Commit |
|---|---|---|---|---|---|---|
| 2026-11-23 | pre-data | - (synthetic only) | Harness tests on synthetic data: planted block in tfidf, emb, llm_m in turn; 3-permutation placebo; canary at 2020-06-01 and 2022-03-07 plus a planted-leak negative control | Planted gain 0.047-0.097, CW t 31-41; noise abs(gain) <= 0.0001, CW t <= 0.76; placebo gains about 0; canary PASS (max change 0), leak control FAIL as intended | diagnostic (tests the machinery; no real data) | pre-data commit |
