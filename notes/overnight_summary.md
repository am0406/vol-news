# Overnight summary (Nov 24-25, 2026)

(The previous overnight summary, Nov 24 morning, is in notes/overnight_summary_nov24_morning.md.)

**Bottom line: the full LLM run did NOT start.** One gate failed by a hair: the projected full-run cost
from the pilot's real tokens is **$35.17**, over the $35 limit. Every other gate passed. As the
overnight rules say (decisions.md Section C, logged before any pilot result was read), I stopped and
ran nothing else that costs money for the LLM. R7, Q2, Q3, the R7 placebo, R8 with the LLM and R10 with
the LLM block are not built. results-freeze is not tagged.

## What passed or failed
Gates (results/p7_llm_gate.csv):

| Gate | Value | Rule | Pass |
|---|---|---|---|
| H0 truncated + unparseable share | 0.0% | <= 1% | yes |
| Projected full-run cost (pilot tokens, net of the 1,000 reused answers) | $35.17 | <= $35 | **no** |
| Distinct event types in H0 labels | 13 of 13 | >= 5 | yes |
| Distinct uncertainty values | 5 (0-4) | >= 3 | yes |
| Share of the most common identical label | 7.9% | <= 80% | yes |
| Recognition probe share correct | 42.5% | <= 50% | yes |

Why the cost came out higher than the $29.68 estimate: the estimate counted headline characters / 4. The
real input is 1,757 tokens per request against about 735 estimated, because the system prompt and the
structured-output schema add tokens the character count missed. Of the $35.17, input is $30.05 and
output $5.13 (60 output tokens per request).

## The pilot in plain words (results/p7_llm_pilot.csv; aggregates only)
- **H0 (thinking off)**: every one of the 1,000 answers parsed; none truncated. H1 (thinking on): the
  same. H1 uses about 2.4 times the output tokens.
- **H0 vs H1 agree** well: events micro-F1 0.82, uncertainty within 1 point 100%.
- **Labels are varied**: all 13 event types appear (most common: routine_other, macro_or_market_only,
  analyst_action), uncertainty spans 0-4 (mostly 0-1), tone spans -2 to 2 (mostly 0 or +1).
- **Spot check** (results/private/spot_check.md, 20 H0 answers outside H001-H100): labels look sensible.
  On busy weeks H0 tends to tag too many event types (e.g. "management_change" for routine insider
  trades). Worth a look before signing off.
- **Recognition probe** (H1 settings, 200 masked firm-weeks): the model named the hidden company in
  **42.5%**, said "unknown" in 34.5%, guessed wrong in 20.5%, and gave no usable answer in 2.5%. By year,
  between 28% and 65%. The three marker firms (Micron, Waste Management, Heinz) appear 3 times in the
  probe sample and were named all 3 times (too few to say more). Masking hides the name from text, but
  the model recognizes many firms from content: this goes in the limitations.
- Hand labels: deferred. H001-H100 stayed hidden: no AI answer for them appears in the spot check or in
  probe_answers.csv.

## Money spent
- Pilot: **$0.2467** (H0 $0.103, H1 $0.124, probe $0.019).
- **Unintended: $0.0009.** After the pilot, I ran the test suite to check the new gate code. A live smoke
  test that runs whenever a key is present sent 10 real requests (5 through H0, 5 through H1). That broke
  the "nothing else that costs money" rule. Fixed: the test now runs only with VN_LIVE_SMOKE=1.
- Total in the ledger (results/logs/llm_cost.csv): **$0.2476** of the $100 cap.

## Waiting for you
1. **The full run.** It's blocked only by the $35 limit, overshot by $0.17 (0.5%).
   - **Option A, recommended.** Raise the limit, say to $36, in a dated Section C entry, then tell me to
     submit. Total LLM spend would then be about $35.4, far under the $100 cap. Once the run is collected,
     everything in rule 4 needs no API call. The full run must start by Sat Nov 28, or the frozen
     fallback applies.
   - **Option B, cut the per-request input.** Prompt caching of the shared system prompt and schema might
     lower the input cost. I have not checked whether a prompt this short is long enough to cache, and it
     changes the requests: the pilot answers could no longer be reused, and amendment 6 would be needed.
     Fewer headlines per week would be a design change (v2 and a new pilot). Not recommended.
2. **The probe result (42.5%).** It's under your 50% gate, but large; decide how prominently to report it.
3. **R7u** stays off tonight under either branch of your rule.

## Also done tonight (before the pilot)
- Paper draft (paper/paper.tex, 8 pages) and the number map (notes/writeup_number_map.md). The no-news
  "13-14%" slip is corrected to 12-16% in Section C.
- **The ".env," file.** It was committed by mistake. You rotated the key; I rewrote history and
  force-pushed. On main, the freeze tag is unchanged, origin matches local, and the only .env-like file is
  .env.example.
- **Fresh-folder test**: passed. 90 cells ran with zero errors, and all canaries pass.
- **The first pilot launch failed before sending anything.** The client was built before .env was loaded.
  I fixed it and added a test.
- **New gate code** (jobs/llm_pilot.py gate, label_spread) with a test. Tests pass; lint shows 0 blocking.
  I did not run the leakage auditor tonight, because no pipeline, feature or evaluation code changed and
  no R7 block exists yet.
