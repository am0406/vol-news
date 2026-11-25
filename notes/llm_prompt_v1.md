# LLM labeling, prompt v1 (part of the frozen design)

Any change to this file after the design freeze makes v2: new pilot, logged in decisions.md Section C.

## Requests
- Model: claude-haiku-5-5, Message Batches API (at most 100,000 requests or 256 MB per batch; most
  batches finish within an hour; results downloadable for 29 days; at the lowest usage tier the queue
  holds 200,000 requests, so submit batches one after another).
  Docs: https://platform.claude.com/docs/en/build-with-claude/batch-processing
- JSON through structured outputs: `output_config.format` with the JSON schema built from the Pydantic
  model below (`from anthropic import transform_schema`, then `transform_schema(WeekLabel)`), included
  in each request's params. Numeric min/max constraints aren't supported, hence the integer enums.
  Enum string casing isn't guaranteed: compare case-insensitively.
  Docs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
- One request per firm-week with news. max_tokens 200. custom_id: f"{permno}_{week_start:%Y%m%d}_{variant}"
  (variant m = masked, u = unmasked; must match ^[a-zA-Z0-9_-]{1,64}$).
- Input: the week's masked, deduplicated headlines in time order, capped at 40 (highest relevance first,
  then earliest). No dates anywhere in the prompt. The unmasked variant (R7u) restores the firm's name
  and nothing else.
- Cache: one JSONL file per batch under data/llm/v1/<variant>/; skip custom_ids already done.
- Pilot: 1,000 random 2010-2018 news firm-weeks on Haiku 5.5; ~~the first 300 also on claude-sonnet-5-5~~
  (removed by amendment 3); 100 hand labels (by the student, amendment 3). Report label distributions, H0-H1 agreement (Haiku-Sonnet before amendment 3) (exact and within 1
  on uncertainty; per event), Haiku-human agreement, mean tokens per request, projected full-run cost.
  The student signs off before any full run.

## Amendment, 2026-11-23 (before any labeling, so this stays v1)
Claude Haiku 5.5 thinks by default and thinking tokens count toward max_tokens, so "max_tokens 200"
alone could cut responses off before the JSON. The thinking setting is decided by the pilot, with
the rule fixed now (decided by the student):
- Pilot arms, on the same 1,000 firm-weeks:
  - H0: claude-haiku-5-5, thinking {"type": "disabled"}, output_config.effort "low", max_tokens 200.
  - H1: claude-haiku-5-5, adaptive thinking (the default; no thinking field sent), effort "low",
    max_tokens 1024.
  - ~~S~~ (removed by amendment 3): claude-sonnet-5-5 on the first 300, default adaptive thinking (no thinking field sent),
    max_tokens 4096. Sonnet 5.5 rejects thinking "disabled" with a 400: never send it there.
- Rule: the full runs use H0 unless H1 beats H0 on agreement with the 100 hand labels by at least
  5 percentage points (on events, or on uncertainty within 1), or H0 has more than 1% of responses
  cut off (stop_reason max_tokens) or unparseable. Report agreement, truncation rate, tokens and
  projected full-run cost for every arm.
- Smoke test (only if ANTHROPIC_API_KEY is in .env): 5 synthetic firm-weeks through H0 and H1.
- R7u (decisions.md, "R7u (unmasked) inputs"): original headlines; the system prompt sentence
  "The company's name and ticker are replaced with [FIRM]." becomes "The headlines show the
  company's real name; [FIRM] below refers to that company." Nothing else changes.

## Amendment 2, 2026-11-23 (before any labeling, so this stays v1)
Decided by the student:
- Inputs: years and dates are masked in the documents before prompting ([YEAR], [DATE]; rules in
  decisions.md "Years and dates in documents"), for R7 and R7u alike. R7u = original headlines with
  years and dates masked; the firm's name is the only difference from R7.
- Pilot rule: "agreement on events" is micro-averaged F1 over the 13 events (events either side
  tagged; events both mark absent ignored). The 5-point threshold applies to micro-F1 or to
  uncertainty within 1; a tie goes to H0. Exact-set agreement and per-event accuracy are reported
  as secondary.
- Final vs retried: in the pilot, truncated / refused / unparseable answers are final and counted;
  errored / expired / canceled requests are resent. In the full runs, a firm-week whose answer is
  truncated, refused or unparseable gets zeros for its label features plus llm_missing = 1, and the
  count is reported by year. The same rule applies to R7 and R7u.

## Amendment 3, 2026-11-24 (before any labeling; the model, prompt and schema the labels use are unchanged, so this stays v1)
Decided by the student (decisions.md Section C, 2026-11-24):
- No Sonnet: the S arm is removed from the pilot, and the LLM escalation rule is dropped. A full Sonnet
  run would cost about $1,700, so the escalation could never be met under the $100 cap.
- The pilot runs H0 and H1 on the same 1,000 firm-weeks. The H0-vs-H1 rule (amendments 1 and 2) is
  unchanged and is judged against the 100 hand labels, which the student makes blind (sheet:
  results/private/hand_label_sheet.md). H0-vs-H1 agreement is reported as a secondary check, in place
  of Haiku-Sonnet agreement.

## Amendment 4, 2026-11-24 (before any labeling; model, prompt and schema unchanged, so this stays v1)
Decided by the student (decisions.md Section C, 2026-11-24):
- The full runs use H0 whatever the pilot rule says: the H1 full run's upper bound ($100.41) is over the
  $100 cap. The pilot still runs H1 and reports the rule's verdict; H1 beating H0 by 5 or more points of
  events micro-F1 against the hand labels is reported as a limitation.
- All 100 hand labels are kept; agreement with them is reported with 95% bootstrap intervals.
- The recognition probe keeps H1's settings (an upper bound on recognition).
- The full R7 run reuses the pilot's cached H0 answers (identical requests only) and never resends them.

## Amendment 5, 2026-11-24 (before any labeling; model, prompt and schema unchanged, so this stays v1)
Decided by the student (decisions.md Section C, 2026-11-24): hand labels are deferred, not required
before the pilot. The pilot report keeps H0-vs-H1 agreement, truncated / unparseable shares and the
recognition probe, and adds the hand-label comparisons only once labels exist (from the cache, no new
API call). H001-H100 stay reserved: no AI answer for those firm-weeks is shown anywhere. A spot check of
20 random H0 answers outside H001-H100 goes to results/private/spot_check.md.

## Features (R7 and R7u)
13 event dummies, uncertainty, tone, abs(tone), material, pending. Weeks without news: zeros plus
no_news.

## Schema
```python
from typing import Literal
from pydantic import BaseModel

Event = Literal["earnings_results", "guidance_change", "analyst_action", "litigation_legal",
                "regulatory_government", "mna_deal", "management_change", "product_news",
                "operational_disruption", "financing_capital", "labor",
                "macro_or_market_only", "routine_other"]

class WeekLabel(BaseModel):
    events: list[Event]
    uncertainty: Literal[0, 1, 2, 3, 4]
    tone: Literal[-2, -1, 0, 1, 2]
    material: Literal[0, 1, 2]
    pending: bool
```

## System prompt
```
You label business news for an academic study. You will see every headline about one company
from one week. The company's name and ticker are replaced with [FIRM]. Describe only what the
headlines themselves say. Do not use outside knowledge about what happened later, and do not
predict stock prices or volatility.

events: every category that applies (it can be empty).
  earnings_results: reported results
  guidance_change: outlook raised, cut, or withdrawn
  analyst_action: rating or price-target changes
  litigation_legal: lawsuits, settlements, court rulings
  regulatory_government: investigations, fines, approvals, policy
  mna_deal: mergers, acquisitions, divestitures, stake changes
  management_change: executive or board changes
  product_news: launches, approvals, trial results
  operational_disruption: recalls, accidents, outages, cyberattacks, supply problems
  financing_capital: debt or equity issuance, buybacks, dividends
  labor: strikes, layoffs, union news
  macro_or_market_only: market roundups or macro news with nothing specific to [FIRM]
  routine_other: anything else routine
uncertainty: how much unresolved uncertainty about [FIRM]'s business or value the headlines reveal.
  0 = nothing new or routine, 1 = minor, 2 = notable, 3 = major, 4 = extreme (for example fraud
  allegations, bankruptcy risk, a sudden CEO exit, a failed pivotal drug trial).
tone: direction of the news for [FIRM], from -2 (very negative) to 2 (very positive).
material: 0 = no firm-specific news (roundups, routine filings, passing mentions),
  1 = minor firm news, 2 = major firm news.
pending: true if any headline describes an outcome that is still unresolved (an investigation
  opened, a deal announced but not closed, a ruling or vote still to come).

Example 1
Headlines: [FIRM] declares quarterly dividend || Stocks to watch: [FIRM], others
Label: {"events": ["financing_capital", "macro_or_market_only"], "uncertainty": 0, "tone": 0,
        "material": 1, "pending": false}

Example 2
Headlines: [FIRM] faces DOJ antitrust probe || [FIRM] CFO to step down, search under way
Label: {"events": ["regulatory_government", "management_change"], "uncertainty": 3, "tone": -2,
        "material": 2, "pending": true}
```

## User message
```
Headlines:
1. <first headline>
2. <second headline>
...
```
