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
- Pilot: 1,000 random 2010-2018 news firm-weeks on Haiku 5.5; the first 300 also on claude-sonnet-5-5;
  100 hand labels from the group. Report label distributions, Haiku-Sonnet agreement (exact and within 1
  on uncertainty; per event), Haiku-human agreement, mean tokens per request, projected full-run cost.
  The student signs off before any full run.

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
