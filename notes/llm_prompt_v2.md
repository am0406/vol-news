# LLM labeling, prompt v2 (decisions.md Section C, 2026-11-25)

v2 = v1 (notes/llm_prompt_v1.md, with its amendments 1-5) plus two clarifications in the system prompt,
written by the student after reading the v1 pilot's spot check (results/private/spot_check.md). The
prompt was redesigned on the pilot's 2010-2018 firm-weeks only; no test-year text or answer was seen.

## What changed
- System prompt: a "Clarifications" paragraph after the event list (the only change):
  (a) insider share purchases or sales and other routine filings are routine_other, not
      management_change, unless an executive actually joins or leaves;
  (b) "Files 8K" alerts are classified by what the headline says the filing is about, otherwise
      routine_other.
- Unchanged: the model (claude-haiku-5-5), the schema, the arms (H0 for the full runs), the headline
  selection (40, highest relevance first, shown in time order), the user message, the custom_ids,
  the features, the R7u variant (the same one-sentence swap as v1).

## Pilot v2
- Arm H0 only, on the same 1,000 firm-weeks (data/llm/v1/pilot/sample.csv, seed 35137); cached under
  data/llm/v2/pilot_H0. H1 is not rerun (its v1 answers stay the reference for H0-vs-H1 agreement)
  and the recognition probe's v1 result stands (notes/llm_probe_v1.md; its own prompt).
- The report adds v2-vs-v1 H0 agreement. The gates (Section C, 2026-11-24; cost gate $38 since
  2026-11-25) are rerun on the v2 H0 answers. A new spot check: 20 v2 H0 answers (seed 35137) outside
  H001-H100 and outside the 20 firm-weeks of the v1 spot check (results/private/spot_check_v2.md).
- The full R7 run uses v2 and reuses the v2 pilot's H0 answers (identical requests, never resent).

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
Clarifications:
  Insider share purchases or sales and other routine filings are routine_other, not
  management_change, unless an executive actually joins or leaves.
  "Files 8K" alerts: classify them by what the headline says the filing is about (for example
  "Files 8K - Changes Exec Mgmt" is management_change); if it says nothing more, routine_other.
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
