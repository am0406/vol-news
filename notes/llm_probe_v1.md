# Recognition probe v1 (pilot diagnostic; decisions.md Section C, 2026-11-24)

Written before any LLM request was sent. Separate from the frozen labeling prompt (notes/llm_prompt_v1.md
is unchanged). Any change to this file before the probe runs is logged in Section C; after it runs,
a change makes v2.

## Question
How often can the model name the hidden company from masked headlines alone? Masking hides names,
tickers, years and dates, but distinctive events can give a firm away. The share answered correctly
measures that.

## Sample
The first 200 firm-weeks of the pilot's seeded random order (data/llm/v1/pilot/sample.csv, order 1-200;
seed 35137; news weeks of 2010-2018). Their masked documents (headline_masked), with the same selection
as R7: at most 40 headlines, highest relevance first then earliest, shown in time order.

## Model and settings
claude-haiku-5-5 with arm H1's settings (adaptive thinking, effort low, max_tokens 1024), so the probe
gives an upper bound on recognition whatever thinking setting the pilot picks for the labels. Message
Batches API, structured output (JSON schema below), cached per custom_id `<permno>_<YYYYMMDD>_probe`
under data/llm/v1/pilot_probe/; the cost counts against the $100 cap (same ledger).

## Prompt (verbatim; vn.llm.PROBE_SYSTEM)
System:
> You will see headlines about one publicly traded US company from one week. The company's name and
> ticker are replaced with [FIRM], and years and dates are replaced with [YEAR] and [DATE]. Which
> company is [FIRM]? Give your best guess of its name and stock ticker. If you cannot tell, answer
> "unknown" for both.

User: the same "Headlines:" numbered list as R7 (vn.llm.user_message).

Output schema: {"company": string, "ticker": string}.

## Scoring (vn.llm.score_probe)
- correct: the answered ticker (upper case, "$" and exchange prefix removed) equals any CRSP ticker the
  firm ever had, OR the answered company name is matched by the firm's own alias rules (vn.masking:
  every alias of the firm, any valid_from, the fused and short forms included).
- unknown: the company answer is "unknown" (or empty) and the ticker answer is "unknown" (or empty).
- Anything else (another firm, a malformed or failed answer) is wrong.
Reported (aggregate, results/): n, share correct, share unknown, share wrong; per-firm-week answers only
in results/private/.
