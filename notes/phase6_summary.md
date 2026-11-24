# Phase 6 summary (parts that need no LLM): subsamples and interpretation

Date: 2026-11-24. results-freeze is NOT tagged (it waits for the LLM decision). Pre-specified subsamples
only (decisions.md); no Tier 3 rung beyond the promoted R10 / R10b.

## Pre-specified subsamples (results/p6_subsamples.csv; gain vs R2, Clark-West t vs R2 for text rungs)
- R4 (tf-idf): positive in news weeks (+0.056%, CW t 4.27), other weeks (+0.110%, t 4.84), every size
  third (+0.037% to +0.066%, t 3.3-3.7), excluding 2020 (+0.106%, t 4.38) and 2022 (+0.018%); negative
  in earnings weeks (-0.469%, t -0.13) and in 2020 (-0.116%). Text helps least exactly when volatility
  news matters most (earnings weeks, 2020).
- R6 (embeddings): small everywhere; its best are earnings weeks (+0.057%, t 2.16) and small firms
  (+0.074%, t 2.07); about zero otherwise.
- R3 (dictionary): negative or zero in every subsample (t -2.13 in 2020).
- R8 (no LLM): below R4 in most subsamples; -0.332% in earnings weeks.
- No-news weeks: every residual text rung equals R2 by construction (gain 0).
- R10b (network, no text) beats R2 in every subsample, most in earnings weeks (+12.5%); R10 (plus
  embeddings) is below R10b in every subsample.
- R1 vs R2 (news volume): R2 is better in news weeks and large firms but worse in no-news weeks
  (R1 +0.94% there): the no_news / news_rel terms do not travel well across years.

## Interpretation
- Top 20 tf-idf terms of the last refit (test year 2023 fit; p6_top_terms_R4_last_fit.csv; stemmed).
  Higher volatility: "resum trade" / "xfirmx resum" / "resumpt" (trading resumes after a halt), "target
  cut", "upsid", "maintain", "cfra", "quot", "ffo", "steel"; lower: "hot stock", "announc investig",
  "store sale", "acquisit", "buyout", "merger", "propos sale", "sale compani", "xfirmx cut".
  Several top terms are company or source names (micron, alexion, regeneron, lyondellbasel,
  exxonmobil, heinz, natl semiconductor, wm; marketwatch, barron): other firms named in a headline, or
  masking leftovers. Either way they act as firm or source markers, which fits the placebo result
  (tf-idf's gain is mostly firm vocabulary).
- Slope on a negative weekly return (ret_w + ret_w_neg; p6_negative_return_slope.csv): about -0.93 in
  the 2019-2022 fits (R1 and R2 alike) and -1.54 in the 2023 fit, whose training window first includes
  the 2020 crash weeks: a 1% weekly loss raises next week's log volatility by about 0.009 before 2023 and
  0.015 after. The slope on positive returns (ret_w alone) shrinks from about -1.9 to -1.1.
- Headlines behind the 20 largest R4 text corrections: results/private/r4_largest_corrections.md
  (firm-level text: private).

## Checks
Canaries: ALL CANARIES PASS (network canary rerun on commit 7ff20c6; code unchanged since). audit_prep:
no mechanical findings, 0 of 27 numbers untraced. Leakage auditor: **VERDICT: CLEAN**. Its checks:
the coefficients are paired with the right terms (jobs/walk_text.py and the notebook load the same
term list in the same order), and whether the company-name terms are the focal firm's own names (next
paragraph).

## For the student
- MASKING GAP (decision needed): most occurrences of five top company-name terms sit in the focal
  firm's own documents: regeneron 85% of 4,007 headlines, exxonmobil 84% of 4,895, alexion 77% of
  1,510, heinz 65% of 2,624, micron 61% of 5,927. The alias rules miss short and fused forms ("Micron"
  for Micron Technology, "ExxonMobil" for Exxon Mobil). So some focal-firm names reach the text models
  (tf-idf can partly identify the firm, which fits the placebo result), and they would reach the LLM's
  masked run (R7) too. Options: (a) keep the frozen masking and disclose it as a limitation; (b) add
  alias forms (e.g. the first word of a multi-word name when it is distinctive, and fused forms) and
  rebuild documents, blocks and every text rung, before any LLM full run. (lyondellbasel, natl
  semiconductor and wm matched nothing in this count because the stemmed term differs from the raw
  text; not evidence either way.)
- results-freeze tag waits for your LLM decision.
