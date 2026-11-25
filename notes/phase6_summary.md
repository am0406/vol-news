# Phase 6 summary (parts that need no LLM): subsamples, interpretation, masking fix, shock weeks

Date: 2026-11-24 (updated after the masking fix). results-freeze is NOT tagged (it waits for the LLM
decision). Pre-specified subsamples only (decisions.md); the shock weeks are an exploratory addition,
logged in Section C before anything was computed.

## The masking fix (decisions.md Section C, 2026-11-24; student option b)
The first Phase 6 run found focal-firm names that the frozen alias rules missed. Two derived alias
kinds were added (vn.masking.derived_aliases), and documents, the lm / tfidf / emb blocks, R3, R4,
R4en, R6, R8 (no LLM), R10 and the 20 R4 placebos were rebuilt:
- fused or hyphenated forms of multi-word names (ExxonMobil, Wal-Mart, Bristol-Myers): 1,450;
- single name words that mark the firm in the 2010-2018 documents (Micron, Regeneron, Verizon,
  Disney), or rare names first used after 2018 (Truist): 222.
Leftovers (results/p6_masking_fix_leftovers.csv): the firm's own headlines that still hold a derived
word fall from 595,340 to 1,557 (the remainder are weeks before the name's valid_from). The five
flagged names now have 0 own-firm leftovers (Regeneron, ExxonMobil, Alexion, Heinz, Micron; before
58%-85% of their leftover headlines were the firm's own). The panel is unchanged (bit for bit), so R1,
R2 and R10b are untouched; 10.3% of masked headlines changed.

Before vs after (pooled gain vs R2, % of R2's MSE; Clark-West t; results/p6_masking_fix_rungs.csv):

| Rung | Before | After | CW t before | CW t after |
|---|---|---|---|---|
| R3 dictionary | -0.100% | -0.098% | -1.66 | -1.64 |
| R4 tf-idf (Q1) | +0.051% | +0.039% | 4.38 | 4.20 |
| R4 elastic net | +0.045% | +0.042% | 4.64 | 4.51 |
| R6 embeddings | +0.020% | +0.017% | 1.15 | 1.04 |
| R8 (no LLM) | +0.018% | +0.013% | 3.00 | 2.90 |
| R10 network + embeddings | +1.13% | +1.35% | 7.92 | 8.87 |

R4 placebo (20 permutations): before, the real gain ranked 2nd of 21 (placebo mean -0.005%, max
+0.054%); after, it ranks 1st of 21 (placebo mean -0.013%, max +0.027%: no placebo gains as much).
Its CW t ranks 3rd of 21 both times (placebo t's 1.39-5.96 after). So the leftover names were part of
what the placebos picked up as a firm marker; with them masked, the placebo gains fall and the real
gain sits above all of them, though it is smaller.

**Q1 (wording decided by the student, 2026-11-24):** "tf-idf adds a statistically significant but economically tiny gain over R2 (0.039% of squared error; Clark-West t 4.20). Against 20 within-firm placebos it ranks 1st of 21 on gain but 3rd on the Clark-West t, so the evidence for a timely-news component is weak; much of the signal reflects each firm's usual vocabulary." (Before the masking fix: +0.051%, Clark-West t 4.38, 2nd of 21 on gain and 3rd on the t.)

R10 vs R10b: R10 (+1.35%) is still significantly worse than R10b (+3.52%): DM t -3.55 (before -3.86).
The network's top-edge years are reported as they are (no further widening, your decision).

## Pre-specified subsamples (results/p6_subsamples.csv; after the fix)
- R4: positive in news weeks (+0.044%, CW t 4.13), other weeks (+0.093%, t 4.61), every size third
  (+0.023% to +0.050%, t 3.1-3.8) and excluding 2020 (+0.097%, t 4.13); 2022 +0.021% (t 1.27);
  negative in earnings weeks (-0.431%, t 0.37) and in 2020 (-0.135%). Text helps least exactly when
  volatility news matters most.
- R6: small everywhere; best in small firms (+0.073%) and earnings weeks (+0.057%).
- R3: negative or zero in every subsample. R8 (no LLM): below R4 in most subsamples.
- No-news weeks: every residual text rung equals R2 by construction.
- R10b beats R2 in every subsample (most in earnings weeks, +12.5%); R10 is below R10b in every one.

## Interpretation (after the fix)
- Top tf-idf terms of the last refit (2023 fit; p6_top_terms_R4_last_fit.csv; stemmed). Higher
  volatility: trading resumptions ("resum trade", "xfirmx resum", "resumpt"), "target cut", "maintain",
  "cfra", "steel", "ffo", "xfirmx upsid"; lower: "hot stock", "announc investig", "store sale",
  "acquisit", "buyout", "merger", "xfirmx deal", "propos sale". The company names micron, alexion,
  regeneron, exxonmobil, heinz and lyondellbasel are gone from the list. Still there: the sources
  marketwatch and barron; "natl semiconductor" (mostly other firms' headlines: 9% own-firm); and three
  focal-firm markers outside the fix's scope (next section).
- Slope on a negative weekly return (ret_w + ret_w_neg; p6_negative_return_slope.csv; unchanged, R1 and
  R2 do not use the documents): about -0.93 in the 2019-2022 fits and -1.54 in the 2023 fit, whose
  training window first includes the 2020 crash weeks.
- Headlines behind the 20 largest R4 text corrections: results/private/r4_largest_corrections.md.

## EXPLORATORY: shock weeks (post hoc; Section C, 2026-11-24; results/p6_shock_weeks.csv)
Decided after seeing the main results, so not a headline result. Shock weeks use only information
known at W, ranked within week W's panel firms: (a) the prior week's return in the bottom 5% (6,197
test firm-weeks); (b) its absolute value in the top 5% (6,455). Saved forecasts, no refitting.

| Rung | (a) gain vs R2 | (a) t | (b) gain vs R2 | (b) t |
|---|---|---|---|---|
| R3 | +0.02% | 0.67 | -0.12% | -0.65 |
| R4 | +0.48% | 4.06 | +0.51% | 3.57 |
| R4 elastic net | +0.50% | 4.41 | +0.57% | 3.80 |
| R6 | -0.05% | -0.14 | -0.03% | -0.09 |
| R8 (no LLM) | +0.10% | 2.30 | +0.20% | 2.13 |
| R10b (no CW: no text) | +4.71% | - | +7.40% | - |
| R10 (CW vs R2; DM vs R10b) | +2.59% | 5.29; DM -1.62 | +5.16% | 7.65; DM -1.55 |

(R1 vs R2: +0.14% and -0.19%.) Power recalibrated to each subset (R2's 2017-2018 errors on the same
shock rows): size 0.062 and 0.056; 80%-power gain about 0.09%-0.17% of R2's MSE. Plain reading: after
a large prior-week move, tf-idf's gain is about ten times its full-sample gain and well above what the
test can detect, while embeddings and the dictionary add nothing; R10 is again below R10b, but not
significantly within these small subsets.

Shock-week placebo (exploratory; Section C, logged before computing; results/p6_shock_weeks_placebo*.csv):
the 20 saved R4 placebo forecasts on the same two definitions. The real R4 ranks 1st of 21 on gain and
on the Clark-West t in both. (a): every placebo loses to R2 (best -0.23%, placebo t at most 0.01)
while the real gain is +0.48%; (b): the best placebo gains +0.46% (t 3.12) against the real +0.51%
(t 3.57), so in (b) much of the gain is again firm vocabulary. Caveats: post hoc, two overlapping
definitions of one idea, and about 6,200-6,500 firm-weeks each.

## Checks
Canaries: ALL CANARIES PASS (every block and rung at 2020-06-01 and 2022-03-07; the network canary
reran on commit f77efb9, max change 0). Tests: all pass. Lint: 0 blocking. Leakage auditor: **VERDICT: CLEAN**
(derived aliases chosen on 2010-2018 documents only, each keeps its source name's valid_from; the shock
weeks use ret_w only; the shock power check calibrates on 2017-2018 errors). Its two output checks,
run afterwards: aliases_derived.csv holds 1,450 fused and 222 short rows, none dated before its source
name; all 1,557 remaining own-firm leftovers fall in weeks up to the name's valid_from.
Wrap-up audit (Q1 wording, marker disclosure, shock-week placebo): **VERDICT: CLEAN**. Its output
checks, run afterwards: the 20 placebo forecast files are from the post-fix rerun (written 15:50-17:46)
and none has a missing forecast on the evaluation rows.

## For the student
- Remaining focal-firm markers (decided: keep the frozen short-ticker rule, no rebuild; disclosed in
  Known limitations): bare two-letter tickers MU (Micron; 90% of its leftover headlines are Micron's own)
  and WM (Waste Management; 76%), and the initials HJ (H.J. Heinz; 92%). All three are among R4's top
  terms. The within-firm placebo keeps each firm's vocabulary, so identity effects like these are netted
  out of the placebo comparison.
- Hand labels: the blind sheet was redrawn from the fixed documents (same 1,000 firm-weeks, same
  first 100). Please label from the new results/private/hand_label_sheet.md.
- results-freeze tag waits for your LLM decision.
