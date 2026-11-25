# Slides outline: 20-minute talk, 11 slides (about 1.5-2 minutes each)

Drafted in slides/slides.tex (Beamer; numbers from slides/numbers.tex, built by slides/make_numbers.py).
Numbers are aggregates from results/*.csv; [LLM] = placeholder, filled only if the full LLM runs happen
(otherwise "not run (no API access)").

1. **Title and question** - Can what the news says about a firm predict its volatility next week,
   beyond a strong benchmark and beyond how much news there is?
2. **Why it is hard** - volatility is persistent (past volatility, VIX, earnings dates already explain a
   lot); text has to add on top; look-ahead is easy to get wrong with news and LLMs.
3. **Data** - S&P 500 2010-2023, about 496 firms a week; 4.79M RavenPack headlines, names / years /
   dates masked; target: log realized volatility of next week.
4. **Design: one ladder, one benchmark** - R0 -> R1 benchmark -> R2 + news volume -> R3 dictionary,
   R4 tf-idf, R6 embeddings, [LLM R7], R8 all; residual approach; walk-forward 2019-2023, no refit.
5. **Keeping it honest** - timing rule (before Monday 00:00), canary scramble test (all pass, max
   change 0), within-firm placebos, power check, leakage auditor.
6. **The benchmark is strong** - R1 R2_OOS 0.383 vs the firm-mean forecast; news volume adds nothing
   (-0.03%).
7. **Q1: classic text** - statistically significant but economically tiny: tf-idf +0.039% (CW t 4.20);
   1st of 21 vs within-firm placebos on gain, 3rd on CW t (placebo_R4.png): weak evidence for a timely-news
   component, much of it firm vocabulary. Before the masking fix +0.051%, 2nd of 21. Dictionary -0.10%.
8. **Embeddings and stacking** - MiniLM +0.017% (n.s.), R8 (no LLM) +0.013%; figure gain_by_rung.png.
   [LLM: Q2 R7 vs R2; Q3 R7 vs R4; R7u masking diagnostic.]
9. **What does help: non-linearity** - network on the benchmark alone +3.52%; adding embeddings to it
   hurts (+1.35%, DM t -3.55); figure gain_nn.png.
10. **Robustness** - by year (gain_by_year.png; 2020 hurts), subsamples (tf-idf negative in earnings
    weeks -0.43%, positive elsewhere), exploratory shock weeks (tf-idf +0.5% after big moves, 1st of 21 vs its placebos), top tf-idf terms (top_terms_R4_last_fit.png: resumptions and
    target cuts up; deals down), masking fix before/after, power: detectable gains about 0.005%-0.1%.
11. **Takeaways and limitations** - small, placebo-matched text gains; benchmark non-linearity matters
    more; limits: 5-return weekly volatility, S&P 500 only, coverage shifts, [LLM: closed-model
    reproducibility].
