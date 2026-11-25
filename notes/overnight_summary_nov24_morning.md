# Overnight summary (Nov 24, 2026, about 04:00-10:20)

Every step of the queue finished. All work is committed and pushed. No LLM run was started, no package
was installed beyond the nltk you approved earlier, and the frozen design was not changed: every
addition is a dated Section C entry. results-freeze is not tagged.

## What finished (commits, in order)
1. **Phase 4.** The R4 placebos (20 permutations, 4 workers), R10b and R10 finished.
   Commits: c181f62 (Phase 4); 43c0ebb and eb969ca (fixes after the audit).
2. **Phase 5 without the LLM:** R6, R8 (no LLM), the MiniLM cutoff check and their canaries.
   Commits: 8562c33 (code), d1581f2 (Phase 5).
3. **Phase 6 without the LLM:** subsamples, top terms, the negative-return slope and private
   example headlines. Commit: e1d93e8.
4. **Write-up prep:** four figures in results/figures/ and the paper and slide outlines.
   Commit: 7a08326.

## Key numbers in plain words (test years 2019-2023, 128,350 firm-weeks)
**The benchmark is strong.** R1 cuts the squared error of each firm's own historical average by 38%.
Adding how much news there is (R2) changes nothing (-0.03%).

**Q1: classic text (R4, tf-idf).** It beats R2 by 0.051% of R2's error (Clark-West t 4.38). But the
placebo matches it: shuffling each firm's tf-idf rows across its own news weeks keeps the firm and
breaks the timing, and the real gain ranks only 2nd of 21. So most of R4's gain is each firm's typical
vocabulary acting like a firm marker, not what the week's news says.
- The elastic net agrees (+0.045%).
- The dictionary (R3) loses 0.10%.

**Embeddings.**
- R6 adds +0.02%, which is not significant. The validation data shrink it to nothing in the
  2019-2022 fits.
- R8 (no LLM) = R3 + R4 + R6 stacked: +0.02%, less than R4 alone.
- The MiniLM cutoff check can't tell us anything this time, because R6 equals R2 in the 2019-2022
  fits.

**A neural network on the benchmark's own features (R10b) beats R2 by 3.5%, positive every year.**
Adding embeddings to the network (R10) cuts that to 1.1% and is significantly worse than R10b
(Diebold-Mariano t -3.86). Non-linearity in the benchmark matters far more than any text.

**Where text helps and where it doesn't.** tf-idf helps a little almost everywhere, but it hurts in
earnings weeks (-0.47%) and in 2020, the moments when volatility news matters most.

**Power.** The test can detect gains down to about 0.005%-0.1% of R2's error, so these small gains
are measured, not missed.

## What failed or needed fixing (all fixed; nothing outstanding)
**The leakage auditor found protocol issues four times. No look-ahead leak was ever found.**
- **Phase 4, first run.** The network's penalty grid was never widened at an edge (Section B), and
  the dictionary and tf-idf blocks had no block-level canary. Fixed: the ridge edge rule now applies
  to the network, R10 and R10b were rerun, and block canaries were added.
- **Phase 4, second run.** R6 and R8 had been run early, without a canary. The canary was added in
  Phase 5.
- **Phase 5, first run.** The check that the saved network canary still applies compared two commits
  instead of the working tree. Fixed. The MiniLM split lacked a Section C entry and the summary
  over-read it. Logged and reworded.
- **Phase 5 second run and Phase 6: VERDICT CLEAN.**

**Smaller problems.**
- **Faster solver rejected.** It didn't reproduce the R4 forecasts to 1e-8 (difference 2.4e-5), so
  scikit-learn's solver was kept.
- **A git mistake of mine.** `git checkout vol.ipynb` threw away the notebook's freshly added
  Phase 5 cells. They were re-applied from the script that wrote them. The only cost was one extra
  25-minute notebook run.
- **A "CANARY FAILED" message once in the Phase 6 run.** It came from a new untracked file in jobs/,
  which correctly marked the saved network canary as out of date. No canary had actually failed. I
  committed the file, reran the canary, and the notebook passed.

**Check state now.** ALL CANARIES PASS, pytest passes, lint shows 0 blocking. vol.ipynb runs in about
25 minutes; the canaries take most of it.

## Decisions waiting for you (most urgent first)
1. **The masking gap, before any full LLM run.** Short or fused company names survive masking in the
   focal firm's own headlines. Share of each name's headlines that are about the focal firm:
   Regeneron 85%, ExxonMobil 84%, Alexion 77%, Heinz 65%, Micron 61%. Options:
   - (a) keep the frozen rules and disclose it;
   - (b) add the alias forms and rebuild the documents, every block and every text rung, which is
     about 4-5 hours of compute.
   It affects R7 (masked) directly. Details are in notes/phase6_summary.md.
2. **The LLM itself.** It needs the API key in .env, the Console spend limit, and your 100 hand labels
   in results/private/hand_labels.csv (check them with `python jobs/llm_pilot.py check-hand`). The full
   runs must start by **Sat Nov 28**, otherwise the frozen API-fallback rule applies (R8 = R3 + R4 + R6,
   which is the R8 (no LLM) already run).
3. **How to word Q1.** The gain is significant against R2 but matched by its placebo. My wording is in
   notes/phase4_summary.md.
4. **R8 block rescaling.** I rescaled each block to the same average squared column size and used one
   penalty, because Section B is silent and its grid rationale points that way (Section C entry).
   Keep it, or use one penalty on the unrescaled stack?
5. **Elastic-net grid.** Section B fixes it (logspace(-5, 1)) but also says grids are widened at
   edges. It has no effect so far, since R4en never chose an edge. Which rule holds?
6. **The network still wants more shrinkage.** Even after widening, it picks the largest penalty
   (top_still at alpha = 1) in 2-3 years. A wider grid would be a further design change.
7. **The results-freeze tag**, after the LLM decision and any masking rebuild. The fresh-folder test
   is due then too (it's a milestone).

## Where to look
- Phase summaries: notes/phase4_summary.md, phase5_summary.md, phase6_summary.md.
- Every experiment: notes/results_log.md. Design changes: decisions.md Section C.
- Figures: results/figures/. Outlines: notes/report_outline.md and notes/slides_outline.md.
- Example headlines (private): results/private/r4_largest_corrections.md.
