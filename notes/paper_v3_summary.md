# Paper v3: summary (2026-12-02)

Brief: notes/paper_v3_instructions.md, with the student's addendum (appended there). Edited file:
paper/paper_revised.tex, compiled to paper/paper_revised.pdf, on branch paper-v3 (one commit per section,
each pushed). paper/paper.tex and paper/paper_Julien.tex are untouched. There were no new fits and no reruns.

## Result
- **10 pages including references** (11pt, 0.9in margins). Clean compile: no undefined references or
  citations, no overfull boxes.
- Every result number is a macro from slides/numbers.tex. New macros were added in slides/make_numbers.py
  (`paper_v3_macros`, `covid_macros`, `add_abs`); existing macros were checked unchanged by diff.
- notes/writeup_number_map.md was regenerated. slides/make_number_map.py now also scans paper_revised.tex
  ("paper v3" in the Used-in column) and lists a source for every new macro.
- The only plain digits left in prose are design constants:
  - 5% cuts and test level, 80% power, a 1% illustrative loss;
  - Haiku 5.5, $100 budget, $1,700 estimate, 1,000 / 100 pilot firm-weeks;
  - LLM scales, 40 headlines, 13 types, 30,000 terms, 384 numbers.
- Grep checks pass:
  - no itemize or enumerate;
  - none of the banned phrases;
  - no "R7 (no LLM)", "R6u", "R4-EN", "xfirmx" or "gain vs R2" in prose (codes appear only in tables and
    the code-name footnote);
  - no em-dash chains;
  - one "X, not Y" in the paper ("the benchmark's linear form, not missing information", Section 4.6).
- Consistency checks:
  - The Q1 sentence uses "much" ("much of what tf-idf ... picks up is how each firm is usually written
    about").
  - The shock weeks are never called pre-specified. Footnote 1 discloses that they were chosen after the
    main results, and Section 4.7 points back to it.
  - The 2020–21 exclusion is described as chosen after the results, with no placebo (Table 5 note).
  - "2024" is used throughout (limits and conclusion).

## Changes by section
- **Abstract.** Rewritten around the ladder, with the placebo caveat, the shock-week pattern "that now
  needs a fresh test", and the network at about 90 times tf-idf's gain.
- **1 Introduction.**
  - New opening (prices an option, sets a risk limit), motivation from the literature, the ladder and its
    three pre-specified comparisons.
  - Findings, with the shock-week disclosure footnote.
  - Contribution: a careful test, and placebos plus power for small text gains.
  - A one-sentence roadmap.
- **2 Data.** Four subsections, each choice with its reason:
  - sample (772 distinct firms);
  - target and timing (0.40% earnings effective-date moves, traced to p1_earnings_timing.csv);
  - news (novelty shares 79% / 99.5%, and the coverage shift);
  - masking, with the Micron example labelled illustrative.
  - **Table 1 (sample by period) was dropped for pages** (brief cut order, step 5). Its key numbers are in
    the prose, and the `\SampleRows` macro remains.
- **3 Method.**
  - Compact ladder table (now Table 1) and each reader in prose.
  - Why Haiku, with the cost.
  - One software and model footnote (MiniLM / Sentence-BERT, scikit-learn, Claude Haiku 5.5). No LLM
    cutoff date is stated: the text says "trained on text that postdates our whole sample" (addendum 5).
  - Network depth: validation chose (64, 32) in every year.
  - Reasons for the residual fit, the no-news zero rows, the scale-free penalty, the walk-forward and the
    no-shuffle rule, with the cost stated (2020 forecasts are fit through 2017).
  - Evaluation, with 2020's 25% weight, Clark–West / Newey–West, Diebold–Mariano, placebos, power and the
    canary.
  - No lecture references (addendum 3).
- **4 Results.**
  - Interpretation for each result.
  - HAR and GARCH, with the Jensen gap and the GARCH-base result.
  - The dictionary versus Jegadeesh–Wu.
  - The tf-idf placebo ranks: 1st on gain, 3rd on t; 14 of 20 placebos significant.
  - The meaning-based nulls versus Chen–Kelly–Xiu and Lopez-Lira–Tang.
  - Why the readers were switched off: Table 3 prints "off" where max_shrinkage is True.
  - The network, with two untested channels.
  - The shock weeks, moved in from exploratory, with the three-row placebo figure
    (results/figures/shock_placebo.png, at 0.56 linewidth).
- **5 Robustness.**
  - Subsamples: short table without the "R7 (no LLM)" column.
  - COVID: Table 5 from p9_excluding_covid.csv. Per addendum 1, the network with embeddings and LLM labels
    is no longer significantly below the network without text (t = −1.48 / −0.32). The network with
    embeddings only still is without 2020 (t = −2.11) but not without 2020–21 (t = −0.82). The section's
    last line now says that only the cost of adding text to the network rests mostly on the COVID years;
    the earlier "none of the findings depends on COVID" was inconsistent with addendum 1. Section 4.6 also
    points to it.
  - Masking and the LLM: the recognition probe as an upper bound, the Glasserman–Lin distraction effect,
    and the tf-idf top terms in one sentence.
- **6 Discussion.**
  - 6.1 ranks the explanations: speed of pricing, then firm identity, then target noise, then model limits.
  - 6.2 covers the shock-week and network theory: news drift versus reversal, earnings as scheduled
    events, and the practical lesson.
- **7 Limitations and extensions.**
  - What was added beyond the proposal.
  - A fresh 2024 shock-week test as the cheapest next step.
  - Better text, a better target (implied volatility, intraday data, QLIKE), interpretation, and scope.
- **8 Conclusion.** Two paragraphs from the brief's draft, trimmed to avoid repeating numbers.
- **References.** Two columns, footnotesize.
  - 12 new entries, each confirmed by DOI on Crossref.
  - Lopez-Lira and Tang is now JFE 184 (2026).
  - Every entry is cited, and no citation is missing.

## Untraced, omitted or changed from the brief
- **Huang, Wang and Yang (2023, FinBERT)** was dropped from the bibliography for pages. FinBERT is still
  named in the extensions, where it was only a mention (addendum 4).
- **Chen, Kelly and Xiu (2024)** is still a working paper (SSRN 4416687): Crossref has no journal version.
- **Table 1 (sample by period)** was dropped for pages (see above).
- **Not verified:** RavenPack coverage of 2024, which the fresh 2024 test needs. The paper says only that
  2024 is a year we never touched.
- **The LLM training cutoff is not stated** (no Anthropic documentation cited; addendum 5).
- **Figure 3 (top terms)** was not kept. The terms are one sentence in 5.3.
- **The full vol.ipynb run and the leakage auditor are still deferred** from the excluding-COVID task
  (commit 6f8c310). This revision changes no pipeline code.

## Open questions for the student
1. Does the 10-page limit include references? The addendum says yes, and the paper is built to that. If it
   does not, Table 1 (by period) and the FinBERT reference could come back.
2. The title-page footnote links github.com/am0406/vol-news. If the repo is private, the grader needs
   access, or the footnote should change.
3. Merge paper-v3 into main once the group has read it? Not done, and no pull request was opened.

## What to check
- Read paper/paper_revised.pdf once, especially:
  - footnote 1 (shock-week disclosure);
  - Section 5.2 (COVID wording);
  - the software footnote in 3.1.
- Confirm that dropping Table 1 is acceptable.
