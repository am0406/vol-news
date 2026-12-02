# Paper revision log (review session, 2026-11-30)

> **File names.** Julien's versions live next to the team's, not over them: `paper/paper_Julien.tex` and `.pdf`, `slides/slides_Julien.tex` and `.pdf`, `slides_v2/slides_v2_Julien.pptx`. Below, `paper.tex` and `slides.tex` mean those `_Julien` files. The shared scripts (`make_numbers.py`, `make_number_map.py`, `numbers.tex`) carry only additive fixes, and the team's `paper.tex` and `slides.tex` still build with them.


Written by Claude at Julien's request. This is a record of what a review session changed and what is still open.
It is NOT an entry in decisions.md or results_log.md (those are still to be written; see "Still to do").
Nothing here is committed or pushed.

## How the review worked
- Round 1: three read-only reviewer agents (paper vs assignment; number audit and rebuild; code and methodology).
- Round 2, after the edits: three more (fresh grader; fact-checker of every new claim; skeptical professor).
- No TeX was installed, so tectonic 0.17.0 was installed at `%LOCALAPPDATA%\tectonic-bin` (not on PATH) and used to
  rebuild the PDFs. The raw WRDS data is not on this machine, so no model was refit and no result was recomputed
  except the one number listed under "New number".

## Files changed (git status: 7 modified files, no new tracked files except this log)
| File | Change |
|---|---|
| `paper/paper.tex` | all text edits below |
| `paper/paper.pdf` | rebuilt: 10 pages including references, no overfull boxes, no `??` |
| `slides/make_numbers.py` | R7 shrinkage count fixed; three new macros |
| `slides/numbers.tex` | `RsevenMaxShrink` 0 -> 3; new `PlaceboMeanT` 2.36, `PlaceboNAbove` 14, `RtenBVsRtwoDM` +4.67 |
| `slides/make_number_map.py`, `notes/writeup_number_map.md` | rows for the changed or new macros |
| `slides/slides.pdf` | rebuilt only; `slides.tex` NOT edited. Slide 8 now shows "3 of 5 years" |
| `notes/paper_revision_log.md` | this file |
Compiler `.log` files were also left next to the PDFs by `--keep-logs`; they can be deleted.

## Bug fixed
- `slides/make_numbers.py` counted R7 maximum-shrinkage years by comparing a bool column to the string `'True'`, so it
  printed 0. Correct count is 3 (2020, 2021, 2022). The line now compares as text and asserts five tuning rows.
  Paper text "so R7 equals R2 there" was contradictory with 0; it is now consistent. No sibling bugs were found.

## New number (computed, not re-run from data)
- Diebold-Mariano t of R10b vs R2 = +4.67 (two-sided, Newey-West 4 lags, 260 weeks), from `results/weekly_losses.csv`
  column `dm_diff_mean` for R10b. Computed in `make_numbers.py` with the same formula as `vn.evaluate.newey_west_t`.

## Paper edits (paper.tex)
Front matter
- Authors: Aabir Mukherjee, Alan Rodal, Jashith Sachdeva, Julien L'Her. Abstract now says "we". Date: December 2026.
- Header comments about LLM placeholders removed; unused `\llm` macro removed.

New sections and paragraphs
- "Relation to the proposal" (Introduction): proposal listed dictionary, tf-idf, embeddings, topic model; LDA (R5) and a
  RavenPack sentiment block (R9) were planned lower priority and not run; LLM labels, network, GARCH/HAR (TA request) and
  shock weeks were added later; each test year has its own fit on weeks through Y-3 (Y-2, Y-1 used for tuning only).
- "How to read the significance" (Results): nominal Clark-West p-values are mis-sized for tuned text models (placebos
  average t 2.36; 14 of 20 exceed 1.645); placebo rank is the better evidence; rank 1 of 21 is p about 0.05 at best; tf-idf
  is at that best rank on gain but not on t; neither was pre-specified as primary; 15 specifications listed, no correction.
- Section "Why is the text effect so small?": five explanations, each marked as supported or only suggested
  (benchmark already holds the information; firm identity; noisy target; linear models too weak; LLM labels coarse/unvalidated).
- Contribution sentence added to the Introduction (nominal tests over-reject for tuned text models).

Corrections and softening
- "statistically significant" -> "nominally significant" in abstract, Introduction (Q1 answer) and Conclusion.
  NOTE: the Q1 sentence was recorded as a student decision (decisions.md, 2026-11-24). Needs Aabir's OK.
- Abstract: LLM labels add "nothing detectable", with the shrinkage count.
- "Exactly when volatility news matters most" -> "where one would most expect news to matter"; flagged as interpretation,
  with a note that shock weeks are a different notion of when news matters.
- Power paragraph: no longer says small gains were "measured, not missed"; says tf-idf, embeddings and LLM gains are below
  the common-signal detectable gain; assumes a correctly sized test.
- "None reaches R1" -> neither HAR nor GARCH alone reaches R1; R2 + GARCH is numerically above R1 but only tested vs R2.
- "R7 shows no gain" -> "no significant gain"; recognition probe marked as an upper bound (thinking on).
- "Identity effects are netted out" -> "only in part".
- Network wording made consistent (R10llm +1.67% beats R10 +1.35% but stays below R10b); R10 / R10llm Clark-West t called
  descriptive only because a network is not nested in R2.
- Shock-week paragraph shortened with caveats (post hoc, R10b gains far more in the same weeks).

Methods and clarity
- Plain-English descriptions of Clark-West, Newey-West (4 lags, 260 test weeks) and Diebold-Mariano; loss function stated
  (squared error on log volatility, no QLIKE); gain vs R2 explained; Table 1 caption says gain is always vs R2.
- HAR renamed "HAR-style" (5/21/252-day windows from daily returns, not Corsi's 1/5/22); log bias of raw GARCH explained.
- R8 defined with and without the LLM; 18 label features listed; R9 described correctly; network architecture and tuning
  range added; Table 3 caption explains the 2020 and 2022 rows.
- Limitations rewritten: dropped rows (fewer than 200 returns in the 252-day window), merged duplicate LLM bullets,
  prompt revision used 2010-2018 weeks only, labels not validated by hand.
- References added: Clark-West 2007, Diebold-Mariano 1995, Newey-West 1987, Loughran-McDonald 2011; He et al. now has
  volume 185, article 104374.

Layout (to stay within 10 pages)
- Margins 1in -> 0.9in; bibliography in footnote size; figures resized; "gain by year" figure removed (Table 2 has the
  numbers); leverage-effect paragraph removed; RavenPack-coverage bullet in Limitations removed (still in Data).
- Float placement changed to `htbp`.

## Verified by reviewers (no action needed)
- About 45 headline numbers, all tables and all five figures match results/*.csv; numbers.tex regenerates identically
  except the two LLM spend values (their source log is not in the repo; notes give $37.38 and $37.02).
- No look-ahead found in the code. Citation details checked for the standard references.

## 2026-12-01: teammate version (paper/paper_Jashith.pdf) reviewed
Only a PDF was supplied (no .tex, no figure source), and it is 11 pages (references alone fill page 11), so it was NOT
adopted as the main file. Its text edits were ported into paper.tex instead:
- spelling "Jashith Sachdeva" (the earlier "Jashinth" was a typo; CLAUDE.md and his PDF use "Jashith");
- abstract: "shrank them to the benchmark"; "R10 with the LLM" in place of the code name R10llm;
- placebo paragraph: R7 permutations and the shock-week reuse of saved R4 placebo forecasts;
- R7 placebo rank on t (20th) and pre-fix R4 rank on t (3rd);
- conclusion: one sentence calling the shock-week result an exploratory hint to be revisited.
Not ported (needs his source files): Figure 2 as two panels (gain, and Clark-West t against the nominal 5% critical value),
the restructured Table 1 caption with descriptive t's in parentheses, and the moved "masking fix" paragraph.
Trimmed a few sentences elsewhere (Limitations future-work bullet, Relation-to-proposal, Section 4.2) so paper.pdf stays at 10 pages.
Ask him for paper.tex plus the new Figure 2 PNG (and whatever script made it) if the two-panel figure is wanted.

## 2026-12-01: alternative slide deck (slides_v2/)
New PowerPoint deck built from scratch; the original `slides/slides.tex` and its PDF were not changed.
- `slides_v2/build_deck.py` (python-pptx, installed for this) reads results/*.csv and writes `slides_v2/slides_v2.pptx`:
  11 main slides plus 8 backup, native editable charts, speaker notes with a speaker tag (Speaker 1 to 4), slide time,
  cumulative time (main talk about 16:30 plus handoffs) and source files. Re-run with `python slides_v2/build_deck.py`.
- Colour rule: teal = text, orange = the network, gray = baselines and placebos, red = negative, navy = benchmark.
- Reviewed in two rounds by subagents (design, fact-check, timing); rendered through PowerPoint to check layout.
- Known soft spots: the minute cues are a time budget, the notes themselves read faster (about 8 to 10 minutes of text),
  so speakers should rehearse with a timer; value labels on two bar charts sit close to the bar ends; masking, LLM and
  network statements follow the paper's wording (interpretations, not tests).
- Nothing in the deck is committed.

## 2026-12-01 (later): second review round (eight reviewers) and the changes made
Paper (`paper.tex`, 10 pages): reworded the "tests are mis-sized / over-reject" claim (the placebos keep firm vocabulary, which R2
lacks, so a nominally significant t does not show timely news; dropped as a stated contribution); firm vocabulary reproduces the
significance, not the gain; gain rank noted as the pre-specified statistic; power paragraph rewritten (lower bound, not for tuned or
shrunk models, LLM gain below the firm-specific threshold); calibrated GARCH corrects level and scale; network wording (not
attributed to non-linearity as such; overfitting caveat; no R10 / R10llm t's relied on); R3 and R10 facts; "R2 vs R2OOS"
clarified; rungs defined up front; "TA's request" and Lecture references removed; Figure 1 removed (never cited); R10llm
renamed; limitations merged and a stale-fit limitation added; conclusion tightened; masking audit timing stated; He et al.
volume and article number removed (unverified).
Numbers: `make_numbers.py` now falls back to the committed `results/p7_llm_spend.csv` (the job ledger is git-ignored) and prints
the sign of `RtenBVsRtwoDM`; `numbers.tex` regenerates identically with the real script (150 macros); `writeup_number_map.md`
regenerated.
Decks: `slides_v2/build_deck.py` rewritten (21 slides: 11 main, 10 backup; strip plot of t with labelled dots; "neural net on
non-text features" used throughout; sources and caveats in notes; new backup slides for data/limits and the network);
`slides_v2/slides_v2_revised.pptx` is the new build (the older `slides_v2.pptx` was open in PowerPoint and could not be
overwritten: close it and rebuild, or use the revised file). Original `slides/slides.tex` aligned with the paper ("nominally
significant", four authors, HAR-style, probe wording, power wording) and rebuilt.
Housekeeping: README rewritten (where things are, rebuild commands, run order); `phase5_summary.md` marked superseded.
Not changed: `decisions.md` (needs Aabir's sign-off), the analyses that need the data (see below), the untracked PDF snapshots.

## Still to do
Needs a decision or sign-off
1. Aabir to confirm the "nominally significant" wording and the other wording changes; then add dated entries to
   `notes/decisions.md` (Section C) and `notes/results_log.md` (the +4.67 DM test, the placebo summary figures, the
   corrected shrinkage count). Not done: those files record the student's choices.
2. Commit and push (nothing is committed). Decide whether to rebuild from a fresh clone on Aabir's machine.

Possible further edits to the paper (small)
3. Table 1 mixes three test conventions; could move the benchmark rows to their own table.
4. "R2" is both a model and the R2OOS statistic; consider renaming one.
5. One sentence on why plain squared error was used (Lecture 2 mentions Huber loss); QLIKE as future work.
6. Chen et al. (2024) and Lopez-Lira and Tang (2024): year and SSRN identifier not verified.
7. Reconcile 342,958 firm-weeks with news against about 338,278 implied by the no-news shares (different definitions).
8. Proposal cited Boudoukh et al. (2019); not cited in the paper (minor).
9. Page budget is exactly 10 including references; any addition needs an equal cut.

Needs the data and Aabir's machine (not done, by decision)
10. Add firm-level mean (or fixed effect) to R2 and rerun tf-idf, to test the "firm vocabulary" explanation directly.
11. QLIKE / variance-scale evaluation; GJR, EGARCH and Student-t GARCH variants; GARCH log-bias correction.
12. Newey-West lag sensitivity; expanding refit on train plus validation.
13. Hand-label the reserved H001-H100 headlines (`python jobs/llm_pilot.py report --n-hand 100`, no API call) to
    validate the LLM labels.
14. Note that the network's penalty grid sits at an edge in several years (tuning_log.csv).

Housekeeping
15. `notes/phase5_summary.md` still shows pre-masking-fix numbers with no "superseded" note.
16. README is 6 lines (no run order); `SETUP.md` and some notes/ files read like private prompts.
17. `CLAUDE.md` still has a blank for the in-class presentation date.
18. Delete the `.log` files left by the build if they are untracked clutter.

Presentation (not touched in this session)
19. `slides.tex` unchanged. Ideas given earlier: a headline chart, takeaway titles, fewer numbers per slide, define the
    jargon, a shock-weeks slide framed as exploratory, a "why null" slide, a rehearsal for 20 minutes. The slides'
    wording still says "statistically significant" on the tf-idf slide and should be aligned with the paper.
