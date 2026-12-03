# Paper v3: plan (brief: notes/paper_v3_instructions.md, with the student's addendum)

Source: paper/paper_revised.tex (pushed by Alan to main as 0721d3c, "source of paper_revised.pdf"; it
compiles to the same 11 pages and text as the PDF). Branch paper-v3. Commit and push after each section.

1. Setup: brief and addendum in notes/, Section C entries (brief section 1), this plan.
2. Macros (slides/make_numbers.py, new only; existing unchanged and checked by diff): Abs twins of every
   signed percent macro; COVID set from p9_excluding_covid.csv (incl. the R9 vs R8 test the addendum asks
   for); shock-week LLM and network tests; 2020's share of R2's SSE (25%); network / tf-idf ratio (90);
   distinct firms (772, new results/p1_distinct_firms.csv); earnings effective-date share (0.40%, traced
   to p1_earnings_timing.csv share_effective_week_differs; the earlier "about 2%" is not used); novelty
   shares (79%, 99.5%, p1_novelty_options.csv); leverage effect of a 1% loss; Table 1, by-year "off",
   short subsample and COVID table rows.
3. Sections in brief order, P1 first: abstract and introduction; data (+ Table 1); method (+ Table 2,
   one software footnote); results 4.1-4.8 (figure: results/figures/shock_placebo.png, the three-row
   figure, replaces the missing two-panel placebo figure); robustness 5.1-5.4 (+ COVID table);
   discussion; limitations and extensions; conclusion; references (each new entry checked on Crossref).
4. Page check (pdfinfo) after each section; cuts in the brief's order (5.4); 10 pages including
   references.
5. Done checks (brief section 8), notes/writeup_number_map.md, notes/paper_v3_summary.md, push, stop.

Checks already made: the slides' Micron masking example is illustrative, not a RavenPack headline
(closest real headline similarity 0.39), so it can be shown, labelled illustrative. Every network
chose the (64, 32) architecture in every test year (tuning_log.csv extra column).
