# Away summary (Nov 24, 2026, about 19:15-20:30)

Every step finished. All work is committed and pushed. No API call was made, nothing was installed,
and the frozen design was not changed: every addition is a dated Section C entry. results-freeze is
not tagged.

## What finished (commits, in order)
1. **Wrap-up of the current task.** Q1 wording, the remaining-marker disclosure and the exploratory
   shock-week placebo. Notebook executed, all canaries pass, leakage auditor CLEAN.
   Commits: 9e2c4aa, bd95f09, dcd0475, 4fee443.
2. **LLM prep, no API calls.**
   - Section C entries, written before any LLM result: R7u runs only if R7 shows a gain; the
     recognition probe's specification (notes/llm_probe_v1.md).
   - The probe is built and tested with the fake client.
   - jobs/llm_pilot.py has three new commands: `ready`, `run` and `report`.
   - Commit: 6f0a1f4.
3. **Write-up drafts, aggregates only.** Figures redrawn, outlines updated, slides/numbers.tex macros,
   slides/slides.tex (11 Beamer slides with speaker notes) and a compiled slides.pdf.
   Commit: 4bed2da. The network canary was refreshed on that commit and passes.
4. **This summary.**

## Key numbers in plain words (test years 2019-2023, 128,350 firm-weeks; after the masking fix)
**Q1, in your wording.** tf-idf adds a statistically significant but economically tiny gain over R2:
0.039% of squared error, Clark-West t 4.20.
- Against 20 within-firm placebos it ranks 1st of 21 on gain but 3rd on the t. So the evidence for a
  timely-news component is weak; much of the signal reflects each firm's usual vocabulary.
- Before the masking fix it was 0.051% (t 4.38) and ranked 2nd of 21.

**Shock-week placebo (exploratory).** After a large prior-week move, tf-idf's gain is about 0.5%:
- (a) prior-week return in the bottom 5% of its week: +0.48%, t 4.06;
- (b) absolute return in the top 5%: +0.51%, t 3.57.

It ranks 1st of 21 against the same placebos on both gain and t, in both definitions.
- In (a) every placebo loses to R2.
- In (b) the best placebo comes close (+0.46%, t 3.12), so firm vocabulary explains much of it again.

It is post hoc, so it is not a headline result.

**Unchanged.**
- The network on the benchmark's own features (R10b) gains +3.52%. Adding embeddings (R10) gives
  +1.35%, significantly worse (DM t -3.55).
- Embeddings (R6) +0.017%, not significant; R8 (no LLM) +0.013%.
- tf-idf is negative in earnings weeks (-0.431%) and in 2020 (-0.135%).

**LLM cost, projected from the current headline counts.** Upper bounds with output at max_tokens, at
config batch prices, input estimated at 4 characters per token:
- pilot: H0 $0.09, H1 $0.29, probe $0.05;
- full masked run (342,958 requests): $29.76 with H0, $100.41 with H1;
- R7u would cost the same as R7, but now runs only if R7 shows a gain.

## The LLM pilot: ready to run once you have the key and the labels
`python jobs/llm_pilot.py ready` checks everything without sending anything. Right now it says
NOT READY: no key in .env, and 0 of 100 hand labels.

Once both are in place, `python jobs/llm_pilot.py run` does the whole pilot in one command:
- It submits H0 and H1 on the 1,000 firm-weeks, plus the 200-firm-week probe, through the cached,
  capped batch code.
- It waits for the batches, collects them and writes results/p7_llm_pilot.csv. That file holds the
  thinking-rule decision, the H0-vs-H1 agreement, the probe's share correct, the spend, and the
  full-run cost projected from the pilot's real tokens.
- It refuses to start without the key and all 100 valid hand labels.
- Rerunning resends nothing already cached.
- It never starts a full run: that needs your sign-off after the report.

The fake-client test runs this end to end.

## What failed or needed fixing (all fixed)
- **Figures.** In "gain by rung" and "gain by year" the network rungs (about 1-4%) flattened the text
  bars (about 0.04%). The networks now have their own chart, gain_nn.png. I also fixed label overlaps
  and a cut-off title.
- **Slides.** A first compile had two overfull lines from highlighted placeholders. They are now plain
  colored text.
- **Network canary.** It had to be rerun after each code commit, as designed. It passed each time.

**Checks now.** ALL CANARIES PASS (network canary on 4bed2da). pytest: 149 passed, 1 skipped. Lint:
0 blocking. Leakage auditor on the wrap-up: CLEAN; on the LLM prep: **VERDICT: CLEAN**.

## Two items for when the full LLM run is built (from the auditor; neither is a leak)
- The pilot's answers are cached under data/llm/v1/pilot_H0 and pilot_H1. A full run in its own folder
  would resend the chosen arm's 1,000 pilot firm-weeks (about $0.1-0.3). That breaks the "never
  resend a cached request" rule, so the full-run submit and the R7 block will reuse the pilot cache
  for the chosen arm. I'll build that with the full-run code, which needs your sign-off anyway.
- The llm_m / llm_u blocks and the R7 forecasts will get the same canary at 2020-06-01 and
  2022-03-07 as every other block, once they exist.

## Decisions waiting for you
1. **The LLM.** Put the key in .env, set the Console spend limit, and fill the 100 hand labels in
   results/private/hand_labels.csv from the new sheet (results/private/hand_label_sheet.md). Then run
   `python jobs/llm_pilot.py ready`, then `run`. The full runs must start by Sat Nov 28, otherwise the
   frozen fallback applies (R8 = R8 (no LLM)).
2. **Cost if the pilot picks H1.** A full masked run with H1 has an upper bound of $100.41, just over
   the cap on its own. The pilot's real output tokens will give the actual figure, and the cap code
   refuses any batch that would cross $100. If H1 wins and its real cost is near the cap, you will
   have to decide what to cut (e.g. R7u, which is now conditional anyway).
3. **Recognition probe settings.** I used H1's settings (adaptive thinking) as an upper bound on
   recognition. If you'd rather the probe use whichever arm the pilot picks, say so before `run`.
4. **The results-freeze tag** and the fresh-folder test, after the LLM decision.

## Where to look
- notes/phase6_summary.md: masking fix before and after, shock weeks and their placebo.
- notes/llm_probe_v1.md: the probe. decisions.md Section C: every change today.
- slides/slides.pdf and slides/slides.tex; results/figures/; notes/report_outline.md and
  notes/slides_outline.md.

## Update (Nov 24, evening): pilot decisions logged and built (no API calls)
Section C entries (before any LLM result), amendment 4 in notes/llm_prompt_v1.md:
1. The full runs use H0. The pilot still runs H1 and reports the rule's verdict. If H1 beats H0 by 5+
   points of events micro-F1 against the hand labels, that is reported as a limitation.
2. All 100 hand labels are kept. Each arm's agreement with them (events micro-F1, uncertainty within 1)
   and H1 minus H0 are reported with 95% bootstrap intervals (results/p7_llm_pilot_agreement.csv).
   `ready` / `run` / `report` / `check-hand` accept `--n-hand N`.
3. The probe keeps H1's settings.
4. The full R7 run reuses the pilot's cached H0 answers by default (identical requests only; checked:
   all 1,000 pilot requests match the full-run requests). The R7 block and forecasts join the canary
   once they exist.

Projected H0 full-run cost, net of the reused pilot answers: $29.68 (upper bound).
Checks: pytest 152 passed, 1 skipped; lint 0 blocking. The first audit found that a plain `submit`
without `--reuse` would resend the pilot answers; fixed (reuse is now the default for a full H0 run,
and reused ids are always skipped). Re-audit: **VERDICT: CLEAN**.

## Fresh-folder test (Nov 24, 22:53-23:27)
Run on commit c3657d5's vol.ipynb, src/ and checks/ (unchanged in 2aa0e20) in .fresh/20261124-225335 with a
symlink to data/: 90 cells, **zero errors**, 2,028 seconds; ALL CANARIES PASS. (In a fresh folder the
network-canary staleness check looks at the copied src/ only, so it cannot flag repo changes there; the
main notebook's check is the one that counts.)
