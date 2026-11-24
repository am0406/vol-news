# Setup and phase prompts (vol-news)

## Today, before Claude Code (about 20 minutes)
1. Email the library's WRDS administrator about your full account and mention the Dec 3 deadline.
   Request a WRDS Day Pass (https://guides.lib.uchicago.edu/wrds, UChicago email) only when you can
   do all the downloads in notes/data_checklist.md in one sitting: the email can take about 30
   minutes and the pass lasts about a day.
2. If Claude Code is open in ~/vol-news, type /exit. Then in Terminal:
   `rmdir ~/vol-news/docs 2>/dev/null; unzip -o ~/Downloads/vol-news-kit.zip -d ~/vol-news`
3. Put ML_Project_Proposal_v3.docx and the Lecture 2 and Lecture 5 PDFs into ~/vol-news/reference/.
4. Install what's missing: uv (https://docs.astral.sh/uv/) and the GitHub CLI (`brew install gh`,
   then `gh auth login`).
5. `cd ~/vol-news` then `claude`. Choose "Yes, I trust this folder". Set /effort high and paste the
   Phase 0 prompt.

## Phase 0 prompt (effort: high)
Read CLAUDE.md and SETUP.md. Do Phase 0 only.
1) Create .venv with Python 3.12 using uv and install requirements.txt. Write the exact installed
   versions to requirements.lock (uv pip freeze). Make the venv's python the Jupyter kernel that
   nbconvert uses.
2) Run `.venv/bin/python checks/selftest.py` and show me the full output. It must end with
   ALL CHECKS PASSED. Don't edit checks/ to make it pass: if a check fails, explain why and stop.
3) git init (branch main) and commit everything .gitignore allows. If the folder is already a git
   repo, reuse it. Create a PRIVATE GitHub repo named vol-news with
   `gh repo create vol-news --private --source . --push` (reuse it if it already exists). If gh is
   missing or not logged in, stop and tell me exactly what to run.
4) Show me `git ls-files` so I can confirm that data/ and reference/ were NOT pushed.
5) Write notes/phase0_summary.md (versions, selftest result, anything repaired), commit, push. Stop.

## Review loop (every phase)
After Claude Code pushes, go to the Claude.ai review chat and write "Check phase N". The first time,
open a new chat in the same Claude.ai project and paste notes/review_chat_handoff.md.
When you want the group's eyes on it (after Phases 1b and 6), add them as collaborators on GitHub
(repo Settings, Collaborators) and send them the phase summary.

## Phase 1a prompt (effort: high), once notes/data_checklist.md items 1-3 are in data/raw/
Phase 1a (link). Show me your plan before writing code.
If `python -c "import wrds; wrds.Connection()"` works with my account, first write jobs/pull_wrds.py
that pulls checklist items 1-3 (inspect every table with list_tables/describe_table; never guess names).
1) src/vn/link.py: S&P 500 members with any membership day from 2009-12-28 to 2023-12-31. Map each
   permno to rp_entity_id through the 8-character CUSIP (ncusip) with overlapping date ranges, with a
   ticker-plus-dates fallback. Report the match rate by year (target 95%+) and spot-check AAPL, MSFT,
   JPM, XOM, JNJ, WMT, BA, GE, META and GOOGL.
2) Write data/interim/permnos.txt and data/interim/rp_entity_ids.txt (one code per line) for the
   remaining WRDS queries.
3) Save the match rates to results/p1a_match_rates.csv, write notes/phase1a_summary.md, commit, push,
   stop.

## Phase 1b prompt (effort: high), once checklist items 4-7 are in data/raw/
Phase 1b (know your data). Show me your plan before writing code.
1) jobs/build_data.py -> data/clean/{prices, news, vix, earn, members, info}.parquet with the timing
   columns in CLAUDE.md (download VIX from FRED yourself). Apply the news filters in decisions.md. Read
   the RavenPack field definitions for the novelty field and PROPOSE a novelty rule; don't choose it.
   Build masking (src/vn/masking.py, data/interim/aliases.csv) and write 50 random masked documents to
   results/private/masking_check.md for me to read.
2) src/vn/panel.py: build_panel(data, spec) with the target, R1 and R2 columns from decisions.md
   Section B, and build_docs(data, spec) for the weekly documents.
3) vol.ipynb sections 0-3. DIAGNOSE; don't fix and don't model:
   - rows and firms per week, and link coverage
   - headlines per firm-week by year (quantiles), the no-news share by year, duplicate and
     low-relevance shares
   - y by year, corr(y, rv_w), mean y in earnings weeks vs other weeks
   - zero-return weeks, missing prices, weeks with fewer than 3 trading days
   - anything odd in timestamps (time zones, clusters at midnight, missing times)
   Do NOT compute any relationship between text and volatility for 2019-2023.
4) Canary on the panel features (cutoffs 2020-06-01 and 2022-03-07, 60-firm subsample).
5) Save aggregate tables to results/p1_*.csv. Write notes/phase1_summary.md: key numbers, data issues,
   and open questions for Section B. Run the leakage-auditor, follow the end-of-phase checklist in
   CLAUDE.md, and stop.

## Phase 2 (design freeze)
Bring notes/phase1_summary.md to the Claude.ai DESIGN chat and confirm Section B row by row. Then:
Phase 2 (design freeze). Replace notes/decisions.md Section B with exactly the text below. Write
src/vn/config.py holding only the dates and constants from Section B. Commit "Design freeze", tag it
design-freeze, push the commit and the tag, record the commit hash at the bottom of Section B, commit,
push, stop.
<paste the confirmed Section B here>

## Phase 2b prompt (effort: high): LLM labels and embeddings, launched before Thanksgiving
Phase 2b. Show me your plan first.
1) src/vn/llm.py and jobs/llm_label.py exactly as notes/llm_prompt_v1.md says: no dates in prompt
   text, structured outputs, cache by custom_id, resumable. Read ANTHROPIC_API_KEY from .env.
2) Pilot: 1,000 random 2010-2018 news firm-weeks (seed 35137) on claude-haiku-5-5 (arms H0 and H1;
   no Sonnet since 2026-11-24, decisions.md Section C). Write results/p2b_pilot.csv (label distributions, agreement, mean tokens,
   projected cost of the full masked and unmasked runs) and results/private/hand_label_sheet.csv (100
   masked firm-weeks with blank label columns) for the group. STOP and show me the pilot numbers.
3) After I sign off: submit the full masked and unmasked runs (at most 100,000 requests per batch and
   200,000 queued), poll, and collect into data/blocks/llm_m.parquet and llm_u.parquet. Log the cost.
4) jobs/embed.py: all-MiniLM-L6-v2 on masked headlines (cache by headline hash) ->
   data/blocks/emb.parquet, the mean per firm-week.
5) Canary on the block joins (timing rule ('week_start', 'gt', 0)). Summary, commit, push, stop.

## Phase 3 prompt (effort: max): the harness
Phase 3. Show me your plan first.
1) src/vn/walk.py: walk_forward(rung, panel, blocks, scheme) with the residual approach and the tuning
   scheme exactly as Section B says; it writes results/tuning_log.csv. src/vn/evaluate.py: R0,
   R2_OOS, gain vs R2 (pooled and by year), Clark-West and Diebold-Mariano exactly as Section B says;
   it writes results/weekly_losses.csv and results/p3_*.csv.
2) Run R0, R1 and R2, and the sanity checks in CLAUDE.md.
3) Canary on the R2 forecasts (cutoffs 2020-06-01 and 2022-03-07, 60-firm subsample) in vol.ipynb
   section 3.
4) Leakage-auditor, end-of-phase checklist, stop.

## Phases 4-7 (confirm in the design chat after the freeze)
- Phase 4 (xhigh): R3 and R4 (ridge, plus elastic net as robustness) through the same walk_forward;
  Clark-West vs R2; 20-permutation placebo for R4; canary on the R4 forecasts; answer Q1.
- Phase 5 (xhigh): R6, R7, R7u and R8; Clark-West vs R2; Diebold-Mariano for R7 vs R4; placebo for
  R7; canary on the R6 and R7 forecasts; answer Q2 and Q3.
- Phase 6 (xhigh): pre-specified subsamples for every rung; interpretation (top 20 positive and negative
  tf-idf words from the last refit, LLM label coefficients, headlines for the 20 largest text
  corrections in results/private/); Tier 3 only if I say so; tag results-freeze.
- Phase 7 (high): notes/writeup_number_map.md tracing every number in the draft to a results/*.csv cell
  or a notebook output; outlines for the paper and slides.
