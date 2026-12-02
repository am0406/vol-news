# Can financial news improve short-horizon stock volatility forecasts?

BUSN 35137 final project (Aabir Mukherjee, Alan Rodal, Jashith Sachdeva, Julien L'Her). Weekly panel of S&P 500 firms,
2010-2023: does the content of the week's news headlines predict next week's realized volatility beyond a linear benchmark
and beyond news volume? Text representations range from word counts to LLM labels; a neural network on the benchmark's own
features is the control. Rules: CLAUDE.md. Design decisions: notes/decisions.md. Licensed WRDS data is not in this
repository (data/ is git-ignored).

## Where things are
- `paper/paper.tex`, `paper/paper.pdf`: the write-up (10 pages). Every result number is a macro from `slides/numbers.tex`.
- `results/*.csv`: the frozen aggregate results (tag `results-freeze`); aggregates only, no firm-level data.
- `slides/`: the original Beamer deck, `numbers.tex` (macros) and the scripts that make it.
- `slides_v2/`: an alternative PowerPoint deck (`build_deck.py` writes `slides_v2.pptx`).
- `src/vn/`: the pipeline functions; `jobs/`: the heavy one-time jobs; `checks/`: the look-ahead tests; `vol.ipynb`: the notebook.
- `notes/`: decisions, phase summaries, `paper_revision_log.md` (what changed in the final write-up and what is still open).

## Rebuilding the write-up from the saved results (no data needed)
```
python slides/make_numbers.py        # results/*.csv -> slides/numbers.tex (150 macros)
python slides/make_number_map.py     # traces each macro to its source file -> notes/writeup_number_map.md
tectonic paper/paper.tex             # or any LaTeX; the figures are in results/figures
tectonic slides/slides.tex
python slides_v2/build_deck.py       # needs python-pptx; optional output path as the first argument
```
`results/p7_llm_spend.csv` holds the LLM spend recorded in the (git-ignored) job ledger, so `make_numbers.py` runs on a clean clone.

## Rerunning the pipeline (needs the licensed data and API access)
Run order, from the job docstrings (each job lists its own arguments and is resumable):
`jobs/pull_wrds.py`, `build_link.py`, `build_data.py`, `build_features.py`, `build_text_blocks.py`, `embed.py`,
`llm_pilot.py`, `llm_label.py`, `llm_block.py`, `build_garch.py`, `walk_text.py`, `placebo.py`, `power.py`,
`marker_shares.py`, `make_figures.py`, then `vol.ipynb` top to bottom. Python 3.12 (the `wrds` package supports up to 3.12);
exact versions are in `requirements.lock`. Secrets (`.env`, `~/.pgpass`) are never committed.
