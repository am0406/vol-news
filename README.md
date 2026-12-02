# Can financial news improve short-horizon stock volatility forecasts?

BUSN 35137 final project (Aabir Mukherjee, Alan Rodal, Jashith Sachdeva, Julien L'Her). Weekly panel of S&P 500 firms,
2010-2023: does the content of the week's news headlines predict next week's realized volatility beyond a linear benchmark
and beyond news volume? Text representations range from word counts to LLM labels; a neural network on the benchmark's own
features is the control. Rules: CLAUDE.md. Design decisions: notes/decisions.md. Licensed WRDS data is not in this
repository (data/ is git-ignored).

## Where things are
- `paper/paper.tex`, `paper/paper.pdf`: the team write-up. `paper/paper_Julien.tex` / `paper_Julien.pdf` is Julien's revised version (10 pages; see `notes/paper_revision_log.md`). Every result number is a macro from `slides/numbers.tex`.
- `results/*.csv`: the frozen aggregate results (tag `results-freeze`); aggregates only, no firm-level data.
- `slides/`: the Beamer decks. **`presentation.tex` / `presentation.pdf` is the presentation deck**: Alan's `alanv2.tex` plus the group's chosen slides from `final.tex`, in alanv2's formatting. Speaker notes: `presentation_notes.pdf`. Editable PowerPoint copy: `presentation.pptx` (`.venv/bin/python slides/make_pptx.py`: XeLaTeX build in Arial, LibreOffice PDF import; every text line is an editable text box, figures are images, no speaker notes). `final.tex` is the earlier group-critique draft (not used). Earlier decks: `slides.tex`, `alanv2.tex`; `slides_Julien.tex` is Julien's aligned copy of the original. Also `numbers.tex` (macros) and the scripts that make them.
- Rung labels: the paper, `presentation.tex` and `final.tex` number the rungs without gaps (R5 embeddings ... R10 network + embeddings + LLM); code and `results/*.csv` keep the internal codes. Mapping: `src/vn/labels.py` and `notes/writeup_number_map.md`.
- `slides_v2/`: Julien's PowerPoint decks: `slides_v3_Julien.pptx` (latest, combines Alan's drawings with the charts; `build_deck_v3.py`) and the earlier `slides_v2_Julien.pptx` (`build_deck.py`).
- `src/vn/`: the pipeline functions; `jobs/`: the heavy one-time jobs; `checks/`: the look-ahead tests; `vol.ipynb`: the notebook.
- `notes/`: decisions, phase summaries, `paper_revision_log.md` (what changed in the final write-up and what is still open).

## Rebuilding the write-up from the saved results (no data needed)
```
python slides/make_numbers.py        # results/*.csv -> slides/numbers.tex (150 macros)
python slides/make_number_map.py     # traces each macro to its source file -> notes/writeup_number_map.md
tectonic paper/paper_Julien.tex      # or paper/paper.tex; any LaTeX works, the figures are in results/figures
tectonic slides/slides_Julien.tex   # or slides/slides.tex
python slides_v2/build_deck_v3.py    # needs python-pptx; optional output path as the first argument
```
`results/p7_llm_spend.csv` holds the LLM spend recorded in the (git-ignored) job ledger, so `make_numbers.py` runs on a clean clone.

## Rerunning the pipeline (needs the licensed data and API access)
Run order, from the job docstrings (each job lists its own arguments and is resumable):
`jobs/pull_wrds.py`, `build_link.py`, `build_data.py`, `build_features.py`, `build_text_blocks.py`, `embed.py`,
`llm_pilot.py`, `llm_label.py`, `llm_block.py`, `build_garch.py`, `walk_text.py`, `placebo.py`, `power.py`,
`marker_shares.py`, `make_figures.py`, then `vol.ipynb` top to bottom. Python 3.12 (the `wrds` package supports up to 3.12);
exact versions are in `requirements.lock`. Secrets (`.env`, `~/.pgpass`) are never committed.
