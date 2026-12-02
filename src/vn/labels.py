"""Display labels for the rungs in the paper, the slides and the figures (2026-12-01, group critique).

Internal codes (config.py RUNGS, results/*.csv, macro names in slides/numbers.tex) are unchanged; only
the names a reader sees are renumbered so the ladder has no gaps (the optional topic-model and
RavenPack-sentiment rungs were never run):

  R6 embeddings -> R5     R7 LLM labels -> R6 (R7u -> R6u)     R8 all text -> R7
  R10b network, no text -> R8     R10 network + embeddings -> R9     R10llm network + emb. + LLM -> R10
  R0-R4 keep their numbers; R4en is shown as R4-EN.
"""
import re

DISPLAY = {'R0': 'R0', 'R1': 'R1', 'R2': 'R2', 'R3': 'R3', 'R4': 'R4', 'R4en': 'R4-EN',
           'R6': 'R5', 'R7': 'R6', 'R7u': 'R6u', 'R8noLLM': 'R7 (no LLM)', 'R8': 'R7',
           'R10b': 'R8', 'R10': 'R9', 'R10llm': 'R10'}

# old display codes that change, longest first so R10b is never read as R10 (R4en is not used in text)
_OLD = ['R10llm', 'R10b', 'R10', 'R8', 'R7u', 'R7', 'R6']
# a code only counts as a whole token: not after a letter, digit, underscore or backslash (file names
# such as p7_placebo_R7_rank.csv and macro names stay), and not followed by a letter or digit (R7g stays)
_TOKEN = r'(?<![\w\\])({})(?![\w])'


def code(rung):
    """Display label of an internal rung code, e.g. code('R10b') -> 'R8'."""
    return DISPLAY[rung]


def relabel(text):
    """Renumber old rung codes in prose (LaTeX source) in two passes through placeholders, so a
    relabelled code (R7 -> R6) is never relabelled again (R6 -> R5)."""
    holders = {old: f'@@RUNG{k}@@' for k, old in enumerate(_OLD)}
    for old in _OLD:
        text = re.sub(_TOKEN.format(re.escape(old)), holders[old], text)
    for old, h in holders.items():
        text = text.replace(h, DISPLAY[old])
    return text
