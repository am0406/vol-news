"""vn.labels: rung display labels and the placeholder relabel used on paper/paper.tex."""
from vn.labels import DISPLAY, code, relabel


def test_each_code_is_renumbered_once():
    # R7 -> R6 must not then become R5 (the reason for the placeholders)
    assert relabel('R6 and R7 and R8') == 'R5 and R6 and R7'


def test_longest_code_wins():
    assert relabel('R10b vs R10 vs R10llm') == 'R8 vs R9 vs R10'
    assert relabel('R7u') == 'R6u'
    assert relabel('R8 (no LLM)') == 'R7 (no LLM)'


def test_macros_files_and_unchanged_codes_stay():
    text = r'\RsixGain{} p7_placebo_R7_rank.csv R7g R2 R3 R4'
    assert relabel(text) == text


def test_display_codes_are_distinct_where_rungs_differ():
    shown = [v for k, v in DISPLAY.items() if k != 'R8noLLM']
    assert len(shown) == len(set(shown))
    assert code('R10b') == 'R8'
