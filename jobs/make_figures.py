"""Figures for the write-up from the aggregate results/*.csv only (no firm-level data), after vol.ipynb
has written them.

  python jobs/make_figures.py

Writes results/figures/: gain_by_rung.png (benchmark and text rungs), gain_nn.png (the networks, on their own
scale: about 100 times the text gains), gain_by_year.png (text rungs), placebo_R4.png, top_terms_R4_last_fit.png.
LLM rungs: R7, R8 (with the LLM) and R10llm; R7u was not run.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
from vn import figures
from vn.config import SPEC

RES, FIG = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'results', 'figures')
LABELS = {'R1': 'R1 benchmark (no news volume)', 'R3': 'R3 dictionary', 'R4': 'R4 tf-idf ridge',
          'R4en': 'R4 tf-idf elastic net', 'R6': 'R6 embeddings', 'R8noLLM': 'R8 (no LLM)',
          'R10b': 'R10b network, no text', 'R10': 'R10 network + embeddings',
          'R7': 'R7 LLM labels', 'R8': 'R8 (with LLM)', 'R10llm': 'R10 + embeddings + LLM'}


def main():
    m = pd.read_csv(os.path.join(RES, 'metrics.csv'), dtype={'period': str})
    pooled = m[m['period'] == 'pooled'].set_index('rung')['gain_vs_r2']
    period = f"{SPEC['test_years'][0]}-{SPEC['test_years'][-1]}"
    text = [r for r in ['R1', 'R3', 'R4', 'R4en', 'R6', 'R7', 'R8noLLM', 'R8'] if r in pooled.index]
    print(figures.gain_by_rung(pooled[text].to_numpy(), [LABELS[r] for r in text], os.path.join(FIG, 'gain_by_rung.png'),
                               period, note='benchmark and text rungs'))
    nn = [r for r in ['R10b', 'R10', 'R10llm'] if r in pooled.index]
    print(figures.gain_by_rung(pooled[nn].to_numpy(), [LABELS[r] for r in nn], os.path.join(FIG, 'gain_nn.png'),
                               period, note='neural networks (scikit-learn MLP)'))
    four = ['R4', 'R6', 'R7', 'R8']
    print(figures.gain_by_year(m, four, [LABELS[r] for r in four], os.path.join(FIG, 'gain_by_year.png')))
    perms = pd.read_csv(os.path.join(RES, 'p4_placebo_R4.csv'), dtype={'period': str})
    print(figures.placebo_strip(perms.loc[perms['period'] == 'pooled', 'gain_vs_r2'], pooled['R4'], os.path.join(FIG, 'placebo_R4.png')))
    terms = pd.read_csv(os.path.join(RES, 'p6_top_terms_R4_last_fit.csv'))
    print(figures.top_terms_chart(terms, os.path.join(FIG, 'top_terms_R4_last_fit.png'), f"test year {SPEC['test_years'][-1]}"))


if __name__ == '__main__':
    main()
