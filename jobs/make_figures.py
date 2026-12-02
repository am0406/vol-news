"""Figures for the write-up from the aggregate results/*.csv only (no firm-level data), after vol.ipynb
has written them.

  python jobs/make_figures.py

Writes results/figures/: gain_by_rung.png (benchmark and text rungs), gain_nn.png (the networks, on their own
scale: about 100 times the text gains), gain_by_year.png (text rungs), placebo_R4.png, top_terms_R4_last_fit.png,
shock_weeks.png (exploratory shock weeks: tf-idf's gain vs R2 next to its best placebo).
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


def shock_weeks(r4_gain, period):
    """shock_weeks.png: all test weeks (metrics.csv, p4_placebo_R4_rank.csv) and the two exploratory
    shock subsets (p6_shock_weeks.csv, p6_shock_weeks_placebo_rank.csv); aggregates only."""
    m = pd.read_csv(os.path.join(RES, 'metrics.csv'), dtype={'period': str})
    n_all = int(m.query("period == 'pooled' and rung == 'R4'")['n'].iloc[0])
    rank = pd.read_csv(os.path.join(RES, 'p4_placebo_R4_rank.csv'), index_col=0)['value']
    sh = pd.read_csv(os.path.join(RES, 'p6_shock_weeks.csv')).query("rung == 'R4'").set_index('subsample')
    spr = pd.read_csv(os.path.join(RES, 'p6_shock_weeks_placebo_rank.csv'), index_col=0)
    print('shock subsets:', list(spr.index), 'shape', sh.shape)
    groups = ['All weeks', 'After big drops\n(bottom 5% return)', 'After big moves\n(top 5% |return|)']
    real = [r4_gain] + [sh.loc[s, 'gain_vs_r2'] for s in spr.index]
    best = [rank['placebo_gain_max']] + [spr.loc[s, 'placebo_gain_max'] for s in spr.index]
    n = [n_all] + [int(sh.loc[s, 'n']) for s in spr.index]
    return figures.shock_weeks_bars(groups, real, best, n, int(rank['n_placebos']), period,
                                    os.path.join(FIG, 'shock_weeks.png'))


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
    print(shock_weeks(pooled['R4'], period))
    terms = pd.read_csv(os.path.join(RES, 'p6_top_terms_R4_last_fit.csv'))
    print(figures.top_terms_chart(terms, os.path.join(FIG, 'top_terms_R4_last_fit.png'), f"test year {SPEC['test_years'][-1]}"))


if __name__ == '__main__':
    main()
