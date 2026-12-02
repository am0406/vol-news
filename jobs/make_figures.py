"""Figures for the write-up from the aggregate results/*.csv only (no firm-level data), after vol.ipynb
has written them.

  python jobs/make_figures.py

Writes results/figures/: gain_by_rung.png (benchmark and text rungs), gain_nn.png (the networks, on their own
scale: about 100 times the text gains), gain_by_year.png (text rungs), placebo_R4.png, top_terms_R4_last_fit.png,
shock_weeks.png (exploratory shock weeks: tf-idf's gain vs R2 next to its best placebo),
text_gains.png (the four readers and all text combined), top_terms_R4_slide.png (13 terms, for the slides), nn_by_year.png (R8, the network without text,
by test year) and all_models.png (every model on one scale, plus a zoom on the text models).
Rung labels are the display codes of vn.labels (R10b is shown as R8, and so on).
LLM rungs: R7, R8 (with the LLM) and R10llm; R7u was not run.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
from vn import figures
from vn.labels import code
from vn.config import SPEC

RES, FIG = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'results', 'figures')
# figure labels; keys are the internal codes in results/*.csv, labels start with the display code (vn.labels)
LABELS = {'R1': 'R1 benchmark (no news volume)', 'R3': 'R3 dictionary', 'R4': 'R4 tf-idf ridge',
          'R4en': 'R4-EN tf-idf elastic net', 'R6': 'R5 embeddings', 'R8noLLM': 'R7 all text (no LLM)',
          'R10b': 'R8 network, no text', 'R10': 'R9 network + embeddings',
          'R7': 'R6 LLM labels', 'R8': 'R7 all text', 'R10llm': 'R10 network + embeddings + LLM'}
assert all(lab.split()[0] == code(r).split()[0] for r, lab in LABELS.items()), 'a figure label disagrees with vn.labels'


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
    readers = ['R3', 'R4', 'R6', 'R7', 'R8']
    print(figures.gain_by_rung(pooled[readers].to_numpy(), [LABELS[r] for r in readers],
                               os.path.join(FIG, 'text_gains.png'), period, note='ways of reading the news', width=4.4))
    yr = m[(m['rung'] == 'R10b') & (m['period'] != 'pooled')].sort_values('period')
    print('R10b by year:', yr.shape)
    print(figures.gain_by_year_bars(yr['period'].astype(int).tolist(), yr['gain_vs_r2'].to_numpy(),
                                    LABELS['R10b'], os.path.join(FIG, 'nn_by_year.png')))
    every = ['R1', 'R3', 'R4', 'R4en', 'R6', 'R7', 'R8', 'R10b', 'R10', 'R10llm']
    print(figures.all_models(pooled[every].to_numpy(), [LABELS[r] for r in every],
                             [r.startswith('R10') for r in every], os.path.join(FIG, 'all_models.png')))
    terms = pd.read_csv(os.path.join(RES, 'p6_top_terms_R4_last_fit.csv'))
    print(figures.top_terms_chart(terms, os.path.join(FIG, 'top_terms_R4_last_fit.png'), f"test year {SPEC['test_years'][-1]}"))
    print(figures.top_terms_chart(terms, os.path.join(FIG, 'top_terms_R4_slide.png'), f"test year {SPEC['test_years'][-1]}",
                                  n=13, width=6.6))       # slide version: fewer terms (13 shows merger, xyearx), larger text


if __name__ == '__main__':
    main()
