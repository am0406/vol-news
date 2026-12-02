"""Shock-week figure for slides_v2.tex: real tf-idf (R4) vs its 20 within-firm placebos, on the full
test sample and on the two exploratory (post hoc) shock-week definitions.
Reads aggregates only: results/p4_placebo_R4.csv and results/p6_shock_weeks_placebo.csv.
Writes results/figures/shock_placebo.png. Run from the repo root: python slides/make_shock_figure.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from vn.figures import _save, SURFACE, INK, INK2, GRID, BLUE, NEUTRAL  # same style as the paper

SEED = 35137   # vertical jitter of the placebo dots only


def load_groups():
    """Return [(label, real_t, placebo_ts, real_gain, placebo_gains)] for the three samples."""
    full = pd.read_csv('results/p4_placebo_R4.csv').query("period == 'pooled'")
    rank = pd.read_csv('results/p4_placebo_R4_rank.csv', index_col=0)['value']
    groups = [('Full test sample', rank['real_cw_t'], full['cw_t'].to_numpy(),
               rank['real_gain'], full['gain_vs_r2'].to_numpy())]
    shock = pd.read_csv('results/p6_shock_weeks_placebo.csv')
    names = {'(a) ret_w bottom 5%': 'After a bottom-5% return',
             '(b) abs(ret_w) top 5%': 'After a top-5% absolute move'}
    for key, label in names.items():
        s = shock[shock['subsample'] == key]
        real, plac = s[s['perm'] == 0].iloc[0], s[s['perm'] > 0]   # perm 0 is the real block
        groups.append((label, real['cw_t'], plac['cw_t'].to_numpy(),
                       real['gain_vs_r2'], plac['gain_vs_r2'].to_numpy()))
    return groups


def draw(groups, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), facecolor=SURFACE)
    rng = np.random.default_rng(SEED)
    panels = [(1, 'Clark-West t vs R2', '{:.2f}'), (3, 'Gain vs R2 (% of R2 MSE)', '{:+.2f}%')]
    for ax, (col, title, fmt) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        ax.spines['left'].set_color(GRID)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=11)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        scale = 100 if col == 3 else 1
        for i, g in enumerate(groups):
            y = len(groups) - 1 - i
            plac = g[col + 1] * scale
            ax.scatter(plac, y + rng.uniform(-0.18, 0.18, len(plac)), s=16, color=NEUTRAL,
                       zorder=2, label='20 placebos' if i == 0 else None)
            real = g[col] * scale
            ax.scatter([real], [y], s=90, color=BLUE, marker='D', zorder=3,
                       label='real tf-idf' if i == 0 else None)
            ax.annotate(fmt.format(real), (real, y), xytext=(8, 6), textcoords='offset points',
                        color=BLUE, fontsize=12, fontweight='bold')
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([g[0] for g in groups][::-1] if col == 1 else [''] * len(groups),
                           color=INK, fontsize=12)
        ax.set_title(title, loc='left', color=INK, fontsize=13)
    # no legend: the slide caption says gray dots = placebos, blue diamond = real tf-idf
    return _save(fig, path)


if __name__ == '__main__':
    out = draw(load_groups(), os.path.join('results', 'figures', 'shock_placebo.png'))
    print('wrote', out)
