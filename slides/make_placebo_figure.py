"""Two-panel placebo figure for the paper: real tf-idf (R4) against its 20 within-firm placebos, on pooled gain
vs R2 (left) and on the Clark-West t vs R2 (right, with the nominal one-sided 5% value).
Reads aggregates only: results/p4_placebo_R4.csv, results/p4_placebo_R4_rank.csv.
Writes results/figures/placebo_R4_two_panel.png. Run from the repo root: python slides/make_placebo_figure.py"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from vn.figures import _save, SURFACE, INK, INK2, GRID, BLUE, NEUTRAL

SEED = 35137   # vertical jitter of the placebo dots only


def draw(path):
    import matplotlib.pyplot as plt
    p = pd.read_csv('results/p4_placebo_R4.csv').query("period == 'pooled'")
    rank = pd.read_csv('results/p4_placebo_R4_rank.csv', index_col=0)['value']
    rng = np.random.default_rng(SEED)
    jit = rng.uniform(-0.3, 0.3, len(p))
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), facecolor=SURFACE)
    panels = [(p['gain_vs_r2'] * 100, rank['real_gain'] * 100, f"Gain: real ranks {int(rank['rank_gain'])} of 21",
               'pooled gain vs R2 (% of R2 MSE)', '{:+.3f}%'),
              (p['cw_t'], rank['real_cw_t'], f"Clark-West t: real ranks {int(rank['rank_cw_t'])} of 21; "
               f"{int((p['cw_t'] > 1.645).sum())} placebos exceed 1.645", 'Clark-West t vs R2', '{:.2f}')]
    for ax, (vals, real, title, xlab, fmt) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for side in ['top', 'right', 'left']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9, left=False, labelleft=False)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.scatter(vals, jit, s=18, color=NEUTRAL, zorder=2, label='20 within-firm placebos')
        ax.axvline(real, color=BLUE, lw=2, zorder=3, label='real R4 (tf-idf)')
        ax.text(real, 0.42, ' real: ' + fmt.format(real), color=BLUE, fontsize=9, va='bottom')
        ax.set_ylim(-0.6, 0.6)
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_xlabel(xlab, color=INK2, fontsize=9)
    axes[0].axvline(0, color=INK2, lw=0.8)
    axes[1].axvline(1.645, color=INK2, lw=0.9, ls='--')
    axes[1].text(1.645, -0.55, ' 1.645 (nominal 5%)', color=INK2, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc='lower left', labelcolor=INK2)
    return _save(fig, path)


if __name__ == '__main__':
    print('wrote', draw(os.path.join('results', 'figures', 'placebo_R4_two_panel.png')))
