"""Figures for the write-up (results/figures/), drawn from aggregate tables only (no firm-level data).
Colors from the dataviz reference palette (light mode): one series in blue; up to four series in the
categorical order blue, orange, aqua, yellow with a legend and direct labels; positive vs negative
coefficients on the blue <-> red diverging pair; recessive gray grid and axes; one y-axis per chart.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']     # categorical slots 1-4, fixed order
BLUE, RED, NEUTRAL = '#2a78d6', '#e34948', '#a3a29c'


def _axes(figsize):
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def gain_by_rung(gains, labels, path, period, note=''):
    """Horizontal bars: pooled gain vs R2 (percent of R2's MSE) per rung, value labels at the bar ends."""
    fig, ax = _axes((6.5, 0.45 * len(gains) + 1.2))
    y = np.arange(len(gains))[::-1]
    pct = 100 * np.asarray(gains)
    ax.barh(y, pct, height=0.55, color=BLUE)
    ax.axvline(0, color=INK2, linewidth=0.8)
    span = max(abs(pct).max(), 0.01) * 1.45
    pad = 0.02 * span                                             # label gap, relative to the axis span
    for yi, v in zip(y, pct):
        ax.text(v + (pad if v >= 0 else -pad), yi, f'{v:+.3f}%', va='center', ha='left' if v >= 0 else 'right',
                fontsize=8, color=INK)
    ax.set_yticks(y, labels, color=INK)
    ax.set_xlim(-span if (pct < 0).any() else -0.05 * span, span)
    ax.set_xlabel(f'gain vs R2, % of R2 mean squared error\n(test years {period}, pooled)', color=INK2, fontsize=9)
    ax.set_title('Out-of-sample gain over the R2 benchmark' + (f'\n{note}' if note else ''), color=INK, fontsize=11, loc='left')
    return _save(fig, path)


def gain_by_year(table, rungs, labels, path):
    """Lines: gain vs R2 by test year for up to four rungs (table: rung, period, gain_vs_r2)."""
    fig, ax = _axes((6.5, 3.6))
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.grid(axis='x', visible=False)
    ends = []
    for k, (r, lab) in enumerate(zip(rungs, labels)):
        g = table[(table['rung'] == r) & (table['period'] != 'pooled')].sort_values('period')
        yrs, v = g['period'].astype(int).to_numpy(), 100 * g['gain_vs_r2'].to_numpy()
        ax.plot(yrs, v, color=SERIES[k], linewidth=2, marker='o', markersize=5, label=lab)
        ends.append([v[-1], yrs[-1], lab])
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)                                   # direct labels at least this far apart
    ends.sort(reverse=True)                                  # top-down: push a label down only if it
    top = hi - gap / 2                                       # would sit within `gap` of the one above
    for e in ends:
        e[0] = min(e[0], top)
        top = e[0] - gap
    for y_lab, x_end, lab in ends:
        ax.annotate(lab, (x_end, y_lab), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8,
                    color=INK, annotation_clip=False)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(sorted(table.loc[table['period'] != 'pooled', 'period'].astype(int).unique()))
    ax.set_ylabel('gain vs R2, % of R2 MSE', color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.set_title('Gain over R2 by test year', color=INK, fontsize=11, loc='left')
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + 0.6)
    return _save(fig, path)


def placebo_strip(placebo_gains, real_gain, path, rung_label='R4 (tf-idf)'):
    """Dots: the placebo permutations' pooled gains vs R2 (gray) and the real rung's gain (blue line)."""
    fig, ax = _axes((6.5, 2.4))
    pct = 100 * np.sort(np.asarray(placebo_gains))
    jitter = np.random.default_rng(35137).uniform(-0.12, 0.12, len(pct))
    ax.scatter(pct, jitter, s=40, color=NEUTRAL, edgecolor=SURFACE, linewidth=1.5, zorder=3,
               label=f'{len(pct)} placebo permutations')
    ax.axvline(100 * real_gain, color=BLUE, linewidth=2, zorder=4, label=f'real {rung_label}')
    ax.annotate(f'real {rung_label}: {100 * real_gain:+.3f}%', (100 * real_gain, 0.3), xytext=(4, 0),
                textcoords='offset points', fontsize=8, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks([])
    ax.set_ylim(-0.5, 0.5)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('pooled gain vs R2, % of R2 MSE', color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc='lower left', ncol=2)
    ax.set_title('Real tf-idf gain against its placebo distribution', color=INK, fontsize=11, loc='left')
    return _save(fig, path)


def top_terms_chart(terms, path, fit_label, n=15):
    """Two panels of horizontal bars: largest positive (red, higher volatility) and negative (blue)
    tf-idf coefficients of one fit (terms: top_terms output)."""
    t = terms.head(n)
    fig, axes = plt.subplots(1, 2, figsize=(8, 0.32 * n + 1.4), facecolor=SURFACE)
    for ax, col, color, title in [(axes[0], 'negative', BLUE, 'Lower volatility next week'),
                                  (axes[1], 'positive', RED, 'Higher volatility next week')]:
        ax.set_facecolor(SURFACE)
        y = np.arange(len(t))[::-1]
        ax.barh(y, t[f'{col}_coef'], height=0.6, color=color)
        ax.set_yticks(y, t[f'{col}_term'], fontsize=8, color=INK)
        ax.axvline(0, color=INK2, linewidth=0.8)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, color=INK, fontsize=10, loc='left')
        ax.set_xlabel('ridge coefficient (stemmed tf-idf term)', color=INK2, fontsize=8)
    fig.suptitle(f'Top tf-idf terms, R4 fit for {fit_label}', color=INK, fontsize=11, x=0.02, ha='left')
    return _save(fig, path)


def shock_weeks_bars(groups, real, best_placebo, n, n_placebos, period, path):
    """Paired horizontal bars per subset of weeks: the real tf-idf gain vs R2 (blue) next to the best of its
    placebo permutations (gray), with value labels at the bar ends and n under each subset's name.
    groups: subset names; real, best_placebo: gains as shares of R2's MSE; n: firm-weeks per subset."""
    fig, ax = _axes((5.0, 3.4))
    y = np.arange(len(groups))[::-1].astype(float)
    real_pct, plac_pct = 100 * np.asarray(real), 100 * np.asarray(best_placebo)
    h = 0.34
    ax.barh(y + h / 2 + 0.01, real_pct, height=h, color=BLUE, label='real tf-idf (R4)')
    ax.barh(y - h / 2 - 0.01, plac_pct, height=h, color=NEUTRAL, label=f'best of {n_placebos} placebos')
    lo, hi = min(plac_pct.min(), real_pct.min(), 0), max(plac_pct.max(), real_pct.max())
    pad = 0.02 * (hi - lo)
    for yy, vals in [(y + h / 2 + 0.01, real_pct), (y - h / 2 - 0.01, plac_pct)]:
        for yi, v in zip(yy, vals):
            d = 3 if abs(v) < 0.1 else 2                          # same decimals as the slide macros
            ax.text(v + (pad if v >= 0 else -pad), yi, f'{v:+.{d}f}%'.replace('-', '\u2212'), va='center',
                    ha='left' if v >= 0 else 'right', fontsize=10, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y, [f'{g}\nn = {k:,}' for g, k in zip(groups, n)], color=INK, fontsize=10)
    ax.set_xlim(lo - 0.5 * (hi - lo), hi + 0.3 * (hi - lo))   # room for the value labels
    ax.tick_params(axis='x', labelsize=9)
    ax.set_xlabel(f'gain vs R2, % of R2 mean squared error\n(test years {period})', color=INK2, fontsize=9)
    ax.tick_params(axis='y', length=0)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0))   # above the bars
    ax.set_title("tf-idf's gain over R2: real vs best placebo", color=INK, fontsize=12, loc='left', pad=24)
    return _save(fig, path)
