"""slides/numbers.tex: LaTeX macros for every number the slides use, read from results/*.csv (aggregates
only; the CSVs are written by vol.ipynb). Rerun after the notebook:

  .venv/bin/python slides/make_numbers.py

Each macro is one formatted number, e.g. \\RfourGain -> +0.039\\%. Percent macros are shares of R2's
mean squared error unless the name says otherwise. Placeholders for results that do not exist yet
(the LLM rungs) are written as \\textbf{[LLM]}.
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(ROOT, 'slides', 'numbers.tex')


def csv(name, **kw):
    return pd.read_csv(os.path.join(RES, f'{name}.csv'), **kw)


def num(x, d=3, sign=False):
    """Formatted number for LaTeX text: a real minus sign, optional plus sign."""
    s = f'{abs(x):,.{d}f}'
    if x < 0 and float(s.replace(',', '')) != 0:
        return '$-$' + s
    return ('+' if sign else '') + s


def pct(x, d=3, sign=True):
    return num(100 * x, d, sign) + r'\%'


def rung_rows():
    """Pooled gain vs R2 and CW t of every rung (metrics.csv and significance.csv)."""
    m = csv('metrics')
    g = m[m['period'] == 'pooled'].set_index('rung')
    s = csv('significance')
    cw = s[s['test'] == 'CW vs R2'].set_index('rung')['t']
    return g, cw


def macros():
    g, cw = rung_rows()
    out = {}
    out['NTest'] = f'{int(g.loc["R2", "n"]):,}'
    ov = csv('p1_panel_overview')
    out['NFirmWeeks'] = f'{int(ov["firm_weeks"].sum()):,}'
    out['FirmsPerWeek'] = f'{ov["firm_weeks"].sum() / ov["weeks"].sum():.0f}'
    out['NHeadlinesM'] = num(csv('p1_news_funnel')['headlines_after_dedup'].sum() / 1e6, 2)
    out['ROneOOS'] = num(g.loc['R1', 'r2_oos'], 3)
    out['RTwoOOS'] = num(g.loc['R2', 'r2_oos'], 3)
    out['ROneCut'] = num(100 * g.loc['R1', 'r2_oos'], 0) + r'\%'
    p3 = csv('p3_metrics').set_index('period')
    out['RTwoVsROne'] = pct(p3.loc['pooled', 'gain_R2_vs_R1'], 2)
    names = {'R3': 'Rthree', 'R4': 'Rfour', 'R4en': 'RfourEN', 'R6': 'Rsix', 'R8noLLM': 'ReightNoLLM',
             'R10': 'Rten', 'R10b': 'RtenB'}
    for r, n in names.items():
        out[f'{n}Gain'] = pct(g.loc[r, 'gain_vs_r2'], 2 if r in ('R10', 'R10b') else 3)
        if r in cw.index:
            out[f'{n}T'] = num(cw[r], 2)
    nn = csv('p4_nn_tests')
    out['RtenDM'] = num(nn.loc[nn['test'] == 'DM vs R10b', 't'].iloc[0], 2)
    rank = csv('p4_placebo_R4_rank', index_col=0)['value']
    out['PlaceboRankGain'] = f'{int(rank["rank_gain"])}'
    out['PlaceboRankT'] = f'{int(rank["rank_cw_t"])}'
    out['PlaceboN'] = f'{int(rank["n_placebos"])}'
    out['PlaceboTotal'] = f'{int(rank["n_placebos"]) + 1}'
    out['PlaceboMean'] = pct(rank['placebo_gain_mean'])
    out['PlaceboMax'] = pct(rank['placebo_gain_max'])
    fix = csv('p6_masking_fix_rungs', index_col=0)
    out['RfourGainPre'] = pct(fix.loc['R4', 'gain_vs_r2_before'])
    out['RfourTPre'] = num(fix.loc['R4', 'cw_t_before'], 2)
    out['PlaceboRankGainPre'] = f'{int(fix.loc["R4", "placebo_rank_gain_before"])}'
    left = csv('p6_masking_fix_leftovers', index_col=0)
    out['LeftoverBefore'] = f'{int(left.loc["all", "before"]):,}'
    out['LeftoverAfter'] = f'{int(left.loc["all", "after"]):,}'
    sub = csv('p6_subsamples').set_index(['subsample', 'rung'])['gain_vs_r2']
    out['RfourEarn'] = pct(sub[('earnings weeks', 'R4')])
    out['RfourTwentyTwenty'] = pct(sub[('2020', 'R4')])
    out['RfourExTwenty'] = pct(sub[('excluding 2020', 'R4')])
    out['RtenBEarn'] = pct(sub[('earnings weeks', 'R10b')], 1)
    sh = csv('p6_shock_weeks').set_index(['subsample', 'rung'])
    for key, name in zip(['A', 'B'], sh.index.get_level_values(0).unique()):
        out[f'ShockN{key}'] = f'{int(sh.loc[(name, "R4"), "n"]):,}'
        out[f'RfourShock{key}'] = pct(sh.loc[(name, 'R4'), 'gain_vs_r2'], 2)
        out[f'RfourShockT{key}'] = num(sh.loc[(name, 'R4'), 'cw_t'], 2)
        out[f'RsixShock{key}'] = pct(sh.loc[(name, 'R6'), 'gain_vs_r2'], 2)
        mdg = sh.loc[(name, 'R4')].filter(like='min_gain_80')
        out[f'ShockMDGLo{key}'] = pct(mdg.min(), 2, sign=False)
        out[f'ShockMDGHi{key}'] = pct(mdg.max(), 2, sign=False)
    path = os.path.join(RES, 'p6_shock_weeks_placebo_rank.csv')
    if os.path.exists(path):
        spr = pd.read_csv(path, index_col=0)
        for key, name in zip(['A', 'B'], spr.index):
            out[f'ShockPlaceboRankGain{key}'] = f'{int(spr.loc[name, "rank_gain"])}'
            out[f'ShockPlaceboRankT{key}'] = f'{int(spr.loc[name, "rank_cw_t"])}'
    mdg = csv('p3_power_mdg')
    col = 'min_gain_power_80'
    indep = mdg[(mdg['rho_s'] == 0) & (mdg['phi_s'] == 0)][col]
    common = mdg[mdg['rho_s'] > 0][col]
    out['MDGIndep'] = pct(indep.max(), 3, sign=False)
    out['MDGCommonLo'] = pct(common.min(), 2, sign=False)
    out['MDGCommonHi'] = pct(common.max(), 2, sign=False)
    neg = csv('p6_negative_return_slope')
    r2 = neg[neg['rung'] == 'R2'].set_index('test_year')['negative_return_slope']
    out['NegSlopeEarly'] = num(r2.loc[r2.index < r2.index.max()].mean(), 2)
    out['NegSlopeLast'] = num(r2.iloc[-1], 2)
    for k in ['RsevenGain', 'RsevenT', 'RsevenUGain', 'ProbeShare']:
        out[k] = r'\textbf{[LLM]}'
    return out


def main():
    m = macros()
    lines = ['% Generated by slides/make_numbers.py from results/*.csv (aggregates only). Do not edit.']
    lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in m.items()]
    with open(OUT, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'{OUT}: {len(m)} macros')


if __name__ == '__main__':
    main()
