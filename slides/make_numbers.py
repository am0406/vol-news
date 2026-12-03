"""slides/numbers.tex: LaTeX macros for every number the slides use, read from results/*.csv (aggregates
only; the CSVs are written by vol.ipynb). Rerun after the notebook:

  .venv/bin/python slides/make_numbers.py

Each macro is one formatted number, e.g. \\RfourGain -> +0.039\\%. Percent macros are shares of R2's
mean squared error unless the name says otherwise. Placeholders for results that do not exist yet
(the LLM rungs) are written as \\textbf{[LLM]}.
"""
import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from vn.labels import code      # display labels of the rungs (R10b is shown as R8, and so on)
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(ROOT, 'slides', 'numbers.tex')


def csv(name, **kw):
    return pd.read_csv(os.path.join(RES, f'{name}.csv'), **kw)


def num(x, d=3, sign=False):
    """Formatted number for LaTeX text: a real minus sign, optional plus sign."""
    s = f'{abs(x):,.{d}f}'
    if float(s.replace(',', '')) == 0:
        return s                                                     # rounds to zero: no sign
    return ('$-$' if x < 0 else '+' if sign else '') + s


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
    yr = csv('metrics', dtype={'period': str}).query("rung == 'R10b' and period != 'pooled'")['gain_vs_r2']
    out['RtenBYearMin'], out['RtenBYearMax'] = pct(yr.min(), 1), pct(yr.max(), 1)    # R10b's gain by test year
    sh = csv('p6_shock_weeks').set_index(['subsample', 'rung'])
    for key, name in zip(['A', 'B'], sh.index.get_level_values(0).unique()):
        out[f'ShockN{key}'] = f'{int(sh.loc[(name, "R4"), "n"]):,}'
        out[f'RfourShock{key}'] = pct(sh.loc[(name, 'R4'), 'gain_vs_r2'], 2)
        out[f'RfourShockT{key}'] = num(sh.loc[(name, 'R4'), 'cw_t'], 2)
        out[f'RsixShock{key}'] = pct(sh.loc[(name, 'R6'), 'gain_vs_r2'], 2)
        out[f'RtenBShock{key}'] = pct(sh.loc[(name, 'R10b'), 'gain_vs_r2'], 1)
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
    out.update(paper_macros(g, cw))
    pilot = csv('p7_llm_pilot', index_col=0)['value']          # the probe (v1 pilot; it stands under prompt v2)
    out['ProbeN'] = str(int(float(pilot['probe_n'])))
    for k, n in [('probe_share_correct', 'ProbeShare'), ('probe_share_unknown', 'ProbeUnknown'),
                 ('probe_share_wrong', 'ProbeWrong')]:
        out[n] = num(100 * float(pilot[k]), 1) + r'\%'
    out.update(llm_macros(g, cw))
    out.update(paper_v3_macros(g, cw))
    return out


def llm_macros(g, cw):
    """R7 (prompt v2, H0, names hidden), R8 and R10llm (results/metrics.csv, significance.csv, p7_*).
    R7u is not run (2026-11-24 rule: R7 shows no gain, or the student decides), so its macros say so."""
    out, sig = {}, csv('significance')
    out['RsevenGain'], out['RsevenT'] = pct(g.loc['R7', 'gain_vs_r2'], 3), num(cw['R7'], 2)
    out['RsevenP'] = num(sig.query("test == 'CW vs R2' and rung == 'R7'")['p'].iloc[0], 2)
    out['RsevenOOS'] = num(g.loc['R7', 'r2_oos'], 4)
    out['RsevenVsRfourDM'] = num(sig.query("test == 'DM vs R4' and rung == 'R7'")['t'].iloc[0], 2)
    out['ReightGain'], out['ReightT'] = pct(g.loc['R8', 'gain_vs_r2'], 3), num(cw['R8'], 2)
    out['RtenLLMGain'] = pct(g.loc['R10llm', 'gain_vs_r2'], 2)
    t = csv('p7_llm_tests')
    out['RtenLLMVsRtenBDM'] = num(t.query("test == 'DM vs R10b' and rung == 'R10llm'")['t'].iloc[0], 2)
    out['RtenLLMVsRtenDM'] = num(t.query("test == 'DM vs R10' and rung == 'R10llm'")['t'].iloc[0], 2)
    rank = csv('p7_placebo_R7_rank', index_col=0)['value']
    out['RsevenPlaceboRank'], out['RsevenPlaceboRankT'] = f'{int(rank["rank_gain"])}', f'{int(rank["rank_cw_t"])}'
    tl = csv('tuning_log')
    # max_shrinkage is a bool column once pandas parses the csv: compare as text so both forms count
    shrunk = tl.loc[tl['rung'] == 'R7', 'max_shrinkage'].astype(str) == 'True'
    assert len(shrunk) == 5, 'R7 should have one tuning row per test year'
    out['RsevenMaxShrink'] = str(int(shrunk.sum()))
    miss = csv('p7_llm_missing_m', index_col=0)
    out['LlmMissing'] = f"{int(miss['llm_missing'].sum()):,}"
    out['LlmFirmWeeks'] = f"{int(miss['firm_weeks'].sum()):,}"
    try:                                   # the full job ledger is git-ignored; fall back to its committed aggregate
        led = csv('logs/llm_cost')
        total = led['cost_usd'].sum()
        full = led.loc[(led['run'] == 'm') & (led['version'] == 'v2'), 'cost_usd'].sum()
    except FileNotFoundError:
        sp = csv('p7_llm_spend').set_index('scope')['usd']
        total, full = sp['total'], sp['full_run_v2']
    out['LlmSpend'] = '\\$' + num(total, 2)
    out['LlmFullSpend'] = '\\$' + num(full, 2)
    for k in ['RsevenUGain', 'RsevenUT', 'RsevenUVsRsevenDM']:
        out[k] = 'not run'
    return out


# table labels; keys are the internal codes in results/*.csv, labels start with the display code (vn.labels)
LABELS = {'R1': 'R1 benchmark (OLS)', 'R2': 'R2 = R1 + news volume', 'R3': 'R3 dictionary (LM)',
          'R4': 'R4 tf-idf, ridge', 'R4en': 'R4-EN tf-idf, elastic net', 'R6': 'R5 MiniLM embeddings',
          'R7': 'R6 LLM labels, names hidden', 'R8noLLM': 'R7 (no LLM): R3 + R4 + R5',
          'R8': 'R7: R3 + R4 + R5 + R6', 'R10b': 'R8 network, no text',
          'R10': 'R9 network + embeddings', 'R10llm': 'R10 network + embeddings + LLM'}
assert all(lab.startswith(code(r)) for r, lab in LABELS.items()), 'a table label disagrees with vn.labels'


def gain_digits(rung):
    return 2 if rung in ('R10', 'R10b', 'R10llm') else 3


def scorecard_rows(g, cw):
    """Table rows: rung, R2_OOS, gain vs R2 (% of R2's MSE), Clark-West t vs R2 (-- if not nested)."""
    rows = []
    for r, lab in LABELS.items():
        t = num(cw[r], 2) if r in cw.index else '--'
        gain = '--' if r == 'R2' else pct(g.loc[r, 'gain_vs_r2'], gain_digits(r))
        rows.append(f"{lab} & {num(g.loc[r, 'r2_oos'], 4)} & {gain} & {t} \\\\")
    return '\n'.join(rows)


def by_year_rows():
    """Table rows: R2's R2_OOS by test year, then every rung's gain vs R2 by test year and pooled."""
    m = csv('metrics', dtype={'period': str})
    years = sorted(p for p in m['period'].unique() if p != 'pooled') + ['pooled']
    oos = m[m['rung'] == 'R2'].set_index('period')['r2_oos']
    rows = ['R2: R$^2_{OOS}$ & ' + ' & '.join(num(oos[y], 3) for y in years) + ' \\\\ \\midrule']
    gain = m.set_index(['rung', 'period'])['gain_vs_r2']
    for r, lab in LABELS.items():
        if r != 'R2':
            rows.append(lab + ' & ' + ' & '.join(pct(gain[(r, y)], gain_digits(r)) for y in years) + ' \\\\')
    return '\n'.join(rows)


def subsample_rows():
    """Table rows: pre-specified subsample, n, gain vs R2 of R4 (with its CW t), R6, R8 (no LLM), R10b."""
    sub = csv('p6_subsamples').set_index(['subsample', 'rung'])
    rows = []
    for name in dict.fromkeys(sub.index.get_level_values(0)):
        r4 = sub.loc[(name, 'R4')]
        t = '--' if pd.isna(r4['cw_t']) else num(r4['cw_t'], 2)
        cells = [f"{int(r4['n']):,}", pct(r4['gain_vs_r2']), t] + [pct(sub.loc[(name, r), 'gain_vs_r2'], gain_digits(r))
                                                                  for r in ['R6', 'R8noLLM', 'R10b']]
        rows.append(name + ' & ' + ' & '.join(cells) + ' \\\\')
    return '\n'.join(rows)


BENCH_LABELS = {'HAR': 'HAR (Corsi 2009)', 'GARCH': 'GARCH(1,1), raw', 'GARCHcal': 'GARCH(1,1), calibrated',
                'R2g': 'R2 + GARCH', 'R4g': 'R4 on R2 + GARCH'}
BENCH_MARK = {'DM vs R1': r'$^\dagger$', 'CW vs R2': '', 'CW vs R2g': r'$^\ddagger$'}
BENCH_NAMES = {'HAR': 'Har', 'GARCH': 'Garch', 'GARCHcal': 'GarchCal', 'R2g': 'RtwoG', 'R4g': 'RfourG'}


def bench_rows():
    """Scorecard rows for the established benchmarks (results/p8_benchmarks.csv; Section C, 2026-11-25):
    R2_OOS, gain vs R2, and the test statistic, marked by test (dagger: Diebold-Mariano vs R1, two-sided;
    double dagger: Clark-West vs R2 + GARCH; none: Clark-West vs R2)."""
    b = csv('p8_benchmarks').set_index('rung')
    rows = []
    for r, lab in BENCH_LABELS.items():
        t = '--' if pd.isna(b.loc[r, 't']) else num(b.loc[r, 't'], 2) + BENCH_MARK[b.loc[r, 'test']]
        rows.append(f"{lab} & {num(b.loc[r, 'r2_oos'], 4)} & {pct(b.loc[r, 'gain_vs_r2'], 2)} & {t} \\\\")
    return '\n'.join(rows)


def bench_macros():
    """One macro per benchmark number used in the text (results/p8_*.csv)."""
    b, out = csv('p8_benchmarks').set_index('rung'), {}
    out['BenchN'] = f"{int(b['n'].iloc[0]):,}"
    for r, n in BENCH_NAMES.items():
        out[f'{n}OOS'] = num(b.loc[r, 'r2_oos'], 3)
        out[f'{n}Gain'] = pct(b.loc[r, 'gain_vs_r2'], 2)
        out[f'{n}T'] = num(b.loc[r, 't'], 2)
    out['RfourGGainVsRtwoG'] = pct(b.loc['R4g', 'gain_vs_r2g'], 3)
    cal = csv('p8_garch_calibration', index_col=0)
    out['GarchCalSlopeLo'], out['GarchCalSlopeHi'] = num(cal['garch'].min(), 2), num(cal['garch'].max(), 2)
    par = csv('p8_garch_params', index_col=0)
    out['GarchMedianShortMax'] = str(int(par['n_median_short'].max()))
    out['GarchPersistMed'] = num((par['median_alpha'] + par['median_beta']).dropna().median(), 3)
    return out


def paper_macros(g, cw):
    """Numbers the paper uses beyond the slides (all from results/*.csv)."""
    out = {'ScorecardRows': scorecard_rows(g, cw), 'ByYearRows': by_year_rows(), 'SubsampleRows': subsample_rows(),
           'BenchRows': bench_rows(), **bench_macros()}
    out['ROneOOSFour'] = num(g.loc['R1', 'r2_oos'], 4)
    est = csv('p7_llm_cost_estimate')
    out['NNewsFirmWeeks'] = f"{int(est['requests'].max()):,}"
    ov = csv('p1_panel_overview').set_index('year')
    mid = ov.loc[2018:2021, 'no_news_share']
    out['NoNewsLo'], out['NoNewsHi'] = num(100 * mid.min(), 0) + r'\%', num(100 * mid.max(), 0) + r'\%'
    out['NoNewsLate'] = num(100 * ov.loc[2022:2023, 'no_news_share'].max(), 0) + r'\%'
    out['SampleFirst'], out['SampleLast'] = str(ov.index.min()), str(ov.index.max())
    sub = csv('p6_subsamples').set_index(['subsample', 'rung'])['gain_vs_r2']
    for key, name in [('News', 'news weeks'), ('Other', 'other weeks'), ('Small', 'small third'),
                      ('Mid', 'middle third'), ('Large', 'large third')]:
        out[f'Rfour{key}'] = pct(sub[(name, 'R4')])
    out['RtenBSubMin'] = pct(sub[sub.index.get_level_values(1) == 'R10b'].min(), 1)
    tl = csv('tuning_log')
    out['NTestYears'] = str(tl.loc[tl['rung'] == 'R4', 'test_year'].nunique())
    out['EnetEdges'] = str(int((tl.loc[tl['rung'] == 'R4en', 'at_grid_edge'] != 'no').sum()))
    out['RsixTopEdge'] = str(int((tl.loc[tl['rung'] == 'R6', 'at_grid_edge'] == 'top').sum()))
    rank = csv('p4_placebo_R4_rank', index_col=0)['value']
    out['PlaceboCWTMax'] = num(rank['placebo_cw_t_max'], 2)
    # how often the nominal Clark-West test "rejects" on the 20 within-firm placebos (pooled t > 1.645)
    pt = csv('p4_placebo_R4').query("period == 'pooled'")['cw_t']
    out['PlaceboMeanT'] = num(pt.mean(), 2)
    out['PlaceboNAbove'] = str(int((pt > 1.645).sum()))
    # Diebold-Mariano t of R10b vs R2 (weekly mean of e2_R2 - e2_R10b, Newey-West 4 lags, as in vn.evaluate)
    wl = csv('weekly_losses').query("rung == 'R10b'").sort_values('week_start')['dm_diff_mean'].to_numpy(float)
    T, L = len(wl), 4
    u = wl - wl.mean()
    lrv = u @ u / T + sum(2 * (1 - j / (L + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, L + 1))
    out['RtenBVsRtwoDM'] = num(wl.mean() / (lrv / T) ** 0.5, 2, sign=True)
    spr = csv('p6_shock_weeks_placebo_rank', index_col=0)
    for key, name in zip(['A', 'B'], spr.index):
        out[f'ShockPlaceboMax{key}'] = pct(spr.loc[name, 'placebo_gain_max'], 2)
        out[f'ShockPlaceboMean{key}'] = pct(spr.loc[name, 'placebo_gain_mean'], 2)
    out['ShockPlaceboMaxTB'] = num(spr.iloc[1]['placebo_cw_t_max'], 2)
    out['DelistWeeks'] = f"{int(csv('p1_price_checks')['last_trading_week'].sum()):,}"
    mk = csv('p6_marker_shares').set_index('marker')['own_share']
    for k in ['MU', 'WM', 'HJ']:
        out[f'Marker{k}'] = num(100 * mk[k], 0) + r'\%'
    fix = csv('p6_masking_fix_rungs', index_col=0)
    out['RfourENGainPre'] = pct(fix.loc['R4en', 'gain_vs_r2_before'])
    out['RtenGainPre'] = pct(fix.loc['R10', 'gain_vs_r2_before'], 2)
    out['RsixGainPre'] = pct(fix.loc['R6', 'gain_vs_r2_before'])
    out['PlaceboRankTPre'] = f'{int(fix.loc["R4", "placebo_rank_cw_t_before"])}'
    return out


PERIODS = {'2010--2013': (2010, 2013), '2014--2017': (2014, 2017), '2018--2021': (2018, 2021),
           '2022--2023': (2022, 2023)}


def sample_rows():
    """Paper Table 1: firm-weeks, firms per week, share without news and mean headlines per firm-week
    (zeros included) by period, from p1_panel_overview.csv; shares and means weighted by firm-weeks."""
    ov = csv('p1_panel_overview')
    rows = []
    for lab, (a, b) in {**PERIODS, 'All years': (ov['year'].min(), ov['year'].max())}.items():
        p = ov[(ov['year'] >= a) & (ov['year'] <= b)]
        fw = p['firm_weeks']
        cells = [f'{int(fw.sum()):,}', f"{fw.sum() / p['weeks'].sum():.0f}",
                 num(100 * (p['no_news_share'] * fw).sum() / fw.sum(), 1) + r'\%',
                 num((p['headlines_mean'] * fw).sum() / fw.sum(), 1)]
        rows.append(('\\midrule\n' if lab == 'All years' else '') + lab + ' & ' + ' & '.join(cells) + ' \\\\')
    return '\n'.join(rows)


def by_year_off_rows():
    """Paper Table 4: by_year_rows, with 'off' where the tuning chose maximum shrinkage
    (results/tuning_log.csv, max_shrinkage), so the rung equals R2 that year."""
    m = csv('metrics', dtype={'period': str})
    years = sorted(p for p in m['period'].unique() if p != 'pooled') + ['pooled']
    tl = csv('tuning_log')
    off = set(zip(tl.loc[tl['max_shrinkage'].astype(str) == 'True', 'rung'], tl.loc[tl['max_shrinkage'].astype(str) == 'True', 'test_year'].astype(str)))
    oos = m[m['rung'] == 'R2'].set_index('period')['r2_oos']
    rows = ['R2: R$^2_{OOS}$ & ' + ' & '.join(num(oos[y], 3) for y in years) + ' \\\\ \\midrule']
    gain = m.set_index(['rung', 'period'])['gain_vs_r2']
    for r, lab in LABELS.items():
        if r != 'R2':
            cells = ['off' if (r, y) in off else pct(gain[(r, y)], gain_digits(r)) for y in years]
            rows.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
    return '\n'.join(rows)


def subsample_short_rows():
    """Paper Table 5: subsample_rows without the all-text-but-LLM column: n, R4 gain and CW t, R6, R10b."""
    sub = csv('p6_subsamples').set_index(['subsample', 'rung'])
    rows = []
    for name in dict.fromkeys(sub.index.get_level_values(0)):
        r4 = sub.loc[(name, 'R4')]
        t = '--' if pd.isna(r4['cw_t']) else num(r4['cw_t'], 2)
        cells = [f"{int(r4['n']):,}", pct(r4['gain_vs_r2']), t] + [pct(sub.loc[(name, r), 'gain_vs_r2'], gain_digits(r))
                                                                  for r in ['R6', 'R10b']]
        rows.append(name + ' & ' + ' & '.join(cells) + ' \\\\')
    return '\n'.join(rows)


COVID_ROWS = [('R4', 'tf-idf (R4)', 'cw_vs_r2_t'), ('R6', 'Embeddings (R5)', 'cw_vs_r2_t'),
              ('R7', 'LLM labels (R6)', 'cw_vs_r2_t'), ('R10b', 'Network, no text (R8)', 'dm_vs_r2_t'),
              ('R10', 'Network + embeddings (R9)', 'dm_vs_r10b_t'),
              ('R10llm', 'Network + embeddings + LLM (R10)', 'dm_vs_r10b_t')]


def covid_macros(g, cw):
    """Paper Section 5.2 (decisions.md Section C, 2026-12-02): macros and table rows from
    results/p9_excluding_covid.csv (sets A = excluding 2020, B = excluding 2020 and 2021); the all-years
    column from metrics.csv, significance.csv, p4_nn_tests.csv, p7_llm_tests.csv and weekly_losses.csv."""
    x = csv('p9_excluding_covid').set_index(['set', 'rung'])
    sets = {'A': 'excluding 2020', 'B': 'excluding 2020 and 2021'}
    out = {}
    for k, s in sets.items():
        out[f'CovidRtwoOOSEx{k}'] = num(x.loc[(s, 'R2'), 'r2_oos'], 3)
        out[f'CovidNEx{k}'] = f"{int(x.loc[(s, 'R2'), 'n']):,}"
        for r, n in [('R4', 'Rfour'), ('R6', 'Rsix'), ('R7', 'Rseven'), ('R10b', 'RtenB'), ('R10', 'Rten'),
                     ('R10llm', 'RtenLLM')]:
            out[f'Covid{n}Ex{k}'] = pct(x.loc[(s, r), 'gain_vs_r2'], gain_digits(r))
        out[f'CovidRfourTEx{k}'] = num(x.loc[(s, 'R4'), 'cw_vs_r2_t'], 2)
        out[f'CovidRtenvsRtenBDMEx{k}'] = num(x.loc[(s, 'R10'), 'dm_vs_r10b_t'], 2)
        out[f'CovidRtenLLMvsRtenBDMEx{k}'] = num(x.loc[(s, 'R10llm'), 'dm_vs_r10b_t'], 2)
        out[f'CovidRtenvsRtenBPEx{k}'] = num(x.loc[(s, 'R10'), 'dm_vs_r10b_p'], 2)
    sig = pd.concat([csv('significance'), csv('p4_nn_tests'), csv('p7_llm_tests')]).drop_duplicates(['test', 'rung'])
    dm_b = sig[sig['test'] == 'DM vs R10b'].set_index('rung')['t']
    full_t = {'R10b': float(paper_macros_rtenb_dm()), 'R10': dm_b['R10'], 'R10llm': dm_b['R10llm']}
    rows = ["Benchmark R2: $R^2_{OOS}$ & " + num(g.loc['R2', 'r2_oos'], 3) + ' & ' +
            ' & '.join(num(x.loc[(s, 'R2'), 'r2_oos'], 3) for s in sets.values()) + ' \\\\ \\midrule']
    for r, lab, col in COVID_ROWS:
        d = gain_digits(r)
        t0 = cw[r] if col == 'cw_vs_r2_t' else full_t[r]
        cells = [f"{pct(g.loc[r, 'gain_vs_r2'], d)} ({num(t0, 2)})"]
        cells += [f"{pct(x.loc[(s, r), 'gain_vs_r2'], d)} ({num(x.loc[(s, r), col], 2)})" for s in sets.values()]
        rows.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
    rows.append('\\midrule\nFirm-weeks & ' + f"{int(g.loc['R2', 'n']):,} & " +
                ' & '.join(f"{int(x.loc[(s, 'R2'), 'n']):,}" for s in sets.values()) + ' \\\\')
    out['CovidRows'] = '\n'.join(rows)
    return out


def paper_macros_rtenb_dm():
    """R10b's Diebold-Mariano t against R2 (weekly mean of e2_R2 - e2_R10b, Newey-West 4 lags), as in
    paper_macros' RtenBVsRtwoDM, unformatted."""
    wl = csv('weekly_losses').query("rung == 'R10b'").sort_values('week_start')['dm_diff_mean'].to_numpy(float)
    T, L = len(wl), 4
    u = wl - wl.mean()
    lrv = u @ u / T + sum(2 * (1 - j / (L + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, L + 1))
    return wl.mean() / (lrv / T) ** 0.5


def paper_v3_macros(g, cw):
    """New macros for paper v3 (notes/paper_v3_instructions.md, 2026-12-02). Existing macros unchanged."""
    out = {'SampleRows': sample_rows(), 'ByYearRowsOff': by_year_off_rows(), 'SubsampleRowsShort': subsample_short_rows(),
           **covid_macros(g, cw)}
    sh = csv('p6_shock_weeks').set_index(['subsample', 'rung'])
    a = sh.index.get_level_values(0).unique()[0]                            # (a) ret_w bottom 5%
    out['RsevenShockA'] = pct(sh.loc[(a, 'R7'), 'gain_vs_r2'], 3)
    out['RsevenVsRfourShockDMA'] = num(sh.loc[(a, 'R7'), 'dm_t'], 2)
    out['RtenShockA'] = pct(sh.loc[(a, 'R10'), 'gain_vs_r2'], 2)
    out['RtenVsRtenBShockDMA'] = num(sh.loc[(a, 'R10'), 'dm_t'], 2)
    wl = csv('weekly_losses').query("rung == 'R1'")
    sse = wl.groupby(pd.to_datetime(wl['week_start']).dt.year)['sse_R2'].sum()
    out['RtwoSSEShareTwenty'] = num(100 * sse[2020] / sse.sum(), 0) + r'\%'
    out['RatioNNTfidf'] = f"{g.loc['R10b', 'gain_vs_r2'] / g.loc['R4', 'gain_vs_r2']:.0f}"
    out['NDistinctFirms'] = f"{int(csv('p1_distinct_firms')['distinct_firms'].iloc[0]):,}"
    et = csv('p1_earnings_timing', index_col=0)['value']
    out['EarnEffMove'] = num(100 * et['share_effective_week_differs'], 2) + r'\%'
    nov = csv('p1_novelty_options')
    base, frozen = nov[nov['rule'].str.startswith('R0')], nov[nov['rule'].str.contains('frozen')]
    out['NoveltyHeadShare'] = num(100 * frozen['headlines'].sum() / base['headlines'].sum(), 0) + r'\%'
    out['NoveltyFWShare'] = num(100 * frozen['news_firm_weeks'].sum() / base['news_firm_weeks'].sum(), 1) + r'\%'
    neg = csv('p6_negative_return_slope')
    r2 = neg[neg['rung'] == 'R2'].set_index('test_year')['negative_return_slope']
    out['NegEffectPre'] = num(-0.01 * r2.loc[r2.index < r2.index.max()].mean(), 3)   # 1% weekly loss, decimal returns
    out['NegEffectPost'] = num(-0.01 * r2.iloc[-1], 3)
    m = csv('metrics', dtype={'period': str}).set_index(['rung', 'period'])
    out['RfourYrNineteen'] = pct(m.loc[('R4', '2019'), 'gain_vs_r2'], 3)
    out['RtenBYrNineteen'] = pct(m.loc[('R10b', '2019'), 'gain_vs_r2'], 1)
    out['RtenBYrTwenty'] = pct(m.loc[('R10b', '2020'), 'gain_vs_r2'], 1)
    oos = m.xs('R2')['r2_oos']
    out['RTwoOOSTwenty'] = num(oos['2020'], 3)
    calm = oos[['2019', '2021', '2023']]
    out['RTwoOOSCalmLo'], out['RTwoOOSCalmHi'] = num(calm.min(), 2), num(calm.max(), 2)
    sub = csv('p6_subsamples').set_index(['subsample', 'rung'])['gain_vs_r2']
    out['RtenBNoNews'] = pct(sub[('no-news weeks', 'R10b')], 2)
    out['RfourEarnT'] = num(csv('p6_subsamples').set_index(['subsample', 'rung']).loc[('earnings weeks', 'R4'), 'cw_t'], 2)
    tl = csv('tuning_log')
    out['RthreeMaxShrink'] = str(int((tl.loc[tl['rung'] == 'R3', 'max_shrinkage'].astype(str) == 'True').sum()))
    return out


def add_abs(m):
    """For every signed percent macro (+x\\% or $-$x\\%), an unsigned twin ending in Abs, for prose."""
    for k, v in list(m.items()):
        if v.endswith(r'\%') and (v.startswith('+') or v.startswith('$-$')):
            m[k + 'Abs'] = v[1:] if v.startswith('+') else v[3:]
    return m


def ordinal(k):
    k = int(k)
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def add_ordinals(m):
    """For every rank macro (name contains 'Rank', value a whole number), a twin ending in Ord: 1 -> 1st."""
    for k, v in list(m.items()):
        if 'Rank' in k and v.isdigit():
            m[k + 'Ord'] = ordinal(v)
    return m


def main():
    m = add_abs(add_ordinals(macros()))
    lines = ['% Generated by slides/make_numbers.py from results/*.csv (aggregates only). Do not edit.']
    lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in m.items()]
    with open(OUT, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'{OUT}: {len(m)} macros')


if __name__ == '__main__':
    main()
