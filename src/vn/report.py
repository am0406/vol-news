"""Phase 3 pieces around walk_forward and evaluate: running the benchmark rungs, the forecast table the
forecast canary checks, and the aggregate tables of results/p3_*.csv (coverage, coefficients, in-sample
vs out-of-sample R2, the CLAUDE.md sanity checks). Pure functions; only aggregates come out.
"""
import os
import numpy as np, pandas as pd
from vn.blocks import build_block
from vn.docs import build_docs
from vn.evaluate import evaluate, newey_west_t, nw_lags, r0_forecast, significance, weekly_losses
from vn.garch import garch_feature, garch_forecasts
from scipy.stats import norm
from vn.panel import build_panel
from vn.walk import walk_forward


def run_rungs(panel, blocks, spec, rungs, log_path, verbose=True):
    """walk_forward for each rung: ({rung: forecasts}, {rung: fits by test year})."""
    forecasts, fits = {}, {}
    for r in rungs:
        forecasts[r], fits[r] = walk_forward(r, panel, blocks, spec, log_path, verbose=verbose)
    return forecasts, fits


def forecast_table(panel, forecasts, spec):
    """Test-year rows of the panel: R0 and each rung's yhat (NaN where a rung has no forecast).
    Forecast columns only, never y: this is what the forecast canary compares."""
    test = np.isin(panel.index.get_level_values('week_start').year, spec['test_years'])
    out = pd.DataFrame({'R0': r0_forecast(panel, spec['r0_min_weeks'])}, index=panel.index)
    for r, f in forecasts.items():
        out[r] = f['yhat'].reindex(panel.index)
    return out[test]


def benchmark_forecasts(data, spec, log_path, rungs=('R1', 'R2'), block_names=(), garch=False):
    """data dict -> build_docs -> build_panel -> build_block (each of block_names) -> R0 and the rungs
    on the test-year rows (the forecast canary's build_fn; the same run_rungs and forecast_table as the
    main run, so text fitting such as the tf-idf vocabulary is redone from scratch). garch=True: the
    GARCH(1,1) column is rebuilt from the prices too (vn.garch.garch_feature, parameters refit) and GARCH
    raw is added as a column (Section C, 2026-11-25)."""
    docs = build_docs(data, spec)[0]
    panel = build_panel(data, spec, docs=docs)
    if garch:
        panel = panel.assign(garch=garch_feature(data['prices'], panel.index, spec['garch'])[0])
    blocks = {b: build_block(b, data, panel, spec, docs=docs) for b in block_names}
    forecasts, _ = run_rungs(panel, blocks, spec, list(rungs), log_path, verbose=False)
    if garch:
        forecasts['GARCH'] = garch_forecasts(panel, spec)
    return forecast_table(panel, forecasts, spec)


def coverage(panel, table, spec):
    """By test year: panel rows, rows in the common evaluation sample, and rows missing each base
    feature that is ever missing (those rows get no forecast: missing values are dropped, never filled)."""
    p = panel[np.isin(panel.index.get_level_values('week_start').year, spec['test_years'])]
    yr, tyr = p.index.get_level_values('week_start').year, table.index.get_level_values('week_start').year
    out = pd.DataFrame({'panel_rows': p.groupby(yr).size(), 'eval_rows': table.groupby(tyr).size()})
    miss = p[spec['r2_cols']].isna()
    for c in miss.columns[miss.any()]:
        out[f'missing_{c}'] = miss[c].groupby(yr).sum()
    out['missing_R0'] = r0_missing(panel, spec).reindex(out.index).fillna(0).astype(int)
    out.loc['all'] = out.sum()
    return out.astype(int)


def r0_missing(panel, spec):
    """Test-year rows without an R0 forecast (no earlier y at all), by year."""
    r0 = r0_forecast(panel, spec['r0_min_weeks'])
    yr = panel.index.get_level_values('week_start').year
    test = np.isin(yr, spec['test_years'])
    return r0[test].isna().groupby(yr[test]).sum()


def coefficients(fits, spec):
    """OLS coefficients of each rung's yearly fit (rung, test_year, term, coef): aggregates only."""
    rows = []
    for rung, by_year in fits.items():
        terms = ['const', *spec['rungs'][rung]['base']]
        for year, f in by_year.items():
            rows += [{'rung': rung, 'test_year': year, 'term': t, 'coef': float(c)} for t, c in zip(terms, f['coef'])]
    return pd.DataFrame(rows)


def in_vs_out_r2(fits, table):
    """Per rung and test year: the fit's in-sample R2 and MSE (train rows, vs the train mean of y) and the
    same fit's out-of-sample R2 on that year's evaluation rows vs the test year's own mean (each R2
    against its own sample's mean) and vs the train mean, plus the out-of-sample MSE. A 'pooled' row
    per rung: mean in-sample R2 and MSE over the yearly fits; out-of-sample 1 - sum SSE / sum SST over
    the test years (each year around its own mean)."""
    yr = table.index.get_level_values('week_start').year
    rows = []
    for rung, by_year in fits.items():
        sse_all = sst_all = 0.0
        for year, f in by_year.items():
            g = table[yr == year]
            sse = float(((g['y'] - g[rung]) ** 2).sum())
            sst = float(((g['y'] - g['y'].mean()) ** 2).sum())
            sse_all, sst_all = sse_all + sse, sst_all + sst
            rows.append({'rung': rung, 'test_year': str(year), 'in_sample_r2': f['train_r2'], 'oos_r2': 1 - sse / sst,
                         'oos_r2_vs_train_mean': 1 - sse / float(((g['y'] - f['train_mean']) ** 2).sum()),
                         'in_sample_mse': f['train_mse'], 'oos_mse': sse / len(g)})
        yearly = pd.DataFrame(rows[-len(by_year):])
        rows.append({'rung': rung, 'test_year': 'pooled', 'in_sample_r2': yearly['in_sample_r2'].mean(),
                     'oos_r2': 1 - sse_all / sst_all, 'oos_r2_vs_train_mean': np.nan,
                     'in_sample_mse': yearly['in_sample_mse'].mean(), 'oos_mse': sse_all / len(table)})
    return pd.DataFrame(rows)


def sanity_checks(metrics, inout, target):
    """CLAUDE.md sanity checks (a failure means a bug until shown otherwise). metrics: evaluate's
    metrics table; inout: in_vs_out_r2; target: vn.diagnose.target_checks (by year plus 'all').
    'Wide margin' for R1 vs R0 is read as: pooled R2_OOS of at least 0.10 and positive in every test year."""
    m = metrics[metrics['rung'] == 'R1'].set_index('period')['r2_oos']
    years = target.drop(index='all')
    pooled = inout[inout['test_year'] == 'pooled']
    gap = pooled['in_sample_r2'] - pooled['oos_r2']
    yearly = inout[inout['test_year'] != 'pooled']
    above = sorted({f"{r.rung} {r.test_year}" for r in yearly.itertuples() if r.oos_r2 >= r.in_sample_r2})
    rows = [
        ('R1 beats R0 by a wide margin', 'pooled R2_OOS >= 0.10 and > 0 every test year',
         f"pooled {m['pooled']:.4f}; min year {m.drop('pooled').min():.4f}",
         bool(m['pooled'] >= 0.10 and (m.drop('pooled') > 0).all())),
        ('in-sample R2 > out-of-sample R2', 'pooled over the test years, each R2 vs its own sample mean; every rung',
         f"smallest pooled gap {gap.min():.4f}; years with out-of-sample >= in-sample: {', '.join(above) or 'none'}",
         bool((gap > 0).all())),
        ('corr(y, rv_w) between 0.3 and 0.9', 'all years together; every year shown',
         f"all {target.loc['all', 'corr_y_rv_w']:.4f}; years {years['corr_y_rv_w'].min():.4f}-{years['corr_y_rv_w'].max():.4f}",
         bool(0.3 <= target.loc['all', 'corr_y_rv_w'] <= 0.9)),
        ('mean y higher in earnings weeks', 'every year',
         f"smallest difference {(years['y_earn_weeks'] - years['y_other_weeks']).min():.4f}",
         bool((years['y_earn_weeks'] > years['y_other_weeks']).all())),
    ]
    return pd.DataFrame(rows, columns=['check', 'rule', 'value', 'pass'])


def metrics_wide(metrics):
    """R2_OOS by period (rows) and rung (columns), plus R2's gain over R1 (the news-volume features):
    1 - MSE(R2) / MSE(R1), reported only (no test was pre-specified for it)."""
    w = metrics.pivot(index='period', columns='rung', values='r2_oos')
    mse = metrics.pivot(index='period', columns='rung', values='mse')
    w['gain_R2_vs_R1'] = 1 - mse['R2'] / mse['R1']
    w['n'] = metrics.groupby('period')['n'].first()
    return w.loc[['pooled', *sorted(p for p in w.index if p != 'pooled')]]


def save(df, out_dir, name, prefix='p3'):
    """Aggregate table -> results/<prefix>_<name>.csv; returns df for display."""
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f'{prefix}_{name}.csv'))
    return df


def text_metrics(metrics, sig, rungs):
    """Per text rung and period: R2_OOS, gain vs R2; pooled rows carry the Clark-West t and p vs R2."""
    m = metrics[metrics['rung'].isin(rungs)][['rung', 'period', 'n', 'r2_oos', 'gain_vs_r2']]
    cw = sig[sig['test'] == 'CW vs R2'].set_index('rung')[['t', 'p']].rename(columns={'t': 'cw_t', 'p': 'cw_p'})
    m = m.join(cw, on='rung')
    m.loc[m['period'] != 'pooled', ['cw_t', 'cw_p']] = np.nan
    return m.reset_index(drop=True)


def placebo_rank(perms, real_gain, real_t):
    """Where the real pooled gain vs R2 (and CW t) ranks among the placebo permutations: rank 1 = the
    largest of the 1 + n values; share of placebos at least as large."""
    pooled = perms[perms['period'] == 'pooled']
    g, t = pooled['gain_vs_r2'].to_numpy(), pooled['cw_t'].to_numpy()
    return pd.Series({'n_placebos': len(g), 'real_gain': real_gain, 'rank_gain': int(1 + (g > real_gain).sum()),
                      'share_placebo_gain_ge_real': float((g >= real_gain).mean()),
                      'placebo_gain_mean': g.mean(), 'placebo_gain_max': g.max(),
                      'real_cw_t': real_t, 'rank_cw_t': int(1 + (t > real_t).sum()), 'placebo_cw_t_max': t.max()})


def masking_fix_compare(before, after, rank_before, rank_after):
    """Pooled gain vs R2 and Clark-West t of each text rung before and after the 2026-11-24 masking fix
    (before / after: text_metrics tables), plus R4's placebo ranks (placebo_rank Series)."""
    cols = ['gain_vs_r2', 'cw_t']
    b = before[before['period'] == 'pooled'].set_index('rung')[cols].add_suffix('_before')
    a = after[after['period'] == 'pooled'].set_index('rung')[cols].add_suffix('_after')
    out = b.join(a, how='outer')[['gain_vs_r2_before', 'gain_vs_r2_after', 'cw_t_before', 'cw_t_after']]
    for k in ['rank_gain', 'rank_cw_t']:
        out.loc['R4', f'placebo_{k}_before'] = rank_before[k]
        out.loc['R4', f'placebo_{k}_after'] = rank_after[k]
    return out


def cw_by_years(weekly, rung, groups):
    """A rung's gain vs R2 and Clark-West t (one-sided, Newey-West, lags by the group's T) within groups
    of test years, from the weekly_losses table: {label: [years]}."""
    w = weekly[weekly['rung'] == rung].set_index('week_start').sort_index()
    rows = []
    for label, years in groups.items():
        g = w[w.index.year.isin(years)]
        lags = nw_lags(len(g))
        t = newey_west_t(g['cw_adj_mean'], lags)
        rows.append({'rung': rung, 'years': label, 'n_weeks': len(g), 'lags': lags,
                     'gain_vs_r2': 1 - g['sse_model'].sum() / g['sse_R2'].sum(), 'cw_t': t, 'cw_p': norm.sf(t)})
    return pd.DataFrame(rows)


def years_only(weekly, years, cw_rungs, dm_pairs, dm_vs_ref=()):
    """EXPLORATORY (decisions.md Section C, 2026-12-02): each rung's n, R2_OOS and gain vs the reference
    (column sse_R2) on the test weeks of `years` only, from a weekly_losses table (saved forecasts, no
    refit). Tests as on the full period: Clark-West vs the reference for cw_rungs, Diebold-Mariano for
    dm_pairs (vn.evaluate.significance) and DM vs the reference for each rung in dm_vs_ref. Long format:
    one row per rung and test (a rung with no test has one row, test empty)."""
    w = weekly[pd.to_datetime(weekly['week_start']).dt.year.isin(years)]
    sse = w.groupby('rung', sort=False)[['n_firms', 'sse_R0', 'sse_R2', 'sse_model']].sum()
    tab = pd.DataFrame({'n': sse['n_firms'], 'n_weeks': w.groupby('rung', sort=False).size(),
                        'r2_oos': 1 - sse['sse_model'] / sse['sse_R0'],
                        'gain_vs_r2': 1 - sse['sse_model'] / sse['sse_R2']})
    ref = sse.iloc[0]                                     # every rung's block holds the same reference SSE
    tab.loc['R2'] = [ref['n_firms'], tab['n_weeks'].iloc[0], 1 - ref['sse_R2'] / ref['sse_R0'], 0.0]
    tab = tab.astype({'n': int, 'n_weeks': int})
    sig = [significance(w, cw_rungs, dm_pairs)]
    for m in dm_vs_ref:                                   # dm_diff_mean = weekly mean of e2_ref - e2_m
        s = w[w['rung'] == m].set_index('week_start').sort_index()['dm_diff_mean']
        L, t = nw_lags(len(s)), newey_west_t(s, nw_lags(len(s)))
        row = {'test': 'DM vs R2', 'rung': m, 'lags': L, 't': t, 'p': 2 * norm.sf(abs(t))}
        sig.append(pd.DataFrame([row]))         # lint-ok: a Python list of frames, joined by pd.concat below
    sig = pd.concat(sig, ignore_index=True)[['rung', 'test', 'lags', 't', 'p']]
    out = tab.rename_axis('rung').reset_index().merge(sig, on='rung', how='left')
    return out.assign(test=out['test'].fillna(''))


def years_table(weekly, sets, cw_rungs, nets, net_pairs):
    """EXPLORATORY (decisions.md Section C, 2026-12-02): one row per set of test years and rung, from the
    weekly_losses table. sets: {name: [years]}. Columns n, n_weeks, r2_oos, gain_vs_r2, then t and p of
    each test, named after it: Clark-West vs R2 for cw_rungs (cw_vs_r2_*), Diebold-Mariano vs R2 for nets
    (dm_vs_r2_*) and for each (a, b) in net_pairs, b against a (e.g. dm_vs_r10b_*)."""
    out = []
    for name, years in sets.items():
        x = years_only(weekly, years, cw_rungs, net_pairs, dm_vs_ref=nets)
        wide = x.drop_duplicates('rung').set_index('rung')[['n', 'n_weeks', 'r2_oos', 'gain_vs_r2']]
        for test in [t for t in x['test'].unique() if t]:
            col = test.lower().replace(' ', '_')               # 'DM vs R10b' -> dm_vs_r10b
            s = x[x['test'] == test].set_index('rung')
            wide[f'{col}_t'], wide[f'{col}_p'] = s['t'], s['p']
        out.append(wide.reset_index().assign(set=name, years=', '.join(map(str, years))))
    return pd.concat(out, ignore_index=True)


def subsample_masks(table, panel, year_subsamples):
    """The pre-specified subsamples (decisions.md) as boolean masks on the evaluation table's rows.
    year_subsamples: config SUBSAMPLE_YEARS ({name: {'only': [years]} or {'exclude': [years]}})."""
    p = panel.reindex(table.index)
    yr = table.index.get_level_values('week_start').year
    size = p['log_mcap'].groupby(level='week_start').rank(pct=True)          # within the week
    out = {'earnings weeks': (p['earn_next'] == 1).to_numpy(), 'other weeks': (p['earn_next'] == 0).to_numpy(),
           'news weeks': (p['no_news'] == 0).to_numpy(), 'no-news weeks': (p['no_news'] == 1).to_numpy(),
           'small third': (size <= 1 / 3).to_numpy(), 'middle third': ((size > 1 / 3) & (size <= 2 / 3)).to_numpy(),
           'large third': (size > 2 / 3).to_numpy()}
    for name, rule in year_subsamples.items():
        out[name] = np.isin(yr, rule['only']) if 'only' in rule else ~np.isin(yr, rule['exclude'])
    return out


def subsample_metrics(table, panel, rungs, text_rungs, year_subsamples):
    """Per subsample and rung: n, R2_OOS vs R0, gain vs R2, and for text rungs the Clark-West t and p on
    the subsample's weekly series (NaN where a rung equals R2 on every row, e.g. no-news weeks)."""
    rows = []
    for name, mask in subsample_masks(table, panel, year_subsamples).items():
        sub = table[mask]
        sse = {m: float(((sub['y'] - sub[m]) ** 2).sum()) for m in ['R0', *rungs]}
        with np.errstate(divide='ignore', invalid='ignore'):
            sig = significance(weekly_losses(sub, rungs), [r for r in text_rungs if r in rungs], []).set_index('rung')
        for m in rungs:
            rows.append({'subsample': name, 'rung': m, 'n': len(sub), 'r2_oos': 1 - sse[m] / sse['R0'],
                         'gain_vs_r2': 1 - sse[m] / sse['R2'],
                         'cw_t': sig['t'].get(m, np.nan), 'cw_p': sig['p'].get(m, np.nan)})
    return pd.DataFrame(rows)


def shock_masks(panel, shocks):
    """EXPLORATORY shock weeks (config SHOCK_WEEKS): {name: boolean Series on panel.index}. ret_w (the
    prior week's return, known at W) is ranked within each week among the panel firms that have it;
    bottom: rank share <= share; top: rank share > 1 - share."""
    out = {}
    for name, d in shocks.items():
        x = panel[d['col']].abs() if d['abs'] else panel[d['col']]
        pct = x.groupby(level='week_start').rank(pct=True)
        out[name] = (pct <= d['share']) if d['side'] == 'bottom' else (pct > 1 - d['share'])
    return out


def shock_metrics(table, masks, rungs, text_rungs, dm_pairs):
    """Per shock subset and rung: n, R2_OOS, gain vs R2, Clark-West t / p vs R2 (text rungs) and the
    Diebold-Mariano t / p for the rung named second in a dm_pairs pair (e.g. R10 vs R10b)."""
    rows = []
    for name, mask in masks.items():
        sub = table[mask.reindex(table.index, fill_value=False).to_numpy()]
        sse = {m: float(((sub['y'] - sub[m]) ** 2).sum()) for m in ['R0', *rungs]}
        sig = significance(weekly_losses(sub, rungs), [r for r in text_rungs if r in rungs],
                           [p for p in dm_pairs if p[0] in rungs and p[1] in rungs])
        cw = sig[sig['test'] == 'CW vs R2'].set_index('rung')
        dm = sig[sig['test'] != 'CW vs R2'].set_index('rung')
        for m in rungs:
            rows.append({'subsample': name, 'rung': m, 'n': len(sub),
                         'n_weeks': sub.index.get_level_values('week_start').nunique(),
                         'r2_oos': 1 - sse[m] / sse['R0'], 'gain_vs_r2': 1 - sse[m] / sse['R2'],
                         'cw_t': cw['t'].get(m, np.nan), 'cw_p': cw['p'].get(m, np.nan),
                         'dm_test': dm['test'].get(m, ''), 'dm_t': dm['t'].get(m, np.nan), 'dm_p': dm['p'].get(m, np.nan)})
    return pd.DataFrame(rows)


def shock_placebo(table, masks, perm_forecasts, rung):
    """EXPLORATORY: each placebo permutation's gain vs R2 and Clark-West t on each shock subset, on the
    evaluation table's rows (table: evaluate's table, with y, R0, R2 and the real rung), plus the real
    rung's own row (perm 0)."""
    t = table[['y', 'R0', 'R2', rung]].rename(columns={rung: 'P'})
    rows = []
    for k, f in [(0, None), *perm_forecasts.items()]:
        tk = t if f is None else t.assign(P=f['yhat'].reindex(t.index).to_numpy())
        m = shock_metrics(tk, masks, ['R2', 'P'], ['P'], [])
        rows.append(m[m['rung'] == 'P'].assign(perm=k)[['subsample', 'perm', 'n', 'gain_vs_r2', 'cw_t']])
    return pd.concat(rows, ignore_index=True)


def shock_placebo_rank(placebo):
    """Per shock subset: where the real rung (perm 0) ranks among the 1 + n permutations on gain and on
    the Clark-West t (rank 1 = largest), and the placebos' mean and max."""
    rows = []
    for name, g in placebo.groupby('subsample', sort=False):
        real, perms = g[g['perm'] == 0].iloc[0], g[g['perm'] != 0]
        rows.append({'subsample': name, 'n_placebos': len(perms), 'real_gain': real['gain_vs_r2'],
                     'rank_gain': int(1 + (perms['gain_vs_r2'] > real['gain_vs_r2']).sum()),
                     'placebo_gain_mean': perms['gain_vs_r2'].mean(), 'placebo_gain_max': perms['gain_vs_r2'].max(),
                     'real_cw_t': real['cw_t'], 'rank_cw_t': int(1 + (perms['cw_t'] > real['cw_t']).sum()),
                     'placebo_cw_t_max': perms['cw_t'].max()})
    return pd.DataFrame(rows).set_index('subsample')


def shock_power_columns(metrics, curves, min_gain):
    """Adds the recalibrated power check to shock_metrics output: per subset, the test's size (null
    rows) and the smallest gain detected 80% of the time for each signal (min_gain: the
    power.min_detectable_gain function; curves: {subset name: power curve})."""
    cols = {}
    for name, curve in curves.items():
        m = min_gain(curve)
        row = {'power_size': float(curve.loc[curve['variant'] == 'null', 'power'].iloc[0])}
        for r in m.itertuples(index=False):
            row[f'min_gain_80_{r.variant}_phi{r.phi_s:g}_rho{r.rho_s:g}'] = r[-1]
        cols[name] = row
    return metrics.join(pd.DataFrame(cols).T, on='subsample')


def top_terms(coef, terms, n=20):
    """The n most positive and n most negative tf-idf coefficients (one fit): rank, term, coefficient."""
    order = np.argsort(coef)
    pos, neg = order[::-1][:n], order[:n]
    return pd.DataFrame({'rank': range(1, n + 1), 'positive_term': np.asarray(terms)[pos], 'positive_coef': coef[pos],
                         'negative_term': np.asarray(terms)[neg], 'negative_coef': coef[neg]})


def negative_return_slope(coefs):
    """Per rung and test year: ret_w, ret_w_neg and their sum, the slope on a negative weekly return."""
    w = coefs[coefs['term'].isin(['ret_w', 'ret_w_neg'])].pivot_table(index=['rung', 'test_year'], columns='term', values='coef')
    return w.assign(negative_return_slope=w['ret_w'] + w['ret_w_neg']).reset_index()


def largest_corrections(forecast, docs, n, cap_per_week=10):
    """Markdown (results/private/ only: firm-level text): the n test firm-weeks whose text part
    yhat_text is largest in absolute value, with up to cap_per_week of their masked headlines."""
    top = forecast['yhat_text'].abs().sort_values(ascending=False).head(n).index
    groups = docs.groupby(['week_start', 'permno'])
    parts = ['# Largest text corrections (firm-level text: private)\n']
    for k, key in enumerate(top, 1):
        heads = groups.get_group(key)['headline_masked'].head(cap_per_week)
        parts.append(f"## {k}. week {key[0]:%Y-%m-%d}, text part {forecast.loc[key, 'yhat_text']:+.4f} "
                     f"(R2 part {forecast.loc[key, 'yhat_base']:.3f})\n" + '\n'.join(f'- {h}' for h in heads) + '\n')
    return '\n'.join(parts)


# ---- established volatility benchmarks (TA request; decisions.md Section C, 2026-11-25) -------------
BENCH_RUNGS = ['R1', 'R2', 'HAR', 'GARCH', 'GARCHcal', 'R2g', 'R4', 'R4g']
BENCH_TESTS = {'GARCH': 'DM vs R1', 'GARCHcal': 'DM vs R1', 'HAR': 'DM vs R1', 'R2g': 'CW vs R2', 'R4': 'CW vs R2'}


def benchmark_table(forecasts, panel, spec, out_dir):
    """HAR, GARCH raw, GARCH calibrated, R2 + GARCH (R2g) and R4 on that base (R4g) through the same
    evaluate, in their own files so no headline file changes: p8_metrics / p8_weekly_losses /
    p8_significance (R2 the reference; Diebold-Mariano for spec['bench_dm_pairs']; Clark-West for R2g and
    the text rungs) and p8_vs_R2g_* (R4g, and R7g once it exists, against R2g: in those files 'R2' means
    R2g, 'R4' means R4g and 'R7' means R7g).
    Returns the pooled summary (one row per rung) and the two evaluate outputs."""
    rungs = BENCH_RUNGS + [r for r in ['R7', 'R7g'] if r in forecasts]
    ev = evaluate({r: forecasts[r] for r in rungs}, panel, {**spec, 'dm_pairs': spec['bench_dm_pairs']},
                  out_dir, prefix='p8_')
    sig = pd.concat([ev['significance'], significance(ev['weekly'], ['R2g'], [])], ignore_index=True)
    on_base = {'R4': 'R4g', **({'R7': 'R7g'} if 'R7g' in forecasts else {})}
    on = evaluate({'R2': forecasts['R2g'], **{k: forecasts[v] for k, v in on_base.items()}}, panel,
                  {**spec, 'dm_pairs': []}, out_dir, prefix='p8_vs_R2g_')
    tab = ev['metrics'][ev['metrics']['period'] == 'pooled'].set_index('rung')[['n', 'r2_oos', 'gain_vs_r2']]
    tab['gain_vs_r2g'] = np.nan
    tab.loc['R2g', 'gain_vs_r2g'] = 0.0
    tests = {r: sig[(sig['rung'] == r) & (sig['test'] == t)].iloc[0] for r, t in BENCH_TESTS.items()}
    if 'R7' in forecasts:
        tests['R7'] = sig[(sig['rung'] == 'R7') & (sig['test'] == 'CW vs R2')].iloc[0]
    for k, v in on_base.items():
        tab.loc[v, 'gain_vs_r2g'] = on['metrics'].query(f"period == 'pooled' and rung == '{k}'")['gain_vs_r2'].iloc[0]
        tests[v] = on['significance'].query(f"rung == '{k}'").iloc[0].copy()
        tests[v]['test'] = 'CW vs R2g'
    for c in ['test', 't', 'p']:
        tab[c] = [tests[r][c] if r in tests else (np.nan if c != 'test' else '') for r in tab.index]
    return tab.reset_index(), ev, on
