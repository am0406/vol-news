"""Phase 3 pieces around walk_forward and evaluate: running the benchmark rungs, the forecast table the
forecast canary checks, and the aggregate tables of results/p3_*.csv (coverage, coefficients, in-sample
vs out-of-sample R2, the CLAUDE.md sanity checks). Pure functions; only aggregates come out.
"""
import os
import numpy as np, pandas as pd
from vn.evaluate import r0_forecast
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


def benchmark_forecasts(data, spec, log_path, rungs=('R1', 'R2')):
    """data dict -> build_panel -> R0 and the benchmark rungs on the test-year rows (the forecast
    canary's build_fn; the same run_rungs and forecast_table as the main run)."""
    panel = build_panel(data, spec)
    forecasts, _ = run_rungs(panel, {}, spec, list(rungs), log_path, verbose=False)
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


def save(df, out_dir, name):
    """Aggregate table -> results/p3_<name>.csv; returns df for display."""
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f'p3_{name}.csv'))
    return df
