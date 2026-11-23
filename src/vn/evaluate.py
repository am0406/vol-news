"""Out-of-sample evaluation (decisions.md: "Benchmark R0 and metrics", "Significance").

R0       each firm's expanding mean of y over weeks before W; the pooled expanding mean (all firm-weeks
         before W) until the firm has r0_min_weeks earlier weeks of y.
R2_OOS   1 - SSE(model) / SSE(R0);   gain vs R2 = 1 - SSE(model) / SSE(R2). Test years only, on one
         common sample: the firm-weeks where y, R0 and every rung's forecast exist.
weekly_losses.csv  per test week and rung: n_firms, sse_R0, sse_R2, sse_model, and the weekly means
         across firms of the Clark-West adjusted loss differential (cw_adj_mean) and of the plain loss
         differential e2_R2 - e2_model (dm_diff_mean; positive = the rung beats R2).
Clark-West (text rung vs R2, nested): one-sided Newey-West t on the weekly cw_adj_mean series.
Diebold-Mariano (rung b vs rung a, not nested): two-sided Newey-West t on dm_diff_mean_b - dm_diff_mean_a
         = weekly mean of e2_a - e2_b, which needs only weekly_losses.csv (same firms in every rung).
Newey-West lags = floor(4 (T/100)^(2/9)) (4 for T of about 260); Bartlett kernel, no small-sample factor.
Rung names may carry a variant after a colon ('R6:perm3'); the part before it decides text vs not.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import norm


def r0_forecast(panel, min_weeks):
    """R0 for every panel row, using y strictly before W only (cumulative sums shifted one row)."""
    d = panel[['y']].reset_index().sort_values(['permno', 'week_start'])
    obs = d['y'].notna()
    d['y0'], d['n'] = d['y'].where(obs, 0.0), obs.astype(float)   # 0 only so sums skip missing y
    g = d.groupby('permno')
    d['csum'], d['cnt'] = g['y0'].cumsum(), g['n'].cumsum()
    prev = d.groupby('permno')[['csum', 'cnt']].shift(1)           # through the firm's previous row
    firm_mean = prev['csum'] / prev['cnt']
    w = d.groupby('week_start')[['y0', 'n']].sum().sort_index()
    pooled_by_week = w['y0'].cumsum().shift(1) / w['n'].cumsum().shift(1)  # all weeks before W
    pooled = d['week_start'].map(pooled_by_week)
    d['R0'] = np.where(prev['cnt'].to_numpy() >= min_weeks, firm_mean, pooled)
    return d.set_index(['week_start', 'permno'])['R0'].reindex(panel.index)


def eval_table(forecasts, panel, r0, test_years):
    """Common evaluation sample: test firm-weeks where y, R0 and every rung's forecast exist."""
    t = pd.DataFrame({'y': panel['y'], 'R0': r0})
    for name, f in forecasts.items():
        t[name] = f['yhat'].reindex(panel.index)
    t = t[np.isin(t.index.get_level_values('week_start').year, test_years)]
    return t.dropna()


def oos_metrics(t, rungs):
    """MSE, R2_OOS vs R0 and gain vs R2 for R0 and every rung, pooled and by test year."""
    rows = []
    years = t.index.get_level_values('week_start').year
    for period, g in [('pooled', t), *t.groupby(years)]:
        sse = {m: float(((g['y'] - g[m]) ** 2).sum()) for m in ['R0', *rungs]}
        rows += [{'rung': m, 'period': str(period), 'n': len(g), 'mse': sse[m] / len(g),
                  'r2_oos': 1 - sse[m] / sse['R0'], 'gain_vs_r2': 1 - sse[m] / sse['R2']}
                 for m in ['R0', *rungs]]
    return pd.DataFrame(rows)


def weekly_losses(t, rungs):
    """The weekly_losses table (columns in the module docstring), one block of rows per rung."""
    wk = t.index.get_level_values('week_start')
    e2 = {m: (t['y'] - t[m]) ** 2 for m in ['R0', *rungs]}
    out = []
    for m in [r for r in rungs if r != 'R2']:
        d = pd.DataFrame({'sse_R0': e2['R0'], 'sse_R2': e2['R2'], 'sse_model': e2[m],
                          'cw_adj_mean': e2['R2'] - (e2[m] - (t['R2'] - t[m]) ** 2),
                          'dm_diff_mean': e2['R2'] - e2[m]})
        g = d.groupby(wk)
        w = g[['sse_R0', 'sse_R2', 'sse_model']].sum().join(g[['cw_adj_mean', 'dm_diff_mean']].mean())
        w.insert(0, 'n_firms', g.size())
        w.insert(0, 'rung', m)
        out.append(w.reset_index())
    return pd.concat(out, ignore_index=True)


def nw_lags(T):
    """Newey-West lag rule floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def newey_west_t(x, lags):
    """t-statistic of the mean of x with a Bartlett-kernel Newey-West long-run variance."""
    x = np.asarray(x, float)
    T, u = len(x), x - x.mean()
    lrv = u @ u / T
    for j in range(1, lags + 1):
        lrv += 2 * (1 - j / (lags + 1)) * (u[j:] @ u[:-j]) / T
    return x.mean() / np.sqrt(lrv / T)


def significance(weekly, text_rungs, dm_pairs):
    """Clark-West (one-sided) for each text rung vs R2; Diebold-Mariano (two-sided) for each pair."""
    by = {m: g.set_index('week_start').sort_index() for m, g in weekly.groupby('rung')}
    rows = []
    for m in text_rungs:
        s = by[m]['cw_adj_mean']
        L, t = nw_lags(len(s)), newey_west_t(s, nw_lags(len(s)))
        rows.append({'test': 'CW vs R2', 'rung': m, 'n_weeks': len(s), 'lags': L,
                     'mean': s.mean(), 't': t, 'p': norm.sf(t)})
    for a, b in dm_pairs:
        if a in by and b in by:
            s = by[b]['dm_diff_mean'] - by[a]['dm_diff_mean']        # weekly mean of e2_a - e2_b
            L, t = nw_lags(len(s)), newey_west_t(s, nw_lags(len(s)))
            rows.append({'test': f'DM vs {a}', 'rung': b, 'n_weeks': len(s), 'lags': L,
                         'mean': s.mean(), 't': t, 'p': 2 * norm.sf(abs(t))})
    return pd.DataFrame(rows)


def evaluate(forecasts, panel, spec, out_dir, prefix=''):
    """forecasts: {rung: table with column yhat}, must include 'R2'. Writes {prefix}weekly_losses.csv,
    {prefix}metrics.csv and {prefix}significance.csv to out_dir (aggregates only). The main run uses
    prefix='' (results/weekly_losses.csv); placebos and variants need their own prefix so they never
    overwrite it."""
    rungs = list(forecasts)
    t = eval_table(forecasts, panel, r0_forecast(panel, spec['r0_min_weeks']), spec['test_years'])
    n_weeks = t.index.get_level_values('week_start').nunique()
    print(f'evaluation sample: {len(t):,} test firm-weeks over {n_weeks} weeks; rungs {rungs}')
    text = [m for m in rungs if spec['rungs'].get(m.split(':')[0], {}).get('block')]
    metrics, weekly = oos_metrics(t, rungs), weekly_losses(t, rungs)
    sig = significance(weekly, text, spec['dm_pairs'])
    os.makedirs(out_dir, exist_ok=True)
    weekly.to_csv(os.path.join(out_dir, f'{prefix}weekly_losses.csv'), index=False)
    metrics.to_csv(os.path.join(out_dir, f'{prefix}metrics.csv'), index=False)
    sig.to_csv(os.path.join(out_dir, f'{prefix}significance.csv'), index=False)
    return {'metrics': metrics, 'weekly': weekly, 'significance': sig, 'table': t}
