"""GARCH(1,1) benchmark (Bollerslev 1986), added at the TA's request (decisions.md Section C, 2026-11-25).

Per firm, on daily CRSP returns (in percent for the fit, missing returns dropped):
  parameters  for rows in calendar year Y: a zero-mean GARCH(1,1) with normal errors fit (arch package)
              on the firm's returns dated through Dec 31 of Y-1 (expanding window). Fewer than
              cfg['min_obs'] returns, or no convergence: the median (omega, alpha, beta) of the firms
              that have their own fit for Y, among the firms in the panel during Y-1 (known before Y).
              No such firm (2010: returns start 2009-01-02): no forecast.
  filter      sigma2[t+1] = omega + alpha r[t]^2 + beta sigma2[t], with those fixed parameters, started
              at the mean squared return of the firm's first cfg['backcast_n'] returns when all of them are
              dated before year Y; otherwise (a recent listing, which has the median parameters) at the
              parameters' unconditional variance omega / (1 - alpha - beta). Either start is known before Y
              (the canary found the first version, which always used the first returns, leaking for recent
              listings; Section C, 2026-11-25). The value after the last return strictly before W is the
              one-step forecast for W's first trading day.
  forecast    h-step: sigma2(h) = omega + (alpha + beta) sigma2(h - 1), h = 2..n, n = W's trading days
              (the CRSP trading calendar in [W, W + 7): exchange holidays are scheduled);
              garch = 0.5 * log(mean of sigma2(1..n) / scale^2), the target's units (log daily volatility).
Every value uses returns dated before W and parameters from returns through the end of the year before.
Pure functions: inputs are arguments; pipeline code never reads globals.
"""
import warnings
import numpy as np, pandas as pd
from arch import arch_model
from arch.utility.exceptions import ConvergenceWarning, DataScaleWarning
from scipy.signal import lfilter


def fit_params(r_pct, cfg):
    """(omega, alpha, beta) of a zero-mean GARCH(1,1) with normal errors fit on r_pct (percent returns),
    and a status: 'own', 'short' (fewer than cfg['min_obs'] returns) or 'not_converged'."""
    if len(r_pct) < cfg['min_obs']:
        return None, 'short'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)   # read from convergence_flag instead
        warnings.simplefilter('ignore', DataScaleWarning)     # returns are already in percent
        res = arch_model(r_pct, mean='Zero', vol='GARCH', p=1, q=1, dist='normal', rescale=False).fit(disp='off')
    if res.convergence_flag != 0:
        return None, 'not_converged'
    return res.params[['omega', 'alpha[1]', 'beta[1]']].to_numpy(float), 'own'


def year_params(ret, firms_by_year, cfg):
    """Parameters for each (year, permno) needed. ret: wide daily returns (date x permno, decimals).
    firms_by_year: {year: permnos with panel rows that year}. Returns a DataFrame indexed (year, permno):
    omega, alpha, beta, source ('own', 'median_short', 'median_not_converged', or 'none' if no firm in the
    pool has its own fit)."""
    rows = []
    for year in sorted(firms_by_year):
        past = ret[ret.index <= pd.Timestamp(year - 1, 12, 31)]
        own = {}
        for p in firms_by_year[year]:
            r = past[p].dropna().to_numpy() * cfg['scale'] if p in past else np.array([])
            own[p] = fit_params(r, cfg)
        pool = [own[p][0] for p in firms_by_year.get(year - 1, []) if p in own and own[p][1] == 'own']
        pool += [fit_params(past[p].dropna().to_numpy() * cfg['scale'], cfg)[0]      # pool firms not needed in Y
                 for p in firms_by_year.get(year - 1, []) if p not in own and p in past]
        pool = [v for v in pool if v is not None]
        med = np.median(np.vstack(pool), axis=0) if pool else np.full(3, np.nan)
        for p, (par, status) in own.items():
            src = 'own' if status == 'own' else ('none' if not pool else f'median_{status}')
            rows.append({'year': year, 'permno': p, **dict(zip(['omega', 'alpha', 'beta'], par if par is not None else med)),
                         'source': src})
    return pd.DataFrame(rows).set_index(['year', 'permno'])


def start_variance(r_pct, params, backcast_n, n_before):
    """sigma2[0]: the mean of the first backcast_n squared returns if the firm has that many returns dated
    before year Y (n_before), else the unconditional variance omega / (1 - alpha - beta); NaN if that
    does not exist (alpha + beta >= 1). Never uses a return dated in year Y or later."""
    omega, alpha, beta = params
    if n_before >= backcast_n:
        return float(np.mean(r_pct[:backcast_n] ** 2))
    return omega / (1 - alpha - beta) if alpha + beta < 1 else np.nan


def one_step_path(r_pct, params, s0):
    """after[t] = sigma2 for the day after return t (known at the close of day t):
    after[t] = omega + alpha r[t]^2 + beta after[t-1], started at sigma2[0] = s0. A linear recursion, so
    scipy's lfilter computes it exactly."""
    omega, alpha, beta = params
    return lfilter([1.0], [1.0, -beta], omega + alpha * r_pct ** 2, zi=[beta * s0])[0]


def week_forecast(s1, params, n_days):
    """0.5 * log of the mean h-step variance over h = 1..n_days (arrays over weeks), percent units."""
    omega, alpha, beta = params
    s, total = s1.copy(), s1.copy()
    for h in range(2, int(n_days.max()) + 1):
        s = omega + (alpha + beta) * s
        total = total + np.where(n_days >= h, s, 0.0)
    return 0.5 * np.log(total / n_days)


def firm_forecasts(dates, r_pct, weeks, params, n_days, cfg, year_start):
    """garch for one firm's weeks of one year (one parameter set): the one-step variance after the last
    return strictly before each W, then week_forecast; converted from percent to decimal units."""
    if np.isnan(params).any() or len(r_pct) == 0:
        return np.full(len(weeks), np.nan)
    s0 = start_variance(r_pct, params, cfg['backcast_n'], int((dates < year_start).sum()))
    after = one_step_path(r_pct, params, s0)
    last = np.searchsorted(dates, weeks.to_numpy(), side='left') - 1          # last return before W
    s1 = np.where(last >= 0, after[np.maximum(last, 0)], np.nan)
    return week_forecast(s1, params, n_days) - np.log(cfg['scale'])


def garch_feature(prices, index, cfg):
    """The garch column on index ((week_start, permno) rows, e.g. the panel's) and the parameter table.
    prices: the data dict's daily frame (permno, date, ret)."""
    ret = prices.pivot(index='date', columns='permno', values='ret').sort_index()
    calendar = ret.index.to_numpy()
    rows = index.to_frame(index=False)
    rows['year'] = rows['week_start'].dt.year
    firms_by_year = {y: sorted(g['permno'].unique()) for y, g in rows.groupby('year')}
    params = year_params(ret, firms_by_year, cfg)
    pieces = []
    for (year, p), g in rows.groupby(['year', 'permno']):
        r = ret[p].dropna()
        weeks = pd.DatetimeIndex(g['week_start'])
        n_days = (np.searchsorted(calendar, (weeks + pd.Timedelta(days=7)).to_numpy())
                  - np.searchsorted(calendar, weeks.to_numpy())).astype(float)
        par = params.loc[(year, p), ['omega', 'alpha', 'beta']].to_numpy(float)
        vals = firm_forecasts(r.index.to_numpy(), r.to_numpy() * cfg['scale'], weeks, par, n_days, cfg,
                              np.datetime64(pd.Timestamp(year, 1, 1)))
        pieces.append(pd.Series(vals, index=pd.MultiIndex.from_arrays([weeks, np.full(len(weeks), p)],
                                                                      names=['week_start', 'permno'])))
    return pd.concat(pieces).reindex(index).rename('garch'), params


def params_summary(params):
    """Aggregate parameter table by year (no firm identifiers): firms by source, medians of the own fits,
    the share of own fits with alpha + beta >= 1."""
    own = params[params['source'] == 'own']
    by = params.groupby(level='year')
    out = by['source'].value_counts().unstack(fill_value=0)
    out.columns = [f'n_{c}' for c in out.columns]
    g = own.groupby(level='year')
    return out.join(g[['omega', 'alpha', 'beta']].median().add_prefix('median_')).join(
        ((own['alpha'] + own['beta']) >= 1).groupby(level='year').mean().rename('share_persistence_ge_1'))


def garch_forecasts(panel, spec):
    """GARCH raw as a forecast table (the garch column itself) on the test-year rows that have it."""
    test = np.isin(panel.index.get_level_values('week_start').year, spec['test_years']) & panel['garch'].notna().to_numpy()
    g = panel.loc[test, 'garch']
    return pd.DataFrame({'yhat_base': g, 'yhat_text': 0.0, 'yhat': g})
