"""GARCH(1,1) benchmark (vn.garch; decisions.md Section C, 2026-11-25)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
import pytest
from arch import arch_model
from vn import garch
from vn.config import SPEC

CFG = SPEC['garch']


def simulated(n, seed, params=(0.05, 0.08, 0.9)):
    return arch_model(None, mean='Zero', vol='GARCH', p=1, q=1).simulate(list(params), n, burn=500,
                                                                         initial_value=None)['data'].to_numpy()


def test_filter_and_forecast_match_arch():
    np.random.seed(SPEC['seed'])
    r = simulated(2000, SPEC['seed'])
    par, status = garch.fit_params(r, CFG)
    assert status == 'own'
    res = arch_model(r, mean='Zero', vol='GARCH', p=1, q=1, rescale=False).fit(disp='off')
    after = garch.one_step_path(r, par, garch.start_variance(r, par, CFG['backcast_n'], len(r)))   # sigma2[t + 1]
    cv = res.conditional_volatility ** 2
    assert np.allclose(after[300:-1], cv[301:], rtol=1e-10)           # same recursion once the start fades
    f = res.forecast(horizon=5, reindex=False).variance.iloc[-1].to_numpy()
    for n in [3, 4, 5]:
        assert garch.week_forecast(np.array([after[-1]]), par, np.array([float(n)]))[0] == pytest.approx(0.5 * np.log(f[:n].mean()))


def test_short_history_is_not_fit():
    assert garch.fit_params(np.zeros(CFG['min_obs'] - 1), CFG) == (None, 'short')


def toy_prices(seed):
    """Four firms of daily returns 2009-2012 (business days); firm 3 starts in 2011, firm 4 (a recent
    listing) on 2011-05-02, five weeks before the test's cutoff."""
    np.random.seed(seed)
    dates = pd.bdate_range('2009-01-02', '2012-12-31')
    frames = []
    for p, start in [(1, 0), (2, 0), (3, 520), (4, int(np.searchsorted(dates, pd.Timestamp('2011-05-02'))))]:
        r = simulated(len(dates) - start, seed + p) / 100
        frames.append(pd.DataFrame({'permno': p, 'date': dates[start:], 'ret': r}))
    return pd.concat(frames, ignore_index=True)


def toy_index():
    weeks = pd.date_range('2010-01-04', '2012-12-24', freq='W-MON')
    idx = pd.MultiIndex.from_product([weeks, [1, 2]], names=['week_start', 'permno'])
    late = pd.MultiIndex.from_product([weeks[weeks.year >= 2012], [3]], names=['week_start', 'permno'])
    new = pd.MultiIndex.from_product([weeks[weeks >= '2011-05-09'], [4]], names=['week_start', 'permno'])
    return idx.append(late).append(new).sort_values()


def test_feature_years_sources_and_no_look_ahead():
    prices, idx = toy_prices(SPEC['seed']), toy_index()
    g, params = garch.garch_feature(prices, idx, CFG)
    yr = g.index.get_level_values('week_start').year
    assert g[yr == 2010].isna().all() and g[yr >= 2011].notna().all()  # 2010: nobody has 500 returns
    assert params.loc[(2011, 4), 'source'] == 'median_short'           # the recent listing: unconditional start
    assert params.loc[(2010, 1), 'source'] == 'none' and params.loc[(2011, 1), 'source'] == 'own'
    assert params.loc[(2012, 3), 'source'] == 'median_short'           # firm 3: ~270 returns by 2011
    med = params.loc[[(2012, 1), (2012, 2)], ['omega', 'alpha', 'beta']].median()
    assert np.allclose(params.loc[(2012, 3), ['omega', 'alpha', 'beta']].astype(float), med)
    assert g.dropna().between(np.log(0.002), np.log(0.1)).all()       # daily volatility between 0.2% and 10%
    # scramble returns dated on or after a Monday: every row dated on or before it is unchanged
    cut = pd.Timestamp('2011-06-06')
    alt = prices.copy()
    late = alt['date'] >= cut
    alt.loc[late, 'ret'] = alt.loc[late, 'ret'] * np.random.default_rng(0).uniform(-5, 5, late.sum())
    g2, _ = garch.garch_feature(alt, idx, CFG)
    keep = g.index.get_level_values('week_start') <= cut
    assert np.array_equal(g[keep].to_numpy(), g2[keep].to_numpy(), equal_nan=True)
    assert not np.allclose(g[~keep].dropna(), g2[~keep].dropna())      # later rows do move


def test_forecast_uses_the_weeks_trading_days():
    par = np.array([0.05, 0.1, 0.85])
    s1 = np.array([2.0, 2.0])
    two = garch.week_forecast(s1, par, np.array([1.0, 2.0]))
    assert two[0] == pytest.approx(0.5 * np.log(2.0))
    assert two[1] == pytest.approx(0.5 * np.log((2.0 + 0.05 + 0.95 * 2.0) / 2))
