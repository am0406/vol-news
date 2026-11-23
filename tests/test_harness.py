"""Tests of the walk-forward harness on SYNTHETIC data only (src/vn/synth.py). No real data is read.

Run:  .venv/bin/python -m pytest tests/ -v -s
Every output (tuning logs, weekly_losses.csv, metrics) goes to pytest's temporary folders.
Pass/fail thresholds were fixed before the first test run and must not be tuned to the results.
"""
import numpy as np, pandas as pd, pytest
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from vn.config import SPEC
from vn.synth import make_synthetic, synth_panel, synth_blocks
from vn.walk import walk_forward, split_masks
from vn.evaluate import evaluate, r0_forecast, newey_west_t, nw_lags
from vn.placebo import permute_block
from vn.subsample import firm_subsample
from canary import canary_test

TEXT = {'R4': 'tfidf', 'R6': 'emb', 'R7': 'llm_m'}      # text rung -> synthetic block
RUNGS = ['R1', 'R2', *TEXT]
PLANTED_MIN_T = 4.0            # Clark-West t the planted block must exceed
NOISE_MAX_T = 2.33             # noise blocks: not significant at 1% (one-sided)
NOISE_MAX_ABS_GAIN = 0.005     # noise blocks: |gain vs R2| below half a percent
PLACEBO_MAX_SHARE = 0.2        # a placebo keeps at most 20% of the real gain
N_PLACEBO_TEST = 3             # the study uses 20; 3 keeps the test fast


def run_rungs(data, out_dir, rungs=RUNGS, scheme=SPEC):
    """Synthetic data -> panel and blocks -> walk_forward for each rung -> evaluate."""
    panel, blocks = synth_panel(data), synth_blocks(data)
    res = {r: walk_forward(r, panel, blocks, scheme, out_dir / 'tuning_log.csv', verbose=False)
           for r in rungs}
    ev = evaluate({r: f for r, (f, _) in res.items()}, panel, scheme, out_dir)
    return {'panel': panel, 'blocks': blocks, 'res': res, 'ev': ev, 'dir': out_dir}


@pytest.fixture(scope='session')
def runs(tmp_path_factory):
    """runs(signal_block) -> results with the signal planted in that block (computed once each)."""
    cache = {}
    def get(signal_block):
        if signal_block not in cache:
            data = make_synthetic(SPEC['seed'], SPEC, signal_block=signal_block)
            cache[signal_block] = run_rungs(data, tmp_path_factory.mktemp(signal_block))
        return cache[signal_block]
    return get


def pooled(ev, rung):
    """(gain vs R2, Clark-West t) of a rung, pooled over the test years."""
    m = ev['metrics'].set_index(['rung', 'period'])
    s = ev['significance'].query("test == 'CW vs R2'").set_index('rung')
    return m.loc[(rung, 'pooled'), 'gain_vs_r2'], s.loc[rung, 't']


@pytest.mark.parametrize('signal_block', list(TEXT.values()))
def test_planted_block_found_noise_blocks_not(runs, signal_block):
    ev = runs(signal_block)['ev']
    for rung, block in TEXT.items():
        gain, t = pooled(ev, rung)
        print(f'planted={signal_block:6s} {rung} ({block:6s}): gain vs R2 {gain:+.4f}, CW t {t:6.2f}')
        if block == signal_block:
            assert gain > 0 and t > PLANTED_MIN_T
        else:
            assert abs(gain) < NOISE_MAX_ABS_GAIN and t < NOISE_MAX_T


def test_benchmark_never_penalized(runs):
    """Inside every text rung, the R2 part equals plain OLS R2 (coefficients and forecasts)."""
    r = runs('emb')
    panel, (f2, _) = r['panel'], r['res']['R2']
    X, y = panel[SPEC['r2_cols']].to_numpy(float), panel['y'].to_numpy(float)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    for rung in TEXT:
        f, fits = r['res'][rung]
        assert np.array_equal(f['yhat_base'].to_numpy(), f2['yhat'].reindex(f.index).to_numpy())
        for year in SPEC['test_years']:
            tr = split_masks(panel.index.get_level_values('week_start'), year, SPEC['val_years'])[0] & ok
            lr = LinearRegression().fit(X[tr], y[tr])          # independent plain OLS
            assert np.allclose(fits[year]['coef'], np.r_[lr.intercept_, lr.coef_], rtol=1e-7, atol=1e-9)


def test_text_rung_equals_r2_in_no_news_weeks(runs):
    r = runs('emb')
    f2 = r['res']['R2'][0]
    for rung in TEXT:
        f = r['res'][rung][0]
        quiet = r['panel'].loc[f.index, 'no_news'].to_numpy() == 1
        print(f'{rung}: {quiet.sum():,} no-news test rows')
        assert quiet.sum() > 0
        assert np.array_equal(f['yhat'].to_numpy()[quiet], f2['yhat'].reindex(f.index).to_numpy()[quiet])
        assert (f['yhat_text'].to_numpy()[quiet] == 0).all()


def test_tuning_log_never_uses_test_year(runs):
    log = pd.read_csv(runs('emb')['dir'] / 'tuning_log.csv', dtype=str, keep_default_na=False)
    assert set(log['rung']) == set(RUNGS)
    for _, row in log.iterrows():
        Y, d = int(row['test_year']), {k: pd.Timestamp(row[k]) for k in
                                       ['train_first', 'train_last', 'val_first', 'val_last']}
        assert d['train_first'] >= pd.Timestamp(SPEC['sample_first'])
        assert d['train_last'] < d['val_first'] <= d['val_last'] < pd.Timestamp(year=Y, month=1, day=1)
        assert d['train_last'].year == Y - 3 and d['val_first'].year == Y - 2 and d['val_last'].year == Y - 1
    assert len(log) == len(RUNGS) * len(SPEC['test_years'])         # one row per rung and year
    text = log[log['rung'].isin(TEXT)]
    assert (text['c'] != '').all() and (text['alpha'] != '').all()
    assert text['max_shrinkage'].isin(['True', 'False']).all()


def test_grid_edges_flagged(tmp_path):
    """Narrow grids force each edge: a noise block hits the top twice -> max_shrinkage True at
    c = 1e0 (1e-2 + two decades); the planted block under heavy shrinkage hits the bottom -> widened
    down once to 1e1 and flagged."""
    data = make_synthetic(SPEC['seed'], SPEC, signal_block='emb')
    panel, blocks, log_path = synth_panel(data), synth_blocks(data), tmp_path / 'tuning_log.csv'
    top = {**SPEC, 'c_grid': {'log10_lo': -4, 'log10_hi': -2, 'widen_decades': 2}}
    bottom = {**SPEC, 'c_grid': {'log10_lo': 3, 'log10_hi': 5, 'widen_decades': 2}}
    walk_forward('R7', panel, blocks, top, log_path)           # llm_m is noise here
    walk_forward('R6', panel, blocks, bottom, log_path)        # emb carries the signal
    log = pd.read_csv(log_path, dtype=str, keep_default_na=False)
    r7, r6 = log[log['rung'] == 'R7'], log[log['rung'] == 'R6']
    assert (r7['at_grid_edge'] == 'top').all() and (r7['max_shrinkage'] == 'True').all()
    assert (r7['c'] == '1e+00').all()
    assert r6['at_grid_edge'].isin(['bottom', 'bottom_still']).all()
    assert (r6['max_shrinkage'] == 'False').all()
    assert (r6['c'].astype(float) >= 10.0).all()                  # never below the widened bottom 1e1


def canary_forecasts(tmp_path, leak=False):
    """build_fn for the canary: data dict -> R0 and every rung's forecasts (forecast columns only)."""
    def build(d):
        panel, blocks = synth_panel(d), synth_blocks(d)
        if leak:                                   # negative control: this week's y as a feature
            panel = panel.assign(rv_w=panel['y'])
        cols = {'R0': r0_forecast(panel, SPEC['r0_min_weeks'])}
        for r in RUNGS:
            cols[r] = walk_forward(r, panel, blocks, SPEC, tmp_path / 'tl.csv', verbose=False)[0]['yhat']
        return pd.DataFrame(cols)
    return build


CANARY_TIMING = {'target': ('week_start', 'ge', 0),     # y is realized during week W
                 **{k: ('week_start', 'gt', 0) for k in ['features', *TEXT.values()]}}


def test_canary_passes_on_synthetic_forecasts(tmp_path):
    data = make_synthetic(SPEC['seed'], SPEC, signal_block='emb')
    sub = firm_subsample(data, SPEC['canary_n_firms'], SPEC['seed'])
    assert canary_test(canary_forecasts(tmp_path), sub, SPEC['canary_cutoffs'],
                       timing=CANARY_TIMING, seed=SPEC['seed'])


def test_canary_catches_a_planted_leak(tmp_path):
    data = make_synthetic(SPEC['seed'], SPEC, signal_block='emb')
    sub = firm_subsample(data, SPEC['canary_n_firms'], SPEC['seed'])
    assert not canary_test(canary_forecasts(tmp_path, leak=True), sub, SPEC['canary_cutoffs'],
                           timing=CANARY_TIMING, seed=SPEC['seed'])


def test_placebo_destroys_planted_gain(runs, tmp_path):
    r = runs('emb')
    panel, blocks, (real_gain, _) = r['panel'], r['blocks'], pooled(r['ev'], 'R6')
    news = (panel['no_news'] == 0).to_numpy()
    rng = np.random.default_rng(SPEC['seed'])
    forecasts = {'R2': r['res']['R2'][0]}
    for k in range(1, N_PLACEBO_TEST + 1):
        pb = permute_block(blocks['emb'], news, SPEC['placebo_periods'], rng)
        assert (pb.to_numpy()[~news] == 0).all()                       # no-news rows stay zero
        late = pb.index.get_level_values('week_start').year >= SPEC['placebo_periods'][1][0]
        key = [pb.index.get_level_values('permno'), late]           # firm x period groups
        assert np.allclose(pb.groupby(key).sum(), blocks['emb'].groupby(key).sum())  # same rows per firm-period
        forecasts[f'R6:perm{k}'] = walk_forward('R6', panel, {**blocks, 'emb': pb}, SPEC,
                                                tmp_path / 'tl.csv', label=f'R6:perm{k}', verbose=False)[0]
    ev = evaluate(forecasts, panel, SPEC, tmp_path, prefix='placebo_')
    assert (tmp_path / 'placebo_weekly_losses.csv').exists()
    assert len(ev['table']) == len(r['ev']['table'])              # same firm-weeks as the real run
    for k in range(1, N_PLACEBO_TEST + 1):
        gain, t = pooled(ev, f'R6:perm{k}')
        print(f'placebo {k}: gain {gain:+.4f} (real {real_gain:+.4f}), CW t {t:.2f}')
        assert gain < PLACEBO_MAX_SHARE * real_gain and t < NOISE_MAX_T


def test_r0_matches_hand_computation():
    """Firm mean once the firm has 26 earlier weeks of y, pooled mean of all earlier firm-weeks before."""
    rng = np.random.default_rng(SPEC['seed'])
    weeks = pd.date_range(SPEC['sample_first'], periods=40, freq='W-MON')
    rows = [(w, 1) for w in weeks] + [(w, 2) for w in weeks[10:]]
    panel = pd.DataFrame({'y': rng.normal(size=len(rows))},
                         index=pd.MultiIndex.from_tuples(rows, names=['week_start', 'permno']))
    panel.loc[(weeks[5], 1), 'y'] = np.nan                        # a missing week is not counted
    got = r0_forecast(panel, 26)
    long = panel.reset_index()
    for (w, p), val in got.items():
        before = long[long['week_start'] < w]
        own = before.loc[before['permno'] == p, 'y'].dropna()
        want = own.mean() if len(own) >= 26 else before['y'].dropna().mean()
        assert (np.isnan(val) and np.isnan(want)) or np.isclose(val, want, rtol=1e-12)


def test_newey_west_matches_statsmodels():
    rng = np.random.default_rng(SPEC['seed'])
    e = rng.standard_normal(261)
    x = 0.1 + e[1:] + 0.5 * e[:-1]                                # MA(1): autocorrelated
    ols = sm.OLS(x, np.ones_like(x)).fit(cov_type='HAC', cov_kwds={'maxlags': 4, 'use_correction': False})
    assert nw_lags(260) == 4
    assert np.isclose(newey_west_t(x, 4), ols.tvalues[0], rtol=1e-10)


def test_dm_from_weekly_aggregates_matches_firm_level(runs):
    """The DM statistic recomputed from firm-level losses equals the one built from weekly_losses."""
    ev = runs('emb')['ev']
    t = ev['table']
    d = ((t['y'] - t['R4']) ** 2 - (t['y'] - t['R7']) ** 2).groupby(level='week_start').mean()
    dm = ev['significance'].query("test == 'DM vs R4'").set_index('rung').loc['R7', 't']
    assert np.isclose(newey_west_t(d.sort_index(), nw_lags(len(d))), dm, rtol=1e-10)


def test_sanity_checks_on_synthetic(runs):
    """CLAUDE.md sanity checks, here on synthetic data (Phase 3 reruns them on real data)."""
    r = runs('emb')
    m = r['ev']['metrics'].set_index(['rung', 'period'])
    panel, fits = r['panel'], r['res']['R2'][1]
    corr = panel[['y', 'rv_w']].corr().iloc[0, 1]
    earn = panel.groupby('earn_next')['y'].mean()
    print(f"R1 R2_OOS {m.loc[('R1', 'pooled'), 'r2_oos']:.3f}; corr(y, rv_w) {corr:.3f}; "
          f"mean y earnings weeks {earn[1.0]:.3f} vs others {earn[0.0]:.3f}")
    assert m.loc[('R1', 'pooled'), 'r2_oos'] > 0.1
    assert 0.3 < corr < 0.9 and earn[1.0] > earn[0.0]
    test_y = r['ev']['table']
    oos = 1 - ((test_y['y'] - test_y['R2']) ** 2).sum() / ((test_y['y'] - test_y['y'].mean()) ** 2).sum()
    assert all(fits[y]['train_r2'] > oos for y in SPEC['test_years'])   # in-sample > out-of-sample
