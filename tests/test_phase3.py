"""Phase 3 pieces on SYNTHETIC data: the benchmark forecast table and its canary (with a leaky negative
control), the report tables, and the power check's calibration, size and power.
Run: .venv/bin/python -m pytest tests/test_phase3.py -v
"""
import numpy as np, pandas as pd, pytest

from vn.config import SPEC
from vn import power
from vn.panel import build_panel
from vn.report import benchmark_forecasts, coverage, forecast_table, in_vs_out_r2, run_rungs, sanity_checks, coefficients
from vn.evaluate import evaluate
from vn.synth import make_synthetic_raw

STATIC = ('info', 'members', 'aliases')


@pytest.fixture(scope='module')
def raw():
    return make_synthetic_raw(SPEC['seed'], SPEC)


# ---- forecast canary --------------------------------------------------------------------------------
def test_forecast_canary_passes_on_r0_r1_r2(raw, tmp_path):
    from canary import canary_test
    build = lambda d: benchmark_forecasts(d, SPEC, str(tmp_path / 'tl.csv'))
    out = build(raw)
    assert list(out.columns) == ['R0', 'R1', 'R2'] and 'y' not in out.columns
    assert set(out.index.get_level_values('week_start').year) == set(SPEC['test_years'])
    assert canary_test(build, raw, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


def test_forecast_canary_catches_a_leaky_forecast(raw, tmp_path):
    """Negative control: adding a bit of week W's own realized volatility to R2 must FAIL."""
    from canary import canary_test
    def leaky(d):
        t = benchmark_forecasts(d, SPEC, str(tmp_path / 'tl.csv'))
        return t.assign(R2=t['R2'] + 0.1 * build_panel(d, SPEC)['y'].reindex(t.index))
    assert not canary_test(leaky, raw, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


# ---- report tables ----------------------------------------------------------------------------------
def test_report_tables_on_synthetic_data(raw, tmp_path):
    from vn.diagnose import target_checks
    panel = build_panel(raw, SPEC)
    forecasts, fits = run_rungs(panel, {}, SPEC, ['R1', 'R2'], str(tmp_path / 'tl.csv'), verbose=False)
    ev = evaluate(forecasts, panel, SPEC, str(tmp_path / 'res'))
    io = in_vs_out_r2(fits, ev['table'])
    assert len(io) == 2 * (len(SPEC['test_years']) + 1)              # 5 years + pooled, per rung
    t, r = ev['table'], io[(io['rung'] == 'R2') & (io['test_year'] == '2021')].iloc[0]
    g = t[t.index.get_level_values('week_start').year == 2021]
    assert r['oos_r2'] == pytest.approx(1 - ((g['y'] - g['R2']) ** 2).sum() / ((g['y'] - g['y'].mean()) ** 2).sum())
    assert r['oos_r2_vs_train_mean'] == pytest.approx(1 - ((g['y'] - g['R2']) ** 2).sum() / ((g['y'] - fits['R2'][2021]['train_mean']) ** 2).sum())
    assert r['oos_mse'] == pytest.approx(((g['y'] - g['R2']) ** 2).mean())
    cov = coverage(panel, ev['table'], SPEC)
    assert (cov['eval_rows'] <= cov['panel_rows']).all() and cov.loc['all', 'eval_rows'] == len(ev['table'])
    co = coefficients(fits, SPEC)
    assert set(co['term']) == {'const', *SPEC['r2_cols']} and len(co) == len(SPEC['test_years']) * (2 + len(SPEC['r1_cols']) * 2 + 2)
    s = sanity_checks(ev['metrics'], io, target_checks(panel))
    assert list(s.columns) == ['check', 'rule', 'value', 'pass'] and len(s) == 4
    tab = forecast_table(panel, forecasts, SPEC)
    assert tab['R1'].notna().sum() >= len(ev['table'])


# ---- power check ------------------------------------------------------------------------------------
def grid_layout(T, N, no_news_share=0.1, seed=0):
    weeks = pd.date_range('2019-01-07', periods=T, freq='W-MON')
    idx = pd.MultiIndex.from_product([weeks, np.arange(N) + 1], names=['week_start', 'permno'])
    no_news = (np.random.default_rng(seed).random(len(idx)) < no_news_share).astype(float)
    return idx, no_news


def test_noise_params_recover_known_values():
    rng = np.random.default_rng(1)
    T, N = 300, 400
    true = {'mu': 0.1, 'sd_a': 0.2, 'phi_a': 0.3, 'sd_u': 0.45, 'phi_u': 0.2}
    a = power.ar1_grid(rng, T, 1, true['phi_a'], true['sd_a'])
    u = power.ar1_grid(rng, T, N, true['phi_u'], true['sd_u'])
    idx, _ = grid_layout(T, N)
    e = pd.Series((true['mu'] + a + u).ravel(), index=idx)
    got = power.noise_params(e)
    # against the realized paths (one draw of 300 weekly values can sit far from the true sd_a)
    assert abs(got['mu'] - 0.1 - a.mean()) < 0.005 and abs(got['sd_a'] / a.std() - 1) < 0.02
    assert abs(got['phi_a'] - power.ar1_coef(a - a.mean())) < 0.01
    assert abs(got['sd_u'] / true['sd_u'] - 1) < 0.02 and abs(got['phi_u'] - true['phi_u']) < 0.02


def test_clark_west_size_is_about_5_percent_and_power_rises():
    idx, no_news = grid_layout(150, 120)
    lay = power.make_layout(idx, no_news)
    prm = {'mu': 0.1, 'sd_a': 0.2, 'phi_a': 0.0, 'sd_u': 0.45, 'phi_u': 0.0, 'sd_e': 0.5}
    curve = power.power_curve(lay, prm, [1e-4, 3e-3], [(0.0, 0.0)], 300, SPEC['seed'], log=lambda m: None)
    size = curve.loc[curve['variant'] == 'null', 'power'].iloc[0]
    assert 0.02 <= size <= 0.09                                     # one-sided 5% test
    big = curve[(curve['variant'] == 'oracle') & (curve['target_gain'] == 3e-3)].iloc[0]
    small = curve[(curve['variant'] == 'oracle') & (curve['target_gain'] == 1e-4)].iloc[0]
    assert big['power'] > 0.9 and big['power'] > small['power']
    assert abs(big['mean_gain'] / 3e-3 - 1) < 0.25                  # beta_for_gain hits its target


def test_min_detectable_gain_interpolates():
    curve = pd.DataFrame({'variant': 'oracle', 'phi_s': 0.0, 'rho_s': 0.0, 'target_gain': [1, 2, 3],
                          'mean_gain': [0.001, 0.002, 0.003], 'power': [0.5, 0.7, 0.9]})
    m = power.min_detectable_gain(curve)
    assert m['min_gain_power_80'].iloc[0] == pytest.approx(0.0025)
    never = curve.assign(power=[0.1, 0.2, 0.3])
    assert np.isnan(power.min_detectable_gain(never)['min_gain_power_80'].iloc[0])
