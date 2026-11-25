"""EXPLORATORY shock weeks (decisions.md Section C, 2026-11-24): masks and metrics on a small made-up
panel. Run: .venv/bin/python -m pytest tests/test_shock.py -v
"""
import numpy as np, pandas as pd

from vn.config import SPEC
from vn.report import shock_masks, shock_metrics


def panel(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([pd.date_range('2020-01-06', periods=30, freq='W-MON'), range(1, 41)],
                                     names=['week_start', 'permno'])
    return pd.DataFrame({'ret_w': rng.normal(0, 0.05, len(idx)), 'y': rng.normal(-4, 0.5, len(idx))}, index=idx)


def test_shock_masks_take_5_percent_per_week_from_ret_w_only():
    p = panel()
    m = shock_masks(p, SPEC['shock_weeks'])
    a, b = m['(a) ret_w bottom 5%'], m['(b) abs(ret_w) top 5%']
    assert (a.groupby(level='week_start').sum() == 2).all() and (b.groupby(level='week_start').sum() == 2).all()
    low = p['ret_w'].groupby(level='week_start').transform(lambda s: s.nsmallest(2).max())
    assert (a == (p['ret_w'] <= low)).all()
    q = p.assign(y=p['y'] + 9.0)                          # outcomes never enter the definition
    assert all((shock_masks(q, SPEC['shock_weeks'])[k] == v).all() for k, v in m.items())


def test_shock_metrics_report_cw_and_dm():
    p = panel(1)
    rng = np.random.default_rng(2)
    t = pd.DataFrame({'y': p['y'], 'R0': -4.0, 'R2': p['y'] + rng.normal(0, 0.4, len(p))}, index=p.index)
    t['R10b'] = t['R2'] + rng.normal(0, 0.05, len(p))
    t['R10'] = t['R2'] + rng.normal(0, 0.05, len(p))
    out = shock_metrics(t, shock_masks(p, SPEC['shock_weeks']), ['R2', 'R10b', 'R10'], ['R10'], [('R10b', 'R10')])
    r10 = out[(out['rung'] == 'R10')].iloc[0]
    assert r10['n'] == 60 and r10['n_weeks'] == 30 and np.isfinite(r10['cw_t'])
    assert r10['dm_test'] == 'DM vs R10b' and np.isfinite(r10['dm_t'])
    assert (out.loc[out['rung'] == 'R2', 'gain_vs_r2'] == 0).all()


def test_shock_placebo_ranks_the_real_rung():
    """A real rung halfway from R2 to y beats placebos that are R2 plus noise, on every subset."""
    from vn.report import shock_placebo, shock_placebo_rank
    p = panel(3)
    rng = np.random.default_rng(4)
    t = pd.DataFrame({'y': p['y'], 'R0': -4.0, 'R2': p['y'] + rng.normal(0, 0.5, len(p))}, index=p.index)
    t['R4'] = 0.5 * t['R2'] + 0.5 * t['y']
    perms = {k: pd.DataFrame({'yhat': t['R2'] + rng.normal(0, 0.05, len(p))}, index=p.index) for k in (1, 2, 3)}
    sp = shock_placebo(t, shock_masks(p, SPEC['shock_weeks']), perms, 'R4')
    assert len(sp) == 2 * 4 and set(sp['perm']) == {0, 1, 2, 3}
    rank = shock_placebo_rank(sp)
    assert (rank['rank_gain'] == 1).all() and (rank['rank_cw_t'] == 1).all() and (rank['n_placebos'] == 3).all()
