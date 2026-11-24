"""Phase 5/6 pieces on SYNTHETIC data: R6 and the stacked R8 (no LLM) through walk_forward, the block
rescaling inside walk.design, the canary on their forecasts, and the report helpers (Clark-West by
years, subsamples, top terms, negative-return slope).
Run: .venv/bin/python -m pytest tests/test_phase5.py -v
"""
import zlib
import numpy as np, pandas as pd, pytest

from vn.config import SPEC
from vn.blocks import build_block
from vn.docs import build_docs
from vn.embed import embed_with_cache, weekly_means
from vn.evaluate import evaluate
from vn.panel import build_panel
from vn import report
from vn.synth import make_synthetic_raw
from vn.walk import design, penalty_unit

LM = pd.DataFrame({'Word': ['DOWNGRADED', 'PROBE', 'SLOWS', 'TALKS'], 'Negative': [2009, 2009, 2011, 0],
                   'Uncertainty': [0, 0, 0, 2009]})
STATIC = ('info', 'members', 'aliases', 'lm_dict')


@pytest.fixture(scope='module')
def data():
    raw = make_synthetic_raw(SPEC['seed'], SPEC)
    d = build_docs(raw, SPEC)[0]
    enc = lambda texts: np.array([[len(t), zlib.crc32(t.encode()) % 997, t.count(' ')] for t in texts], float)
    vecs, _ = embed_with_cache(list(d['headline_masked']), enc, {})
    return {**raw, 'lm_dict': LM, 'emb': weekly_means(d, vecs)}


@pytest.fixture(scope='module')
def built(data, tmp_path_factory):
    docs = build_docs(data, SPEC)[0]
    panel = build_panel(data, SPEC, docs=docs)
    blocks = {b: build_block(b, data, panel, SPEC, docs=docs) for b in ('lm', 'tfidf', 'emb')}
    log = str(tmp_path_factory.mktemp('t') / 'tl.csv')
    f, fits = report.run_rungs(panel, blocks, SPEC, ['R1', 'R2', 'R3', 'R4', 'R6', 'R8noLLM'], log, verbose=False)
    return panel, blocks, f, evaluate(f, panel, SPEC, str(tmp_path_factory.mktemp('ev')))


def test_stacked_blocks_enter_with_equal_scale(built):
    panel, blocks, f, _ = built
    news = (panel['no_news'] == 0).to_numpy()
    tr = panel.index.get_level_values('week_start').year <= 2016
    X = design([blocks['lm'], blocks['tfidf'], blocks['emb']], news, tr, [True, False, True])
    widths = [2, blocks['tfidf'].shape[1], blocks['emb'].shape[1]]
    edges = np.cumsum([0, *widths])
    for a, b in zip(edges[:-1], edges[1:]):
        assert penalty_unit(X[tr][:, a:b]) == pytest.approx(1.0)
    nn = panel.loc[f['R8noLLM'].index, 'no_news'] == 1
    assert np.allclose(f['R8noLLM'].loc[nn, 'yhat'], f['R2'].loc[nn, 'yhat'])          # no text, no change


def test_text_rungs_get_clark_west(built):
    sig = built[3]['significance']
    assert set(sig['rung']) == {'R3', 'R4', 'R6', 'R8noLLM'}


def test_cw_by_years_matches_the_full_test_on_all_years(built):
    ev = built[3]
    one = report.cw_by_years(ev['weekly'], 'R6', {'all': SPEC['test_years']}).iloc[0]
    full = ev['significance'].set_index('rung').loc['R6']
    assert one['cw_t'] == pytest.approx(full['t']) and one['n_weeks'] == full['n_weeks']
    two = report.cw_by_years(ev['weekly'], 'R6', {'2019-2021': [2019, 2020, 2021], '2022-2023': [2022, 2023]})
    assert two['n_weeks'].sum() == full['n_weeks']


def test_subsamples_partition_and_text_equals_r2_without_news(built):
    panel, _, f, ev = built
    masks = report.subsample_masks(ev['table'], panel, SPEC['subsample_years'])
    n = len(ev['table'])
    assert masks['earnings weeks'].sum() + masks['other weeks'].sum() == n
    assert masks['news weeks'].sum() + masks['no-news weeks'].sum() == n
    assert masks['small third'].sum() + masks['middle third'].sum() + masks['large third'].sum() == n
    sm = report.subsample_metrics(ev['table'], panel, ['R1', 'R2', 'R4', 'R6', 'R8noLLM'], ['R4', 'R6', 'R8noLLM'], SPEC['subsample_years'])
    assert masks['excluding 2020'].sum() + masks['2020'].sum() == n
    nn = sm[(sm['subsample'] == 'no-news weeks') & sm['rung'].isin(['R4', 'R6', 'R8noLLM'])]
    assert np.allclose(nn['gain_vs_r2'], 0.0)


def test_top_terms_and_negative_return_slope():
    t = report.top_terms(np.array([0.5, -2.0, 1.5, 0.0, -0.1]), ['a', 'b', 'c', 'd', 'e'], n=2)
    assert list(t['positive_term']) == ['c', 'a'] and list(t['negative_term']) == ['b', 'e']
    co = pd.DataFrame({'rung': 'R2', 'test_year': [2023, 2023], 'term': ['ret_w', 'ret_w_neg'], 'coef': [-1.1, -0.4]})
    assert report.negative_return_slope(co)['negative_return_slope'].iloc[0] == pytest.approx(-1.5)


def test_forecast_canary_passes_on_r6_and_r8(data, tmp_path):
    from canary import canary_test
    from vn.subsample import firm_subsample
    sub = firm_subsample(data, 40, SPEC['seed'])
    build = lambda d: report.benchmark_forecasts(d, SPEC, str(tmp_path / 'tl.csv'), rungs=('R2', 'R6', 'R8noLLM'),
                                                 block_names=('lm', 'tfidf', 'emb'))
    assert canary_test(build, sub, SPEC['canary_cutoffs'], timing={'emb': ('week_start', 'gt', 0)},
                       static=STATIC, seed=SPEC['seed'])
