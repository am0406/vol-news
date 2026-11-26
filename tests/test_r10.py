"""R10 / R10b (network rungs) on SYNTHETIC data with a tiny configuration: tuning-log entries, a fixed
number of passes, reproducibility, and the forecast canary (one seed, the smallest architecture).
Run: .venv/bin/python -m pytest tests/test_r10.py -v
"""
import zlib
import numpy as np, pandas as pd, pytest

from vn.config import SPEC
from vn.docs import build_docs
from vn.embed import embed_with_cache, weekly_means
from vn.panel import build_panel
from vn.blocks import build_block
from vn.report import benchmark_forecasts, run_rungs
from vn.subsample import firm_subsample
from vn.synth import make_synthetic_raw

TINY = {**SPEC, 'mlp': {**SPEC['mlp'], 'hidden': [(8,), (8, 4)], 'alphas': [1e-3, 1e-2], 'passes': 3, 'n_seeds': 2}}
STATIC = ('info', 'members', 'aliases')


@pytest.fixture(scope='module')
def data():
    raw = firm_subsample(make_synthetic_raw(SPEC['seed'], SPEC), 30, SPEC['seed'])
    d = build_docs(raw, SPEC)[0]
    enc = lambda texts: np.array([[len(t), zlib.crc32(t.encode()) % 997, t.count(' ')] for t in texts], float)
    vecs, _ = embed_with_cache(list(d['headline_masked']), enc, {})
    return {**raw, 'emb': weekly_means(d, vecs)}


def test_network_rungs_log_their_choices_and_reproduce(data, tmp_path):
    panel = build_panel(data, SPEC)
    blocks = {'emb': build_block('emb', data, panel, SPEC)}
    log = str(tmp_path / 'tl.csv')
    f1, fits = run_rungs(panel, blocks, TINY, ['R10b', 'R10'], log, verbose=False)
    f2, _ = run_rungs(panel, blocks, TINY, ['R10b', 'R10'], str(tmp_path / 'tl2.csv'), verbose=False)
    for r in ['R10b', 'R10']:
        assert np.array_equal(f1[r]['yhat'].to_numpy(), f2[r]['yhat'].to_numpy())        # fixed seeds
        assert (f1[r]['yhat_text'] == 0).all() and f1[r]['yhat'].notna().all()
    tl = pd.read_csv(log, dtype=str, keep_default_na=False)
    assert len(tl) == 10 and tl['extra'].str.contains('passes=3; seeds=2').all() and (tl['c'] == '').all()
    grid, wide = {1e-3, 1e-2}, {1e-5, 1e-4, 1e-1, 1.0}                     # base grid; widened by 2 decades
    for a, e in zip(tl['alpha'].astype(float), tl['at_grid_edge']):
        assert a in grid | wide and (e != 'no' or a in grid) and (a in grid or e in ('top', 'bottom', 'top_still', 'bottom_still'))
    m = fits['R10'][2019]
    assert m['train_r2'] > 0


def test_forecast_canary_passes_on_the_network_rungs(data, tmp_path):
    from canary import canary_test
    one = {**TINY, 'mlp': {**TINY['mlp'], 'hidden': [(8,)], 'n_seeds': 1}}       # one seed, smallest net
    build = lambda d: benchmark_forecasts(d, one, str(tmp_path / 'tl.csv'), rungs=('R10b', 'R10'), block_names=('emb',))
    assert canary_test(build, data, SPEC['canary_cutoffs'], timing={'emb': ('week_start', 'gt', 0)},
                       static=STATIC, seed=SPEC['seed'])


def test_network_grid_is_widened_at_an_edge():
    """Pure noise: heavy shrinkage wins, the top edge is hit, and the grid is widened two decades."""
    from vn.walk import choose_mlp
    rng = np.random.default_rng(0)
    Z, y = rng.standard_normal((600, 5)), rng.standard_normal(600)
    cfg = {**TINY['mlp'], 'hidden': [(8,)], 'alphas': [1e-5, 1e-4], 'passes': 30, 'n_seeds': 1}
    hidden, alpha, models, edge = choose_mlp(Z[:400], y[:400], Z[400:], y[400:], cfg, SPEC['seed'])
    assert edge.startswith('top') and alpha in (1e-4, 1e-3, 1e-2)


def test_mlp_inputs_stack_several_blocks():
    """R10llm (embeddings + LLM labels): each block scaled on its own train news rows, side by side."""
    import numpy as np, pandas as pd
    from vn.walk import mlp_inputs
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    news = np.arange(50) % 3 != 0
    tr = np.arange(50) < 30
    a = pd.DataFrame(rng.normal(size=(50, 2)) * 5 + 1)
    b = pd.DataFrame(rng.normal(size=(50, 4)))
    Z = mlp_inputs(X, [a, b], news, tr, [True, True])
    assert Z.shape == (50, 3 + 2 + 4)
    assert np.allclose(Z[:, 3:5], mlp_inputs(X, a, news, tr, True)[:, 3:])
    assert np.allclose(Z[~news, 3:], 0) and np.allclose(Z[tr & news, 3:5].mean(axis=0), 0)
