"""Phase 4 pieces on SYNTHETIC data: text cleaning, Lecture 5's tf-idf, LM word shares, the document
blocks, sparse blocks through walk_forward (ridge and elastic net), the sparse placebo, and the canary
on the R3 / R4 forecasts.
Run: .venv/bin/python -m pytest tests/test_phase4.py -v
"""
import numpy as np, pandas as pd, pytest
from scipy import sparse

from vn.config import SPEC
from vn import text
from vn.blocks import SparseBlock, build_block
from vn.docs import build_docs
from vn.panel import build_panel
from vn.placebo import permute_block
from vn.report import benchmark_forecasts, run_rungs
from vn.synth import make_synthetic_raw

STATIC = ('info', 'members', 'aliases', 'lm_dict')
# A small stand-in dictionary: flags are the year a word was added; a negative flag = removed.
LM = pd.DataFrame({'Word': ['DOWNGRADED', 'PROBE', 'SLOWS', 'DOWN', 'TALKS', 'MAY', 'ROUTINE'],
                   'Negative': [2009, 2009, 2011, 2009, 0, 0, -2020],
                   'Uncertainty': [0, 0, 0, 0, 2009, 2009, 0]})


@pytest.fixture(scope='module')
def raw():
    return {**make_synthetic_raw(SPEC['seed'], SPEC), 'lm_dict': LM}


# ---- cleaning -----------------------------------------------------------------------------------------
def test_cleaning_follows_the_lecture_slide_with_negations_kept():
    h = "[FIRM] Doesn’t expect FDA to approve the drug in [YEAR]; can't, won't: 5% DOWN"
    assert text.words(h) == ['xfirmx', 'does', 'not', 'expect', 'fda', 'to', 'approve', 'the', 'drug', 'in',
                             'xyearx', 'can', 'not', 'will', 'not', 'down']          # numbers, punctuation gone
    toks = text.tfidf_tokens(h)
    assert 'the' not in toks and 'to' not in toks and toks.count('not') == 3            # stop words out, negations in
    assert 'approv' in toks and 'xfirmx' in toks and 'xyearx' in toks                   # stemmed; mask tokens intact
    assert text.tfidf_tokens('[FIRM] says no deal without approval') == ('xfirmx', 'say', 'no', 'deal', 'without', 'approv')
    assert text.tfidf_tokens('a firm year') == ('firm', 'year')                          # words stay apart from the tags


def test_bigrams_never_cross_two_headlines():
    doc = (('stock', 'fall'), ('ceo', 'resign'))
    grams = text.headline_ngrams(doc)
    assert 'stock fall' in grams and 'ceo resign' in grams and 'fall ceo' not in grams


# ---- tf-idf (Lecture 5 formulas) -----------------------------------------------------------------------
def test_tfidf_matches_the_lecture_formulas_and_fits_on_the_fit_documents_only():
    cfg = {'min_df': 1, 'max_df': 1.0, 'max_features': None}
    fit = pd.Series([(('a', 'b'),), (('a',),), (('c',),)])
    model = text.fit_tfidf(fit, cfg)
    df = {'a': 2, 'b': 1, 'c': 1, 'a b': 1}
    for t, d in df.items():
        k = list(model['terms']).index(t)
        assert model['idf'][k] == pytest.approx(np.log(3 / (1 + d)))                   # idf = log(N / (1 + df))
    later = pd.Series([(('a', 'a', 'b', 'zz'),)])                                       # zz: never in the fit docs
    x = text.transform_tfidf(model, later).toarray()[0]
    assert 'zz' not in model['terms']
    tf = {'a': 1 + np.log(2), 'b': 1.0, 'a b': 1.0, 'c': 0.0}                           # tf = 1 + log(count)
    raw_w = np.array([tf.get(t, 0.0) * model['idf'][k] for k, t in enumerate(model['terms'])])
    assert np.allclose(x, raw_w / np.linalg.norm(raw_w))                                # then L2-normalized


def test_tfidf_vocabulary_ignores_test_years(raw):
    """A term that appears only after the fit years never enters the vocabulary."""
    docs = build_docs(raw, SPEC)[0]
    late = docs['week_start'].dt.year > SPEC['text_fit_years'][1]
    docs.loc[late, 'headline_masked'] = docs.loc[late, 'headline_masked'] + ' zebracorn'
    panel = build_panel(raw, SPEC, docs=docs)
    b = build_block('tfidf', raw, panel, SPEC, docs=docs)
    assert not any('zebracorn' in t for t in b.columns)


# ---- LM shares ------------------------------------------------------------------------------------------
def test_lm_shares_count_unstemmed_words_and_skip_removed_words():
    docs = pd.DataFrame({'week_start': pd.Timestamp('2015-01-05'), 'permno': [1, 1, 2],
                         'headline_masked': ['[FIRM] downgraded, probe may widen', 'Routine filing by [FIRM]',
                                             '[FIRM] downgrades']})
    out = text.lm_shares(docs, text.lm_lists(LM)).set_index('permno')
    # firm 1: words downgraded probe may widen routine filing by (7; [FIRM] excluded); 'routine' was removed
    assert out.loc[1, 'lm_neg'] == pytest.approx(2 / 7) and out.loc[1, 'lm_unc'] == pytest.approx(1 / 7)
    assert out.loc[2, 'lm_neg'] == 0.0                                                   # 'downgrades' is not listed: no stemming


# ---- document blocks ------------------------------------------------------------------------------------
def test_document_blocks_align_with_the_panel(raw):
    docs = build_docs(raw, SPEC)[0]
    panel = build_panel(raw, SPEC, docs=docs)
    news = (panel['no_news'] == 0).to_numpy()
    lm = build_block('lm', raw, panel, SPEC, docs=docs)
    assert lm.index.equals(panel.index) and (lm[~news] == 0).all().all() and lm['lm_neg'][news].gt(0).any()
    tf = build_block('tfidf', raw, panel, SPEC, docs=docs)
    assert isinstance(tf, SparseBlock) and tf.index.equals(panel.index)
    row_nnz = np.diff(tf.matrix.indptr)
    assert (row_nnz[~news] == 0).all() and (row_nnz[news] > 0).mean() > 0.99
    norms = np.sqrt(np.asarray(tf.matrix.multiply(tf.matrix).sum(axis=1)).ravel())
    assert np.allclose(norms[row_nnz > 0], 1.0)


# ---- sparse blocks through walk_forward ----------------------------------------------------------------
def test_ridge_and_elastic_net_on_the_sparse_block(raw, tmp_path):
    docs = build_docs(raw, SPEC)[0]
    panel = build_panel(raw, SPEC, docs=docs)
    blocks = {'tfidf': build_block('tfidf', raw, panel, SPEC, docs=docs)}
    log = str(tmp_path / 'tl.csv')
    f, fits = run_rungs(panel, blocks, SPEC, ['R2', 'R4', 'R4en'], log, verbose=False)
    nn = panel.loc[f['R4'].index, 'no_news'] == 1
    assert np.allclose(f['R4'].loc[nn, 'yhat'], f['R2'].loc[nn, 'yhat'])               # no text in no-news weeks
    assert np.allclose(f['R4en'].loc[nn, 'yhat'], f['R2'].loc[nn, 'yhat'])
    tl = pd.read_csv(log, dtype=str, keep_default_na=False)
    assert list(tl.columns)[-1] == 'extra'
    en = tl[tl['rung'] == 'R4en']
    assert len(en) == 5 and en['extra'].str.startswith('l1_ratio=').all() and (en['c'] == '').all()
    assert set(en['alpha'].astype(float)) <= set(SPEC['enet']['alphas'])
    assert (tl.loc[tl['rung'] == 'R4', 'c'] != '').all() and (tl.loc[tl['rung'] == 'R2', 'extra'] == '').all()


def test_sparse_placebo_permutes_within_firm_and_period_among_news_rows(raw):
    docs = build_docs(raw, SPEC)[0]
    panel = build_panel(raw, SPEC, docs=docs)
    b = build_block('tfidf', raw, panel, SPEC, docs=docs)
    news = (panel['no_news'] == 0).to_numpy()
    p = permute_block(b, news, SPEC['placebo_periods'], np.random.default_rng(SPEC['seed']))
    assert isinstance(p, SparseBlock) and p.index.equals(b.index)
    assert (np.diff(p.matrix.indptr)[~news] == 0).all()                                  # no-news rows stay empty
    yrs, firms = panel.index.get_level_values('week_start').year, panel.index.get_level_values('permno')
    g = news & (firms == firms[news][0]) & (yrs <= 2018)                                  # one firm, first period
    key = lambda m: sorted(map(tuple, np.round(m[np.flatnonzero(g)].toarray(), 12)))
    assert key(p.matrix) == key(b.matrix)                                                 # same rows, reordered
    assert (p.matrix[np.flatnonzero(g)] != b.matrix[np.flatnonzero(g)]).nnz > 0


# ---- canary on the R3 and R4 forecasts ------------------------------------------------------------------
def test_forecast_canary_passes_on_r3_r4(raw, tmp_path):
    from canary import canary_test
    build = lambda d: benchmark_forecasts(d, SPEC, str(tmp_path / 'tl.csv'), rungs=('R2', 'R3', 'R4'),
                                          block_names=('lm', 'tfidf'))
    out = build(raw)
    assert list(out.columns) == ['R0', 'R2', 'R3', 'R4']
    assert canary_test(build, raw, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


def test_block_canaries_pass_on_lm_and_tfidf(raw):
    """Block-level canaries (CLAUDE.md (b)): the dictionary shares and the tf-idf fingerprint."""
    from canary import canary_test
    from vn.blocks import sparse_summary
    lm = lambda d: build_block('lm', d, build_panel(d, SPEC), SPEC)
    tf = lambda d: sparse_summary(build_block('tfidf', d, build_panel(d, SPEC), SPEC))
    assert canary_test(lm, raw, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])
    assert canary_test(tf, raw, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


def test_sparse_fingerprint_moves_with_any_entry(raw):
    from vn.blocks import sparse_summary
    docs = build_docs(raw, SPEC)[0]
    panel = build_panel(raw, SPEC, docs=docs)
    b = build_block('tfidf', raw, panel, SPEC, docs=docs)
    m = b.matrix.copy()
    m.data[5] += 1e-6                                                    # one entry, a tiny change
    f0, f1 = sparse_summary(b), sparse_summary(SparseBlock(b.index, m, b.columns))
    assert (f0 != f1).any(axis=1).sum() == 1
