"""build_block(name, data, panel, spec): one text block as a frame on exactly the panel's index
(CLAUDE.md architecture: data dict -> build_panel -> build_block -> walk_forward -> evaluate).

Weekly precomputed blocks (decisions.md "Text blocks"): emb (R6, jobs/embed.py) and llm_m / llm_u (R7,
R7u, jobs/llm_label.py) sit in data[name] with week_start and permno as COLUMNS; the row dated W was
built from news in [W - 7 days, W) only, so it is known at W (canary timing rule ('week_start', 'gt', 0)).
The block is joined on (week_start, permno). No-news rows are exactly 0 (decisions.md "Text-block
scaling and no-news rows"). A news row without a block row is an error: every news firm-week is
embedded, and every one is labelled (unanswered LLM requests carry llm_missing = 1, not a gap).
Document blocks are built from the weekly documents (vn.docs.build_docs; vn.text for the cleaning):
lm (R3, Loughran-McDonald word shares; the dictionary is the static frame data['lm_dict']) and tfidf
(R4; vocabulary and idf fit on the text_fit_years news firm-weeks only, applied to every week). tfidf is
a SparseBlock (about 362k x 30k: dense it would need about 87 GB).
"""
import zlib
import numpy as np, pandas as pd
from scipy import sparse
from vn.docs import build_docs
from vn.text import firm_week_docs, fit_tfidf, lm_lists, lm_shares, tfidf_tokens, transform_tfidf

WEEKLY = ('emb', 'llm_m', 'llm_u')


class SparseBlock:
    """A sparse block on the panel's rows: .index (week_start, permno), .matrix (CSR, one row per index
    entry, no-news rows empty), .columns (terms), .meta (e.g. idf, number of fit documents)."""

    def __init__(self, index, matrix, columns, meta=None):
        if matrix.shape[0] != len(index):
            raise ValueError('SparseBlock: one matrix row per index entry')
        self.index, self.matrix, self.columns, self.meta = index, matrix.tocsr(), list(columns), meta or {}

    @property
    def shape(self):
        return self.matrix.shape

    def __len__(self):
        return self.matrix.shape[0]


def news_mask(panel):
    return (panel['no_news'] == 0).to_numpy()


def tfidf_block(docs, panel, spec):
    """R4 on the panel's rows: fit on the text_fit_years firm-weeks of docs, transform the news rows."""
    fw = firm_week_docs(docs, tfidf_tokens)
    years = fw.index.get_level_values('week_start').year
    first, last = spec['text_fit_years']
    model = fit_tfidf(fw[(years >= first) & (years <= last)], spec['tfidf'])
    news = news_mask(panel)
    keys = panel.index[news]
    missing = ~keys.isin(fw.index)
    if missing.any():
        raise ValueError(f"block 'tfidf': {int(missing.sum()):,} news firm-weeks have no document")
    rows = transform_tfidf(model, fw.reindex(keys)).tocoo()
    pos = np.flatnonzero(news)[rows.row]                         # panel row of each news document
    mat = sparse.csr_matrix((rows.data, (pos, rows.col)), shape=(len(panel), len(model['terms'])))
    print(f"block tfidf: {mat.shape}, {mat.nnz:,} nonzeros; vocabulary and idf from {model['n_fit_docs']:,} "
          f"firm-weeks {first}-{last}")
    return SparseBlock(panel.index, mat, model['terms'], {'idf': model['idf'], 'n_fit_docs': model['n_fit_docs']})


def lm_block(docs, panel, lm_dict):
    """R3 on the panel's rows: lm_neg, lm_unc; no-news rows 0."""
    out = lm_shares(docs, lm_lists(lm_dict)).set_index(['week_start', 'permno']).reindex(panel.index)
    news = news_mask(panel)
    if (news & out.isna().any(axis=1).to_numpy()).any():
        raise ValueError("block 'lm': news firm-weeks without a document")
    out.loc[~news] = 0.0
    print(f"block lm: {out.shape}; mean share on news rows: negative {out['lm_neg'][news].mean():.4f}, "
          f"uncertainty {out['lm_unc'][news].mean():.4f}")
    return out


def build_block(name, data, panel, spec, docs=None):
    """Block `name` on exactly the panel's rows (same order). docs: build_docs output for the same data,
    if already built (document blocks only)."""
    if name in ('lm', 'tfidf'):
        docs = build_docs(data, spec)[0] if docs is None else docs
        return lm_block(docs, panel, data['lm_dict']) if name == 'lm' else tfidf_block(docs, panel, spec)
    if name not in WEEKLY:
        raise NotImplementedError(f"block '{name}' is not built here")
    src = data[name].set_index(['week_start', 'permno'])
    feats = [c for c in src.columns if c not in ('status',)]
    out = src[feats].reindex(panel.index)
    news = (panel['no_news'] == 0).to_numpy()
    gaps = news & out.isna().any(axis=1).to_numpy()
    if gaps.any():
        raise ValueError(f"block '{name}': {int(gaps.sum()):,} news firm-weeks have no block row")
    out.loc[~news] = 0.0
    print(f"block {name}: {out.shape}; news rows {int(news.sum()):,}, no-news rows set to 0: {int((~news).sum()):,}")
    return out.astype(np.float32 if name == 'emb' else float)


def sparse_summary(block, k=16):
    """A dense fingerprint of a SparseBlock for the block canary (30,000 columns cannot be compared
    densely): per row the number of nonzeros, the sum, the sum of squares and k random projections.
    Each term's projection weights come from a generator seeded with the CRC32 of the term itself, so a
    change to any entry, or to the vocabulary, moves the fingerprint (with probability 1)."""
    W = np.vstack([np.random.default_rng(zlib.crc32(str(t).encode())).standard_normal(k) for t in block.columns])
    M = block.matrix
    out = pd.DataFrame(M @ W, index=block.index, columns=[f'proj_{j}' for j in range(k)])
    out.insert(0, 'nnz', np.diff(M.indptr).astype(float))
    out.insert(1, 'sum', np.asarray(M.sum(axis=1)).ravel())
    out.insert(2, 'sumsq', np.asarray(M.multiply(M).sum(axis=1)).ravel())
    return out
