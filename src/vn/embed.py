"""Sentence embeddings of masked headlines (decisions.md "Text blocks", R6): all-MiniLM-L6-v2, one
vector per unique headline (cached by the SHA-1 of its text), averaged per firm-week.
A per-document transform: nothing is fit, so no look-ahead can come from the model itself.
jobs/embed.py reads and writes the cache; the notebook's canary uses the same encoder.
"""
import hashlib
import numpy as np, pandas as pd


def headline_key(text):
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def embed_with_cache(texts, encode, cache):
    """Vectors for texts (rows in input order). encode(list of str) -> 2-D array; cache: {key: vector}.
    Only headlines missing from the cache are encoded, each once. Returns (matrix, new cache entries)."""
    keys = [headline_key(t) for t in texts]
    missing = list(dict.fromkeys(k for k in keys if k not in cache))          # unique, in order
    text_of = dict(zip(keys, texts))
    new = {}
    if missing:
        vecs = np.asarray(encode([text_of[k] for k in missing]), dtype=np.float32)
        new = dict(zip(missing, vecs))
    lookup = {**cache, **new}
    return np.vstack([lookup[k] for k in keys]), new


def weekly_means(docs, vectors):
    """Mean vector per firm-week. docs: build_docs rows (aligned with vectors). Returns a frame with
    week_start and permno as COLUMNS (CLAUDE.md: timing column kept as a column) and emb_0..emb_{d-1}."""
    cols = [f'emb_{j}' for j in range(vectors.shape[1])]
    v = pd.DataFrame(vectors, columns=cols, index=docs.index)
    v[['week_start', 'permno']] = docs[['week_start', 'permno']]
    out = v.groupby(['week_start', 'permno'], sort=True)[cols].mean().reset_index()
    return out[['week_start', 'permno', *cols]]


def embed_docs(docs, encode, cache):
    """The weekly embedding block of docs, indexed (week_start, permno): cached vectors for known
    headlines, encode() for the rest (not added to the cache). Used by the canary."""
    vecs, _ = embed_with_cache(list(docs['headline_masked']), encode, cache)
    return weekly_means(docs, vecs).set_index(['week_start', 'permno'])


def pick_device():
    """The Mac GPU (torch 'mps') when available, otherwise the CPU."""
    import torch
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_model(cfg, device='cpu'):
    """The pinned sentence-transformers model (config EMBED: model name and revision)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(cfg['model'], revision=cfg['revision'], device=device)


def make_encoder(cfg, device, log=print):
    """encode(list of str) -> unit-norm float32 vectors. If encoding on mps fails, the model is
    reloaded on the cpu and the call repeated (logged through `log`)."""
    state = {'model': load_model(cfg, device), 'device': device}
    def encode(texts):
        kw = dict(batch_size=cfg['batch_size'], normalize_embeddings=True, show_progress_bar=len(texts) > 50_000)
        try:
            return state['model'].encode(texts, **kw)
        except RuntimeError as e:
            if state['device'] == 'cpu':
                raise
            log(f"encoding on {state['device']} failed ({e}); falling back to cpu")
            state['model'], state['device'] = load_model(cfg, 'cpu'), 'cpu'
            return state['model'].encode(texts, **kw)
    return encode
