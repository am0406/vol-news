"""Embedding block R6: all-MiniLM-L6-v2 on masked headlines -> data/blocks/emb.parquet.

  python jobs/embed.py --docs data/interim/docs.parquet     # embed (resumable through the cache)
  python jobs/embed.py --download                           # fetch the pinned model only

The cache data/emb/cache.parquet holds one row per unique headline (key = SHA-1 of the masked text,
then 384 float32 columns), so a rerun encodes only new headlines. The model revision is pinned in
config EMBED['revision']. Logs go to results/logs/embed.log.
"""
import argparse, logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from sentence_transformers import SentenceTransformer
from vn.config import SPEC
from vn.embed import embed_with_cache, weekly_means

LOG = logging.getLogger('embed')


def load_model(cfg):
    return SentenceTransformer(cfg['model'], revision=cfg['revision'])


def load_cache(path):
    if not os.path.exists(path):
        return {}
    c = pd.read_parquet(path)
    return dict(zip(c['key'], c.drop(columns='key').to_numpy(np.float32)))


def save_cache(cache, path):
    keys = list(cache)
    mat = np.vstack([cache[k] for k in keys]) if keys else np.empty((0, 384), np.float32)
    df = pd.DataFrame(mat, columns=[f'd{j}' for j in range(mat.shape[1])])
    df.insert(0, 'key', keys)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)


def run(docs, encode, cache_path, out_path):
    """Embed docs['headline_masked'] through the cache, write the weekly block; returns it."""
    cache = load_cache(cache_path)
    vecs, new = embed_with_cache(list(docs['headline_masked']), encode, cache)
    LOG.info(f'{len(docs):,} headlines: {len(new):,} newly encoded, {len(cache):,} were cached')
    if new:
        save_cache({**cache, **new}, cache_path)
    block = weekly_means(docs, vecs)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    block.to_parquet(out_path, index=False)
    LOG.info(f'block {block.shape} -> {out_path}')
    return block


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs'), ap.add_argument('--download', action='store_true')
    ap.add_argument('--cache', default=os.path.join(ROOT, 'data', 'emb', 'cache.parquet'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'blocks', 'emb.parquet'))
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'embed.log')), logging.StreamHandler()])
    cfg = SPEC['embed']
    model = load_model(cfg)
    if a.download:
        LOG.info(f"model {cfg['model']} at revision {cfg['revision']} is available")
        return
    encode = lambda texts: model.encode(texts, batch_size=cfg['batch_size'], normalize_embeddings=True,
                                        show_progress_bar=len(texts) > 10_000)
    run(pd.read_parquet(a.docs), encode, a.cache, a.out)


if __name__ == '__main__':
    main()
