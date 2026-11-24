"""Embedding block R6: all-MiniLM-L6-v2 on masked headlines -> data/blocks/emb.parquet.

  python jobs/embed.py                    # embed data/clean/docs.parquet (resumable, year by year)
  python jobs/embed.py --time 10000       # timing test: headlines per second on mps and on cpu
  python jobs/embed.py --download         # fetch the pinned model only

Device: the Mac GPU (torch "mps") when available, otherwise the CPU; if encoding on mps fails, the
job falls back to the CPU and logs it.
Work goes year by year (calendar year of week_start). The cache data/emb/cache/<year>.parquet holds one
row per unique masked headline of that year (key = SHA-1 of the text, then 384 float32 columns), so a
finished year is never encoded again and the job resumes at the first unfinished year. Year by year
also keeps memory low: all 3.4M unique vectors at once would take about 5 GB. A headline repeated in
two years is encoded in both (same text, same vector up to float noise; a small cost).
The model revision is pinned in config EMBED['revision']. Logs go to results/logs/embed.log.
"""
import argparse, logging, os, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
import torch
from vn.config import SPEC
from vn.embed import embed_with_cache, weekly_means
from vn.encoder import Encoder, load_model, pick_device

LOG = logging.getLogger('embed')
DOCS = os.path.join(ROOT, 'data', 'clean', 'docs.parquet')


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
    os.replace(path + '.tmp', path)            # atomic: a crash never leaves a half-written year


def run(docs, encode, cache_dir, out_path):
    """Embed docs['headline_masked'] year by year through the cache, write the weekly block; returns it."""
    blocks = []
    for year, d in docs.groupby(docs['week_start'].dt.year, sort=True):
        path = os.path.join(cache_dir, f'{year}.parquet')
        cache, t0 = load_cache(path), time.time()
        vecs, new = embed_with_cache(list(d['headline_masked']), encode, cache)
        if new:
            save_cache({**cache, **new}, path)
        blocks.append(weekly_means(d, vecs))      # lint-ok: a Python list of frames, joined by pd.concat below
        LOG.info(f'{year}: {len(d):,} headlines, {len(new):,} newly encoded, {len(cache):,} cached, '
                 f'{time.time() - t0:.0f}s')
    block = pd.concat(blocks, ignore_index=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    block.to_parquet(out_path, index=False)
    LOG.info(f'block {block.shape} -> {out_path}')
    return block


def timing(docs, cfg, n):
    """Headlines per second on each available device for n unique masked headlines (same texts)."""
    texts = list(docs['headline_masked'].drop_duplicates().sample(n, random_state=SPEC['seed']))
    n_unique = docs['headline_masked'].nunique()
    for device in (['mps'] if torch.backends.mps.is_available() else []) + ['cpu']:
        model = load_model(cfg, device)
        model.encode(texts[:512], batch_size=cfg['batch_size'])                   # warm-up
        t0 = time.time()
        model.encode(texts, batch_size=cfg['batch_size'], normalize_embeddings=True)
        rate = n / (time.time() - t0)
        LOG.info(f'timing {device}: {rate:,.0f} headlines/s on {n:,} headlines; '
                 f'{n_unique:,} unique headlines would take about {n_unique / rate / 60:.0f} minutes')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs', default=DOCS), ap.add_argument('--download', action='store_true')
    ap.add_argument('--time', type=int, help='timing test on this many unique headlines')
    ap.add_argument('--cache', default=os.path.join(ROOT, 'data', 'emb', 'cache'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'blocks', 'emb.parquet'))
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'embed.log')), logging.StreamHandler()])
    cfg = SPEC['embed']
    if a.download:
        load_model(cfg)
        LOG.info(f"model {cfg['model']} at revision {cfg['revision']} is available")
        return
    docs = pd.read_parquet(a.docs, columns=['week_start', 'permno', 'headline_masked'])
    if a.time:
        return timing(docs, cfg, a.time)
    device = pick_device()
    LOG.info(f'device {device}; {len(docs):,} headlines, {docs["headline_masked"].nunique():,} unique')
    run(docs, Encoder(cfg, device, LOG.warning), a.cache, a.out)


if __name__ == '__main__':
    main()
