"""The data dict: clean frames from data/clean (jobs/build_data.py) and the alias table.

Timing columns (CLAUDE.md): prices (date), vix (date), news (ts, New York time), earn (date,
scheduled); static frames: info, members, aliases. Text columns are pyarrow strings to save memory.
"""
import json, os
import numpy as np, pandas as pd
from vn.embed import headline_key

NEWS_COLS = ['permno', 'ts', 'rp_story_id', 'rp_entity_id', 'entity_type', 'entity_name', 'relevance', 'event_similarity_key',
             'event_similarity_days', 'category', 'headline']


def load_data(data_dir, news_cols=NEWS_COLS):
    """{prices, vix, earn, news, members, info, aliases}; prints each frame's shape."""
    clean = os.path.join(data_dir, 'clean')
    data = {name: pd.read_parquet(os.path.join(clean, f'{name}.parquet'))
            for name in ['prices', 'vix', 'earn', 'members', 'info']}
    news = pd.read_parquet(os.path.join(clean, 'news.parquet'), columns=news_cols)
    text = [c for c in news.columns if news[c].dtype == object]
    data['news'] = news.astype({c: 'string[pyarrow]' for c in text})
    data['aliases'] = pd.read_csv(os.path.join(data_dir, 'interim', 'aliases.csv'),
                                  parse_dates=['valid_from'])
    for k, v in data.items():
        print(f'{k:8s} {v.shape}')
    return data


def load_features(data_dir):
    """docs (one row per headline), the masking rule counts, and the panel indexed (week_start, permno),
    as saved by jobs/build_features.py from the same build_docs / build_panel functions."""
    clean = os.path.join(data_dir, 'clean')
    docs = pd.read_parquet(os.path.join(clean, 'docs.parquet'))
    counts = json.load(open(os.path.join(clean, 'docs_counts.json')))
    panel = pd.read_parquet(os.path.join(clean, 'panel.parquet')).set_index(['week_start', 'permno']).sort_index()
    print(f'docs {docs.shape}; panel {panel.shape}')
    return docs, counts, panel


def load_block(data_dir, name, permnos=None):
    """A weekly block saved by a job (data/blocks/<name>.parquet), week_start and permno as columns;
    optionally only the given permnos (the canary subsample)."""
    path = os.path.join(data_dir, 'blocks', f'{name}.parquet')
    filters = [('permno', 'in', list(permnos))] if permnos is not None else None
    b = pd.read_parquet(path, filters=filters)
    print(f'block {name} {b.shape}')
    return b


def load_embedding_cache(cache_dir, texts):
    """{headline key: vector} from jobs/embed.py's per-year cache files, only for the given texts."""
    want = {headline_key(t) for t in texts}
    out = {}
    for name in sorted(os.listdir(cache_dir)):
        c = pd.read_parquet(os.path.join(cache_dir, name), filters=[('key', 'in', list(want))])  # filtered while read
        out.update(zip(c['key'], c.drop(columns='key').to_numpy(np.float32)))
    print(f'embedding cache: {len(out):,} of {len(want):,} headlines found')
    return out


def load_power(data_dir):
    """jobs/power.py output: (calibration dict, power curve frame) from data/interim/power/."""
    d = os.path.join(data_dir, 'interim', 'power')
    cal = json.load(open(os.path.join(d, 'calibration.json')))
    curve = pd.read_csv(os.path.join(d, 'curve.csv'), keep_default_na=False)   # variant 'null' is text, not NA
    print(f'power curve {curve.shape}; calibration weeks {cal["calibration_weeks"]}')
    return cal, curve
