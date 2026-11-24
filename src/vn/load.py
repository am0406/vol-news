"""The data dict: clean frames from data/clean (jobs/build_data.py) and the alias table.

Timing columns (CLAUDE.md): prices (date), vix (date), news (ts, New York time), earn (date,
scheduled); static frames: info, members, aliases. Text columns are pyarrow strings to save memory.
"""
import json, os
import pandas as pd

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
