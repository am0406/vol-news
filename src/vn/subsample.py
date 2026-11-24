"""Fixed firm subsample for the look-ahead canary (CLAUDE.md: 60 firms, seed 35137)."""
import numpy as np


def firm_subsample(data, n, seed, pool=None):
    """The same n randomly drawn permnos in every frame of the data dict that has a permno column;
    frames without one (e.g. vix) pass through unchanged. pool: permnos to draw from (e.g. the panel's,
    so every drawn firm is in the universe); default all permnos in the dict."""
    framed = [v['permno'].unique() for v in data.values() if 'permno' in v.columns]
    pool = np.unique(np.concatenate(framed)) if pool is None else np.unique(np.asarray(pool))
    keep = np.random.default_rng(seed).choice(pool, n, replace=False)
    print(f'firm subsample: {n} of {len(pool)} permnos (seed {seed})')
    return {k: (v[v['permno'].isin(keep)] if 'permno' in v.columns else v) for k, v in data.items()}
