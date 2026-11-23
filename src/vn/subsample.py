"""Fixed firm subsample for the look-ahead canary (CLAUDE.md: 60 firms, seed 35137)."""
import numpy as np


def firm_subsample(data, n, seed):
    """The same n randomly drawn permnos in every frame of the data dict that has a permno column;
    frames without one (e.g. vix) pass through unchanged."""
    framed = [v['permno'].unique() for v in data.values() if 'permno' in v.columns]
    keep = np.random.default_rng(seed).choice(np.unique(np.concatenate(framed)), n, replace=False)
    print(f'firm subsample: {n} of {len(np.unique(np.concatenate(framed)))} permnos (seed {seed})')
    return {k: (v[v['permno'].isin(keep)] if 'permno' in v.columns else v) for k, v in data.items()}
