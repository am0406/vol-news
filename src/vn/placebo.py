"""Placebo text blocks (decisions.md: "Placebo").

Within each firm, the block rows of its news weeks are shuffled among themselves, separately inside
each period (2010-2018 and 2019-2023). No-news rows stay zero. Firm identity and the news/no-news
pattern are kept; only the timing link between text and the week it precedes is broken, so a real
effect must beat the placebo distribution.
"""
import numpy as np, pandas as pd


def permute_block(block, news, periods, rng):
    """Placebo copy of `block` (indexed (week_start, permno)). news: boolean array of news rows.
    periods: [(first_year, last_year), ...]. rng: numpy Generator (one per study, seed 35137)."""
    years = np.asarray(block.index.get_level_values('week_start').year)
    permno = block.index.get_level_values('permno').to_numpy().astype(np.int64)
    period = np.full(len(block), -1)
    for k, (first, last) in enumerate(periods):
        period[(years >= first) & (years <= last)] = k
    rows = np.flatnonzero(news & (period >= 0))
    key = permno[rows] * len(periods) + period[rows]          # one group per firm and period
    in_order = rows[np.argsort(key, kind='stable')]           # rows grouped by key
    shuffled = rows[np.lexsort((rng.random(rows.size), key))] # same groups, random order inside
    vals = block.to_numpy(copy=True)
    vals[in_order] = block.to_numpy()[shuffled]
    return pd.DataFrame(vals, index=block.index, columns=block.columns)
