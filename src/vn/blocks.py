"""build_block(name, data, panel, spec): one text block as a frame on exactly the panel's index
(CLAUDE.md architecture: data dict -> build_panel -> build_block -> walk_forward -> evaluate).

Weekly precomputed blocks (decisions.md "Text blocks"): emb (R6, jobs/embed.py) and llm_m / llm_u (R7,
R7u, jobs/llm_label.py) sit in data[name] with week_start and permno as COLUMNS; the row dated W was
built from news in [W - 7 days, W) only, so it is known at W (canary timing rule ('week_start', 'gt', 0)).
The block is joined on (week_start, permno). No-news rows are exactly 0 (decisions.md "Text-block
scaling and no-news rows"). A news row without a block row is an error: every news firm-week is
embedded, and every one is labelled (unanswered LLM requests carry llm_missing = 1, not a gap).
R3 and R4 (dictionary, tf-idf) are built from documents in Phase 4.
"""
import numpy as np, pandas as pd

WEEKLY = ('emb', 'llm_m', 'llm_u')


def build_block(name, data, panel, spec):
    """Block `name` indexed like panel (same rows, same order): feature columns only."""
    if name not in WEEKLY:
        raise NotImplementedError(f"block '{name}': only the weekly blocks {WEEKLY} exist so far")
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
