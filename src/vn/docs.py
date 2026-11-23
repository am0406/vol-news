"""Weekly news documents (decisions.md: "Week and timing", "News filters", "Masking").

The document for week W (a Monday) holds the firm's headlines with timestamps in [W - 7 days, W),
New York time, i.e. everything published before Monday 00:00. A headline at exactly Monday 00:00:00
belongs to the NEXT week's document.
Steps: Section B filters -> week assignment -> exact duplicate headlines dropped within a firm-week
(earliest kept) -> masking with the static alias table data['aliases'].
build_docs returns one row per headline (long format), so later steps can select by relevance and
time (the LLM's 40-headline cap) or average per firm-week (embeddings, counts).
"""
import zlib
import numpy as np, pandas as pd
from vn.masking import mask_headlines

NY = 'America/New_York'


def doc_week(ts):
    """Week a headline is used for: the first Monday 00:00 New York time strictly after ts.
    Works on local wall-clock dates (tz removed after conversion), so DST changes cannot shift it."""
    day = ts.dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    return day + pd.to_timedelta(7 - day.dt.weekday, unit='D')


def filter_news(news, filters):
    """Company entities with relevance >= the threshold. The novelty rule is chosen in Phase 1b."""
    if filters.get('novelty') is not None:
        raise NotImplementedError('the novelty rule is proposed in Phase 1b and then added here')
    keep = news['relevance'] >= filters['min_relevance']
    if filters.get('entity_type') and 'entity_type' in news.columns:
        keep &= news['entity_type'] == filters['entity_type']
    return news[keep]


def build_docs(data, spec):
    """Long table of the headlines used for each firm-week: week_start, permno, ts, relevance,
    headline (original), headline_masked. Also prints the rows removed at each step."""
    news = data['news']
    kept = filter_news(news, spec['news_filters'])
    kept = kept.assign(week_start=doc_week(kept['ts']))
    weeks = (kept['week_start'] >= pd.Timestamp(spec['sample_first'])) & \
            (kept['week_start'] <= pd.Timestamp(spec['sample_last']))
    kept = kept[weeks].sort_values(['permno', 'week_start', 'ts'], kind='stable')
    deduped = kept.drop_duplicates(['permno', 'week_start', 'headline'], keep='first')
    masked, counts = mask_headlines(deduped, data['aliases'])
    docs = deduped.assign(headline_masked=masked)[
        ['week_start', 'permno', 'ts', 'relevance', 'headline', 'headline_masked']]
    print(f'news rows {len(news):,}; after filters (sample weeks) {len(kept):,}; after dropping exact '
          f'duplicates {len(deduped):,}; {docs.groupby(["week_start", "permno"]).ngroups:,} firm-weeks')
    print('alias rule firings: ' + ', '.join(f'{k} {v:,}' for k, v in sorted(counts.items())))
    return docs.reset_index(drop=True), dict(counts)


def news_counts(docs):
    """Headlines per firm-week after filters and deduplication, indexed (week_start, permno)."""
    return docs.groupby(['week_start', 'permno']).size().rename('n_news')


def doc_features(docs):
    """Numeric summaries of each firm-week document, for the look-ahead canary: headline count,
    mean relevance, mean masked length, and a CRC32 hash of the masked text (any change shows)."""
    d = docs.assign(length=docs['headline_masked'].str.len())
    g = d.groupby(['week_start', 'permno'])
    out = g.agg(n_headlines=('headline_masked', 'size'), mean_relevance=('relevance', 'mean'),
                mean_length=('length', 'mean'))
    out['text_hash'] = g['headline_masked'].agg(lambda s: zlib.crc32('\n'.join(s).encode())).astype(float)
    return out.astype(np.float64)
