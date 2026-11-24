"""Weekly news documents (decisions.md: "Week and timing", "News filters", "Masking").

The document for week W (a Monday) holds the firm's headlines with timestamps in [W - 7 days, W),
New York time, i.e. everything published before Monday 00:00. A headline at exactly Monday 00:00:00
belongs to the NEXT week's document.
Steps: Section B filters (relevance, company, novelty R1) -> week assignment -> exact duplicate headlines dropped within a firm-week
(earliest kept) -> masking: the focal firm's names and tickers (static alias table data['aliases'])
and years and dates (decisions.md "Years and dates in documents").
Columns: headline (original), headline_masked (firm + years/dates masked: what every text block and
R7 sees), headline_u (years/dates masked, names shown: R7u), n_year and n_date (replacements made).
build_docs returns one row per headline (long format), so later steps can select by relevance and
time (the LLM's 40-headline cap) or average per firm-week (embeddings, counts).
"""
import zlib
import numpy as np, pandas as pd
from collections import Counter
from vn.masking import mask_headlines, mask_dates

NY = 'America/New_York'


def doc_week(ts):
    """Week a headline is used for: the first Monday 00:00 New York time strictly after ts.
    Works on local wall-clock dates (tz removed after conversion), so DST changes cannot shift it."""
    day = ts.dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    return day + pd.to_timedelta(7 - day.dt.weekday, unit='D')


def filter_news(news, filters):
    """Company entities with relevance >= the threshold, and novelty rule R1 ("News filters"): drop rows
    whose event_similarity_days is below the threshold (a similar event for the entity less than a day
    earlier); rows with no detected event (missing event_similarity_days) are kept."""
    keep = news['relevance'] >= filters['min_relevance']
    novelty = filters.get('novelty')
    if novelty:
        keep &= ~(news['event_similarity_days'] < novelty['drop_esd_below_days'])   # missing -> kept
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
    u, n_year, n_date = date_mask_columns(deduped['headline'])
    docs = deduped.assign(headline_masked=[mask_dates(h) for h in masked], headline_u=u,
                          n_year=n_year, n_date=n_date)[
        ['week_start', 'permno', 'ts', 'relevance', 'headline', 'headline_masked', 'headline_u',
         'n_year', 'n_date']]
    counts.update(year=sum(n_year), date=sum(n_date))
    print(f'news rows {len(news):,}; after filters (sample weeks) {len(kept):,}; after dropping exact '
          f'duplicates {len(deduped):,}; {docs.groupby(["week_start", "permno"]).ngroups:,} firm-weeks')
    print('masking rule firings: ' + ', '.join(f'{k} {v:,}' for k, v in sorted(counts.items())))
    return docs.reset_index(drop=True), dict(counts)


def date_mask_columns(headlines):
    """mask_dates over each headline: masked texts and the number of years and dates replaced."""
    out, n_year, n_date = [], [], []
    for h in headlines:
        c = Counter()
        out.append(mask_dates(h, c))
        n_year.append(c['year'])
        n_date.append(c['date'])
    return out, n_year, n_date


def date_mask_report(docs):
    """By calendar year of week_start: headlines, and the share with a year or a date masked."""
    g = docs.assign(with_year=docs['n_year'] > 0, with_date=docs['n_date'] > 0).groupby(
        docs['week_start'].dt.year.rename('year'))
    return pd.DataFrame({'headlines': g.size(), 'share_with_year': g['with_year'].mean(),
                         'share_with_date': g['with_date'].mean()})


def news_counts(docs):
    """Headlines per firm-week after filters and deduplication, indexed (week_start, permno)."""
    return docs.groupby(['week_start', 'permno']).size().rename('n_news')


def doc_features(docs, column='headline_masked'):
    """Numeric summaries of each firm-week document, for the look-ahead canary: headline count,
    mean relevance, mean text length, and a CRC32 hash of the text (any change shows). column:
    headline_masked (every text block, R7) or headline_u (R7u)."""
    d = docs.assign(length=docs[column].str.len())
    g = d.groupby(['week_start', 'permno'])
    out = g.agg(n_headlines=(column, 'size'), mean_relevance=('relevance', 'mean'),
                mean_length=('length', 'mean'))
    out['text_hash'] = g[column].agg(lambda s: zlib.crc32('\n'.join(s).encode())).astype(float)
    return out.astype(np.float64)
