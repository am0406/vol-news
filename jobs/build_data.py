"""Phase 1b: raw WRDS / FRED files -> data/clean/*.parquet (the data dict's clean frames).

  python jobs/build_data.py

  prices.parquet   permno, permco, date, ret, prc, shrout, vol   (CRSP daily; vol pulled for a possible
                   turnover feature, decided at the freeze; not used yet)
  vix.parquet      date, vix                                    (FRED VIXCLS; "." -> missing)
  earn.parquet     permno, date, anntims, source, pends         (IBES announcement date via the IBES-CRSP
                   link, best score, date inside the link range; Compustat rdq via CCM for permno-quarters
                   IBES does not cover. date = raw announcement date; anntims stored, not used yet)
  members.parquet  permno, start, ending                        (static)
  info.parquet     CRSP names history                           (static)
  news.parquet     permno, ts (New York time) and RavenPack fields, relevance >= 75 (rp_YYYY.csv.gz plus
                   any rp_extra_<k>.csv.gz). timestamp_utc is
                   localized as UTC, then converted to New York time; each row's document week W
                   (vn.docs.doc_week) and rp_entity_id are joined to data/interim/link_weekly.parquet,
                   which gives the permno whose entity that week is this one. News outside member-weeks
                   drops. Written year by year (pyarrow) so the ~11M rows never sit in memory at once.
  data/interim/aliases.csv  vn.masking.make_aliases on info + news (static frame for the canary)
Logs to results/logs/build_data.log.
"""
import logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn.config import SPEC
from vn.docs import doc_week
from vn.masking import make_aliases

LOG = logging.getLogger('build_data')
RAW = os.path.join(ROOT, 'data', 'raw')
CLEAN = os.path.join(ROOT, 'data', 'clean')
INTERIM = os.path.join(ROOT, 'data', 'interim')
NY = 'America/New_York'
NEWS_COLS = ['permno', 'ts', 'rp_story_id', 'rp_entity_id', 'entity_type', 'entity_name', 'relevance',
             'event_relevance', 'event_similarity_key', 'event_similarity_days', 'event_sentiment_score',
             'headline', 'topic', 'group', 'type', 'category', 'news_type', 'source_name',
             'rp_story_event_index', 'rp_story_event_count']


def save(df, name):
    df.to_parquet(os.path.join(CLEAN, name), index=False)
    LOG.info(f'{name}: {df.shape}')


def clean_prices():
    p = pd.read_csv(os.path.join(RAW, 'crsp_daily.csv.gz'), parse_dates=['date'], low_memory=False)
    for c in ['ret', 'prc', 'shrout', 'vol']:                    # CRSP letter codes -> missing
        p[c] = pd.to_numeric(p[c], errors='coerce')
    return p[['permno', 'permco', 'date', 'ret', 'prc', 'shrout', 'vol']].sort_values(['permno', 'date'])


def clean_static():
    m = pd.read_csv(os.path.join(RAW, 'crsp_sp500_members.csv'), parse_dates=['start', 'ending'])
    i = pd.read_csv(os.path.join(RAW, 'crsp_names.csv'), parse_dates=['namedt', 'nameenddt'],
                    dtype={'ncusip': str, 'cusip': str, 'ticker': str})
    return m[['permno', 'start', 'ending']], i[['permno', 'permco', 'namedt', 'nameenddt', 'ncusip', 'ticker',
                                                  'comnam', 'shrcd', 'exchcd', 'siccd']]


def clean_vix():
    v = pd.read_csv(os.path.join(RAW, 'vix_fred.csv'))
    date_col = 'observation_date' if 'observation_date' in v.columns else 'DATE'
    return pd.DataFrame({'date': pd.to_datetime(v[date_col]), 'vix': pd.to_numeric(v['VIXCLS'], errors='coerce')})


def ibes_dates(permnos):
    """IBES quarterly EPS announcement dates -> permno through the IBES-CRSP link (best score, date in range)."""
    a = pd.read_csv(os.path.join(RAW, 'ibes_actuals.csv'), parse_dates=['anndats', 'pends'])
    k = pd.read_csv(os.path.join(RAW, 'ibes_crsp_link.csv'), parse_dates=['sdate', 'edate'])
    j = a.merge(k, on='ticker')
    j = j[(j['sdate'] <= j['anndats']) & (j['anndats'] <= j['edate']) & j['permno'].isin(permnos)]
    j = j.sort_values('score').drop_duplicates(['permno', 'anndats', 'pends'])
    return pd.DataFrame({'permno': j['permno'].astype(int), 'date': j['anndats'], 'anntims': j['anntims'],
                         'source': 'ibes', 'pends': j['pends']})


def compustat_dates(permnos):
    """Compustat rdq -> permno through CCM (LU/LC links, primary P/C, date inside the link range)."""
    c = pd.read_csv(os.path.join(RAW, 'comp_rdq.csv'), parse_dates=['datadate', 'rdq']).dropna(subset=['rdq'])
    k = pd.read_csv(os.path.join(RAW, 'ccm_link.csv'), parse_dates=['linkdt', 'linkenddt'])
    k = k[k['linktype'].isin(['LU', 'LC']) & k['linkprim'].isin(['P', 'C'])]
    j = c.merge(k, on='gvkey')
    j = j[(j['linkdt'] <= j['rdq']) & ((j['rdq'] <= j['linkenddt']) | j['linkenddt'].isna()) & j['lpermno'].isin(permnos)]
    return pd.DataFrame({'permno': j['lpermno'].astype(int), 'date': j['rdq'], 'anntims': np.nan,
                         'source': 'compustat', 'pends': j['datadate']}).drop_duplicates(['permno', 'date'])


def clean_earn(permnos):
    """IBES dates, plus Compustat for (permno, period-end month) that IBES lacks."""
    ib, cs = ibes_dates(permnos), compustat_dates(permnos)
    key = lambda d: d['permno'].astype(int).astype(str) + '_' + d['pends'].dt.strftime('%Y%m')   # int: '10107', not '10107.0'
    cs = cs[~key(cs).isin(set(key(ib)))]
    e = pd.concat([ib, cs], ignore_index=True).sort_values(['permno', 'date'])
    LOG.info(f'earn: {len(ib):,} IBES + {len(cs):,} Compustat-only announcements')
    return e


def news_year(yr, lw):
    """One year of RavenPack rows -> news rows with permno and New York timestamps."""
    dtypes = {'rp_story_id': str, 'rp_entity_id': str, 'event_similarity_key': str, 'provider_story_id': str}
    r = pd.read_csv(os.path.join(RAW, f'rp_{yr}.csv.gz'), low_memory=False, dtype=dtypes)
    for f in sorted(f for f in os.listdir(RAW) if f.startswith('rp_extra_')):    # entities pulled later
        x = pd.read_csv(os.path.join(RAW, f), low_memory=False, dtype=dtypes)
        r = pd.concat([r, x[pd.to_datetime(x['timestamp_utc']).dt.year == yr]], ignore_index=True)
    ts = pd.to_datetime(r['timestamp_utc']).dt.tz_localize('UTC').dt.tz_convert(NY)
    r = r.assign(ts=ts, week_start=doc_week(ts))
    j = r.merge(lw, on=['week_start', 'rp_entity_id'])                # entity used by that permno that week
    LOG.info(f'news {yr}: {len(r):,} RavenPack rows -> {len(j):,} rows on member-weeks')
    return j[NEWS_COLS]


def clean_news(years):
    """Append each year's news rows to news.parquet without holding every year in memory."""
    lw = pd.read_parquet(os.path.join(INTERIM, 'link_weekly.parquet')).dropna(subset=['rp_entity_id'])
    lw = lw[['week_start', 'rp_entity_id', 'permno']]
    writer, out = None, os.path.join(CLEAN, 'news.parquet')
    for yr in years:
        t = pa.Table.from_pandas(news_year(yr, lw), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out + '.tmp', t.schema)
        writer.write_table(t.cast(writer.schema))
    writer.close()
    os.replace(out + '.tmp', out)


def main():
    os.makedirs(CLEAN, exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'build_data.log')), logging.StreamHandler()])
    members, info = clean_static()
    save(members, 'members.parquet'), save(info, 'info.parquet')
    save(clean_vix(), 'vix.parquet')
    prices = clean_prices()
    save(prices, 'prices.parquet')
    LOG.info(f'CRSP daily last date: {prices["date"].max().date()}')
    save(clean_earn(set(prices['permno'])), 'earn.parquet')
    w = SPEC['pull']['news']
    clean_news(range(int(w[0][:4]), int(w[1][:4]) + 1))
    news = pd.read_parquet(os.path.join(CLEAN, 'news.parquet'), columns=['permno', 'entity_name', 'ts'])
    aliases = make_aliases(info, news, SPEC)
    aliases.to_csv(os.path.join(INTERIM, 'aliases.csv'), index=False)
    LOG.info(f'aliases.csv: {aliases.shape}; rules {aliases["rule"].value_counts().to_dict()}')


if __name__ == '__main__':
    main()
