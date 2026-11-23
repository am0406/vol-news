"""Link S&P 500 permnos to RavenPack rp_entity_ids (Phase 1a).

Inputs (data/raw, see jobs/pull_wrds.py):
  members  crsp.dsp500list: permno, start, ending
  names    crsp.stocknames: permno, namedt, nameenddt, ncusip (8 characters), ticker, comnam, ...
  rp       ravenpack_common.rpa_entity_mappings (COMP): rp_entity_id, data_type, data_value,
           range_start, range_end (empty range_end = still valid)
Rule: a CRSP name record (permno, ncusip, ticker, namedt-nameenddt) links to an entity when the
entity's CUSIP (first 8 of 9 characters) equals ncusip and the date ranges overlap; a ticker match
with overlapping dates is the fallback (tickers are reused, hence the overlap), accepted only if
the names agree: name_key (parenthetical notes and legal suffixes removed, letters only, first 6)
of the CRSP record's comnam equals that of some RavenPack NAME or ENTITY_NAME of the entity
("B B & T CORP" and "BB&T Corp." -> BBT; "ONEOK Inc. (Old)" -> ONEOK). Without it,
ticker reuse across exchanges links e.g. Progress Energy to a pharmacy chain. Every match is kept
as a link row holding the overlap [link_start, link_end], clipped to the window, so one CUSIP can
map to different entities over time (e.g. a firm re-registered by RavenPack after a merger).
Where several links cover the same day, the one used is chosen at that time: CUSIP before ticker,
then the longer link (priority, days). weekly_coverage applies that rule.
"""
import re
import numpy as np, pandas as pd
from vn.masking import strip_suffixes

OPEN_END = pd.Timestamp.max.normalize()          # an empty range_end means "still valid"


def window_members(members, window):
    """Membership spells with any day inside the window."""
    first, last = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    return members[(members['start'] <= last) & (members['ending'] >= first)]


def name_records(names, permnos, window):
    """CRSP name records of the given permnos that overlap the window."""
    first, last = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    n = names[names['permno'].isin(permnos) & (names['namedt'] <= last) & (names['nameenddt'] >= first)]
    return n.assign(rec=np.arange(len(n)))[['rec', 'permno', 'namedt', 'nameenddt', 'ncusip', 'ticker', 'comnam']]


def identifiers(rp, data_type, key):
    """RavenPack rows of one identifier type: rp_entity_id, key, range_start, range_end."""
    r = rp[rp['data_type'] == data_type]
    value = r['data_value'].str.upper().str.strip()
    out = pd.DataFrame({'rp_entity_id': r['rp_entity_id'], key: value.str[:8] if key == 'cusip8' else value,
                        'range_start': pd.to_datetime(r['range_start']),
                        'range_end': pd.to_datetime(r['range_end']).fillna(OPEN_END)})
    return out.drop_duplicates()


def overlap_join(recs, ids, left_key, right_key, window, method):
    """Name records joined to identifiers on a key, kept only where the date ranges overlap."""
    j = recs.dropna(subset=[left_key]).merge(ids, left_on=left_key, right_on=right_key)
    start = np.maximum(j['namedt'], j['range_start']).clip(lower=pd.Timestamp(window[0]))
    end = np.minimum(j['nameenddt'], j['range_end']).clip(upper=pd.Timestamp(window[1]))
    j = j.assign(link_start=start, link_end=end, method=method)
    return j[j['link_start'] <= j['link_end']]


def name_key(name):
    """Comparable key of a company name: parenthetical notes and legal suffixes removed, letters
    only, upper case, first 6 ('B B & T CORP' -> 'BBT', 'Acme Widgets Inc.' -> 'ACMEWI')."""
    core = strip_suffixes(re.sub(r'\(.*?\)', ' ', str(name)))
    return ''.join(ch for ch in core.upper() if ch.isalpha())[:6]


def names_agree(cands, rp):
    """Boolean mask: the candidate's CRSP comnam key equals the key of some RavenPack name of
    its entity (NAME or ENTITY_NAME rows, any date: a renamed firm keeps its entity)."""
    n = rp[rp['data_type'].isin(['NAME', 'ENTITY_NAME'])]
    keys = set(zip(n['rp_entity_id'], n['data_value'].map(name_key)))
    return pd.Series([(e, name_key(c)) in keys for e, c in zip(cands['rp_entity_id'], cands['comnam'])],
                     index=cands.index)


def overlapping_pairs(link, same):
    """Pairs of link rows that overlap in time by more than a week and share column `same`
    (permno: one firm, two entities at once; rp_entity_id: one entity, two permnos at once)."""
    other = 'rp_entity_id' if same == 'permno' else 'permno'
    j = link.merge(link, on=same)
    j = j[j[f'{other}_x'] < j[f'{other}_y']]
    days = (np.minimum(j['link_end_x'], j['link_end_y']) - np.maximum(j['link_start_x'], j['link_start_y'])).dt.days
    return j[days > 7]


def build_link(members, names, rp, window):
    """Link table (permno, rp_entity_id, link_start, link_end, method, priority) and diagnostics."""
    spells = window_members(members, window)
    recs = name_records(names, spells['permno'].unique(), window)
    recs = recs.assign(ticker=recs['ticker'].str.upper().str.strip())
    by_cusip = overlap_join(recs, identifiers(rp, 'CUSIP', 'cusip8'), 'ncusip', 'cusip8', window, 'cusip')
    by_ticker = overlap_join(recs, identifiers(rp, 'TICKER', 'tic'), 'ticker', 'tic', window, 'ticker')
    agree = names_agree(by_ticker, rp)
    rejected, by_ticker = int((~agree).sum()), by_ticker[agree]
    link = pd.concat([by_cusip, by_ticker], ignore_index=True)[
        ['permno', 'rp_entity_id', 'link_start', 'link_end', 'method']].drop_duplicates()
    link = link.assign(priority=(link['method'] == 'ticker').astype(int)).sort_values(
        ['permno', 'link_start', 'priority']).reset_index(drop=True)
    two_entities = overlapping_pairs(link[link['method'] == 'cusip'], 'permno')
    two_permnos = overlapping_pairs(link[link['method'] == 'cusip'], 'rp_entity_id')
    diag = {'member_permnos': spells['permno'].nunique(), 'name_records': len(recs),
            'records_with_cusip_link': int(by_cusip['rec'].nunique()),
            'records_with_ticker_link': int(by_ticker['rec'].nunique()), 'ticker_links_rejected_by_name': rejected,
            'records_without_link': int((~recs['rec'].isin(pd.concat([by_cusip['rec'], by_ticker['rec']]))).sum()),
            'permnos_with_two_cusip_entities_at_once': int(two_entities['permno'].nunique()),
            'entities_with_two_permnos_at_once': int(two_permnos['rp_entity_id'].nunique())}
    print(f'link: {len(link):,} rows, {link["permno"].nunique()} permnos, {link["rp_entity_id"].nunique()} entities; {diag}')
    return link, diag


def weekly_coverage(members, link, weeks):
    """For each Monday W and S&P 500 member on W: the one entity used that week (CUSIP link before
    ticker link, then the longer link) and its method; NaN when no link covers W. This weekly map,
    not the raw link rows, is what assigns news to permnos."""
    m = pd.DataFrame({'week_start': weeks}).merge(members, how='cross')
    m = m[(m['start'] <= m['week_start']) & (m['week_start'] <= m['ending'])][['week_start', 'permno']]
    j = m.merge(link, on='permno', how='left')
    covered = (j['link_start'] <= j['week_start']) & (j['week_start'] <= j['link_end'])
    j = j.assign(method=j['method'].where(covered), rp_entity_id=j['rp_entity_id'].where(covered),
                 priority=j['priority'].where(covered),               # only covering links compete
                 days=(j['link_end'] - j['link_start']).dt.days.where(covered))
    j = j.sort_values(['priority', 'days'], ascending=[True, False], na_position='last')
    j = j.drop_duplicates(['week_start', 'permno'])           # CUSIP first, then the longer link
    return j[['week_start', 'permno', 'rp_entity_id', 'method']].sort_values(['week_start', 'permno'])


def match_rates(cov):
    """By calendar year: member firm-weeks, linked share, and shares by method (aggregates only)."""
    g = cov.assign(year=cov['week_start'].dt.year).groupby('year')
    out = pd.DataFrame({'member_firm_weeks': g.size(), 'linked_share': g['method'].apply(lambda s: s.notna().mean()),
                        'cusip_share': g['method'].apply(lambda s: (s == 'cusip').mean()),
                        'ticker_share': g['method'].apply(lambda s: (s == 'ticker').mean())})
    return out.reset_index()


def spot_check(link, names, members, cov, tickers):
    """For each ticker: its permnos (any CRSP name record with that ticker), linked or not, method,
    and the share of member weeks covered. Firm-level: goes to results/private/ only."""
    rows = []
    for tic in tickers:
        for p in sorted(names.loc[names['ticker'] == tic, 'permno'].unique()):
            c = cov[cov['permno'] == p]
            if c.empty:
                continue
            l = link[link['permno'] == p]
            rows.append({'ticker': tic, 'permno': p, 'member_weeks': len(c),
                         'covered_share': c['method'].notna().mean(),
                         'methods_used': ','.join(sorted(c['method'].dropna().unique())),
                         'entities_used': c['rp_entity_id'].nunique(), 'candidate_entities': l['rp_entity_id'].nunique()})
    return pd.DataFrame(rows)
