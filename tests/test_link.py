"""Phase 1a link rules on small hand-made frames (no WRDS data).
Run: .venv/bin/python -m pytest tests/test_link.py -v
"""
import pandas as pd

from vn.link import build_link, weekly_coverage, match_rates, name_key

T = pd.Timestamp
WINDOW = ('2009-12-28', '2023-12-31')


def frames():
    """Three member firms:
    1001 'ACME WIDGETS INC': one CUSIP that RavenPack maps to entity OLD until 2016-06-30 and to NEW
         afterwards (re-registered after a merger); a ticker row for a foreign 'Acmeco' with ACM.
    1002 'BETA BANK CORP' renamed 'GAMMA FINANCIAL CORP': RavenPack has no CUSIP before 2015, so the
         ticker BTB (with the old name in RavenPack's NAME history) fills 2010-2014.
    1003 'DELTA ENERGY INC': CUSIP never in RavenPack; the ticker DLT belongs to an unrelated
         'Delmar Pharmacies' in RavenPack, so no link (name check).
    """
    members = pd.DataFrame({'permno': [1001, 1002, 1003], 'start': [T('2005-01-03')] * 3,
                            'ending': [T('2024-12-31')] * 3})
    names = pd.DataFrame({
        'permno': [1001, 1002, 1002, 1003], 'namedt': [T('2001-01-02'), T('2001-01-02'), T('2018-01-02'), T('2001-01-02')],
        'nameenddt': [T('2024-12-31'), T('2018-01-01'), T('2024-12-31'), T('2024-12-31')],
        'ncusip': ['11111110', '22222210', '22222210', '33333310'], 'ticker': ['ACM', 'BTB', 'GMF', 'DLT'],
        'comnam': ['ACME WIDGETS INC', 'BETA BANK CORP', 'GAMMA FINANCIAL CORP', 'DELTA ENERGY INC']})
    rows = [('OLD', 'CUSIP', '111111109', '2000-01-01', '2016-06-30'), ('NEW', 'CUSIP', '111111109', '2016-06-30', None),
            ('OLD', 'NAME', 'Acme Widgets Inc.', '2000-01-01', '2016-06-30'), ('NEW', 'NAME', 'Acme Widgets Inc.', '2016-06-30', None),
            ('FOR', 'TICKER', 'ACM', '2000-01-01', None), ('FOR', 'NAME', 'Acmeco SpA', '2000-01-01', None),
            ('BBK', 'CUSIP', '222222108', '2015-01-01', None), ('BBK', 'TICKER', 'BTB', '2000-01-01', '2018-01-01'),
            ('BBK', 'NAME', 'Beta Bank Corp.', '2000-01-01', '2018-01-01'), ('BBK', 'ENTITY_NAME', 'Gamma Financial Corp.', '2000-01-01', None),
            ('DPH', 'TICKER', 'DLT', '2000-01-01', None), ('DPH', 'ENTITY_NAME', 'Delmar Pharmacies Ltd.', '2000-01-01', None)]
    rp = pd.DataFrame(rows, columns=['rp_entity_id', 'data_type', 'data_value', 'range_start', 'range_end'])
    return members, names, rp


def coverage():
    members, names, rp = frames()
    link, diag = build_link(members, names, rp, WINDOW)
    weeks = pd.date_range('2010-01-04', '2023-12-25', freq='W-MON')
    return link, diag, weekly_coverage(members, link, weeks).set_index(['week_start', 'permno'])


def test_name_key():
    assert name_key('B B & T CORP') == name_key('BB&T Corp.') == 'BBT'
    assert name_key('ONEOK INC NEW') == name_key('ONEOK Inc. (Old)') == 'ONEOK'
    assert name_key('ACME WIDGETS INC') != name_key('Acmeco SpA')


def test_one_cusip_two_entities_over_time():
    _, _, cov = coverage()
    assert cov.loc[(T('2014-03-03'), 1001), 'rp_entity_id'] == 'OLD'
    assert cov.loc[(T('2020-03-02'), 1001), 'rp_entity_id'] == 'NEW'
    assert (cov.xs(1001, level='permno')['method'] == 'cusip').all()       # the foreign ACM never wins


def test_ticker_fills_uncovered_weeks_only_when_names_agree():
    link, diag, cov = coverage()
    beta = cov.xs(1002, level='permno')
    assert (beta.loc[:'2014-12-29', 'method'] == 'ticker').all() and (beta.loc[:'2014-12-29', 'rp_entity_id'] == 'BBK').all()
    assert (beta.loc['2015-01-05':, 'method'] == 'cusip').all()           # CUSIP takes over in 2015
    assert cov.xs(1003, level='permno')['method'].isna().all()            # Delmar Pharmacies rejected
    assert 'DPH' not in set(link['rp_entity_id']) and 'FOR' not in set(link['rp_entity_id'])
    assert diag['ticker_links_rejected_by_name'] == 2 and diag['records_without_link'] == 1


def test_match_rates():
    _, _, cov = coverage()
    r = match_rates(cov.reset_index()).set_index('year')
    assert abs(r.loc[2012, 'linked_share'] - 2 / 3) < 1e-12 and r.loc[2012, 'ticker_share'] > 0
    assert abs(r.loc[2020, 'cusip_share'] - 2 / 3) < 1e-12 and r.loc[2020, 'ticker_share'] == 0
