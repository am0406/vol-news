"""Phase 1a: link S&P 500 permnos to RavenPack entities and write the code lists for the next pulls.

  python jobs/build_link.py

Reads data/raw/{crsp_sp500_members.csv, crsp_names.csv, rp_entity_map.csv.gz}. Writes
  data/interim/link.parquet           every candidate link: permno, rp_entity_id, link_start, link_end,
                                      method, priority (firm-level)
  data/interim/link_weekly.parquet    the resolved map: week_start, permno, rp_entity_id, method (the
                                      one entity used per member-week; this assigns news to permnos)
  data/interim/permnos.txt            every member permno in the link window (for the CRSP daily pull)
  data/interim/rp_entity_ids.txt      every entity used in some week (for the RavenPack pull)
  results/p1a_match_rates.csv         by year: member firm-weeks, linked share, share by method
  results/private/p1a_spot_check.csv  the ten spot-check firms (firm-level: never committed)
"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn.config import SPEC
from vn.link import build_link, weekly_coverage, match_rates, spot_check, window_members

SPOT = ['AAPL', 'MSFT', 'JPM', 'XOM', 'JNJ', 'WMT', 'BA', 'GE', 'META', 'GOOGL', 'FB', 'GOOG']


def load_raw(raw):
    members = pd.read_csv(os.path.join(raw, 'crsp_sp500_members.csv'), parse_dates=['start', 'ending'])
    names = pd.read_csv(os.path.join(raw, 'crsp_names.csv'), parse_dates=['namedt', 'nameenddt'],
                        dtype={'ncusip': str, 'cusip': str, 'ticker': str})
    rp = pd.read_csv(os.path.join(raw, 'rp_entity_map.csv.gz'), dtype=str)
    print(f'members {members.shape}, names {names.shape}, rp mappings {rp.shape}')
    return members, names, rp


def write_lists(link, cov, members, window, interim):
    os.makedirs(interim, exist_ok=True)
    permnos = sorted(window_members(members, window)['permno'].unique())
    ids = sorted(cov['rp_entity_id'].dropna().unique())
    open(os.path.join(interim, 'permnos.txt'), 'w').write('\n'.join(map(str, permnos)) + '\n')
    open(os.path.join(interim, 'rp_entity_ids.txt'), 'w').write('\n'.join(ids) + '\n')
    link.to_parquet(os.path.join(interim, 'link.parquet'), index=False)
    cov.to_parquet(os.path.join(interim, 'link_weekly.parquet'), index=False)
    print(f'permnos.txt {len(permnos)} codes; rp_entity_ids.txt {len(ids)} codes (used in some week, of '
          f'{link["rp_entity_id"].nunique()} candidates); link.parquet {link.shape}; link_weekly.parquet {cov.shape}')


def main():
    raw, interim = os.path.join(ROOT, 'data', 'raw'), os.path.join(ROOT, 'data', 'interim')
    members, names, rp = load_raw(raw)
    window = SPEC['link_window']
    link, diag = build_link(members, names, rp, window)
    weeks = pd.date_range(SPEC['sample_first'], SPEC['sample_last'], freq='W-MON')
    cov = weekly_coverage(members, link, weeks)
    write_lists(link, cov, members, window, interim)
    rates = match_rates(cov)
    os.makedirs(os.path.join(ROOT, 'results', 'private'), exist_ok=True)
    rates.to_csv(os.path.join(ROOT, 'results', 'p1a_match_rates.csv'), index=False)
    print(rates.round(4).to_string(index=False))
    spot = spot_check(link, names, members, cov, SPOT)
    spot.to_csv(os.path.join(ROOT, 'results', 'private', 'p1a_spot_check.csv'), index=False)
    print(spot.drop(columns='permno').round(3).to_string(index=False))
    return diag


if __name__ == '__main__':
    main()
