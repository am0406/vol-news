"""Pull data checklist items 1-3 from WRDS into data/raw/ (notes/data_checklist.md, Route A).

  python jobs/pull_wrds.py            # items 1-3 (Phase 1a); files that already exist are skipped
  python jobs/pull_wrds.py --phase1b  # items 4-8 (needs data/interim/permnos.txt, rp_entity_ids.txt)

  1  crsp.dsp500list                        -> data/raw/crsp_sp500_members.csv
  2  crsp.stocknames                        -> data/raw/crsp_names.csv
  3  ravenpack_common.rpa_entity_mappings   -> data/raw/rp_entity_map.csv.gz  (entity_type COMP)
Legacy CRSP tables are used because they carry ncusip and shrcd (the _v2 tables do not); they run
through 2024, past the 2023 sample end. Every table is checked with describe_table first, and the
job stops if an expected column is missing. Item 3 is pulled in chunks (data_type x first character
of rp_entity_id) into data/raw/_parts_rp_map/, so an interrupted pull resumes.
Phase 1b (windows in config PULL):
  4  crsp.dsf (permno, permco, date, ret, prc, shrout, vol) for permnos.txt -> crsp_daily.csv.gz (yearly parts)
  5  ravenpack_dj.rpa_djpr_equities_YYYY for rp_entity_ids.txt, relevance >= 75 -> rp_YYYY.csv.gz
     (monthly parts; timestamp_utc from the news window start to its end, UTC)
  6  ibes.act_epsus: EPS, quarterly, US firms -> ibes_actuals.csv
  7  wrdsapps_link_crsp_ibes.ibcrsphist -> ibes_crsp_link.csv
     fallback: comp.fundq rdq (INDL/STD/D/C) -> comp_rdq.csv; crsp.ccmxpf_lnkhist -> ccm_link.csv
  8  FRED VIXCLS (public CSV, no account) -> vix_fred.csv
  python jobs/pull_wrds.py --extra-entities: RavenPack rows (same columns, filter and window) for the
     entities in rp_entity_ids.txt that are not yet in rp_entity_ids_pulled.txt -> rp_extra_<k>.csv.gz,
     then records them as pulled (used when the link map is rebuilt and needs a few more entities)
Credentials: WRDS_USERNAME from .env (python-dotenv); the password from the WRDS driver's own
~/.pgpass lookup. The job checks that ~/.pgpass exists (it never reads it) and exits instead of
letting the driver prompt. Logs go to results/logs/pull_wrds.log.
"""
import io, logging, os, ssl, sys, urllib.request, warnings
import certifi
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
import wrds
from dotenv import load_dotenv
from vn.config import SPEC

LOG = logging.getLogger('pull_wrds')
RAW = os.path.join(ROOT, 'data', 'raw')
SMALL = {   # file -> (library, table, columns)
    'crsp_sp500_members.csv': ('crsp', 'dsp500list', ['permno', 'start', 'ending']),
    'crsp_names.csv': ('crsp', 'stocknames', ['permno', 'permco', 'namedt', 'nameenddt', 'ncusip',
                                              'ticker', 'comnam', 'shrcd', 'exchcd', 'siccd', 'shrcls', 'cusip']),
}
RP_MAP = ('ravenpack_common', 'rpa_entity_mappings',
          ['rp_entity_id', 'entity_type', 'data_type', 'data_value', 'range_start', 'range_end'])
RP_FILE = 'rp_entity_map.csv.gz'


def connect():
    """WRDS connection without any password prompt."""
    load_dotenv(os.path.join(ROOT, '.env'))
    user = os.environ.get('WRDS_USERNAME')
    if not user:
        sys.exit('WRDS_USERNAME is missing from .env')
    if not os.path.exists(os.path.expanduser('~/.pgpass')):
        sys.exit('~/.pgpass is missing: create it first (the job never prompts for a password)')
    return wrds.Connection(wrds_username=user)


def check_columns(db, lib, table, cols):
    """Stop if the table lacks an expected column (never guess names)."""
    have = set(db.describe_table(lib, table)['name'])
    missing = [c for c in cols if c not in have]
    if missing:
        sys.exit(f'{lib}.{table} has no column(s) {missing}; it has {sorted(have)}')


def write_atomic(df, path):
    df.to_csv(path + '.tmp', index=False, compression='gzip' if path.endswith('.gz') else None)
    os.replace(path + '.tmp', path)


def pull_small(db, name, lib, table, cols):
    path = os.path.join(RAW, name)
    if os.path.exists(path):
        LOG.info(f'{name}: exists, skipped')
        return
    check_columns(db, lib, table, cols)
    df = db.raw_sql(f'select {", ".join(cols)} from {lib}.{table}')
    write_atomic(df, path)
    LOG.info(f'{name}: {df.shape} from {lib}.{table}')


def pull_rp_map(db):
    """Item 3 in chunks: one part file per (data_type, first character of rp_entity_id)."""
    lib, table, cols = RP_MAP
    path, parts = os.path.join(RAW, RP_FILE), os.path.join(RAW, '_parts_rp_map')
    if os.path.exists(path):
        LOG.info(f'{RP_FILE}: exists, skipped')
        return
    check_columns(db, lib, table, cols)
    types = db.raw_sql(f"select data_type, count(*) as n from {lib}.{table} where entity_type = 'COMP' "
                       f"group by data_type order by n desc")
    LOG.info('COMP identifier types: ' + ', '.join(f'{t} {n:,}' for t, n in types.itertuples(index=False)))
    firsts = db.raw_sql(f"select distinct substr(rp_entity_id, 1, 1) as c from {lib}.{table} "
                        f"where entity_type = 'COMP'")['c'].tolist()
    os.makedirs(parts, exist_ok=True)
    for dtype in types['data_type']:
        for c in sorted(firsts):
            part = os.path.join(parts, f'{dtype}_{c}.csv.gz')
            if os.path.exists(part):
                continue
            df = db.raw_sql(f"select {', '.join(cols)} from {lib}.{table} where entity_type = 'COMP' "
                            f"and data_type = %(t)s and substr(rp_entity_id, 1, 1) = %(c)s",
                            params={'t': dtype, 'c': c})
            write_atomic(df, part)
        LOG.info(f'{RP_FILE}: data_type {dtype} done')
    full = pd.concat([pd.read_csv(os.path.join(parts, f)) for f in sorted(os.listdir(parts))
                      if f.endswith('.csv.gz')], ignore_index=True)
    if len(full) != int(types['n'].sum()):
        sys.exit(f'{RP_FILE}: {len(full):,} rows pulled but {int(types["n"].sum()):,} expected')
    write_atomic(full, path)
    LOG.info(f'{RP_FILE}: {full.shape} from {lib}.{table}; parts kept in {parts}')


RP_COLS = ['timestamp_utc', 'rp_story_id', 'rp_entity_id', 'entity_type', 'entity_name', 'relevance',
           'event_relevance', 'event_similarity_key', 'event_similarity_days', 'event_sentiment_score',
           'headline', 'topic', 'group', 'type', 'category', 'news_type', 'source_name', 'rp_source_id',
           'provider_story_id', 'rp_story_event_index', 'rp_story_event_count']
EARN_TABLES = {   # file -> (library, table, columns, where)
    'ibes_actuals.csv': ('ibes', 'act_epsus', ['ticker', 'cusip', 'oftic', 'cname', 'pends', 'pdicity', 'anndats',
                                               'anntims', 'measure', 'usfirm'],
                         "measure = 'EPS' and pdicity = 'QTR' and usfirm = 1 and anndats between %(a)s and %(b)s"),
    'ibes_crsp_link.csv': ('wrdsapps_link_crsp_ibes', 'ibcrsphist', ['ticker', 'permno', 'ncusip', 'sdate', 'edate', 'score'], None),
    'comp_rdq.csv': ('comp', 'fundq', ['gvkey', 'datadate', 'fyearq', 'fqtr', 'rdq'],
                     "indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C' and rdq between %(a)s and %(b)s"),
    'ccm_link.csv': ('crsp', 'ccmxpf_lnkhist', ['gvkey', 'linkprim', 'liid', 'linktype', 'lpermno', 'lpermco',
                                                 'linkdt', 'linkenddt'], None),
}
FRED_VIX = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd={a}&coed={b}'


def read_codes(name):
    return open(os.path.join(ROOT, 'data', 'interim', name)).read().split()


def combine_parts(parts, path, expected=None):
    full = pd.concat([pd.read_csv(os.path.join(parts, f), low_memory=False) for f in sorted(os.listdir(parts))
                      if f.endswith('.csv.gz')], ignore_index=True)
    if expected is not None and len(full) != expected:
        sys.exit(f'{os.path.basename(path)}: {len(full):,} rows combined but {expected:,} pulled')
    write_atomic(full, path)
    return full


def pull_crsp_daily(db, window):
    """Item 4 in yearly parts."""
    path, parts = os.path.join(RAW, 'crsp_daily.csv.gz'), os.path.join(RAW, '_parts_crsp_daily')
    if os.path.exists(path):
        LOG.info('crsp_daily.csv.gz: exists, skipped')
        return
    cols = ['permno', 'permco', 'date', 'ret', 'prc', 'shrout', 'vol']
    check_columns(db, 'crsp', 'dsf', cols)
    plist, n = ','.join(read_codes('permnos.txt')), 0
    os.makedirs(parts, exist_ok=True)
    for yr in range(int(window[0][:4]), int(window[1][:4]) + 1):
        part = os.path.join(parts, f'{yr}.csv.gz')
        if not os.path.exists(part):
            df = db.raw_sql(f"select {', '.join(cols)} from crsp.dsf where permno in ({plist}) and date between "
                            f"%(a)s and %(b)s", params={'a': max(window[0], f'{yr}-01-01'), 'b': min(window[1], f'{yr}-12-31')})
            write_atomic(df, part)
        n += len(pd.read_csv(part, usecols=['permno']))
    full = combine_parts(parts, path, n)
    LOG.info(f'crsp_daily.csv.gz: {full.shape}; last date {full["date"].max()}')


def pull_ravenpack(db, window, min_rel):
    """Item 5: one file per year, built from monthly parts (timestamp_utc in the window, UTC)."""
    ids = ','.join(f"'{i}'" for i in read_codes('rp_entity_ids.txt'))
    for yr in range(int(window[0][:4]), int(window[1][:4]) + 1):
        path, parts = os.path.join(RAW, f'rp_{yr}.csv.gz'), os.path.join(RAW, f'_parts_rp_{yr}')
        if os.path.exists(path):
            LOG.info(f'rp_{yr}.csv.gz: exists, skipped')
            continue
        table = f'rpa_djpr_equities_{yr}'
        check_columns(db, 'ravenpack_dj', table, RP_COLS)
        os.makedirs(parts, exist_ok=True)
        for mo in range(1, 13):
            part = os.path.join(parts, f'{mo:02d}.csv.gz')
            lo = max(pd.Timestamp(window[0]), pd.Timestamp(year=yr, month=mo, day=1))
            hi = min(pd.Timestamp(window[1]) + pd.Timedelta(days=1), pd.Timestamp(year=yr, month=mo, day=1) + pd.offsets.MonthBegin(1))
            if os.path.exists(part) or lo >= hi:
                continue
            cols = ', '.join(f'"{c}"' if c == 'group' else c for c in RP_COLS)
            df = db.raw_sql(f"select {cols} from ravenpack_dj.{table} where rp_entity_id in ({ids}) and relevance >= "
                            f"%(r)s and timestamp_utc >= %(lo)s and timestamp_utc < %(hi)s",
                            params={'r': min_rel, 'lo': lo, 'hi': hi})
            write_atomic(df, part)
        full = combine_parts(parts, path)
        LOG.info(f'rp_{yr}.csv.gz: {full.shape}; timestamps {full["timestamp_utc"].min()} .. {full["timestamp_utc"].max()}')


def pull_earnings(db, window):
    """Items 6-7 and the Compustat fallback (small: one query each)."""
    for name, (lib, table, cols, where) in EARN_TABLES.items():
        path = os.path.join(RAW, name)
        if os.path.exists(path):
            LOG.info(f'{name}: exists, skipped')
            continue
        check_columns(db, lib, table, cols)
        sql = f"select {', '.join(cols)} from {lib}.{table}" + (f' where {where}' if where else '')
        df = db.raw_sql(sql, params={'a': window[0], 'b': window[1]} if where else None)
        write_atomic(df, path)
        LOG.info(f'{name}: {df.shape} from {lib}.{table}')


def pull_ravenpack_extra(db, window, min_rel):
    """RavenPack rows for entities needed by the current link map but not pulled before."""
    pulled_path = os.path.join(ROOT, 'data', 'interim', 'rp_entity_ids_pulled.txt')
    pulled = set(open(pulled_path).read().split())
    extra = sorted(set(read_codes('rp_entity_ids.txt')) - pulled)
    if not extra:
        LOG.info('extra entities: none')
        return
    ids, parts = ','.join(f"'{i}'" for i in extra), []
    cols = ', '.join(f'"{c}"' if c == 'group' else c for c in RP_COLS)
    for yr in range(int(window[0][:4]), int(window[1][:4]) + 1):
        check_columns(db, 'ravenpack_dj', f'rpa_djpr_equities_{yr}', RP_COLS)
        parts.append(db.raw_sql(f"select {cols} from ravenpack_dj.rpa_djpr_equities_{yr} where rp_entity_id in ({ids}) "
                                f"and relevance >= %(r)s and timestamp_utc >= %(lo)s and timestamp_utc < %(hi)s",
                                params={'r': min_rel, 'lo': pd.Timestamp(window[0]),
                                        'hi': pd.Timestamp(window[1]) + pd.Timedelta(days=1)}))
    k = len([f for f in os.listdir(RAW) if f.startswith('rp_extra_')]) + 1
    df = pd.concat(parts, ignore_index=True)
    write_atomic(df, os.path.join(RAW, f'rp_extra_{k}.csv.gz'))
    open(pulled_path, 'a').write('\n'.join(extra) + '\n')
    LOG.info(f'rp_extra_{k}.csv.gz: {df.shape} for {len(extra)} entities; recorded as pulled')


def pull_vix(window):
    """Item 8: FRED VIXCLS (public, no credentials)."""
    path = os.path.join(RAW, 'vix_fred.csv')
    if os.path.exists(path):
        LOG.info('vix_fred.csv: exists, skipped')
        return
    ctx = ssl.create_default_context(cafile=certifi.where())     # python.org builds lack system certs
    raw = urllib.request.urlopen(FRED_VIX.format(a=window[0], b=window[1]), context=ctx, timeout=120).read()
    df = pd.read_csv(io.BytesIO(raw))
    write_atomic(df, path)
    LOG.info(f'vix_fred.csv: {df.shape}; columns {list(df.columns)}')


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'pull_wrds.log')), logging.StreamHandler()])
    db = connect()
    if '--extra-entities' in sys.argv:
        pull_ravenpack_extra(db, SPEC['pull']['news'], SPEC['pull']['news_min_relevance'])
    elif '--phase1b' in sys.argv:
        w = SPEC['pull']
        pull_earnings(db, w['earn'])
        pull_crsp_daily(db, w['crsp_daily'])
        pull_ravenpack(db, w['news'], w['news_min_relevance'])
        pull_vix(w['vix'])
    else:
        for name, (lib, table, cols) in SMALL.items():
            pull_small(db, name, lib, table, cols)
        pull_rp_map(db)
    db.close()


if __name__ == '__main__':
    main()
