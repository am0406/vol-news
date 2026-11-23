"""Pull data checklist items 1-3 from WRDS into data/raw/ (notes/data_checklist.md, Route A).

  python jobs/pull_wrds.py            # items 1-3; files that already exist are skipped

  1  crsp.dsp500list                        -> data/raw/crsp_sp500_members.csv
  2  crsp.stocknames                        -> data/raw/crsp_names.csv
  3  ravenpack_common.rpa_entity_mappings   -> data/raw/rp_entity_map.csv.gz  (entity_type COMP)
Legacy CRSP tables are used because they carry ncusip and shrcd (the _v2 tables do not); they run
through 2024, past the 2023 sample end. Every table is checked with describe_table first, and the
job stops if an expected column is missing. Item 3 is pulled in chunks (data_type x first character
of rp_entity_id) into data/raw/_parts_rp_map/, so an interrupted pull resumes.
Credentials: WRDS_USERNAME from .env (python-dotenv); the password from the WRDS driver's own
~/.pgpass lookup. The job checks that ~/.pgpass exists (it never reads it) and exits instead of
letting the driver prompt. Logs go to results/logs/pull_wrds.log.
"""
import logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
import wrds
from dotenv import load_dotenv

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


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'pull_wrds.log')), logging.StreamHandler()])
    db = connect()
    for name, (lib, table, cols) in SMALL.items():
        pull_small(db, name, lib, table, cols)
    pull_rp_map(db)
    db.close()


if __name__ == '__main__':
    main()
