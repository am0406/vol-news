"""GARCH(1,1) forecasts on the panel's rows, run once (Section C, 2026-11-25; TA request). About 7,000
per-firm fits, too slow for the notebook; vol.ipynb loads the output (vn.load.load_garch) and the canary
reruns the same vn.garch.garch_feature from scratch on the 60-firm subsample.

  caffeinate -i python jobs/build_garch.py

Writes data/clean/garch.parquet (week_start, permno, garch: firm-level, never committed) and
data/clean/garch_params_summary.parquet (by year: firms by parameter source, median parameters; the
notebook saves it to results/p8_garch_params.csv). Logs to results/logs/build_garch.log.
"""
import logging, os, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn.config import SPEC
from vn.garch import garch_feature, params_summary

LOG = logging.getLogger('build_garch')


def main():
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'build_garch.log')), logging.StreamHandler()])
    clean = os.path.join(ROOT, 'data', 'clean')
    t0 = time.time()
    prices = pd.read_parquet(os.path.join(clean, 'prices.parquet'), columns=['permno', 'date', 'ret'])
    panel = pd.read_parquet(os.path.join(clean, 'panel.parquet'), columns=['week_start', 'permno'])
    index = pd.MultiIndex.from_frame(panel).sort_values()
    LOG.info(f'prices {prices.shape}; panel rows {len(index):,}')
    g, params = garch_feature(prices, index, SPEC['garch'])
    g.reset_index().to_parquet(os.path.join(clean, 'garch.parquet'), index=False)
    summary = params_summary(params)
    summary.to_parquet(os.path.join(clean, 'garch_params_summary.parquet'))
    cover = g.notna().groupby(level='week_start').mean().groupby(lambda w: w.year).mean()
    LOG.info('parameters by year:\n' + summary.round(4).to_string())
    LOG.info('share of panel rows with a forecast, by year:\n' + cover.round(4).to_string())
    LOG.info(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
