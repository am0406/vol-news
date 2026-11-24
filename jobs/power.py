"""Power check (vn.power; decisions.md Section C, 2026-11-24): calibrate the R2 noise on the 2017-2018
validation errors (no test-year outcome), simulate on the real evaluation layout, and record the
Clark-West rejection rates.

  caffeinate -i python jobs/power.py            # about 20 minutes

Writes data/interim/power/ (vol.ipynb section 5 loads these and saves the aggregates to results/):
  calibration.json   noise parameters, layout size and news share
  curve.csv          variant, phi_s, rho_s, target_gain, beta, mean_gain, mean_t, power, n_sims
Logs to results/logs/power.log.
"""
import json, logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn import power
from vn.config import SPEC
from vn.evaluate import r0_forecast

LOG = logging.getLogger('power')
OUT = os.path.join(ROOT, 'data', 'interim', 'power')
GAINS = [1e-5 * 10 ** (k / 4) for k in range(13)]     # 0.001% to 1% of R2's MSE, 4 points per decade
SIGNALS = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.25)]      # (phi_s, rho_s): baseline, persistent, partly common
N_SIMS = 500


def eval_layout(panel, spec):
    """The evaluation sample's firm-weeks (test years with y, every R2 feature and R0) and news flags;
    the same rows evaluate keeps for R1 and R2."""
    test = np.isin(panel.index.get_level_values('week_start').year, spec['test_years'])
    ok = panel[spec['r2_cols']].notna().all(axis=1) & panel['y'].notna() & r0_forecast(panel, spec['r0_min_weeks']).notna()
    idx = panel.index[test & ok.to_numpy()]
    return power.make_layout(idx, panel.loc[idx, 'no_news'])


def main():
    os.makedirs(OUT, exist_ok=True), os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'power.log')), logging.StreamHandler()])
    panel = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'panel.parquet')).set_index(['week_start', 'permno']).sort_index()
    e = power.calibration_errors(panel, SPEC, SPEC['test_years'][0])
    prm = power.noise_params(e)
    layout = eval_layout(panel, SPEC)
    cal = {**{k: float(v) for k, v in prm.items()}, 'calibration_weeks': f"{e.index.get_level_values(0).min().date()} to {e.index.get_level_values(0).max().date()}",
           'layout_rows': len(layout['index']), 'layout_weeks': layout['T'], 'layout_firms': layout['N'],
           'news_share': float(layout['news'].mean()), 'n_sims': N_SIMS, 'seed': SPEC['seed']}
    json.dump(cal, open(os.path.join(OUT, 'calibration.json'), 'w'), indent=1)
    LOG.info(f'calibration: {cal}')
    curve = power.power_curve(layout, prm, GAINS, SIGNALS, N_SIMS, SPEC['seed'], LOG.info)
    curve.to_csv(os.path.join(OUT, 'curve.csv'), index=False)
    LOG.info(f'curve.csv: {curve.shape}')


if __name__ == '__main__':
    main()
