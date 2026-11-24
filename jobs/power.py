"""Power check (vn.power; decisions.md Section C, 2026-11-24): calibrate the R2 noise on the 2017-2018
validation errors (no test-year outcome), simulate on the real evaluation layout, and record the
Clark-West rejection rates.

  caffeinate -i python jobs/power.py            # about 20 minutes
  caffeinate -i python jobs/power.py --shock    # EXPLORATORY: recalibrated to each shock-week subset

Writes data/interim/power/ (vol.ipynb section 5 loads these and saves the aggregates to results/):
  calibration.json   noise parameters, layout size and news share
  curve.csv          variant, phi_s, rho_s, target_gain, beta, mean_gain, mean_t, power, n_sims
--shock (decisions.md Section C, 2026-11-24; config SHOCK_WEEKS) writes the same two files to
data/interim/power/shock_a/ and shock_b/: R2's 2017-2018 errors and the test layout restricted to the
shock rows (report.shock_masks), the same gains, signals and number of simulations.
Logs to results/logs/power.log.
"""
import argparse, json, logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn import power
from vn.config import SPEC
from vn.evaluate import r0_forecast
from vn.report import shock_masks

LOG = logging.getLogger('power')
OUT = os.path.join(ROOT, 'data', 'interim', 'power')
GAINS = [1e-5 * 10 ** (k / 4) for k in range(13)]     # 0.001% to 1% of R2's MSE, 4 points per decade
SIGNALS = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.25)]      # (phi_s, rho_s): baseline, persistent, partly common
N_SIMS = 500


def eval_layout(panel, spec, rows=None):
    """The evaluation sample's firm-weeks (test years with y, every R2 feature and R0) and news flags;
    the same rows evaluate keeps for R1 and R2. rows: optional boolean mask on panel (a shock subset)."""
    test = np.isin(panel.index.get_level_values('week_start').year, spec['test_years'])
    ok = panel[spec['r2_cols']].notna().all(axis=1) & panel['y'].notna() & r0_forecast(panel, spec['r0_min_weeks']).notna()
    keep = test & ok.to_numpy() & (np.ones(len(panel), bool) if rows is None else rows.to_numpy())
    idx = panel.index[keep]
    return power.make_layout(idx, panel.loc[idx, 'no_news'])


def main():
    os.makedirs(OUT, exist_ok=True), os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'power.log')), logging.StreamHandler()])
    panel = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'panel.parquet')).set_index(['week_start', 'permno']).sort_index()
    e = power.calibration_errors(panel, SPEC, SPEC['test_years'][0])
    ap = argparse.ArgumentParser()
    ap.add_argument('--shock', action='store_true')
    if ap.parse_args().shock:
        for key, (name, mask) in zip('ab', shock_masks(panel, SPEC['shock_weeks']).items()):
            LOG.info(f'shock subset ({key}) {name}')
            run(e[mask.reindex(e.index).to_numpy()], eval_layout(panel, SPEC, mask), os.path.join(OUT, f'shock_{key}'))
        return
    run(e, eval_layout(panel, SPEC), OUT)


def run(e, layout, out):
    """Calibrate on errors e, simulate on layout, write calibration.json and curve.csv to out."""
    os.makedirs(out, exist_ok=True)
    prm = power.noise_params(e)
    cal = {**{k: float(v) for k, v in prm.items()}, 'calibration_weeks': f"{e.index.get_level_values(0).min().date()} to {e.index.get_level_values(0).max().date()}",
           'layout_rows': len(layout['index']), 'layout_weeks': layout['T'], 'layout_firms': layout['N'],
           'news_share': float(layout['news'].mean()), 'n_sims': N_SIMS, 'seed': SPEC['seed']}
    json.dump(cal, open(os.path.join(out, 'calibration.json'), 'w'), indent=1)
    LOG.info(f'calibration: {cal}')
    curve = power.power_curve(layout, prm, GAINS, SIGNALS, N_SIMS, SPEC['seed'], LOG.info)
    curve.to_csv(os.path.join(out, 'curve.csv'), index=False)
    LOG.info(f'curve.csv: {curve.shape}')


if __name__ == '__main__':
    main()
