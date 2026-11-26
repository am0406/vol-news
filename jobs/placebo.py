"""Placebo distribution for a text rung (decisions.md "Placebo"): 20 permutations of the block's rows
within firm among news weeks, separately inside 2010-2018 and 2019-2023 (vn.placebo.permute_block),
each through the same walk_forward and evaluate as the real rung.

  caffeinate -i python jobs/placebo.py R4              # 20 permutations, 4 worker processes
  caffeinate -i python jobs/placebo.py R4 --alone 1    # permutation 1 alone (the reproducibility check)

Permutation k uses numpy's generator seeded with [35137, k]: its draw does not depend on run order, on
which worker runs it, or on a resume. Each worker limits numpy / BLAS to 1 thread (threadpoolctl), and
so does --alone, so a permutation gives the same numbers in both. Each finished permutation is saved
at once (resumable):
  data/interim/placebo/<rung>/perm_<k>.csv              period (pooled, each test year), gain vs R2, CW t, p
  data/interim/placebo/<rung>/perm_<k>_forecasts.parquet the permutation's forecasts (for the check)
  data/interim/placebo/<rung>/perm_<k>_tuning.csv        its tuning-log rows (label '<rung>:perm<k>')
Worker tuning logs are separate files (no two processes write one file); at the end their rows are
merged into results/tuning_log.csv. --alone writes to data/interim/placebo/<rung>_alone/.
Logs to results/logs/placebo.log.
"""
import argparse, logging, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from threadpoolctl import threadpool_limits
from vn.config import SPEC
from vn.evaluate import evaluate
from vn.blocks import WEEKLY, build_block
from vn.load import load_block, load_text_blocks
from vn.placebo import permute_block
from vn.walk import walk_forward, write_tuning_log, LOG_COLS

LOG = logging.getLogger('placebo')
TUNING_LOG = os.path.join(ROOT, 'results', 'tuning_log.csv')
WORKERS = 4
STATE = {}                                     # per worker process: panel, block, R2 forecasts


def load_inputs(rung, out_dir):
    """Panel, the rung's text block and R2's forecasts (R2's tuning rows go to a scratch file)."""
    panel = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'panel.parquet')).set_index(['week_start', 'permno']).sort_index()
    name = SPEC['rungs'][rung]['block']
    if name in WEEKLY:                                           # llm_m (R7), emb: saved weekly blocks
        block = build_block(name, {name: load_block(os.path.join(ROOT, 'data'), name)}, panel, SPEC)
    else:
        block = load_text_blocks(os.path.join(ROOT, 'data'), panel)[name]
    # each worker its own scratch log: workers start together and must not read a file another is writing
    r2, _ = walk_forward('R2', panel, {}, SPEC, os.path.join(out_dir, f'r2_tuning_{os.getpid()}.csv'), verbose=False)
    return {'panel': panel, 'block': block, 'r2': r2}


def init_worker(rung, out_dir):
    threadpool_limits(1)
    STATE.update(load_inputs(rung, out_dir))


def one_permutation(rung, k, out_dir, inputs):
    """Permute, walk forward, evaluate against R2; write the three perm_<k> files. Returns a log line."""
    t0, name = time.time(), f'{rung}:perm{k}'
    panel, news = inputs['panel'], (inputs['panel']['no_news'] == 0).to_numpy()
    pb = permute_block(inputs['block'], news, SPEC['placebo_periods'], np.random.default_rng([SPEC['seed'], k]))
    f, _ = walk_forward(rung, panel, {SPEC['rungs'][rung]['block']: pb}, SPEC,
                        os.path.join(out_dir, f'perm_{k}_tuning.csv'), label=name, verbose=False)
    ev = evaluate({'R2': inputs['r2'], name: f}, panel, SPEC, os.path.join(out_dir, 'eval'), prefix=f'perm_{k}_')
    m = ev['metrics'][ev['metrics']['rung'] == name][['period', 'gain_vs_r2', 'r2_oos']]
    s = ev['significance'].iloc[0]
    f.reset_index().to_parquet(os.path.join(out_dir, f'perm_{k}_forecasts.parquet'), index=False)
    m.assign(perm=k, cw_t=s['t'], cw_p=s['p']).to_csv(os.path.join(out_dir, f'perm_{k}.csv'), index=False)
    return (f"{name}: pooled gain vs R2 {m.loc[m['period'] == 'pooled', 'gain_vs_r2'].iloc[0]:.6f}, "
            f"CW t {s['t']:.3f} ({time.time() - t0:.0f}s)")


def worker_task(rung, k, out_dir):
    return one_permutation(rung, k, out_dir, STATE)


def merge_tuning(rung, out_dir):
    """Every permutation's tuning rows into results/tuning_log.csv (replacing earlier rows per label)."""
    for k in range(1, SPEC['n_placebo'] + 1):
        rows = pd.read_csv(os.path.join(out_dir, f'perm_{k}_tuning.csv'), dtype=str, keep_default_na=False)
        write_tuning_log(rows[LOG_COLS].values.tolist(), TUNING_LOG, f'{rung}:perm{k}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('rung'), ap.add_argument('--alone', type=int)
    a = ap.parse_args(argv)
    out_dir = os.path.join(ROOT, 'data', 'interim', 'placebo', a.rung + ('_alone' if a.alone else ''))
    os.makedirs(out_dir, exist_ok=True), os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'placebo.log')), logging.StreamHandler()])
    if a.alone:
        threadpool_limits(1)
        LOG.info('alone: ' + one_permutation(a.rung, a.alone, out_dir, load_inputs(a.rung, out_dir)))
        return
    todo = [k for k in range(1, SPEC['n_placebo'] + 1) if not os.path.exists(os.path.join(out_dir, f'perm_{k}.csv'))]
    LOG.info(f'{a.rung}: {len(todo)} permutations to run on {WORKERS} workers')
    with ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=(a.rung, out_dir)) as pool:
        futures = [pool.submit(worker_task, a.rung, k, out_dir) for k in todo]
        for fut in as_completed(futures):
            LOG.info(fut.result())
    merge_tuning(a.rung, out_dir)
    LOG.info(f'{a.rung}: tuning rows merged into {TUNING_LOG}')


if __name__ == '__main__':
    main()
