"""Forecast canary for the network rungs R10b, R10 and (once data/blocks/llm_m.parquet exists) R10llm (CLAUDE.md: every text rung's forecasts), run
here because it trains networks many times: 60-firm subsample (seed 35137), cutoffs 2020-06-01 and
2022-03-07, one seed and the smallest architecture (the student's choice, 2026-11-24: leakage depends
on the pipeline, not on the ensemble size), the same benchmark_forecasts / walk_forward as the main run.

  caffeinate -i python jobs/nn_canary.py

Writes data/interim/nn/canary.txt: the canary's output, the commit hash it ran on and the time;
vol.ipynb prints that file. Logs to results/logs/nn_canary.log.
"""
import contextlib, io, logging, os, subprocess, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'checks')]
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from canary import canary_test
from vn.config import SPEC
from vn.load import load_block, load_data
from vn.report import benchmark_forecasts
from vn.subsample import firm_subsample

LOG = logging.getLogger('nn_canary')
OUT = os.path.join(ROOT, 'data', 'interim', 'nn')
STATIC = ('info', 'members', 'aliases', 'lm_dict')


def main():
    os.makedirs(OUT, exist_ok=True), os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'nn_canary.log')), logging.StreamHandler()])
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', 'src', 'checks', 'jobs'], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    data = load_data(os.path.join(ROOT, 'data'), lm_file=SPEC['lm_file'])
    panel = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'panel.parquet'), columns=['permno'])
    sub = firm_subsample(data, SPEC['canary_n_firms'], SPEC['seed'], pool=panel['permno'].unique())
    sub['emb'] = load_block(os.path.join(ROOT, 'data'), 'emb', permnos=sub['prices']['permno'].unique())
    rungs, blocks, timing = ('R10b', 'R10'), ('emb',), {'emb': ('week_start', 'gt', 0)}
    if os.path.exists(os.path.join(ROOT, 'data', 'blocks', 'llm_m.parquet')):     # R10llm once the R7 labels exist
        sub['llm_m'] = load_block(os.path.join(ROOT, 'data'), 'llm_m', permnos=sub['prices']['permno'].unique())
        rungs, blocks, timing = (*rungs, 'R10llm'), (*blocks, 'llm_m'), {**timing, 'llm_m': ('week_start', 'gt', 0)}
    one = {**SPEC, 'mlp': {**SPEC['mlp'], 'hidden': [min(SPEC['mlp']['hidden'], key=sum)], 'n_seeds': 1}}
    buf, t0 = io.StringIO(), time.time()
    with contextlib.redirect_stdout(buf):
        ok = canary_test(lambda d: benchmark_forecasts(d, one, os.path.join(OUT, 'canary_tuning.csv'),
                                                       rungs=rungs, block_names=blocks),
                         sub, SPEC['canary_cutoffs'], timing=timing, static=STATIC, seed=SPEC['seed'])
    lines = [l for l in buf.getvalue().splitlines() if l.startswith('cutoff')]
    text = '\n'.join([f"{' / '.join(rungs)} forecast canary (one seed, hidden {one['mlp']['hidden'][0]}, {one['mlp']['passes']} passes)",
                      f"commit {commit}{' + uncommitted changes in src/checks/jobs' if dirty else ''}; "
                      f"run {time.strftime('%Y-%m-%d %H:%M')}, {time.time() - t0:.0f}s", *lines,
                      'PASS' if ok else 'FAIL'])
    open(os.path.join(OUT, 'canary.txt'), 'w').write(text + '\n')
    LOG.info(text)


if __name__ == '__main__':
    main()
