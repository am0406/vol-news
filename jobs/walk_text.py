"""Text rungs through walk_forward on the full panel, run once (too slow for the notebook at 30,000
tf-idf columns). vol.ipynb loads the forecasts and runs evaluate on them.

  caffeinate -i python jobs/walk_text.py R3 R4 R4en
  caffeinate -i python jobs/walk_text.py R10b R10        # network rungs (R10 uses the embedding block)
  caffeinate -i python jobs/walk_text.py R6 R8noLLM      # embeddings; R3 + R4 + R6 stacked
  caffeinate -i python jobs/walk_text.py R4g             # R4 on R2 + GARCH (needs jobs/build_garch.py)
  caffeinate -i python jobs/walk_text.py R7 R8 R10llm R7g  # LLM rungs (need data/blocks/llm_m.parquet, jobs/llm_block.py)

Writes, per rung, data/interim/forecasts/<rung>.parquet (week_start, permno, yhat_base, yhat_text,
yhat) and data/interim/forecasts/<rung>_coef.npz (text coefficients of each yearly fit, for
interpretation in Phase 6; ridge and elastic-net rungs only). The tuning-log rows go to results/tuning_log.csv as for every rung.
Logs to results/logs/walk_text.log (time per rung).
"""
import logging, os, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn.config import SPEC
from vn.blocks import WEEKLY, build_block
from vn.load import load_block, load_garch, load_text_blocks
from vn.walk import walk_forward

LOG = logging.getLogger('walk_text')
OUT = os.path.join(ROOT, 'data', 'interim', 'forecasts')
TUNING_LOG = os.path.join(ROOT, 'results', 'tuning_log.csv')


def load_panel():
    p = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'panel.parquet'))
    return p.set_index(['week_start', 'permno']).sort_index()


def run(rung, panel, blocks):
    """One rung through walk_forward; saves forecasts and text coefficients."""
    t0 = time.time()
    f, fits = walk_forward(rung, panel, blocks, SPEC, TUNING_LOG, verbose=False)
    f.reset_index().to_parquet(os.path.join(OUT, f'{rung}.parquet'), index=False)
    if all('text_coef' in v for v in fits.values()):
        np.savez(os.path.join(OUT, f'{rung}_coef.npz'), **{str(y): v['text_coef'] for y, v in fits.items()})
    for y, v in fits.items():
        LOG.info(f"{rung} {y}: alpha {v.get('alpha', float('nan')):.4g} c {v.get('c', '')} edge {v['edge']} "
                 f"max_shrinkage {v.get('max_shrinkage', '')} {v.get('extra', '')}; in-sample R2 {v['train_r2']:.4f}")
    LOG.info(f'{rung}: {len(f):,} forecasts in {time.time() - t0:.0f}s')


def main(rungs):
    os.makedirs(OUT, exist_ok=True), os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'walk_text.log')), logging.StreamHandler()])
    panel = load_panel()
    if any('garch' in SPEC['rungs'][r]['base'] for r in rungs):     # R4g, R7g (Section C, 2026-11-25)
        panel = load_garch(os.path.join(ROOT, 'data'), panel)[0]
    needed = set()
    for r in rungs:
        b = SPEC['rungs'][r].get('block')
        needed |= set(b) if isinstance(b, (list, tuple)) else {b}
    blocks = load_text_blocks(os.path.join(ROOT, 'data'), panel) if needed & {'lm', 'tfidf'} else {}
    for w in sorted(needed & set(WEEKLY)):                         # emb (R6, R10), llm_m (R7, R8, R10llm)
        blocks[w] = build_block(w, {w: load_block(os.path.join(ROOT, 'data'), w)}, panel, SPEC)
    for rung in rungs:
        run(rung, panel, blocks)


if __name__ == '__main__':
    main(sys.argv[1:])
