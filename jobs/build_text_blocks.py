"""Document blocks R3 (lm) and R4 (tfidf) on the full panel, built once (vn.blocks.build_block, the
same function the canary calls on the 60-firm subsample).

  caffeinate -i python jobs/build_text_blocks.py

Reads data/clean/docs.parquet and panel.parquet (jobs/build_features.py) and the LM dictionary
(config LM_FILE in data/raw/). Writes data/blocks/:
  lm.parquet           week_start, permno (the panel's rows, in order), lm_neg, lm_unc
  tfidf.npz            the sparse tf-idf matrix (scipy), one row per panel row, no-news rows empty
  tfidf_index.parquet  week_start, permno of the matrix rows (the panel's rows, in order)
  tfidf_terms.parquet  term, idf (vocabulary fit on the text_fit_years news firm-weeks)
Logs to results/logs/build_text_blocks.log.
"""
import json, logging, os, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from scipy import sparse
from vn.blocks import build_block
from vn.config import SPEC

LOG = logging.getLogger('build_text_blocks')
CLEAN, BLOCKS = os.path.join(ROOT, 'data', 'clean'), os.path.join(ROOT, 'data', 'blocks')


def main():
    os.makedirs(BLOCKS, exist_ok=True), os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'build_text_blocks.log')), logging.StreamHandler()])
    docs = pd.read_parquet(os.path.join(CLEAN, 'docs.parquet'), columns=['week_start', 'permno', 'headline_masked'])
    panel = pd.read_parquet(os.path.join(CLEAN, 'panel.parquet'), columns=['week_start', 'permno', 'no_news'])
    panel = panel.set_index(['week_start', 'permno']).sort_index()
    lm_dict = pd.read_csv(os.path.join(ROOT, 'data', 'raw', SPEC['lm_file']), keep_default_na=False,
                          usecols=['Word', 'Negative', 'Uncertainty'])
    data = {'lm_dict': lm_dict}
    t0 = time.time()
    lm = build_block('lm', data, panel, SPEC, docs=docs)
    lm.reset_index().to_parquet(os.path.join(BLOCKS, 'lm.parquet'), index=False)
    LOG.info(f'lm.parquet {lm.shape} ({time.time() - t0:.0f}s)')
    t0 = time.time()
    tf = build_block('tfidf', data, panel, SPEC, docs=docs)
    sparse.save_npz(os.path.join(BLOCKS, 'tfidf.npz'), tf.matrix)
    tf.index.to_frame(index=False).to_parquet(os.path.join(BLOCKS, 'tfidf_index.parquet'), index=False)
    pd.DataFrame({'term': tf.columns, 'idf': tf.meta['idf']}).to_parquet(os.path.join(BLOCKS, 'tfidf_terms.parquet'), index=False)
    json.dump({'n_fit_docs': int(tf.meta['n_fit_docs'])}, open(os.path.join(BLOCKS, 'tfidf_meta.json'), 'w'))
    LOG.info(f'tfidf.npz {tf.shape}, {tf.matrix.nnz:,} nonzeros ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
