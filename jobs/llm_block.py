"""The R7 label block from the cached full run; no API call (llm_prompt_v2.md "Features"; the 2026-11-24
overnight rules, step 4).

  python jobs/llm_block.py          # variant m (R7): data/llm/<version>/m -> data/blocks/llm_m.parquet

Reads every cached answer of the run, including the pilot answers it reused (llm_label.run_records),
parses them (llm.parse_record) and builds one row per news firm-week (llm.label_block): the 18 label
features and llm_missing (1 if the answer is truncated, refused, unparseable or still errored; features
then 0). Refuses if any news firm-week of data/clean/docs.parquet has no answer (resubmit first).
Writes data/blocks/llm_<variant>.parquet (firm-level, never committed) and two aggregate tables:
results/p7_llm_missing_<variant>.csv (firm-weeks and llm_missing by year and status) and
results/p7_llm_label_shares_<variant>.csv (by year: share of firm-weeks tagging each event, mean
uncertainty, tone, material, pending). Logs to results/logs/llm_block.log.
"""
import logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn import llm
from vn.config import SPEC
sys.path.insert(0, os.path.join(ROOT, 'jobs'))
import llm_label

LOG = logging.getLogger('llm_block')


def label_shares(block):
    """By year, over answered firm-weeks: the share tagging each event and the mean of the scalar labels."""
    ok = block[block['llm_missing'] == 0]
    cols = [c for c in ok.columns if c.startswith('ev_')] + ['uncertainty', 'tone', 'abs_tone', 'material', 'pending']
    out = ok.groupby(ok['week_start'].dt.year.rename('year'))[cols].mean()
    out.insert(0, 'answered', ok.groupby(ok['week_start'].dt.year).size())
    return out


def main(variant='m'):
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'llm_block.log')), logging.StreamHandler()])
    rdir = llm_label.run_dir(os.path.join(ROOT, 'data', 'llm'), SPEC['llm']['version'], variant)
    recs = llm_label.run_records(rdir)
    parsed = pd.DataFrame([llm.parse_record(r) for r in recs.values()])
    block = llm.label_block(parsed)
    keys = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'docs.parquet'), columns=['week_start', 'permno']).drop_duplicates()
    have = pd.MultiIndex.from_frame(block[['week_start', 'permno']])
    missing = ~pd.MultiIndex.from_frame(keys).isin(have)
    if missing.any():
        raise SystemExit(f'{int(missing.sum()):,} news firm-weeks have no cached answer: submit and collect again')
    LOG.info(f'{variant}: {len(block):,} firm-weeks; status counts {block["status"].value_counts().to_dict()}')
    os.makedirs(os.path.join(ROOT, 'data', 'blocks'), exist_ok=True)
    block.to_parquet(os.path.join(ROOT, 'data', 'blocks', f'llm_{variant}.parquet'), index=False)
    miss = llm.missing_by_year(block)
    miss.to_csv(os.path.join(ROOT, 'results', f'p7_llm_missing_{variant}.csv'))
    label_shares(block).to_csv(os.path.join(ROOT, 'results', f'p7_llm_label_shares_{variant}.csv'))
    LOG.info('llm_missing by year:\n' + miss.to_string())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'm')
