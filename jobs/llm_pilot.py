"""LLM pilot preparation (notes/llm_prompt_v1.md "Pilot"; decisions.md "LLM design").

  python jobs/llm_pilot.py sample        # draw the pilot firm-weeks, write the blind hand-label sheet
  python jobs/llm_pilot.py check-hand    # validate results/private/hand_labels.csv

sample (seed 35137; reruns give the same draw):
  data/llm/v1/pilot/sample.csv         order, week_start, permno, hand_id (first 100), sonnet (first 300)
  data/llm/v1/pilot/docs_1000.parquet  the documents of all 1,000 firm-weeks (arms H0 and H1)
  data/llm/v1/pilot/docs_300.parquet   the first 300 (arm S)
  results/private/hand_label_sheet.md  the system prompt, then the exact user message of each of the
                                       first 100 firm-weeks (masked), under its hand_id only
  results/private/hand_labels.csv      blank template; never overwritten once any label is filled in
The sheet shows no firm identifier, no date and no model output, so the hand labels stay blind; it is
written before any pilot request is sent.
The pilot itself then goes through jobs/llm_label.py, e.g.
  python jobs/llm_label.py submit --run pilot_H0 --arm H0 --docs data/llm/v1/pilot/docs_1000.parquet
Logs to results/logs/llm_pilot.log.
"""
import argparse, logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn import llm
from vn.config import SPEC

LOG = logging.getLogger('llm_pilot')
DOCS = os.path.join(ROOT, 'data', 'clean', 'docs.parquet')
PILOT = os.path.join(ROOT, 'data', 'llm', SPEC['llm']['version'], 'pilot')
PRIVATE = os.path.join(ROOT, 'results', 'private')


def make_sample(docs, cfg, seed, pilot_dir, private_dir):
    """Draw the sample and write every file listed in the module docstring; returns the sample."""
    p = cfg['pilot']
    s = llm.pilot_sample(docs, p['n'], p['years'], seed)
    s['hand_id'] = [llm.hand_id(o) if o <= p['n_hand'] else '' for o in s['order']]
    s['sonnet'] = s['order'] <= p['n_sonnet']
    os.makedirs(pilot_dir, exist_ok=True), os.makedirs(private_dir, exist_ok=True)
    s.to_csv(os.path.join(pilot_dir, 'sample.csv'), index=False)
    sub = docs.merge(s[['week_start', 'permno', 'sonnet']], on=['week_start', 'permno'])
    sub.drop(columns='sonnet').to_parquet(os.path.join(pilot_dir, 'docs_1000.parquet'), index=False)
    sub[sub['sonnet']].drop(columns='sonnet').to_parquet(os.path.join(pilot_dir, 'docs_300.parquet'), index=False)
    with open(os.path.join(private_dir, 'hand_label_sheet.md'), 'w') as f:
        f.write(llm.hand_sheet(docs, s, p['n_hand'], cfg['max_headlines']))
    write_template(s, p['n_hand'], os.path.join(private_dir, 'hand_labels.csv'))
    LOG.info(f"sample: {len(s):,} firm-weeks, {s['week_start'].min().date()} to {s['week_start'].max().date()}, "
             f"{s['permno'].nunique()} firms; {len(sub):,} headlines; {s['sonnet'].sum()} for Sonnet; "
             f"{p['n_hand']} in the hand-label sheet")
    return s


def write_template(sample, n_hand, path):
    """Blank hand-label CSV, unless one with any filled label already exists (never overwritten)."""
    if os.path.exists(path):
        old = pd.read_csv(path, dtype=str).fillna('')
        if (old[llm.HAND_COLS[1:]] != '').any().any():
            LOG.info(f'{path} already holds labels: left as it is')
            return
    llm.hand_template(sample, n_hand).to_csv(path, index=False)


def check_hand(pilot_dir, private_dir):
    """Validate the filled CSV against the schema; log counts and every problem."""
    sample = pd.read_csv(os.path.join(pilot_dir, 'sample.csv'), parse_dates=['week_start'])
    filled = pd.read_csv(os.path.join(private_dir, 'hand_labels.csv'), dtype=str)
    labels, problems = llm.read_hand_labels(filled, sample[sample['order'] <= SPEC['llm']['pilot']['n_hand']])
    LOG.info(f'hand labels: {len(labels)} valid of {len(filled)}; {len(problems)} problems')
    for msg in problems:
        LOG.info(f'  {msg}')
    return labels, problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sample', 'check-hand'])
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'llm_pilot.log')), logging.StreamHandler()])
    if a.cmd == 'sample':
        return make_sample(pd.read_parquet(DOCS), SPEC['llm'], SPEC['seed'], PILOT, PRIVATE)
    return check_hand(PILOT, PRIVATE)


if __name__ == '__main__':
    main()
