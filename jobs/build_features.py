"""Heavy feature steps, run once: weekly documents (filters, week assignment, duplicates, masking) and
the full panel, saved to data/clean/ so vol.ipynb only loads them.

  python jobs/build_features.py

Calls exactly the pipeline functions the notebook and the canary use (vn.docs.build_docs and
vn.panel.build_panel on the full data dict), so the saved files equal what the notebook would build.
  data/interim/aliases_derived.csv   fused and short name forms (vn.masking.derived_aliases), chosen
                                  on the 2010-2018 documents masked with the base aliases.csv only
  data/interim/aliases_short_candidates.csv   every single-word candidate with its counts (firm-level)
  data/clean/docs.parquet         one row per headline: week_start, permno, ts, relevance, headline,
                                  headline_masked, headline_u, n_year, n_date (firm-level text)
  data/clean/docs_counts.json     masking rule firings over the full sample
  data/clean/panel.parquet        week_start and permno as columns, then y, y_floored, n_days and R2 columns
Rerun after any change to the clean data, the masking, the filters or the panel code. The look-ahead
canary still rebuilds both from scratch on the 60-firm subsample (vol.ipynb section 3).
Logs to results/logs/build_features.log.
"""
import json, logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from vn.config import SPEC
from vn.docs import build_docs
from vn.load import load_data
from vn.masking import DERIVED_RULES, derived_aliases
from vn.panel import build_panel

LOG = logging.getLogger('build_features')
DATA = os.path.join(ROOT, 'data')
CLEAN = os.path.join(DATA, 'clean')


def add_derived(data, spec):
    """Base aliases plus the derived fused and short forms. The derived forms are chosen on the
    text-fit-year documents built with the base aliases only (so a rerun gives the same table)."""
    base = data['aliases'][~data['aliases']['rule'].isin(DERIVED_RULES)]
    end = pd.Timestamp(f'{spec["text_fit_years"][1] + 1}-01-01', tz='America/New_York')
    fit_docs, _ = build_docs({**data, 'news': data['news'][data['news']['ts'] < end], 'aliases': base}, spec)
    derived, cand = derived_aliases(base, fit_docs, set(data['lm_dict']['Word'].str.upper()), spec,
                                   permnos=data['news']['permno'].unique())
    derived.to_csv(os.path.join(DATA, 'interim', 'aliases_derived.csv'), index=False)
    cand.to_csv(os.path.join(DATA, 'interim', 'aliases_short_candidates.csv'), index=False)
    LOG.info(f'aliases_derived.csv: {derived.shape}; rules {derived["rule"].value_counts().to_dict()}')
    return pd.concat([base, derived], ignore_index=True)


def main():
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'build_features.log')), logging.StreamHandler()])
    data = load_data(DATA, lm_file=SPEC['lm_file'])
    data['aliases'] = add_derived(data, SPEC)
    docs, counts = build_docs(data, SPEC)
    docs.to_parquet(os.path.join(CLEAN, 'docs.parquet'), index=False)
    json.dump(counts, open(os.path.join(CLEAN, 'docs_counts.json'), 'w'), indent=1)
    LOG.info(f'docs.parquet: {docs.shape}; masking rule firings {counts}')
    panel = build_panel(data, SPEC, docs=docs)
    panel.reset_index().to_parquet(os.path.join(CLEAN, 'panel.parquet'), index=False)
    LOG.info(f'panel.parquet: {panel.shape}; mean y {panel["y"].mean():.6f}; no_news share {panel["no_news"].mean():.6f}')


if __name__ == '__main__':
    main()
