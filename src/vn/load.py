"""The data dict: clean frames from data/clean (jobs/build_data.py) and the alias table.

Timing columns (CLAUDE.md): prices (date), vix (date), news (ts, New York time), earn (date,
scheduled); static frames: info, members, aliases. Text columns are pyarrow strings to save memory.
"""
import json, os, re, subprocess
import numpy as np, pandas as pd
from scipy import sparse
from vn.blocks import SparseBlock
from vn.embed import headline_key

NEWS_COLS = ['permno', 'ts', 'rp_story_id', 'rp_entity_id', 'entity_type', 'entity_name', 'relevance', 'event_similarity_key',
             'event_similarity_days', 'category', 'headline']


def load_data(data_dir, news_cols=NEWS_COLS, lm_file=None):
    """{prices, vix, earn, news, members, info, aliases} (aliases.csv plus, when jobs/build_features.py
    has written it, aliases_derived.csv) and, given lm_file (config LM_FILE in data/raw/),
    lm_dict (the Loughran-McDonald Master Dictionary, a static frame); prints each frame's shape."""
    clean = os.path.join(data_dir, 'clean')
    data = {name: pd.read_parquet(os.path.join(clean, f'{name}.parquet'))
            for name in ['prices', 'vix', 'earn', 'members', 'info']}
    news = pd.read_parquet(os.path.join(clean, 'news.parquet'), columns=news_cols)
    text = [c for c in news.columns if news[c].dtype == object]
    data['news'] = news.astype({c: 'string[pyarrow]' for c in text})
    data['aliases'] = pd.read_csv(os.path.join(data_dir, 'interim', 'aliases.csv'),
                                  parse_dates=['valid_from'])
    derived = os.path.join(data_dir, 'interim', 'aliases_derived.csv')
    if os.path.exists(derived):       # fused and short name forms, written by jobs/build_features.py
        data['aliases'] = pd.concat([data['aliases'], pd.read_csv(derived, parse_dates=['valid_from'])],
                                    ignore_index=True)
    if lm_file:
        data['lm_dict'] = pd.read_csv(os.path.join(data_dir, 'raw', lm_file), keep_default_na=False,
                                      usecols=['Word', 'Negative', 'Uncertainty'])
    for k, v in data.items():
        print(f'{k:8s} {v.shape}')
    return data


def load_features(data_dir):
    """docs (one row per headline), the masking rule counts, and the panel indexed (week_start, permno),
    as saved by jobs/build_features.py from the same build_docs / build_panel functions."""
    clean = os.path.join(data_dir, 'clean')
    docs = pd.read_parquet(os.path.join(clean, 'docs.parquet'))
    counts = json.load(open(os.path.join(clean, 'docs_counts.json')))
    panel = pd.read_parquet(os.path.join(clean, 'panel.parquet')).set_index(['week_start', 'permno']).sort_index()
    print(f'docs {docs.shape}; panel {panel.shape}')
    return docs, counts, panel


def load_block(data_dir, name, permnos=None):
    """A weekly block saved by a job (data/blocks/<name>.parquet), week_start and permno as columns;
    optionally only the given permnos (the canary subsample)."""
    path = os.path.join(data_dir, 'blocks', f'{name}.parquet')
    filters = [('permno', 'in', list(permnos))] if permnos is not None else None
    b = pd.read_parquet(path, filters=filters)
    print(f'block {name} {b.shape}')
    return b


def load_embedding_cache(cache_dir, texts):
    """{headline key: vector} from jobs/embed.py's per-year cache files, only for the given texts."""
    want = {headline_key(t) for t in texts}
    out = {}
    for name in sorted(os.listdir(cache_dir)):
        c = pd.read_parquet(os.path.join(cache_dir, name), filters=[('key', 'in', list(want))])  # filtered while read
        out.update(zip(c['key'], c.drop(columns='key').to_numpy(np.float32)))
    print(f'embedding cache: {len(out):,} of {len(want):,} headlines found')
    return out


def load_power(data_dir, folder='power'):
    """jobs/power.py output: (calibration dict, power curve frame) from data/interim/<folder>/
    ('power', or 'power/shock_a' and 'power/shock_b' for the exploratory shock-week subsets)."""
    d = os.path.join(data_dir, 'interim', folder)
    cal = json.load(open(os.path.join(d, 'calibration.json')))
    curve = pd.read_csv(os.path.join(d, 'curve.csv'), keep_default_na=False)   # variant 'null' is text, not NA
    print(f'power curve {curve.shape}; calibration weeks {cal["calibration_weeks"]}')
    return cal, curve


def load_text_blocks(data_dir, panel):
    """jobs/build_text_blocks.py output on the panel's rows: {'lm': frame, 'tfidf': SparseBlock}. Raises
    if the saved rows are not exactly the panel's rows (rebuild the blocks after rebuilding the panel)."""
    d = os.path.join(data_dir, 'blocks')
    lm = pd.read_parquet(os.path.join(d, 'lm.parquet')).set_index(['week_start', 'permno'])
    idx = pd.MultiIndex.from_frame(pd.read_parquet(os.path.join(d, 'tfidf_index.parquet')))
    if not (lm.index.equals(panel.index) and idx.equals(panel.index)):
        raise ValueError('saved text blocks do not match the panel rows: rerun jobs/build_text_blocks.py')
    terms = pd.read_parquet(os.path.join(d, 'tfidf_terms.parquet'))
    meta = {'idf': terms['idf'].to_numpy(), **json.load(open(os.path.join(d, 'tfidf_meta.json')))}
    tf = SparseBlock(panel.index, sparse.load_npz(os.path.join(d, 'tfidf.npz')), terms['term'], meta)
    print(f'blocks: lm {lm.shape}; tfidf {tf.shape}, {tf.matrix.nnz:,} nonzeros')
    return {'lm': lm, 'tfidf': tf}


def load_forecasts(data_dir, rungs, folder='forecasts'):
    """{rung: forecasts indexed (week_start, permno)} saved by jobs/walk_text.py (folder under
    data/interim/; 'pre_masking_fix/forecasts' holds the runs before the 2026-11-24 masking fix)."""
    d = os.path.join(data_dir, 'interim', folder)
    out = {r: pd.read_parquet(os.path.join(d, f'{r}.parquet')).set_index(['week_start', 'permno']).sort_index() for r in rungs}
    print({r: f.shape for r, f in out.items()})
    return out


def load_placebo(data_dir, rung, folder='placebo'):
    """Every finished permutation of jobs/placebo.py for a rung: period, gain_vs_r2, r2_oos, perm, cw_t,
    cw_p (folder under data/interim/, as in load_forecasts)."""
    d = os.path.join(data_dir, 'interim', folder, rung)
    files = sorted(f for f in os.listdir(d) if f.startswith('perm_') and f.endswith('.csv') and '_tuning' not in f)
    out = pd.concat([pd.read_csv(os.path.join(d, f)) for f in files], ignore_index=True)
    print(f'placebo {rung}: {out["perm"].nunique()} permutations')
    return out


def load_placebo_forecasts(data_dir, rung, folder='placebo'):
    """{k: forecasts indexed (week_start, permno)} of every saved permutation of jobs/placebo.py."""
    d = os.path.join(data_dir, 'interim', folder, rung)
    ks = sorted(int(f.split('_')[1]) for f in os.listdir(d) if f.endswith('_forecasts.parquet'))
    out = {k: pd.read_parquet(os.path.join(d, f'perm_{k}_forecasts.parquet')).set_index(['week_start', 'permno']).sort_index()
           for k in ks}
    print(f'placebo forecasts {rung}: {len(out)} permutations')
    return out


def nn_canary_status(data_dir, repo_dir):
    """The saved network canary (jobs/nn_canary.py) and whether it still applies: True when it passed,
    ran on a clean tree, and the files under src/, checks/ and jobs/ NOW (working tree, untracked files
    included) are exactly those of its commit."""
    text = open(os.path.join(data_dir, 'interim', 'nn', 'canary.txt')).read()
    commit = re.search(r'commit ([0-9a-f]{40})', text).group(1)
    diff = subprocess.run(['git', 'diff', '--quiet', commit, '--', 'src', 'checks', 'jobs'], cwd=repo_dir)
    untracked = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard', 'src', 'checks', 'jobs'],
                               cwd=repo_dir, capture_output=True, text=True).stdout.strip()
    current = diff.returncode == 0 and not untracked and 'uncommitted' not in text
    print(text + f"code unchanged since that commit: {current}")
    return text.strip().endswith('PASS') and current


def load_text_coefs(data_dir, rung):
    """{test year (str): text coefficients} saved by jobs/walk_text.py (ridge / elastic-net rungs)."""
    z = np.load(os.path.join(data_dir, 'interim', 'forecasts', f'{rung}_coef.npz'))
    return {k: z[k] for k in z.files}


def load_garch(data_dir, panel):
    """The panel with the GARCH(1,1) forecast column 'garch' (data/clean/garch.parquet, written by
    jobs/build_garch.py from vn.garch.garch_feature on the panel's rows) and the parameter summary by year
    (results-ready aggregates). Section C, 2026-11-25."""
    clean = os.path.join(data_dir, 'clean')
    g = pd.read_parquet(os.path.join(clean, 'garch.parquet')).set_index(['week_start', 'permno'])['garch']
    if not g.index.equals(panel.index):
        raise ValueError('garch.parquet is not on the panel rows: rerun jobs/build_garch.py')
    params = pd.read_parquet(os.path.join(clean, 'garch_params_summary.parquet'))
    print(f'garch: {g.notna().sum():,} of {len(g):,} panel rows have a forecast')
    return panel.assign(garch=g), params
