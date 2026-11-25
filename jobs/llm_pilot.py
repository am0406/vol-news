"""LLM pilot preparation (notes/llm_prompt_v1.md "Pilot"; decisions.md "LLM design").

  python jobs/llm_pilot.py sample        # draw the pilot firm-weeks, write the blind hand-label sheet
  python jobs/llm_pilot.py check-hand    # validate results/private/hand_labels.csv
  python jobs/llm_pilot.py ready         # no API call: key set? files? hand labels? projected cost
  python jobs/llm_pilot.py run           # the pilot: H0, H1 (1,000 firm-weeks) and the probe (200)
  python jobs/llm_pilot.py report        # thinking rule, H0-vs-H1 agreement, probe score, full-run cost
  ready / run / report / check-hand take --n-hand N (default 100): use hand labels H001..H<N> only

sample (seed 35137; reruns give the same draw):
  data/llm/v1/pilot/sample.csv         order, week_start, permno, hand_id (first 100)
  data/llm/v1/pilot/docs_1000.parquet  the documents of all 1,000 firm-weeks (arms H0 and H1)
  results/private/hand_label_sheet.md  the system prompt, then the exact user message of each of the
                                       first 100 firm-weeks (masked), under its hand_id only
  results/private/hand_labels.csv      blank template; never overwritten once any label is filled in
The sheet shows no firm identifier, no date and no model output, so the hand labels stay blind; it is
written before any pilot request is sent.
ready / run / report (the pilot, once the key is in .env and the 100 hand labels are complete):
  ready    prints whether ANTHROPIC_API_KEY is set (never its value), the pilot files, the hand-label
           check, and the projected cost of the pilot and of the full runs from the current headline
           counts (results/p7_llm_cost_estimate.csv). Sends nothing.
  run      refuses unless the key is set and all 100 hand labels are valid; then submits runs pilot_H0,
           pilot_H1 (docs_1000, variant m) and pilot_probe (notes/llm_probe_v1.md) through
           jobs/llm_label.py (cache, $100 cap, usage-limit stop), waits for the batches, collects
           them and writes the report. Rerunning resends nothing already cached.
  report   the full runs use H0 whatever the rule says (Section C, 2026-11-24): the report gives the
           rule's verdict, whether H1 beats H0 by 5+ points of events micro-F1 (then a limitation),
           each arm's agreement with the hand labels with 95% bootstrap intervals
           (results/p7_llm_pilot_agreement.csv), H0-vs-H1 agreement, the probe's share correct, spend
           so far and the projected H0 full-run cost from the pilot's tokens, net of the pilot's H0
           answers the full run reuses (results/p7_llm_pilot.csv; probe answers in
           results/private/probe_answers.csv). The full runs need the student's sign-off: nothing
           here starts them.
Logs to results/logs/llm_pilot.log.
"""
import argparse, logging, os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
from dotenv import load_dotenv
from vn import llm
from vn.config import SPEC
sys.path.insert(0, os.path.join(ROOT, 'jobs'))
import llm_label

LOG = logging.getLogger('llm_pilot')
DOCS = os.path.join(ROOT, 'data', 'clean', 'docs.parquet')
PILOT = os.path.join(ROOT, 'data', 'llm', SPEC['llm']['version'], 'pilot')
PRIVATE = os.path.join(ROOT, 'results', 'private')
RESULTS = os.path.join(ROOT, 'results')
BASE = os.path.join(ROOT, 'data', 'llm')
RUNS = {'pilot_H0': 'H0', 'pilot_H1': 'H1'}


def make_sample(docs, cfg, seed, pilot_dir, private_dir):
    """Draw the sample and write every file listed in the module docstring; returns the sample."""
    p = cfg['pilot']
    s = llm.pilot_sample(docs, p['n'], p['years'], seed)
    s['hand_id'] = [llm.hand_id(o) if o <= p['n_hand'] else '' for o in s['order']]
    os.makedirs(pilot_dir, exist_ok=True), os.makedirs(private_dir, exist_ok=True)
    s.to_csv(os.path.join(pilot_dir, 'sample.csv'), index=False)
    sub = docs.merge(s[['week_start', 'permno']], on=['week_start', 'permno'])
    sub.to_parquet(os.path.join(pilot_dir, 'docs_1000.parquet'), index=False)
    with open(os.path.join(private_dir, 'hand_label_sheet.md'), 'w') as f:
        f.write(llm.hand_sheet(docs, s, p['n_hand'], cfg['max_headlines']))
    write_template(s, p['n_hand'], os.path.join(private_dir, 'hand_labels.csv'))
    LOG.info(f"sample: {len(s):,} firm-weeks, {s['week_start'].min().date()} to {s['week_start'].max().date()}, "
             f"{s['permno'].nunique()} firms; {len(sub):,} headlines; "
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


def check_hand(pilot_dir, private_dir, n_hand=None):
    """Validate the filled CSV against the schema for H001..H<n_hand> (default: the config's 100;
    rows after n_hand are ignored); log counts and every problem."""
    n_hand = n_hand or SPEC['llm']['pilot']['n_hand']
    sample = pd.read_csv(os.path.join(pilot_dir, 'sample.csv'), parse_dates=['week_start'])
    sample = sample[sample['order'] <= n_hand]
    filled = pd.read_csv(os.path.join(private_dir, 'hand_labels.csv'), dtype=str)
    filled = filled[filled['hand_id'].isin([llm.hand_id(o) for o in sample['order']])]
    labels, problems = llm.read_hand_labels(filled, sample)
    LOG.info(f'hand labels: {len(labels)} valid of {len(filled)}; {len(problems)} problems')
    for msg in problems:
        LOG.info(f'  {msg}')
    return labels, problems


def key_is_set():
    """True if .env (or the environment) provides ANTHROPIC_API_KEY. The value is never printed."""
    load_dotenv(os.path.join(ROOT, '.env'))
    return bool(os.environ.get('ANTHROPIC_API_KEY'))


def cost_table(docs, pilot_docs, cfg):
    """Projected cost before any request (llm.estimate_cost; output at max_tokens, an upper bound):
    the pilot arms, the probe and the full masked run (R7): with H0, the full-run setting, net of the
    pilot firm-weeks it reuses; with H1 for reference. R7u costs about the same as R7 and runs only if
    R7 shows a gain (Section C)."""
    arms, cap, price = cfg['arms'], cfg['max_headlines'], cfg['batch_price']
    full, pilot = llm.input_chars(docs, cap), llm.input_chars(pilot_docs, cap)
    probe = pilot.loc[[(r.week_start, r.permno) for r in load_sample().sort_values('order').head(cfg['probe']['n']).itertuples()]]
    rest = full.drop(pilot.index, errors='ignore')               # the full run reuses the pilot's H0 answers
    rows = []
    for name, chars, arm, system in [('pilot H0', pilot, 'H0', llm.SYSTEM['m']), ('pilot H1', pilot, 'H1', llm.SYSTEM['m']),
                                     ('probe', probe, cfg['probe']['arm'], llm.PROBE_SYSTEM),
                                     ('full R7 with H0 (the setting; pilot answers reused)', rest, 'H0', llm.SYSTEM['m']),
                                     ('full R7 with H1 (not used: over the cap)', full, 'H1', llm.SYSTEM['m'])]:
        n, tin, tout, usd = llm.estimate_cost(chars, system, arms[arm]['max_tokens'], arms[arm]['model'], price)
        rows.append({'item': name, 'requests': n, 'input_tokens': tin, 'output_tokens_max': tout, 'usd_upper_bound': usd})
    return pd.DataFrame(rows)


def load_sample():
    return pd.read_csv(os.path.join(PILOT, 'sample.csv'), parse_dates=['week_start'])


def ready(cfg):
    """Readiness check; sends nothing. Returns True if `run` would start."""
    key = key_is_set()
    files = {f: os.path.exists(os.path.join(PILOT, f)) for f in ['sample.csv', 'docs_1000.parquet']}
    hand = os.path.exists(os.path.join(PRIVATE, 'hand_labels.csv'))
    labels = check_hand(PILOT, PRIVATE, cfg['pilot']['n_hand'])[0] if hand and all(files.values()) else {}
    est = cost_table(pd.read_parquet(DOCS), pd.read_parquet(os.path.join(PILOT, 'docs_1000.parquet')), cfg)
    est.to_csv(os.path.join(RESULTS, 'p7_llm_cost_estimate.csv'), index=False)
    LOG.info(f'ANTHROPIC_API_KEY set: {key}; pilot files: {files}; valid hand labels: {len(labels)} of {cfg["pilot"]["n_hand"]}')
    LOG.info('projected cost (output at max_tokens, an upper bound; input = characters / 4):\n' + est.round(2).to_string(index=False))
    ok = key and all(files.values()) and len(labels) == cfg['pilot']['n_hand']
    LOG.info('READY: run `python jobs/llm_pilot.py run`' if ok else 'NOT READY (see above)')
    return ok


def run(client, cfg, base=BASE, ledger=llm_label.LEDGER, wait=True):
    """The pilot: submit H0, H1 and the probe, wait, collect, report. Refuses if ready() fails."""
    if not ready(cfg):
        raise SystemExit('pilot not started: fix the items above first')
    docs, sample = pd.read_parquet(os.path.join(PILOT, 'docs_1000.parquet')), load_sample()
    jobs = {run_name: llm.requests_for_docs(docs, cfg['arms'][arm], 'm', cfg['max_headlines']) for run_name, arm in RUNS.items()}
    jobs['pilot_probe'] = llm.probe_requests(docs, sample, cfg['arms'][cfg['probe']['arm']], cfg['max_headlines'], cfg['probe']['n'])
    arms = {**RUNS, 'pilot_probe': cfg['probe']['arm']}
    for run_name, reqs in jobs.items():
        llm_label.submit(client, reqs, llm_label.run_dir(base, cfg['version'], run_name), cfg, arms[run_name], 'm', ledger)
    for run_name in jobs:
        rdir = llm_label.run_dir(base, cfg['version'], run_name)
        if wait and not llm_label.wait_until_ended(client, rdir, every=60, timeout=24 * 3600):
            raise SystemExit(f'{run_name}: batches not ended after 24 hours; rerun `run` later (nothing is resent)')
        llm_label.collect(client, rdir, cfg, ledger)
    return report(cfg, base, ledger)


def parsed_run(base, cfg, run_name, parse):
    recs = llm_label.best_records(llm_label.run_dir(base, cfg['version'], run_name)).values()
    return pd.DataFrame([parse(r) for r in recs])


def report(cfg, base=BASE, ledger=llm_label.LEDGER):
    """Pilot report from the cache (no API call): rule, agreement, probe, spend, projected full run."""
    h0, h1 = parsed_run(base, cfg, 'pilot_H0', llm.parse_record), parsed_run(base, cfg, 'pilot_H1', llm.parse_record)
    hand, problems = check_hand(PILOT, PRIVATE, cfg['pilot']['n_hand'])
    rule_arm, ev = llm.choose_thinking_arm(h0, h1, hand, cfg['pilot'])
    lab = lambda p: {k.rsplit('_', 1)[0]: v for k, v in zip(p['custom_id'], p['label']) if v is not None}
    a01 = llm.agreement(lab(h0), lab(h1))
    ci = llm.agreement_ci(lab(h0), lab(h1), hand, cfg['pilot']['n_boot'], SPEC['seed'], cfg['pilot']['ci_level'])
    ci.to_csv(os.path.join(RESULTS, 'p7_llm_pilot_agreement.csv'), index=False)
    aliases = pd.concat([pd.read_csv(os.path.join(ROOT, 'data', 'interim', f), parse_dates=['valid_from'])
                         for f in ['aliases.csv', 'aliases_derived.csv']], ignore_index=True)
    info = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'info.parquet'), columns=['permno', 'ticker']).dropna()
    tickers = info.assign(ticker=info['ticker'].str.upper()).groupby('permno')['ticker'].apply(set).to_dict()
    probe = llm.score_probe(parsed_run(base, cfg, 'pilot_probe', llm.parse_probe), aliases, tickers)
    probe.to_csv(os.path.join(PRIVATE, 'probe_answers.csv'), index=False)
    led = llm_label.read_ledger(ledger)
    arm = cfg['full_run_arm']                                    # H0, fixed (Section C, 2026-11-24)
    n_full = int(pd.read_parquet(DOCS, columns=['week_start', 'permno']).drop_duplicates().shape[0])
    n_reused = len(llm_label.done_ids(llm_label.run_dir(base, cfg['version'], f'pilot_{arm}')))
    full = llm_label.projected_cost(n_full - n_reused, arm, cfg['arms'][arm], cfg, led)
    f1_gain = ev['gain_pp']['events_micro_f1']
    out = {'full_run_arm': arm, 'rule_would_choose': rule_arm, 'rule_reasons': '; '.join(ev['reasons']) or 'none',
           'h1_beats_h0_by_margin_micro_f1': bool(f1_gain >= cfg['pilot']['h1_margin_pp'] - 1e-9),
           'hand_labels_valid': len(hand), 'h0_bad_share': ev['h0_bad_share'],
           'h0_bad_share_over_limit': bool(ev['h0_bad_share'] > cfg['pilot']['h0_max_bad_share']),
           **{f'h1_minus_h0_pp_{k}': v for k, v in ev['gain_pp'].items()},
           **{f'{r.arm.replace(" - ", "_minus_")}_{r.metric}_{c}': getattr(r, c)
              for r in ci.itertuples() for c in ['estimate', 'ci_lo', 'ci_hi']},
           'h0_vs_h1_events_micro_f1': a01['events_micro_f1'], 'h0_vs_h1_uncertainty_within1': a01['uncertainty_within1'],
           **{f'probe_{k}': v for k, v in llm.probe_summary(probe).items()},
           'spend_usd': float(led['cost_usd'].sum()), 'full_run_requests': n_full,
           'full_run_reused_from_pilot': n_reused, 'full_run_projected_usd': full}
    pd.Series(out).to_frame('value').to_csv(os.path.join(RESULTS, 'p7_llm_pilot.csv'))
    LOG.info('pilot report:\n' + pd.Series(out).to_string())
    LOG.info('Full runs need the student\'s sign-off (CLAUDE.md); nothing was started.')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sample', 'check-hand', 'ready', 'run', 'report'])
    ap.add_argument('--n-hand', type=int, default=SPEC['llm']['pilot']['n_hand'],
                    help='hand labels to use: H001..H<n> (at most the 100 on the sheet)')
    a = ap.parse_args(argv)
    if not 1 <= a.n_hand <= SPEC['llm']['pilot']['n_hand']:
        ap.error(f'--n-hand must be between 1 and {SPEC["llm"]["pilot"]["n_hand"]}')
    cfg = {**SPEC['llm'], 'pilot': {**SPEC['llm']['pilot'], 'n_hand': a.n_hand}}
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'llm_pilot.log')), logging.StreamHandler()])
    if a.cmd == 'sample':
        return make_sample(pd.read_parquet(DOCS), SPEC['llm'], SPEC['seed'], PILOT, PRIVATE)
    if a.cmd == 'ready':
        return ready(cfg)
    if a.cmd == 'run':
        import anthropic
        try:
            return run(anthropic.Anthropic(max_retries=0), cfg)     # no automatic retries
        except (llm_label.CostCapExceeded, llm_label.UsageLimitStop) as e:
            LOG.error(f'STOPPED: {type(e).__name__}: {e}; state is saved')
            sys.exit(2)
    if a.cmd == 'report':
        return report(cfg)
    return check_hand(PILOT, PRIVATE, a.n_hand)


if __name__ == '__main__':
    main()
