"""LLM pilot preparation (notes/llm_prompt_v1.md "Pilot"; decisions.md "LLM design").

  python jobs/llm_pilot.py sample        # draw the pilot firm-weeks, write the blind hand-label sheet
  python jobs/llm_pilot.py check-hand    # validate results/private/hand_labels.csv
  python jobs/llm_pilot.py ready         # no API call: key set? files? hand labels? projected cost
  python jobs/llm_pilot.py run           # the pilot: H0, H1 (1,000 firm-weeks) and the probe (200)
  python jobs/llm_pilot.py report        # thinking rule, H0-vs-H1 agreement, probe score, full-run cost
  python jobs/llm_pilot.py spot-check    # 20 random H0 answers outside H001-H100 (also run by `run`)
  python jobs/llm_pilot.py gate          # the full run's pre-approval gates (Section C overnight rules)
  ready / run / report / check-hand take --n-hand N (default 0: hand labels deferred, Section C
  2026-11-24): use hand labels H001..H<N>. H001-H100 stay reserved: no AI answer for them is shown.

sample (seed 35137; reruns give the same draw):
  data/llm/v1/pilot/sample.csv         order, week_start, permno, hand_id (first 100)
  data/llm/v1/pilot/docs_1000.parquet  the documents of all 1,000 firm-weeks (arms H0 and H1)
  results/private/hand_label_sheet.md  the system prompt, then the exact user message of each of the
                                       first 100 firm-weeks (masked), under its hand_id only
  results/private/hand_labels.csv      blank template; never overwritten once any label is filled in
The sheet shows no firm identifier, no date and no model output, so the hand labels stay blind; it is
written before any pilot request is sent.
ready / run / report (the pilot, once the key is in .env; hand labels are optional since 2026-11-24):
  ready    prints whether ANTHROPIC_API_KEY is set (never its value), the pilot files, the hand-label
           check, and the projected cost of the pilot and of the full runs from the current headline
           counts (results/p7_llm_cost_estimate.csv). Sends nothing.
  run      refuses unless the key is set (and, with --n-hand N > 0, N valid hand labels); then submits runs pilot_H0,
           pilot_H1 (docs_1000, variant m) and pilot_probe (notes/llm_probe_v1.md) through
           jobs/llm_label.py (cache, $100 cap, usage-limit stop), waits for the batches, collects
           them, writes the report and the spot check. Rerunning resends nothing already cached.
  report   from the cache, no API call. The full runs use H0 (Section C, 2026-11-24). Always: each
           arm's truncated / unparseable shares and tokens, H0-vs-H1 agreement, the probe's share
           correct, spend so far and the projected H0 full-run cost from the pilot's tokens, net of the
           pilot's H0 answers the full run reuses (results/p7_llm_pilot.csv; probe answers outside
           H001-H100 in results/private/probe_answers.csv). With hand labels (--n-hand N > 0): also
           the rule's verdict, whether H1 beats H0 by 5+ points of events micro-F1 (then a
           limitation) and each arm's agreement with the hand labels with 95% bootstrap intervals
           (results/p7_llm_pilot_agreement.csv). The full runs need the student's sign-off: nothing
           here starts them.
Logs to results/logs/llm_pilot.log.
"""
import argparse, json, logging, os, sys, warnings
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
PILOT = os.path.join(ROOT, 'data', 'llm', SPEC['llm']['sample_version'], 'pilot')   # the v1 draw, kept for v2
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
    """Validate the filled CSV against the schema for H001..H<n_hand> (None: the sheet's 100; 0: no
    hand labels, nothing read; rows after n_hand are ignored); log counts and every problem."""
    n_hand = SPEC['llm']['pilot']['n_hand'] if n_hand is None else n_hand
    if n_hand == 0:
        LOG.info('hand labels: none used (deferred, Section C 2026-11-24)')
        return {}, []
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


def pilot_dir(base, cfg, run_name, version=None):
    """Cache folder of a pilot run: the given version, else the version its answers come from (H1 and the
    probe keep their v1 answers under prompt v2, config carried_runs), else the current version."""
    return llm_label.run_dir(base, version or cfg.get('carried_runs', {}).get(run_name, cfg['version']), run_name)


def load_sample():
    return pd.read_csv(os.path.join(PILOT, 'sample.csv'), parse_dates=['week_start'])


def ready(cfg):
    """Readiness check; sends nothing. Returns True if `run` would start."""
    key = key_is_set()
    files = {f: os.path.exists(os.path.join(PILOT, f)) for f in ['sample.csv', 'docs_1000.parquet']}
    hand = cfg['pilot']['n_hand'] == 0 or os.path.exists(os.path.join(PRIVATE, 'hand_labels.csv'))
    labels = check_hand(PILOT, PRIVATE, cfg['pilot']['n_hand'])[0] if hand and all(files.values()) else {}
    est = cost_table(pd.read_parquet(DOCS), pd.read_parquet(os.path.join(PILOT, 'docs_1000.parquet')), cfg)
    est.to_csv(os.path.join(RESULTS, 'p7_llm_cost_estimate.csv'), index=False)
    LOG.info(f'ANTHROPIC_API_KEY set: {key}; pilot files: {files}; valid hand labels: {len(labels)} of {cfg["pilot"]["n_hand"]}')
    LOG.info('projected cost (output at max_tokens, an upper bound; input = characters / 4):\n' + est.round(2).to_string(index=False))
    ok = key and all(files.values()) and len(labels) == cfg['pilot']['n_hand']
    LOG.info('READY: run `python jobs/llm_pilot.py run`' if ok else 'NOT READY (see above)')
    return ok


def run(client, cfg, base=BASE, ledger=llm_label.LEDGER, wait=True):
    """The pilot: submit the runs in config pilot_runs (v1: H0, H1 and the probe; v2: H0 only), wait,
    collect, report. Refuses if ready() fails."""
    if not ready(cfg):
        raise SystemExit('pilot not started: fix the items above first')
    docs, sample = pd.read_parquet(os.path.join(PILOT, 'docs_1000.parquet')), load_sample()
    todo = cfg.get('pilot_runs', [*RUNS, 'pilot_probe'])
    jobs = {run_name: llm.requests_for_docs(docs, cfg['arms'][arm], 'm', cfg['max_headlines'])
            for run_name, arm in RUNS.items() if run_name in todo}
    if 'pilot_probe' in todo:
        jobs['pilot_probe'] = llm.probe_requests(docs, sample, cfg['arms'][cfg['probe']['arm']], cfg['max_headlines'], cfg['probe']['n'])
    arms = {**RUNS, 'pilot_probe': cfg['probe']['arm']}
    for run_name, reqs in jobs.items():
        llm_label.submit(client, reqs, llm_label.run_dir(base, cfg['version'], run_name), cfg, arms[run_name], 'm', ledger)
    for run_name in jobs:
        rdir = llm_label.run_dir(base, cfg['version'], run_name)
        if wait and not llm_label.wait_until_ended(client, rdir, every=60, timeout=24 * 3600):
            raise SystemExit(f'{run_name}: batches not ended after 24 hours; rerun `run` later (nothing is resent)')
        llm_label.collect(client, rdir, cfg, ledger)
    out = report(cfg, base, ledger)
    spot_check(cfg, base)
    return out


def reserved_keys(sample):
    """Firm-week keys (permno_YYYYMMDD) of H001..H100, reserved for blind hand labels: no AI answer
    for them is ever shown (Section C, 2026-11-24)."""
    res = sample[sample['order'] <= SPEC['llm']['pilot']['n_hand']]
    return {f'{int(r.permno)}_{pd.Timestamp(r.week_start):%Y%m%d}' for r in res.itertuples()}


def spot_pick(h0, sample, n, exclude=()):
    """n random answers (seed 35137) among the pilot firm-weeks outside H001..H100 and outside exclude."""
    h0 = h0.assign(key=h0['custom_id'].str.rsplit('_', n=1).str[0])
    pool = h0[~h0['key'].isin(reserved_keys(sample) | set(exclude))].sort_values('key')
    return pool.sample(min(n, len(pool)), random_state=SPEC['seed'])


def spot_check(cfg, base=BASE):
    """results/private/spot_check.md (v1) or spot_check_<version>.md: spot_n random H0 answers (seed
    35137) from pilot firm-weeks outside H001..H100, each after the exact masked user message the model
    saw. No firm identifier or date. Under a later prompt version the firm-weeks of the previous
    version's spot check are excluded too, so the new check is on unseen weeks (Section C, 2026-11-25)."""
    docs, sample, n = pd.read_parquet(os.path.join(PILOT, 'docs_1000.parquet')), load_sample(), cfg['pilot']['spot_n']
    prev = cfg.get('prev_version')
    seen = set(spot_pick(parsed_run(base, cfg, 'pilot_H0', llm.parse_record, prev), sample, n)['key']) if prev else set()
    pick = spot_pick(parsed_run(base, cfg, 'pilot_H0', llm.parse_record), sample, n, seen)
    groups, parts = docs.groupby(['week_start', 'permno']), [llm.SPOT_HEAD]
    for i, r in enumerate(pick.itertuples(), 1):
        permno, week = r.key.split('_')
        doc = groups.get_group((pd.Timestamp(week), int(permno)))
        msg = llm.user_message(llm.select_headlines(doc, cfg['max_headlines'], 'headline_masked'))
        answer = json.dumps(r.label, indent=1) if r.label is not None else '(no label)'
        parts.append(f'## S{i:02d} (status: {r.status})\n```\n{msg}\n```\nH0 answer:\n```json\n{answer}\n```\n')
    name = 'spot_check.md' if cfg['version'] == 'v1' else f'spot_check_{cfg["version"]}.md'
    with open(os.path.join(PRIVATE, name), 'w') as f:
        f.write('\n'.join(parts))
    LOG.info(f'spot check ({cfg["version"]}): {len(pick)} H0 answers outside H001-H{SPEC["llm"]["pilot"]["n_hand"]:03d}'
             f'{" and the previous spot check" if seen else ""} -> results/private/{name}')
    return pick['key'].tolist()


def parsed_run(base, cfg, run_name, parse, version=None):
    recs = llm_label.best_records(pilot_dir(base, cfg, run_name, version)).values()
    return pd.DataFrame([parse(r) for r in recs])


def report(cfg, base=BASE, ledger=llm_label.LEDGER):
    """Pilot report from the cache (no API call): rule, agreement, probe, spend, projected full run."""
    h0, h1 = parsed_run(base, cfg, 'pilot_H0', llm.parse_record), parsed_run(base, cfg, 'pilot_H1', llm.parse_record)
    hand, problems = check_hand(PILOT, PRIVATE, cfg['pilot']['n_hand'])
    lab = lambda p: {k.rsplit('_', 1)[0]: v for k, v in zip(p['custom_id'], p['label']) if v is not None}
    a01 = llm.agreement(lab(h0), lab(h1))
    prev = cfg.get('prev_version')                               # v2: how much did the clarifications change H0?
    a_prev = llm.agreement(lab(h0), lab(parsed_run(base, cfg, 'pilot_H0', llm.parse_record, prev))) if prev else {}
    q0, q1 = llm.arm_quality(h0), llm.arm_quality(h1)
    human = hand_comparison(h0, h1, hand, cfg, lab) if hand else {'hand_labels': 'deferred (Section C, 2026-11-24)'}
    aliases = pd.concat([pd.read_csv(os.path.join(ROOT, 'data', 'interim', f), parse_dates=['valid_from'])
                         for f in ['aliases.csv', 'aliases_derived.csv']], ignore_index=True)
    info = pd.read_parquet(os.path.join(ROOT, 'data', 'clean', 'info.parquet'), columns=['permno', 'ticker']).dropna()
    tickers = info.assign(ticker=info['ticker'].str.upper()).groupby('permno')['ticker'].apply(set).to_dict()
    probe = llm.score_probe(parsed_run(base, cfg, 'pilot_probe', llm.parse_probe), aliases, tickers)
    reserved = reserved_keys(load_sample())                       # H001-H100: never shown (Section C, 2026-11-24)
    probe[~probe['custom_id'].str.rsplit('_', n=1).str[0].isin(reserved)].to_csv(os.path.join(PRIVATE, 'probe_answers.csv'), index=False)
    led = llm_label.read_ledger(ledger)
    arm = cfg['full_run_arm']                                    # H0, fixed (Section C, 2026-11-24)
    n_full = int(pd.read_parquet(DOCS, columns=['week_start', 'permno']).drop_duplicates().shape[0])
    n_reused = len(llm_label.done_ids(llm_label.run_dir(base, cfg['version'], f'pilot_{arm}')))
    full = llm_label.projected_cost(n_full - n_reused, arm, cfg['arms'][arm], cfg, led)
    bad0 = q0['truncated'] + q0['unparseable']
    out = {'prompt_version': cfg['version'], 'h1_and_probe_from': cfg.get('carried_runs', {}).get('pilot_H1', cfg['version']),
           'full_run_arm': arm, 'hand_labels_valid': len(hand), **human,
           **{f'{a}_{k}': q[k] for a, q in [('h0', q0), ('h1', q1)]
              for k in ['n', 'truncated', 'unparseable', 'mean_input_tokens', 'mean_output_tokens']},
           'h0_bad_share': bad0, 'h0_bad_share_over_limit': bool(bad0 > cfg['pilot']['h0_max_bad_share']),
           'h0_vs_h1_events_micro_f1': a01['events_micro_f1'], 'h0_vs_h1_uncertainty_within1': a01['uncertainty_within1'],
           **({f'h0_vs_{prev}_h0_events_micro_f1': a_prev['events_micro_f1'],
               f'h0_vs_{prev}_h0_uncertainty_within1': a_prev['uncertainty_within1']} if prev else {}),
           **{f'h0_share_{e}': event_share(h0, e) for e in CHANGED_EVENTS},
           **({f'{prev}_h0_share_{e}': event_share(parsed_run(base, cfg, 'pilot_H0', llm.parse_record, prev), e)
               for e in CHANGED_EVENTS} if prev else {}),
           **{f'probe_{k}': v for k, v in llm.probe_summary(probe).items()},
           'spend_usd': float(led['cost_usd'].sum()), 'full_run_requests': n_full,
           'full_run_reused_from_pilot': n_reused, 'full_run_projected_usd': full}
    pd.Series(out).to_frame('value').to_csv(os.path.join(RESULTS, 'p7_llm_pilot.csv'))
    LOG.info('pilot report:\n' + pd.Series(out).to_string())
    LOG.info('Full runs need the student\'s sign-off (CLAUDE.md); nothing was started.')
    return out


CHANGED_EVENTS = ['management_change', 'routine_other']        # the events prompt v2's clarifications touch


def event_share(parsed, event):
    """Share of an arm's parsed labels that tag `event`."""
    labs = [l for l in parsed['label'] if l is not None]
    return sum(event in l['events'] for l in labs) / max(len(labs), 1)


def label_spread(parsed):
    """Degeneracy measures of one arm's pilot labels (ok answers): distinct event types, distinct
    uncertainty values, and the share of firm-weeks covered by the single most common identical label."""
    labs = [l for l in parsed['label'] if l is not None]
    canon = pd.Series([json.dumps({**l, 'events': sorted(l['events'])}, sort_keys=True) for l in labs])
    return {'n_labels': len(labs), 'event_types': len({e for l in labs for e in l['events']}),
            'uncertainty_values': len({l['uncertainty'] for l in labs}),
            'top_label_share': float(canon.value_counts(normalize=True).iloc[0]) if len(canon) else 1.0}


def gate(cfg, out, base=BASE):
    """The pre-approved full run's gates (Section C, 2026-11-24, overnight rules), from the pilot report
    out and the cached H0 labels. Writes results/p7_llm_gate.csv; returns (all passed, table)."""
    g, spread = cfg['gate'], label_spread(parsed_run(base, cfg, 'pilot_H0', llm.parse_record))
    rows = [('H0 truncated + unparseable share', out['h0_bad_share'], '<=', g['max_bad_share']),
            ('projected full-run cost, $ (pilot tokens, net of reuse)', out['full_run_projected_usd'], '<=', g['max_full_usd']),
            ('distinct event types in H0 labels', spread['event_types'], '>=', g['min_event_types']),
            ('distinct uncertainty values in H0 labels', spread['uncertainty_values'], '>=', g['min_uncertainty_values']),
            ('share of the most common identical H0 label', spread['top_label_share'], '<=', g['max_top_label_share']),
            ('recognition probe share correct', out['probe_share_correct'], '<=', g['max_probe_share'])]
    t = pd.DataFrame(rows, columns=['gate', 'value', 'rule', 'limit'])
    t['pass'] = [v <= lim if r == '<=' else v >= lim for v, r, lim in zip(t['value'], t['rule'], t['limit'])]
    t.to_csv(os.path.join(RESULTS, 'p7_llm_gate.csv'), index=False)
    LOG.info('full-run gates:\n' + t.to_string(index=False))
    return bool(t['pass'].all()), t


def hand_comparison(h0, h1, hand, cfg, lab):
    """Everything that needs hand labels: the frozen rule's verdict (it no longer sets the full-run arm),
    the H1 limitation flag and each arm's agreement with the hand labels with bootstrap intervals
    (results/p7_llm_pilot_agreement.csv). From the cache only."""
    rule_arm, ev = llm.choose_thinking_arm(h0, h1, hand, cfg['pilot'])
    ci = llm.agreement_ci(lab(h0), lab(h1), hand, cfg['pilot']['n_boot'], SPEC['seed'], cfg['pilot']['ci_level'])
    ci.to_csv(os.path.join(RESULTS, 'p7_llm_pilot_agreement.csv'), index=False)
    return {'rule_would_choose': rule_arm, 'rule_reasons': '; '.join(ev['reasons']) or 'none',
            'h1_beats_h0_by_margin_micro_f1': bool(ev['gain_pp']['events_micro_f1'] >= cfg['pilot']['h1_margin_pp'] - 1e-9),
            **{f'h1_minus_h0_pp_{k}': v for k, v in ev['gain_pp'].items()},
            **{f'{r.arm.replace(" - ", "_minus_")}_{r.metric}_{c}': getattr(r, c)
               for r in ci.itertuples() for c in ['estimate', 'ci_lo', 'ci_hi']}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sample', 'check-hand', 'ready', 'run', 'report', 'spot-check', 'gate'])
    ap.add_argument('--n-hand', type=int, default=SPEC['llm']['pilot']['n_hand_default'],
                    help='hand labels to use: H001..H<n> (0 = none, the default; at most the 100 on the sheet)')
    a = ap.parse_args(argv)
    if not 0 <= a.n_hand <= SPEC['llm']['pilot']['n_hand']:
        ap.error(f'--n-hand must be between 0 and {SPEC["llm"]["pilot"]["n_hand"]}')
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
        load_dotenv(os.path.join(ROOT, '.env'))         # before the client is built: it reads ANTHROPIC_API_KEY
        try:
            return run(anthropic.Anthropic(max_retries=0), cfg)     # no automatic retries
        except (llm_label.CostCapExceeded, llm_label.UsageLimitStop) as e:
            LOG.error(f'STOPPED: {type(e).__name__}: {e}; state is saved')
            sys.exit(2)
    if a.cmd == 'report':
        return report(cfg)
    if a.cmd == 'spot-check':
        return spot_check(cfg)
    if a.cmd == 'gate':
        return gate(cfg, report(cfg))[0]
    return check_hand(PILOT, PRIVATE, a.n_hand)


if __name__ == '__main__':
    main()
