"""Resumable LLM labeling through the Message Batches API (notes/llm_prompt_v2.md), under a cost cap.

  python jobs/llm_label.py submit  --run m --arm H0 --variant m [--docs data/clean/docs.parquet] [--limit N]
                                   [--reuse pilot_H0]   # default for a full H0 / m run (config full_run_reuse)
  python jobs/llm_label.py waves   --run m --arm H0 --variant m   # submit, wait, collect, repeat until all cached
  python jobs/llm_label.py poll    --run m
  python jobs/llm_label.py collect --run m
  python jobs/llm_label.py summary --run m --arm H0
  python jobs/llm_label.py smoke   # 5 synthetic firm-weeks through H0 and H1 (needs ANTHROPIC_API_KEY)

Cache: data/llm/<version>/<run>/batch_<id>.jsonl (one JSON result per line, keyed by custom_id) and
data/llm/<version>/<run>/state.json (every submitted batch: custom_ids, arm, variant, projected cost,
whether it was collected). A request is never resent if a final result is cached (ok, truncated,
refusal, unparseable) or its batch is still in flight; errored / expired / canceled results are resent
on the next submit. The state file is written after every batch is created.
Reuse (Section C, 2026-11-24): with --reuse, a request whose identical request (same fingerprint,
llm.request_sha, stored per batch in state.json) already has a final answer in another run is not
sent; state['reused'] records where it lives and run_records() reads it from there.
At most 100,000 requests and 200 MB per batch, and at most 200,000 requests queued.

Cost cap (decisions.md "LLM design": $100 over the pilot and every full run):
- Ledger results/logs/llm_cost.csv: one row per collected batch (batch id, run, arm, variant, model,
  requests, input tokens, output tokens including thinking, cost at config batch prices).
- Before each batch is created, its cost is projected (requests x the arm's mean tokens per request
  in the ledger, i.e. the pilot's; before any data, the config prior with output at max_tokens).
  If ledger spend + projections of batches still in flight + this projection > the cap, nothing is
  sent: CostCapExceeded, state saved, spend reported.
- The API error "You have reached your specified API usage limits" is a hard stop: state saved,
  spend reported, exit. So is a billing error (HTTP 402, e.g. credit used up). Neither is ever
  retried (the client is built with max_retries=0, and nothing in this job retries).
Logs go to results/logs/llm_label.log. The API key comes from .env (ANTHROPIC_API_KEY).
"""
import argparse, json, logging, os, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
pd.options.mode.copy_on_write = True
warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
import anthropic
from dotenv import load_dotenv
from vn import llm
from vn.config import SPEC
from vn.docs import build_docs
from vn.synth import make_synthetic_raw

LOG = logging.getLogger('llm_label')
LEDGER = os.path.join(ROOT, 'results', 'logs', 'llm_cost.csv')
LEDGER_COLS = ['batch_id', 'run', 'arm', 'variant', 'model', 'requests', 'input_tokens',
               'output_tokens', 'cost_usd', 'version']     # version added 2026-11-25 (earlier rows: v1)
USAGE_LIMIT = 'reached your specified API usage limits'
QUEUE_FULL = 'in the middle of processing has exceeded'   # HTTP 429: too many batch requests in flight (wait)


class CostCapExceeded(Exception):
    """A batch would take spend over the cap: nothing was sent."""


class UsageLimitStop(Exception):
    """The API reported that the account's usage limit is reached (or a 402 billing error): stop,
    never retry."""


def run_dir(base, version, run):
    path = os.path.join(base, version, run)
    os.makedirs(path, exist_ok=True)
    return path


def load_state(rdir):
    p = os.path.join(rdir, 'state.json')
    return json.load(open(p)) if os.path.exists(p) else {'batches': []}


def save_state(rdir, state):
    tmp = os.path.join(rdir, 'state.json.tmp')
    json.dump(state, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(rdir, 'state.json'))          # atomic: never a half-written state


def cached_records(rdir):
    """Every cached result (dicts), in file order."""
    for name in sorted(os.listdir(rdir)):
        if name.startswith('batch_') and name.endswith('.jsonl'):
            with open(os.path.join(rdir, name)) as f:
                yield from (json.loads(line) for line in f if line.strip())


def done_ids(rdir):
    """custom_ids with a final cached result (anything but errored / expired / canceled)."""
    return {r['custom_id'] for r in cached_records(rdir) if r['result']['type'] not in llm.RETRY}


def in_flight(state):
    return [b for b in state['batches'] if not b['collected']]


def chunks(requests, max_n, max_bytes):
    """Split requests into batches of at most max_n requests and max_bytes of JSON."""
    out, cur, size = [], [], 0
    for r in requests:
        n = len(json.dumps(r))
        if cur and (len(cur) >= max_n or size + n > max_bytes):
            out.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += n
    return out + ([cur] if cur else [])


# ---- cost ledger and projection ------------------------------------------------------------------
def read_ledger(path):
    """The ledger; rows written before the version column existed (2026-11-25) are all prompt v1."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=LEDGER_COLS)
    led = pd.read_csv(path)
    return led.assign(version=led['version'].fillna('v1')) if 'version' in led else led.assign(version='v1')


def append_ledger(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    if not new and 'version' not in pd.read_csv(path, nrows=0).columns:   # old file: add the column once
        read_ledger(path)[LEDGER_COLS].to_csv(path, index=False)
    pd.DataFrame([row], columns=LEDGER_COLS).to_csv(path, mode='a', header=new, index=False)


def mean_tokens(ledger, arm_name, arm, cfg):
    """Mean (input, output) tokens per request of this arm in the ledger rows of the current prompt
    version (the pilot's; smoke runs on synthetic text left out); before any such data, the config prior
    with output at max_tokens (an upper bound)."""
    rows = ledger[(ledger['arm'] == arm_name) & ~ledger['run'].astype(str).str.startswith('smoke')]
    rows = rows[rows['version'] == cfg['version']] if 'version' in rows else rows
    if len(rows) and rows['requests'].sum() > 0:
        n = rows['requests'].sum()
        return rows['input_tokens'].sum() / n, rows['output_tokens'].sum() / n
    return cfg['prior_input_tokens'], arm['max_tokens']


def projected_cost(n_requests, arm_name, arm, cfg, ledger):
    tin, tout = mean_tokens(ledger, arm_name, arm, cfg)
    return llm.cost(n_requests * tin, n_requests * tout, arm['model'], cfg['batch_price'])


def check_cap(n_requests, arm_name, arm, cfg, ledger_path, base):
    """Raise CostCapExceeded if spend + in-flight projections + this batch's projection > cap."""
    ledger = read_ledger(ledger_path)
    spent = float(ledger['cost_usd'].sum())
    pending = sum(b.get('projected_usd', 0.0) for st in all_states(base) for b in in_flight(st))
    proj = projected_cost(n_requests, arm_name, arm, cfg, ledger)
    if spent + pending + proj > cfg['cost_cap_usd']:
        raise CostCapExceeded(f'batch of {n_requests:,} {arm_name} requests projected at ${proj:.2f}; '
                              f'spent ${spent:.2f} + in flight ${pending:.2f} would exceed the '
                              f'${cfg["cost_cap_usd"]:.2f} cap. Nothing was sent.')
    return proj


def all_states(base):
    """state.json of every run under base (in-flight batches of all runs count against the cap)."""
    for dirpath, _, files in os.walk(base):
        if 'state.json' in files:
            yield load_state(dirpath)


def api(fn, *args, **kwargs):
    """One API call; the usage-limit error and a 402 billing error become UsageLimitStop (never retried)."""
    try:
        return fn(*args, **kwargs)
    except anthropic.APIStatusError as e:
        limit = USAGE_LIMIT in str(e) or USAGE_LIMIT in str(getattr(e, 'api_message', ''))
        if limit or e.status_code == 402:
            raise UsageLimitStop(str(e)) from e
        raise


# ---- submit / poll / collect -----------------------------------------------------------------------
def reusable(reuse_dirs, requests, arm_name, variant, model):
    """{custom_id: source run} for requests that another run (e.g. pilot_H0) already sent with the
    same arm, variant and model and an identical request (llm.request_sha), and that have a final
    cached answer there. Never resend a cached request (CLAUDE.md, Section C 2026-11-24)."""
    want, out = {r['custom_id']: llm.request_sha(r) for r in requests}, {}
    for src in reuse_dirs:
        done = done_ids(src)
        for b in load_state(src)['batches']:
            if (b['arm'], b['variant'], b['model']) != (arm_name, variant, model) or 'request_sha' not in b:
                continue
            for cid, sha in zip(b['custom_ids'], b['request_sha']):
                if cid in done and want.get(cid) == sha:
                    out.setdefault(cid, os.path.basename(src))
    return out


def submit(client, requests, rdir, cfg, arm_name, variant, ledger_path=LEDGER, reuse=()):
    """Create batches for every request not cached, not in flight and not reusable from the runs in
    reuse (sibling run folders), each checked against the cap first; returns the number of requests
    sent. Reused ids are recorded in state['reused'] so run_records() reads them from their source."""
    arm, base, state = cfg['arms'][arm_name], os.path.dirname(rdir), load_state(rdir)
    skip = done_ids(rdir) | {c for b in in_flight(state) for c in b['custom_ids']} | set(state.get('reused', {}))
    todo = [r for r in requests if r['custom_id'] not in skip]     # cached, in flight, or reused earlier
    if reuse:
        srcs = [os.path.join(base, s) for s in reuse]
        if missing := [s for s in srcs if not os.path.isdir(s)]:
            raise FileNotFoundError(f'reuse run(s) not found: {missing}')
        found = reusable(srcs, todo, arm_name, variant, arm['model'])
        state['reused'] = {**state.get('reused', {}), **found}
        save_state(rdir, state)
        todo = [r for r in todo if r['custom_id'] not in state['reused']]
        LOG.info(f'{len(found):,} requests reused from {", ".join(reuse)} (identical request, final answer cached)')
    queued, sent = sum(len(b['custom_ids']) for b in in_flight(state)), 0
    LOG.info(f'{len(requests):,} requests: {len(requests) - len(todo):,} cached or in flight, {len(todo):,} to send')
    for part in chunks(todo, cfg['max_batch_requests'], cfg['max_batch_bytes']):
        if queued + len(part) > cfg['max_queued']:
            LOG.info(f'queue limit {cfg["max_queued"]:,} reached: collect, then submit again')
            break
        proj = check_cap(len(part), arm_name, arm, cfg, ledger_path, base)
        try:
            batch = api(client.messages.batches.create, requests=part)
        except anthropic.RateLimitError as e:
            if QUEUE_FULL not in str(e):
                raise
            LOG.info('the account\'s limit on requests in processing is reached: collect, then submit again')
            break
        state['batches'].append({'id': batch.id, 'custom_ids': [r['custom_id'] for r in part],
                                 'request_sha': [llm.request_sha(r) for r in part],
                                 'arm': arm_name, 'variant': variant, 'model': arm['model'],
                                 'projected_usd': proj, 'status': batch.processing_status, 'collected': False})
        save_state(rdir, state)
        queued, sent = queued + len(part), sent + len(part)
        LOG.info(f'batch {batch.id}: {len(part):,} requests submitted (projected ${proj:.2f})')
    return sent


def poll(client, rdir):
    """Refresh the processing status of every batch not yet collected."""
    state = load_state(rdir)
    for b in in_flight(state):
        b['status'] = api(client.messages.batches.retrieve, b['id']).processing_status
    save_state(rdir, state)
    return {b['id']: b['status'] for b in in_flight(state)}


def batch_usage(results):
    """Input and output tokens (thinking included in output) summed over succeeded results."""
    tin = tout = 0
    for r in results:
        if r['result']['type'] == 'succeeded':
            tin += r['result']['message']['usage']['input_tokens']
            tout += r['result']['message']['usage']['output_tokens']
    return tin, tout


def collect(client, rdir, cfg, ledger_path=LEDGER):
    """Write every ended batch to batch_<id>.jsonl and its ledger row; returns the number of results."""
    state, n = load_state(rdir), 0
    for b in in_flight(state):
        if api(client.messages.batches.retrieve, b['id']).processing_status != 'ended':
            continue
        results = [res.to_dict() for res in api(client.messages.batches.results, b['id'])]  # any order
        tmp = os.path.join(rdir, f'batch_{b["id"]}.jsonl.tmp')
        with open(tmp, 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in results)
        os.replace(tmp, os.path.join(rdir, f'batch_{b["id"]}.jsonl'))
        tin, tout = batch_usage(results)
        append_ledger(ledger_path, {'batch_id': b['id'], 'run': os.path.basename(rdir), 'arm': b['arm'],
                                    'variant': b['variant'], 'model': b['model'], 'requests': len(results),
                                    'input_tokens': tin, 'output_tokens': tout,
                                    'cost_usd': llm.cost(tin, tout, b['model'], cfg['batch_price']),
                                    'version': os.path.basename(os.path.dirname(rdir))})
        b['collected'], b['status'] = True, 'ended'
        save_state(rdir, state)
        n += len(results)
    LOG.info(f'collected {n:,} results; ledger spend ${read_ledger(ledger_path)["cost_usd"].sum():.2f}')
    return n


def best_records(rdir):
    """One cached result per custom_id: a final one (succeeded) if any exists, otherwise the last
    retryable one. Batch ids do not sort by time, so file order must not let an old errored record
    hide a later successful resend."""
    best = {}
    for r in cached_records(rdir):
        old = best.get(r['custom_id'])
        if old is None or old['result']['type'] in llm.RETRY:
            best[r['custom_id']] = r
    return best


def run_records(rdir):
    """best_records(rdir) plus the answers this run reused from other runs (state['reused']), read
    from their source run folder. Use this, not best_records, to build a label block."""
    best, reused = best_records(rdir), load_state(rdir).get('reused', {})
    for src in sorted(set(reused.values())):
        theirs = best_records(os.path.join(os.path.dirname(rdir), src))
        for cid in (c for c, s in reused.items() if s == src):
            if cid not in best or best[cid]['result']['type'] in llm.RETRY:
                best[cid] = theirs[cid]
    return best


def summary(rdir, model, prices):
    """Status counts, tokens and cost over the best cached result per custom_id (reused ones included;
    their cost was paid in the source run)."""
    parsed = pd.DataFrame([llm.parse_record(r) for r in run_records(rdir).values()])
    if parsed.empty:
        return {'n': 0}
    tin, tout = int(parsed['input_tokens'].sum()), int(parsed['output_tokens'].sum())
    return {'n': len(parsed), **parsed['status'].value_counts().to_dict(),
            'input_tokens': tin, 'output_tokens': tout,
            'mean_output_tokens': tout / max((parsed['output_tokens'] > 0).sum(), 1),
            'cost_usd': llm.cost(tin, tout, model, prices)}


def waves(client, requests, rdir, cfg, arm_name, variant, ledger_path=LEDGER, reuse=(), every=60, timeout=24 * 3600,
          max_waves=10):
    """Full run under the queue limit: submit what fits, wait for those batches, collect, and repeat until
    nothing is left to send and nothing is in flight (each submit checks the cost cap; errored or expired
    answers are resent on the next pass). Returns the number of waves."""
    n = 0
    while True:
        sent = submit(client, requests, rdir, cfg, arm_name, variant, ledger_path, reuse)
        if not sent and not in_flight(load_state(rdir)):
            LOG.info(f'waves: done after {n} wave(s); nothing left to send')
            return n
        if n == max_waves:
            raise SystemExit(f'waves: still requests to send after {max_waves} waves (errors?): check the log')
        n += 1
        if not wait_until_ended(client, rdir, every=every, timeout=timeout):
            raise SystemExit('waves: batches not ended in time; rerun `waves` later (nothing is resent)')
        collect(client, rdir, cfg, ledger_path)


def wait_until_ended(client, rdir, every=20, timeout=3600):
    start = time.time()
    while time.time() - start < timeout:
        statuses = poll(client, rdir)
        if all(s == 'ended' for s in statuses.values()):
            return True
        time.sleep(every)
    return False


def smoke(client, spec, base, ledger_path=LEDGER):
    """Send 5 synthetic firm-weeks through arms H0 and H1; print status counts, tokens and cost."""
    docs, _ = build_docs(make_synthetic_raw(spec['seed'], spec), spec)
    keys = docs[['week_start', 'permno']].drop_duplicates().head(5)
    five = docs.merge(keys, on=['week_start', 'permno'])
    cfg, out = spec['llm'], {}
    for arm in ['H0', 'H1']:
        rdir = run_dir(base, cfg['version'], f'smoke_{arm}')
        reqs = llm.requests_for_docs(five, cfg['arms'][arm], 'm', cfg['max_headlines'])
        submit(client, reqs, rdir, cfg, arm, 'm', ledger_path)
        wait_until_ended(client, rdir)
        collect(client, rdir, cfg, ledger_path)
        out[arm] = summary(rdir, cfg['arms'][arm]['model'], cfg['batch_price'])
        LOG.info(f'smoke {arm}: {out[arm]}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['submit', 'waves', 'poll', 'collect', 'summary', 'smoke'])
    ap.add_argument('--run'), ap.add_argument('--arm', default='H0'), ap.add_argument('--variant', default='m')
    ap.add_argument('--docs', default=os.path.join(ROOT, 'data', 'clean', 'docs.parquet'))
    ap.add_argument('--limit', type=int)
    ap.add_argument('--reuse', nargs='*', default=None,
                    help="sibling runs whose identical cached answers are reused; default config full_run_reuse "
                         "(pilot_H0) for the full-run arm, variant m; pass --reuse with no name to turn it off")
    ap.add_argument('--base', default=os.path.join(ROOT, 'data', 'llm'))
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'llm_label.log')), logging.StreamHandler()])
    load_dotenv(os.path.join(ROOT, '.env'))
    client, cfg = anthropic.Anthropic(max_retries=0), SPEC['llm']     # no automatic retries
    try:
        return run_command(a, client, cfg)
    except (CostCapExceeded, UsageLimitStop) as e:
        LOG.error(f'STOPPED: {type(e).__name__}: {e}')
        LOG.error(f'spend so far (ledger): ${read_ledger(LEDGER)["cost_usd"].sum():.2f}; state is saved')
        sys.exit(2)


def default_reuse(a, cfg):
    """Runs to reuse answers from: --reuse if given; otherwise config full_run_reuse (pilot_H0) when
    this is a full run (not a pilot_* run) with the full-run arm and variant m and those run folders
    exist, so a plain submit never resends the pilot's cached answers."""
    if a.reuse is not None:
        return a.reuse
    full = not a.run.startswith('pilot') and a.arm == cfg['full_run_arm'] and a.variant == 'm'
    found = [r for r in cfg['full_run_reuse'] if r != a.run and os.path.isdir(os.path.join(a.base, cfg['version'], r))]
    if full and len(found) < len(cfg['full_run_reuse']):
        LOG.warning(f'no cached run to reuse among {cfg["full_run_reuse"]} (has the pilot run?)')
    return found if full else []


def run_command(a, client, cfg):
    if a.cmd == 'smoke':
        return smoke(client, SPEC, a.base, LEDGER)
    rdir = run_dir(a.base, cfg['version'], a.run)
    if a.cmd == 'submit':
        docs = pd.read_parquet(a.docs)
        reqs = llm.requests_for_docs(docs, cfg['arms'][a.arm], a.variant, cfg['max_headlines'])
        return submit(client, reqs[:a.limit] if a.limit else reqs, rdir, cfg, a.arm, a.variant, LEDGER, default_reuse(a, cfg))
    if a.cmd == 'waves':
        docs = pd.read_parquet(a.docs)
        reqs = llm.requests_for_docs(docs, cfg['arms'][a.arm], a.variant, cfg['max_headlines'])
        return waves(client, reqs[:a.limit] if a.limit else reqs, rdir, cfg, a.arm, a.variant, LEDGER, default_reuse(a, cfg))
    if a.cmd == 'poll':
        return poll(client, rdir)
    if a.cmd == 'collect':
        return collect(client, rdir, cfg, LEDGER)
    print(summary(rdir, cfg['arms'][a.arm]['model'], cfg['batch_price']))


if __name__ == '__main__':
    main()
