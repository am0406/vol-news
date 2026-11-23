"""Resumable LLM labeling through the Message Batches API (notes/llm_prompt_v1.md).

  python jobs/llm_label.py submit  --run m --arm H0 --variant m --docs data/interim/docs.parquet [--limit N]
  python jobs/llm_label.py poll    --run m
  python jobs/llm_label.py collect --run m
  python jobs/llm_label.py summary --run m --arm H0
  python jobs/llm_label.py smoke   # 5 synthetic firm-weeks through H0 and H1 (needs ANTHROPIC_API_KEY)

Cache: data/llm/v1/<run>/batch_<id>.jsonl (one JSON result per line, keyed by custom_id) and
data/llm/v1/<run>/state.json (every submitted batch, its custom_ids, whether it was collected).
A request is never resent if a final result is cached (ok, truncated, refusal, unparseable) or its
batch is still in flight; errored / expired / canceled results are resent on the next submit.
The state file is written after every batch is created, so a crash cannot lose a submitted batch.
At most 100,000 requests and 200 MB per batch, and at most 200,000 requests queued.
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


def submit(client, requests, rdir, limits):
    """Create batches for every request not cached and not in flight; returns the number sent."""
    state = load_state(rdir)
    skip = done_ids(rdir) | {c for b in in_flight(state) for c in b['custom_ids']}
    todo = [r for r in requests if r['custom_id'] not in skip]
    queued, sent = sum(len(b['custom_ids']) for b in in_flight(state)), 0
    LOG.info(f'{len(requests):,} requests: {len(requests) - len(todo):,} cached or in flight, {len(todo):,} to send')
    for part in chunks(todo, limits['max_batch_requests'], limits['max_batch_bytes']):
        if queued + len(part) > limits['max_queued']:
            LOG.info(f'queue limit {limits["max_queued"]:,} reached: collect, then submit again')
            break
        batch = client.messages.batches.create(requests=part)
        state['batches'].append({'id': batch.id, 'custom_ids': [r['custom_id'] for r in part],
                                 'status': batch.processing_status, 'collected': False})
        save_state(rdir, state)
        queued, sent = queued + len(part), sent + len(part)
        LOG.info(f'batch {batch.id}: {len(part):,} requests submitted')
    return sent


def poll(client, rdir):
    """Refresh the processing status of every batch not yet collected."""
    state = load_state(rdir)
    for b in in_flight(state):
        b['status'] = client.messages.batches.retrieve(b['id']).processing_status
    save_state(rdir, state)
    return {b['id']: b['status'] for b in in_flight(state)}


def collect(client, rdir):
    """Write the results of every ended batch to batch_<id>.jsonl; returns the number of results."""
    state, n = load_state(rdir), 0
    for b in in_flight(state):
        if client.messages.batches.retrieve(b['id']).processing_status != 'ended':
            continue
        tmp = os.path.join(rdir, f'batch_{b["id"]}.jsonl.tmp')
        with open(tmp, 'w') as f:
            for res in client.messages.batches.results(b['id']):    # any order: keyed by custom_id
                f.write(json.dumps(res.to_dict()) + '\n')
                n += 1
        os.replace(tmp, os.path.join(rdir, f'batch_{b["id"]}.jsonl'))
        b['collected'], b['status'] = True, 'ended'
        save_state(rdir, state)
    LOG.info(f'collected {n:,} results')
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


def summary(rdir, model, prices):
    """Status counts, tokens and cost over the best cached result per custom_id."""
    parsed = pd.DataFrame([llm.parse_record(r) for r in best_records(rdir).values()])
    if parsed.empty:
        return {'n': 0}
    tin, tout = int(parsed['input_tokens'].sum()), int(parsed['output_tokens'].sum())
    return {'n': len(parsed), **parsed['status'].value_counts().to_dict(),
            'input_tokens': tin, 'output_tokens': tout,
            'mean_output_tokens': tout / max((parsed['output_tokens'] > 0).sum(), 1),
            'cost_usd': llm.cost(tin, tout, model, prices)}


def wait_until_ended(client, rdir, every=20, timeout=3600):
    start = time.time()
    while time.time() - start < timeout:
        statuses = poll(client, rdir)
        if all(s == 'ended' for s in statuses.values()):
            return True
        time.sleep(every)
    return False


def smoke(client, spec, base):
    """Send 5 synthetic firm-weeks through arms H0 and H1; print status counts, tokens and cost."""
    docs, _ = build_docs(make_synthetic_raw(spec['seed'], spec), spec)
    keys = docs[['week_start', 'permno']].drop_duplicates().head(5)
    five = docs.merge(keys, on=['week_start', 'permno'])
    cfg, out = spec['llm'], {}
    for arm in ['H0', 'H1']:
        rdir = run_dir(base, cfg['version'], f'smoke_{arm}')
        reqs = llm.requests_for_docs(five, cfg['arms'][arm], 'm', cfg['max_headlines'])
        submit(client, reqs, rdir, cfg)
        wait_until_ended(client, rdir)
        collect(client, rdir)
        out[arm] = summary(rdir, cfg['arms'][arm]['model'], cfg['batch_price'])
        LOG.info(f'smoke {arm}: {out[arm]}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['submit', 'poll', 'collect', 'summary', 'smoke'])
    ap.add_argument('--run'), ap.add_argument('--arm', default='H0'), ap.add_argument('--variant', default='m')
    ap.add_argument('--docs'), ap.add_argument('--limit', type=int)
    ap.add_argument('--base', default=os.path.join(ROOT, 'data', 'llm'))
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, 'results', 'logs'), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(os.path.join(ROOT, 'results', 'logs', 'llm_label.log')), logging.StreamHandler()])
    load_dotenv(os.path.join(ROOT, '.env'))
    client, cfg = anthropic.Anthropic(), SPEC['llm']
    if a.cmd == 'smoke':
        return smoke(client, SPEC, a.base)
    rdir = run_dir(a.base, cfg['version'], a.run)
    if a.cmd == 'submit':
        docs = pd.read_parquet(a.docs)
        reqs = llm.requests_for_docs(docs, cfg['arms'][a.arm], a.variant, cfg['max_headlines'])
        return submit(client, reqs[:a.limit] if a.limit else reqs, rdir, cfg)
    if a.cmd == 'poll':
        return poll(client, rdir)
    if a.cmd == 'collect':
        return collect(client, rdir)
    print(summary(rdir, cfg['arms'][a.arm]['model'], cfg['batch_price']))


if __name__ == '__main__':
    main()
