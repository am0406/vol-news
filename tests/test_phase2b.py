"""Phase 2b pieces (LLM requests/caching/parsing, embeddings) on SYNTHETIC documents. The Batches API
is replaced by a fake client: nothing is sent. The live smoke test runs only if .env holds
ANTHROPIC_API_KEY. Run: .venv/bin/python -m pytest tests/test_phase2b.py -v -s
"""
import json, os, re
from types import SimpleNamespace
import numpy as np, pandas as pd, pytest
from anthropic import transform_schema

from vn.config import SPEC
from vn import llm
from vn.synth import make_synthetic_raw
from vn.docs import build_docs
from vn.embed import embed_with_cache, weekly_means
import anthropic
import llm_label, embed as embed_job

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = SPEC['llm']['arms']


@pytest.fixture(scope='session')
def docs():
    return build_docs(make_synthetic_raw(SPEC['seed'], SPEC), SPEC)[0]


# ---- prompts and requests ----------------------------------------------------------------------------
def test_system_prompt_and_schema_match_the_spec():
    prompt = lambda v: open(os.path.join(ROOT, 'notes', f'llm_prompt_{v}.md')).read().split(
        '## System prompt\n```\n', 1)[1].split('\n```', 1)[0]
    assert llm.SYSTEM_M_V1 == prompt('v1')            # v1 kept verbatim for the record
    assert llm.SYSTEM_M == prompt('v2')               # the prompt in use (Section C, 2026-11-25)
    spec = open(os.path.join(ROOT, 'notes', 'llm_prompt_v2.md')).read()
    assert llm.SYSTEM_M.count(llm.MASK_SENTENCE) == 1
    assert llm.SYSTEM['u'] != llm.SYSTEM_M and llm.SYSTEM['u'].replace(llm.UNMASK_SENTENCE, llm.MASK_SENTENCE) == llm.SYSTEM_M
    events = re.search(r'Event = Literal\[(.*?)\]', spec, re.S).group(1)
    assert llm.EVENTS == re.findall(r'"(\w+)"', events)
    schema = transform_schema(llm.WeekLabel)
    assert schema['additionalProperties'] is False and set(schema['required']) == set(llm.WeekLabel.model_fields)


def test_requests_follow_each_arm(docs):
    some = docs[docs['week_start'] < docs['week_start'].min() + pd.Timedelta(weeks=2)]
    assert set(ARMS) == {'H0', 'H1', 'P'}            # no Sonnet arm (2026-11-24); P = recognition probe
    for arm in ['H0', 'H1']:
        reqs = llm.requests_for_docs(some, ARMS[arm], 'm', SPEC['llm']['max_headlines'])
        p = reqs[0]['params']
        assert p['model'] == ARMS[arm]['model'] and p['max_tokens'] == ARMS[arm]['max_tokens']
        assert p['output_config']['format'] == {'type': 'json_schema', 'schema': transform_schema(llm.WeekLabel)}
        assert ('thinking' in p) == (arm == 'H0')                    # H1: no thinking field sent
        assert p.get('thinking') in (None, {'type': 'disabled'})
        assert p['output_config'].get('effort') == ARMS[arm]['effort']
        assert all(llm.CUSTOM_ID.match(r['custom_id']) for r in reqs)
        assert len({r['custom_id'] for r in reqs}) == len(reqs)


def test_prompt_content_masked_unmasked_and_dateless(docs):
    key = docs.groupby(['week_start', 'permno']).size().idxmax()           # the busiest firm-week
    doc = docs.set_index(['week_start', 'permno']).loc[[key]].reset_index()
    m = llm.requests_for_docs(doc, ARMS['H0'], 'm', 40)[0]
    u = llm.requests_for_docs(doc, ARMS['H0'], 'u', 40)[0]
    assert m['custom_id'] == f'{key[1]}_{key[0]:%Y%m%d}_m' and u['custom_id'].endswith('_u')
    mt, ut = m['params']['messages'][0]['content'], u['params']['messages'][0]['content']
    assert mt.startswith('Headlines:\n1. ') and '[FIRM]' in mt
    assert len(mt.splitlines()) - 1 == len(ut.splitlines()) - 1 == min(len(doc), 40)
    assert u['params']['system'] == llm.SYSTEM['u']
    assert ut.splitlines()[1:] == [f'{i}. {h}' for i, h in enumerate(
        llm.select_headlines(doc, 40, 'headline_u'), 1)]                 # R7u: names shown, years masked
    assert llm.template_has_no_dates('m') and llm.template_has_no_dates('u')


def test_headline_cap_takes_highest_relevance_then_earliest_in_time_order():
    ts = pd.date_range('2015-03-02', periods=50, freq='h', tz='America/New_York')
    rel = np.r_[np.full(30, 100.0), np.full(20, 95.0)]
    doc = pd.DataFrame({'ts': ts[::-1], 'relevance': rel, 'headline_masked': [f'h{i}' for i in range(50)]})
    got = llm.select_headlines(doc, 40, 'headline_masked')
    # timestamps run backwards, so the 10 earliest of the relevance-95 rows are rows 40-49
    want = doc.iloc[list(range(30)) + list(range(40, 50))].sort_values('ts')['headline_masked'].tolist()
    assert len(got) == 40 and got == want


# ---- parsing, features, pilot rule ------------------------------------------------------------------
def result(cid, text='{}', stop='end_turn', kind='succeeded', tin=500, tout=40):
    msg = {'content': [{'type': 'text', 'text': text}], 'stop_reason': stop,
           'usage': {'input_tokens': tin, 'output_tokens': tout}}
    return {'custom_id': cid, 'result': {'type': kind, **({'message': msg} if kind == 'succeeded' else {})}}


GOOD = json.dumps({'events': ['Earnings_Results', 'LABOR'], 'uncertainty': 2, 'tone': -1,
                   'material': 2, 'pending': True})


def test_parse_record_statuses():
    ok = llm.parse_record(result('a', GOOD))
    assert ok['status'] == 'ok' and ok['label']['events'] == ['earnings_results', 'labor']
    assert llm.parse_record(result('b', GOOD, stop='max_tokens'))['status'] == 'truncated'
    assert llm.parse_record(result('c', GOOD, stop='refusal'))['status'] == 'refusal'
    assert llm.parse_record(result('d', 'not json'))['status'] == 'unparseable'
    assert llm.parse_record(result('e', GOOD.replace('"uncertainty": 2', '"uncertainty": 7')))['status'] == 'unparseable'
    assert llm.parse_record(result('f', kind='errored'))['status'] in llm.RETRY


def test_label_features():
    f = llm.label_features(llm.parse_record(result('a', GOOD))['label'])
    assert f['ev_earnings_results'] == f['ev_labor'] == 1.0 and f['ev_mna_deal'] == 0.0
    assert (f['tone'], f['abs_tone'], f['pending'], f['uncertainty']) == (-1.0, 1.0, 1.0, 2.0)
    assert len([k for k in f if k.startswith('ev_')]) == 13


def parsed_frame(labels, statuses=None):
    rows = [{'custom_id': f'{k}_m', 'status': 'ok', 'label': v, 'input_tokens': 500, 'output_tokens': 40}
            for k, v in labels.items()]
    for r, s in zip(rows, statuses or []):
        r['status'], r['label'] = s, (None if s != 'ok' else r['label'])
    return pd.DataFrame(rows)


def test_choose_thinking_arm_rule():
    rule = SPEC['llm']['pilot']
    lab = lambda ev, u: {'events': ev, 'uncertainty': u, 'tone': 0, 'material': 1, 'pending': False}
    hand = {f'{i}_20150302': lab(['labor'], 1) for i in range(100)}
    same = {k: lab(['labor'], 1) for k in hand}
    worse = {k: (lab(['mna_deal'], 1) if i < 10 else lab(['labor'], 1)) for i, k in enumerate(hand)}
    assert llm.choose_thinking_arm(parsed_frame(same), parsed_frame(same), hand, rule)[0] == 'H0'
    assert llm.choose_thinking_arm(parsed_frame(worse), parsed_frame(same), hand, rule)[0] == 'H1'   # +10 pp
    nearly = {k: (lab(['mna_deal'], 1) if i < 4 else lab(['labor'], 1)) for i, k in enumerate(hand)}
    assert llm.choose_thinking_arm(parsed_frame(nearly), parsed_frame(same), hand, rule)[0] == 'H0'  # +4 pp
    trunc = parsed_frame(same, ['truncated'] * 2 + ['ok'] * 98)                       # 2% cut off
    arm, ev = llm.choose_thinking_arm(trunc, parsed_frame(same), hand, rule)
    assert arm == 'H1' and ev['h0_bad_share'] == pytest.approx(0.02)


def test_cost_at_batch_prices():
    assert llm.cost(1_000_000, 1_000_000, 'claude-haiku-5-5', SPEC['llm']['batch_price']) == pytest.approx(0.30)


# ---- the job: submit / poll / collect / resume (fake client) --------------------------------------
class FakeBatches:
    def __init__(self, answer):
        self.answer, self.created, self.status = answer, [], {}
    def create(self, requests):
        bid = f'msgbatch_{len(self.created)}'
        self.created.append((bid, requests))
        self.status[bid] = 'in_progress'
        return SimpleNamespace(id=bid, processing_status='in_progress')
    def retrieve(self, bid):
        return SimpleNamespace(id=bid, processing_status=self.status[bid])
    def results(self, bid):
        reqs = dict(self.created)[bid]
        return [SimpleNamespace(to_dict=lambda r=r: self.answer(r)) for r in reversed(reqs)]


def fake_client(answer):
    return SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(answer)))


def sent_ids(client):
    return [r['custom_id'] for _, reqs in client.messages.batches.created for r in reqs]


def job_setup(docs, tmp_path, answer, n=30, **cfg_over):
    """30 firm-week requests, a fake client, a run folder under tmp_path/v1 and a private ledger."""
    keys = docs[['week_start', 'permno']].drop_duplicates().head(n)
    reqs = llm.requests_for_docs(docs.merge(keys), ARMS['H0'], 'm', 40)
    cfg = {**SPEC['llm'], 'max_batch_requests': 12, **cfg_over}
    rdir = llm_label.run_dir(str(tmp_path), SPEC['llm']['version'], 'run_h0')   # ledger rows carry the folder's version
    return reqs, fake_client(answer), cfg, rdir, str(tmp_path / 'llm_cost.csv')


def test_submit_caches_and_resumes(docs, tmp_path):
    reqs, client, cfg, rdir, ledger = job_setup(docs, tmp_path, lambda r: result(r['custom_id'], GOOD))
    bad = {reqs[3]['custom_id'], reqs[17]['custom_id']}
    client.messages.batches.answer = lambda r: result(r['custom_id'], GOOD, kind='errored' if r['custom_id'] in bad else 'succeeded')
    assert llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger) == 30          # batches of 12, 12, 6
    assert len(client.messages.batches.created) == 3
    assert llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger) == 0           # all in flight
    assert llm_label.collect(client, rdir, cfg, ledger) == 0                           # nothing ended yet
    client.messages.batches.status = {b: 'ended' for b in client.messages.batches.status}
    assert llm_label.collect(client, rdir, cfg, ledger) == 30
    assert llm_label.done_ids(rdir) == {r['custom_id'] for r in reqs} - bad
    client.messages.batches.answer = lambda r: result(r['custom_id'], GOOD)            # errors fixed
    assert llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger) == 2           # only the errored
    assert set(sent_ids(client)[-2:]) == bad
    s = llm_label.summary(rdir, 'claude-haiku-5-5', SPEC['llm']['batch_price'])
    assert s['n'] == 30 and s.get('errored', 0) == 2                                   # resend not collected yet
    assert len(set(sent_ids(client))) == 30                                             # nothing else resent


def test_queue_limit_stops_submission(docs, tmp_path):
    reqs, client, cfg, rdir, ledger = job_setup(docs, tmp_path, lambda r: result(r['custom_id'], GOOD), max_queued=20)
    assert llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger) == 12


# ---- cost cap (decisions.md "LLM design": $100) ----------------------------------------------------
def test_cost_ledger_adds_up(docs, tmp_path):
    reqs, client, cfg, rdir, ledger = job_setup(docs, tmp_path, lambda r: result(r['custom_id'], GOOD, tin=500, tout=40))
    llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger)
    client.messages.batches.status = {b: 'ended' for b in client.messages.batches.status}
    llm_label.collect(client, rdir, cfg, ledger)
    led = llm_label.read_ledger(ledger)
    assert len(led) == 3 and list(led['requests']) == [12, 12, 6]
    assert led['input_tokens'].sum() == 30 * 500 and led['output_tokens'].sum() == 30 * 40
    want = llm.cost(30 * 500, 30 * 40, 'claude-haiku-5-5', SPEC['llm']['batch_price'])
    assert led['cost_usd'].sum() == pytest.approx(want)
    assert llm_label.summary(rdir, 'claude-haiku-5-5', SPEC['llm']['batch_price'])['cost_usd'] == pytest.approx(want)
    assert set(led['arm']) == {'H0'} and set(led['variant']) == {'m'} and set(led['run']) == {'run_h0'}
    # the next projection uses the ledger's mean tokens per request, not the prior
    proj = llm_label.projected_cost(10, 'H0', ARMS['H0'], cfg, led)
    assert proj == pytest.approx(llm.cost(10 * 500, 10 * 40, 'claude-haiku-5-5', SPEC['llm']['batch_price']))


def test_over_cap_batch_is_refused(docs, tmp_path):
    reqs, client, cfg, rdir, ledger = job_setup(docs, tmp_path, lambda r: result(r['custom_id'], GOOD), cost_cap_usd=1e-9)
    with pytest.raises(llm_label.CostCapExceeded):
        llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger)
    assert client.messages.batches.created == [] and llm_label.load_state(rdir)['batches'] == []
    # batches in flight count against the cap: room for exactly one batch of 12 at the prior
    one = llm_label.projected_cost(12, 'H0', ARMS['H0'], cfg, llm_label.read_ledger(ledger))
    reqs, client, cfg, rdir, ledger = job_setup(docs, tmp_path / 'b', lambda r: result(r['custom_id'], GOOD),
                                                cost_cap_usd=one * 1.5)
    with pytest.raises(llm_label.CostCapExceeded):
        llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger)
    assert len(client.messages.batches.created) == 1                                   # the 2nd was refused
    assert len(llm_label.load_state(rdir)['batches']) == 1                              # and the 1st is saved


def usage_limit_error():
    import httpx2
    req = httpx2.Request('POST', 'https://api.anthropic.com/v1/messages/batches')
    body = {'type': 'error', 'error': {'type': 'invalid_request_error',
            'message': 'You have reached your specified API usage limits. You will regain access on 2026-12-01.'}}
    return anthropic.BadRequestError(body['error']['message'], response=httpx2.Response(400, request=req), body=body)


def test_usage_limit_error_stops_without_retry(docs, tmp_path):
    reqs, client, cfg, rdir, ledger = job_setup(docs, tmp_path, lambda r: result(r['custom_id'], GOOD))
    batches, calls, real_create = client.messages.batches, [], client.messages.batches.create
    def create(requests):
        calls.append(len(requests))
        if len(calls) == 2:
            raise usage_limit_error()
        return real_create(requests)
    batches.create = create
    with pytest.raises(llm_label.UsageLimitStop):
        llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger)
    assert calls == [12, 12]                                                            # stopped, not retried
    assert len(llm_label.load_state(rdir)['batches']) == 1                              # the first batch is saved


def test_billing_error_402_also_stops_without_retry(docs, tmp_path):
    import httpx2
    reqs, client, cfg, rdir, ledger = job_setup(docs, tmp_path, lambda r: result(r['custom_id'], GOOD))
    req = httpx2.Request('POST', 'https://api.anthropic.com/v1/messages/batches')
    body = {'type': 'error', 'error': {'type': 'billing_error', 'message': 'Your credit balance is too low.'}}
    calls = []
    def create(requests):
        calls.append(len(requests))
        raise anthropic.APIStatusError(body['error']['message'], response=httpx2.Response(402, request=req), body=body)
    client.messages.batches.create = create
    with pytest.raises(llm_label.UsageLimitStop):
        llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', ledger)
    assert calls == [12] and llm_label.load_state(rdir)['batches'] == []                # one try, nothing saved as sent


def test_main_exits_on_usage_limit_with_no_client_retries(docs, tmp_path, monkeypatch):
    """main builds the client with max_retries=0 and exits (code 2) on the usage-limit error."""
    kwargs, calls = {}, []
    def factory(**kw):
        kwargs.update(kw)
        c = fake_client(lambda r: result(r['custom_id'], GOOD))
        def create(requests):
            calls.append(1)
            raise usage_limit_error()
        c.messages.batches.create = create
        return c
    monkeypatch.setattr(llm_label.anthropic, 'Anthropic', factory)
    monkeypatch.setattr(llm_label, 'LEDGER', str(tmp_path / 'llm_cost.csv'))
    keys = docs[['week_start', 'permno']].drop_duplicates().head(5)
    path = tmp_path / 'docs.parquet'
    docs.merge(keys).to_parquet(path)
    with pytest.raises(SystemExit) as stop:
        llm_label.main(['submit', '--run', 'x', '--docs', str(path), '--base', str(tmp_path / 'llm')])
    assert stop.value.code == 2 and kwargs.get('max_retries') == 0 and calls == [1]


# ---- embeddings --------------------------------------------------------------------------------------
def test_embedding_cache_encodes_each_headline_once(docs, tmp_path):
    calls = []
    def encode(texts):
        calls.append(len(texts))
        return np.array([[len(t), t.count(' '), 1.0] for t in texts], dtype=np.float32)
    d = docs.head(500)
    v1, new = embed_with_cache(list(d['headline_masked']), encode, {})
    assert calls == [d['headline_masked'].nunique()] and len(new) == calls[0]
    v2, new2 = embed_with_cache(list(d['headline_masked']), encode, new)
    assert calls == [calls[0]] and new2 == {} and np.array_equal(v1, v2)              # all from the cache
    block = weekly_means(d, v1)
    k = block.iloc[0]
    rows = d[(d['week_start'] == k['week_start']) & (d['permno'] == k['permno'])]
    assert np.isclose(k['emb_0'], rows['headline_masked'].str.len().mean())
    assert list(block.columns[:2]) == ['week_start', 'permno']


def test_embed_job_with_the_real_model(docs, tmp_path):
    """The pinned all-MiniLM-L6-v2 (downloaded 2026-11-23): 384 dimensions, unit norm, resumable."""
    model = embed_job.load_model(SPEC['embed'])
    encode = lambda t: model.encode(t, batch_size=64, normalize_embeddings=True)
    d = docs.head(60)
    block = embed_job.run(d, encode, str(tmp_path / 'cache'), str(tmp_path / 'emb.parquet'))
    assert block.shape[1] == 2 + 384
    years = sorted(d['week_start'].dt.year.unique())
    cache = {}
    for y in years:                                   # one cache file per calendar year of week_start
        cache.update(embed_job.load_cache(str(tmp_path / 'cache' / f'{y}.parquet')))
    assert len(cache) == d['headline_masked'].nunique()
    assert np.allclose(np.linalg.norm(np.vstack(list(cache.values())), axis=1), 1.0, atol=1e-5)
    _, new = embed_with_cache(list(d['headline_masked']), encode, cache)
    assert new == {}


# ---- live smoke test (only with a key) ----------------------------------------------------------------
def has_key():
    p = os.path.join(ROOT, '.env')
    return os.path.exists(p) and re.search(r'^ANTHROPIC_API_KEY=\S+', open(p).read(), re.M) is not None


# Spends money (10 real requests, logged in the real ledger), so it never runs by default: opt in with
#   VN_LIVE_SMOKE=1 .venv/bin/python -m pytest tests/test_phase2b.py -k live_smoke
@pytest.mark.skipif(os.environ.get('VN_LIVE_SMOKE') != '1' or not has_key(),
                    reason='live smoke test: set VN_LIVE_SMOKE=1 (and a key in .env) to run; it costs money')
def test_live_smoke_h0_h1(tmp_path):
    from dotenv import load_dotenv
    import anthropic
    load_dotenv(os.path.join(ROOT, '.env'))
    out = llm_label.smoke(anthropic.Anthropic(), SPEC, str(tmp_path))
    for arm, s in out.items():
        print(arm, s)
        assert s['n'] == 5 and s.get('ok', 0) == 5


def test_canary_passes_on_the_embedding_block():
    """The weekly embedding block (mean over the week's masked headlines) at both cutoffs, with a
    deterministic stand-in encoder so the test needs no model."""
    import zlib
    from canary import canary_test
    from vn.subsample import firm_subsample
    sub = firm_subsample(make_synthetic_raw(SPEC['seed'], SPEC), SPEC['canary_n_firms'], SPEC['seed'])
    encode = lambda texts: np.array([[len(t), zlib.crc32(t.encode()) % 997, t.count('[FIRM]')] for t in texts], float)
    def build(d):
        docs = build_docs(d, SPEC)[0]
        vecs, _ = embed_with_cache(list(docs['headline_masked']), encode, {})
        return weekly_means(docs, vecs).set_index(['week_start', 'permno'])
    assert canary_test(build, sub, SPEC['canary_cutoffs'], static=('info', 'members', 'aliases'), seed=SPEC['seed'])


def test_micro_f1_counts_only_tagged_events():
    lab = lambda ev: {'events': ev, 'uncertainty': 0, 'tone': 0, 'material': 0, 'pending': False}
    a = {'w1': lab(['labor', 'mna_deal']), 'w2': lab([]), 'w3': lab(['product_news'])}
    b = {'w1': lab(['labor']), 'w2': lab([]), 'w3': lab(['analyst_action'])}
    # TP 1 (labor), FP 2 (mna_deal, product_news), FN 1 (analyst_action): 2 / (2 + 2 + 1)
    assert llm.micro_f1(a, b, ['w1', 'w2', 'w3']) == pytest.approx(0.4)
    assert llm.micro_f1(a, a, ['w1', 'w2', 'w3']) == 1.0
    assert llm.micro_f1(b, b, ['w2']) == 1.0                          # nothing tagged: agreement
    g = llm.agreement(a, b)
    assert g['events_micro_f1'] == pytest.approx(0.4) and g['events_exact'] == pytest.approx(1 / 3)


def test_pilot_rule_uses_micro_f1_and_ties_go_to_h0():
    rule = SPEC['llm']['pilot']
    lab = lambda ev: {'events': ev, 'uncertainty': 1, 'tone': 0, 'material': 1, 'pending': False}
    hand = {f'{i}_20150302': lab(['labor', 'mna_deal']) for i in range(100)}
    exact = {k: lab(['labor', 'mna_deal']) for k in hand}
    # H0 misses mna_deal in 11 of 100 weeks: TP 189, FN 11 -> F1 378/389 = 97.2%: H1 gains 2.8 pp
    h0 = {k: (lab(['labor']) if i < 11 else lab(['labor', 'mna_deal'])) for i, k in enumerate(hand)}
    assert llm.choose_thinking_arm(parsed_frame(h0), parsed_frame(exact), hand, rule)[0] == 'H0'
    assert llm.choose_thinking_arm(parsed_frame(exact), parsed_frame(exact), hand, rule)[0] == 'H0'  # tie
    # H0 tags nothing in 10 weeks: TP 180, FN 20 -> F1 360/380 = 94.7%: +5.3 pp -> H1
    h0b = {k: (lab([]) if i < 10 else lab(['labor', 'mna_deal'])) for i, k in enumerate(hand)}
    arm, ev = llm.choose_thinking_arm(parsed_frame(h0b), parsed_frame(exact), hand, rule)
    assert arm == 'H1' and ev['gain_pp']['events_micro_f1'] == pytest.approx(100 * (1 - 360 / 380))


def test_label_block_zeros_and_flags_missing_answers():
    rows = [llm.parse_record(result('10001_20150302_m', GOOD)),
            llm.parse_record(result('10002_20150302_m', GOOD, stop='max_tokens')),
            llm.parse_record(result('10003_20160307_m', 'not json')),
            llm.parse_record(result('10004_20160307_m', GOOD, stop='refusal'))]
    block = llm.label_block(pd.DataFrame(rows))
    assert list(block['llm_missing']) == [0.0, 1.0, 1.0, 1.0]
    feats = [c for c in block.columns if c not in ('week_start', 'permno', 'status', 'llm_missing')]
    assert (block.loc[block['llm_missing'] == 1, feats] == 0).all().all()
    assert block.loc[0, 'ev_earnings_results'] == 1.0 and block.loc[0, 'tone'] == -1.0
    rep = llm.missing_by_year(block)
    assert rep.loc[2015, 'llm_missing'] == 1 and rep.loc[2016, 'llm_missing'] == 2
    assert rep.loc[2016, 'unparseable'] == 1 and rep.loc[2016, 'refusal'] == 1


def test_best_record_prefers_a_final_result_over_file_order(tmp_path):
    """Batch ids do not sort by time: an errored record in a later-sorting file must not hide the
    successful resend in an earlier-sorting one."""
    ok = result('10001_20150302_m', GOOD)
    err = result('10001_20150302_m', kind='errored')
    (tmp_path / 'batch_msgbatch_a.jsonl').write_text(json.dumps(ok) + '\n')
    (tmp_path / 'batch_msgbatch_z.jsonl').write_text(json.dumps(err) + '\n')
    assert llm_label.best_records(str(tmp_path))['10001_20150302_m']['result']['type'] == 'succeeded'
    s = llm_label.summary(str(tmp_path), 'claude-haiku-5-5', SPEC['llm']['batch_price'])
    assert s['n'] == 1 and s.get('ok') == 1 and 'errored' not in s


# ---- pilot sample and blind hand labels ----------------------------------------------------------
def small_pilot_cfg():
    return {**SPEC['llm'], 'pilot': {**SPEC['llm']['pilot'], 'n': 40, 'n_hand': 5}}


def test_pilot_sample_is_reproducible_and_inside_the_years(docs):
    a = llm.pilot_sample(docs, 40, (2010, 2018), SPEC['seed'])
    b = llm.pilot_sample(docs.sample(frac=1.0, random_state=1), 40, (2010, 2018), SPEC['seed'])   # row order irrelevant
    pd.testing.assert_frame_equal(a, b)
    assert a['week_start'].dt.year.between(2010, 2018).all() and list(a['order']) == list(range(1, 41))
    assert not a.duplicated(['week_start', 'permno']).any()


def test_hand_sheet_shows_exactly_the_llm_input_and_nothing_else(docs, tmp_path):
    import llm_pilot
    cfg = small_pilot_cfg()
    s = llm_pilot.make_sample(docs, cfg, SPEC['seed'], str(tmp_path / 'pilot'), str(tmp_path / 'private'))
    sheet = open(tmp_path / 'private' / 'hand_label_sheet.md').read()
    assert llm.SYSTEM['m'] in sheet                                   # instructions and field definitions
    sent = llm.requests_for_docs(pd.read_parquet(tmp_path / 'pilot' / 'docs_1000.parquet'), ARMS['H0'], 'm', 40)
    by_id = {r['custom_id']: r['params']['messages'][0]['content'] for r in sent}
    for r in s.head(5).itertuples(index=False):                       # the block equals the request's user turn
        msg = by_id[llm.custom_id(r.permno, r.week_start, 'm')]
        assert f'## {llm.hand_id(r.order)}\n```\n{msg}\n```' in sheet
    blocks = sheet.split('## H001', 1)[1]
    for r in s.head(5).itertuples(index=False):                       # no firm identifier or date of the week
        assert str(r.permno) not in blocks and f'{r.week_start:%Y-%m-%d}' not in blocks
    assert sheet.count('\n## H') == 5 and '"events"' not in blocks    # 5 blocks; no labels / model output
    assert len(pd.read_parquet(tmp_path / 'pilot' / 'docs_1000.parquet').groupby(['week_start', 'permno'])) == 40
    assert not (tmp_path / 'pilot' / 'docs_300.parquet').exists() and 'sonnet' not in s.columns


def test_hand_template_is_never_overwritten_once_filled(docs, tmp_path):
    import llm_pilot
    cfg, pilot, private = small_pilot_cfg(), str(tmp_path / 'pilot'), str(tmp_path / 'private')
    llm_pilot.make_sample(docs, cfg, SPEC['seed'], pilot, private)
    path = tmp_path / 'private' / 'hand_labels.csv'
    t = pd.read_csv(path, dtype=str).fillna('')
    assert list(t['hand_id']) == ['H001', 'H002', 'H003', 'H004', 'H005'] and (t.iloc[:, 1:] == '').all().all()
    t.loc[0, ['uncertainty', 'tone', 'material', 'pending']] = ['1', '0', '1', 'false']
    t.to_csv(path, index=False)
    llm_pilot.make_sample(docs, cfg, SPEC['seed'], pilot, private)
    assert pd.read_csv(path, dtype=str).fillna('').loc[0, 'pending'] == 'false'


def test_read_hand_labels_validates_every_field(docs):
    s = llm.pilot_sample(docs, 6, (2010, 2018), SPEC['seed'])
    filled = pd.DataFrame({'hand_id': ['H001', 'H002', 'H003', 'H004', 'H005', 'H006', 'H099'],
                           'events': ['earnings_results; Analyst_Action', '', 'not_an_event', '', '', '', ''],
                           'uncertainty': ['2', '0', '1', '1.5', '', '0', '0'],
                           'tone': ['-1', '0', '0', '0', '0', '3', '0'],
                           'material': ['2', '0', '1', '1', '1', '1', '1'],
                           'pending': ['TRUE', 'false', 'false', 'false', 'false', 'maybe', 'false']})
    labels, problems = llm.read_hand_labels(filled, s)
    k1 = f'{int(s.permno[0])}_{s.week_start[0]:%Y%m%d}'
    assert labels[k1] == {'events': ['earnings_results', 'analyst_action'], 'uncertainty': 2, 'tone': -1,
                          'material': 2, 'pending': True}
    assert len(labels) == 2                                            # H001 and H002 (no events) are valid
    got = {p.split(':')[0] for p in problems}
    assert got == {'H003', 'H004', 'H005', 'H006', 'H099'}


# ---- build_block: weekly blocks joined to the panel ------------------------------------------------
def emb_data():
    """Synthetic data dict plus an 'emb' block from a deterministic stand-in encoder."""
    import zlib
    from vn.subsample import firm_subsample
    data = firm_subsample(make_synthetic_raw(SPEC['seed'], SPEC), 20, SPEC['seed'])
    d = build_docs(data, SPEC)[0]
    enc = lambda texts: np.array([[len(t), zlib.crc32(t.encode()) % 997] for t in texts], float)
    vecs, _ = embed_with_cache(list(d['headline_masked']), enc, {})
    return {**data, 'emb': weekly_means(d, vecs)}, d


def test_build_block_aligns_with_the_panel_and_zeros_no_news_rows():
    from vn.blocks import build_block
    from vn.panel import build_panel
    data, d = emb_data()
    panel = build_panel(data, SPEC, docs=d)
    b = build_block('emb', data, panel, SPEC)
    assert b.index.equals(panel.index) and list(b.columns) == ['emb_0', 'emb_1']
    assert (b[panel['no_news'] == 1] == 0).all().all() and not b.isna().any().any()
    news = panel[panel['no_news'] == 0].index[:3]
    src = data['emb'].set_index(['week_start', 'permno'])
    assert np.allclose(b.loc[news].to_numpy(), src.loc[news].to_numpy())
    short = {**data, 'emb': data['emb'].drop(index=data['emb'].index[:5])}      # news rows without a block row
    with pytest.raises(ValueError, match='no block row'):
        build_block('emb', short, panel, SPEC)


def test_canary_passes_on_the_block_join():
    """Block rows dated after the cutoff (timing ('week_start', 'gt', 0)) and all later raw data are
    scrambled; the joined block on rows dated <= cutoff must not move."""
    from canary import canary_test
    from vn.blocks import build_block
    from vn.panel import build_panel
    data, _ = emb_data()
    build = lambda dd: build_block('emb', dd, build_panel(dd, SPEC), SPEC)
    assert canary_test(build, data, SPEC['canary_cutoffs'], timing={'emb': ('week_start', 'gt', 0)},
                       static=('info', 'members', 'aliases'), seed=SPEC['seed'])
