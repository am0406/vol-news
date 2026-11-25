"""Recognition probe (notes/llm_probe_v1.md) and the pilot job's ready / run / report, on SYNTHETIC
documents with a fake Batches client: nothing is sent, no key is read.
Run: .venv/bin/python -m pytest tests/test_probe.py -v
"""
import json, os
from types import SimpleNamespace
import pandas as pd, pytest

from vn.config import SPEC
from vn import llm
from vn.docs import build_docs
from vn.synth import make_synthetic_raw
import llm_label, llm_pilot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOOD = json.dumps({'events': ['labor'], 'uncertainty': 1, 'tone': 0, 'material': 1, 'pending': False})


@pytest.fixture(scope='module')
def raw():
    return make_synthetic_raw(SPEC['seed'], SPEC)


@pytest.fixture(scope='module')
def docs(raw):
    return build_docs(raw, SPEC)[0]


def result(cid, text, kind='succeeded', stop='end_turn'):
    msg = {'content': [{'type': 'text', 'text': text}], 'stop_reason': stop, 'usage': {'input_tokens': 300, 'output_tokens': 30}}
    return {'custom_id': cid, 'result': {'type': kind, **({'message': msg} if kind == 'succeeded' else {})}}


def test_probe_prompt_matches_the_spec_and_has_no_dates():
    spec = open(os.path.join(ROOT, 'notes', 'llm_probe_v1.md')).read()
    quoted = ' '.join(l[2:].strip() for l in spec.split('System:\n', 1)[1].split('\n\nUser:', 1)[0].splitlines())
    assert ' '.join(llm.PROBE_SYSTEM.split()) == quoted
    assert not llm.DATE_LIKE.search(llm.PROBE_SYSTEM)


def test_probe_requests_use_the_r7_selection(docs):
    keys = docs[['week_start', 'permno']].drop_duplicates().head(12).reset_index(drop=True)
    sample = keys.assign(order=range(12, 0, -1))                           # order 1 = the last key
    reqs = llm.probe_requests(docs, sample, SPEC['llm']['arms']['P'], 40, 5)
    first = keys.iloc[-1]
    assert len(reqs) == 5 and reqs[0]['custom_id'] == f"{first.permno}_{first.week_start:%Y%m%d}_probe"
    lab = llm.requests_for_docs(docs.merge(keys.iloc[[-1]]), SPEC['llm']['arms']['H1'], 'm', 40)[0]
    assert reqs[0]['params']['messages'] == lab['params']['messages']      # same masked headlines
    assert reqs[0]['params']['system'] == llm.PROBE_SYSTEM
    assert set(reqs[0]['params']['output_config']['format']['schema']['properties']) == {'company', 'ticker'}


def test_score_probe(raw):
    a = raw['aliases']
    p = int(a['permno'].iloc[0])
    name = a[(a['permno'] == p) & (a['rule'] == 'name')]['alias'].iloc[0]
    tic = {p: {'ABCD'}}
    recs = [result(f'{p}_20150105_probe', json.dumps({'company': name, 'ticker': 'zzz'})),
            result(f'{p}_20150112_probe', json.dumps({'company': 'Someone Else Inc', 'ticker': '$abcd'})),
            result(f'{p}_20150119_probe', json.dumps({'company': 'unknown', 'ticker': 'Unknown'})),
            result(f'{p}_20150126_probe', json.dumps({'company': 'Other Co', 'ticker': 'XYZ'})),
            result(f'{p}_20150202_probe', 'not json'),
            result(f'{p}_20150209_probe', '', kind='errored')]
    s = llm.score_probe(pd.DataFrame([llm.parse_probe(r) for r in recs]), a, tic)
    assert list(s['correct']) == [True, True, False, False, False, False]
    assert list(s['unknown']) == [False, False, True, False, False, False]
    summ = llm.probe_summary(s)
    assert summ['share_correct'] == pytest.approx(2 / 6) and summ['share_wrong'] == pytest.approx(1 / 6)
    assert summ['share_not_answered'] == pytest.approx(2 / 6)


def test_cost_estimate_counts_characters(docs):
    chars = llm.input_chars(docs, 40)
    assert len(chars) == docs.groupby(['week_start', 'permno']).ngroups
    n, tin, tout, usd = llm.estimate_cost(chars, 'x' * 400, 200, 'claude-haiku-5-5', SPEC['llm']['batch_price'])
    assert n == len(chars) and tin == pytest.approx((chars.sum() + 400 * n) / 4) and tout == 200 * n
    assert usd == pytest.approx(llm.cost(tin, tout, 'claude-haiku-5-5', SPEC['llm']['batch_price']))


# ---- the pilot job end to end with a fake client -------------------------------------------------------
class FakeBatches:
    def __init__(self, answer):
        self.answer, self.created = answer, {}
    def create(self, requests):
        bid = f'msgbatch_{len(self.created)}'
        self.created[bid] = requests
        return SimpleNamespace(id=bid, processing_status='ended')
    def retrieve(self, bid):
        return SimpleNamespace(id=bid, processing_status='ended')
    def results(self, bid):
        return [SimpleNamespace(to_dict=lambda r=r: self.answer(r)) for r in self.created[bid]]


@pytest.fixture
def pilot_env(raw, docs, tmp_path, monkeypatch):
    """A small pilot (40 firm-weeks, 10 hand labels, probe of 8) in tmp_path; key reported as set."""
    cfg = {**SPEC['llm'], 'pilot': {**SPEC['llm']['pilot'], 'n': 40, 'n_hand': 10, 'years': (2010, 2023)},
           'probe': {'n': 8, 'arm': 'P'}}
    spec = {**SPEC, 'llm': cfg}
    for name, sub in [('PILOT', 'pilot'), ('PRIVATE', 'private'), ('RESULTS', 'results'), ('BASE', 'llm')]:
        os.makedirs(tmp_path / sub, exist_ok=True)
        monkeypatch.setattr(llm_pilot, name, str(tmp_path / sub))
    os.makedirs(tmp_path / 'data' / 'interim'), os.makedirs(tmp_path / 'data' / 'clean')
    raw['aliases'].to_csv(tmp_path / 'data' / 'interim' / 'aliases.csv', index=False)
    raw['aliases'].head(0).to_csv(tmp_path / 'data' / 'interim' / 'aliases_derived.csv', index=False)
    raw['info'].to_parquet(tmp_path / 'data' / 'clean' / 'info.parquet')
    docs.to_parquet(tmp_path / 'docs.parquet')
    monkeypatch.setattr(llm_pilot, 'ROOT', str(tmp_path))
    monkeypatch.setattr(llm_pilot, 'DOCS', str(tmp_path / 'docs.parquet'))
    monkeypatch.setattr(llm_pilot, 'SPEC', spec)
    monkeypatch.setattr(llm_pilot, 'key_is_set', lambda: True)
    sample = llm_pilot.make_sample(docs, cfg, SPEC['seed'], str(tmp_path / 'pilot'), str(tmp_path / 'private'))
    return cfg, sample, tmp_path


def fill_hand(tmp_path, n):
    rows = [{'hand_id': llm.hand_id(k), 'events': 'labor', 'uncertainty': 1, 'tone': 0, 'material': 1, 'pending': 'false'}
            for k in range(1, n + 1)]
    pd.DataFrame(rows).to_csv(tmp_path / 'private' / 'hand_labels.csv', index=False)


def test_run_refuses_without_hand_labels(pilot_env):
    cfg, _, tmp_path = pilot_env
    client = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(lambda r: None)))
    with pytest.raises(SystemExit):
        llm_pilot.run(client, cfg, str(tmp_path / 'llm'), str(tmp_path / 'ledger.csv'))
    assert client.messages.batches.created == {}                         # nothing sent
    assert (tmp_path / 'results' / 'p7_llm_cost_estimate.csv').exists()


def test_run_submits_h0_h1_probe_and_reports(pilot_env, raw):
    cfg, sample, tmp_path = pilot_env
    fill_hand(tmp_path, 10)
    names = raw['aliases'][raw['aliases']['rule'] == 'name'].drop_duplicates('permno').set_index('permno')['alias']
    def answer(r):
        cid = r['custom_id']
        if cid.endswith('_probe'):
            return result(cid, json.dumps({'company': names.get(int(cid.split('_')[0]), 'unknown'), 'ticker': 'unknown'}))
        return result(cid, GOOD)
    client = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(answer)))
    out = llm_pilot.run(client, cfg, str(tmp_path / 'llm'), str(tmp_path / 'ledger.csv'))
    sent = [r['custom_id'] for reqs in client.messages.batches.created.values() for r in reqs]
    assert len(sent) == 40 + 40 + 8 and sum(c.endswith('_probe') for c in sent) == 8
    assert out['full_run_arm'] == 'H0' and out['rule_would_choose'] == 'H0' and out['hand_labels_valid'] == 10
    assert not out['h1_beats_h0_by_margin_micro_f1'] and out['full_run_reused_from_pilot'] == 40
    ci = pd.read_csv(tmp_path / 'results' / 'p7_llm_pilot_agreement.csv')
    assert set(ci['arm']) == {'H0', 'H1', 'H1 - H0'} and (ci['n'] == 10).all()
    assert out['probe_n'] == 8 and out['probe_share_correct'] == pytest.approx(1.0)
    assert out['spend_usd'] > 0 and (tmp_path / 'results' / 'p7_llm_pilot.csv').exists()
    again = llm_pilot.run(client, cfg, str(tmp_path / 'llm'), str(tmp_path / 'ledger.csv'))
    assert len(client.messages.batches.created) == 3 and again['probe_n'] == 8   # nothing resent


def test_n_hand_option_uses_only_the_first_labels(pilot_env):
    cfg, _, tmp_path = pilot_env
    fill_hand(tmp_path, 6)                                               # H001..H006 filled, rest missing
    assert len(llm_pilot.check_hand(str(tmp_path / 'pilot'), str(tmp_path / 'private'), 6)[0]) == 6
    assert llm_pilot.ready({**cfg, 'pilot': {**cfg['pilot'], 'n_hand': 6}})
    assert not llm_pilot.ready(cfg)                                      # 10 needed by default


def test_full_run_reuses_the_pilot_answers(pilot_env, docs):
    cfg, sample, tmp_path = pilot_env
    fill_hand(tmp_path, 10)
    client = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(lambda r: result(r['custom_id'], GOOD))))
    llm_pilot.run(client, cfg, str(tmp_path / 'llm'), str(tmp_path / 'ledger.csv'))
    pilot_keys = sample[['week_start', 'permno']]
    full_docs = docs.merge(pd.concat([pilot_keys, docs[['week_start', 'permno']].drop_duplicates().head(15)]).drop_duplicates())
    reqs = llm.requests_for_docs(full_docs, cfg['arms']['H0'], 'm', cfg['max_headlines'])
    rdir = llm_label.run_dir(str(tmp_path / 'llm'), cfg['version'], 'full_m')
    before = len(client.messages.batches.created)
    sent = llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', str(tmp_path / 'ledger.csv'), reuse=['pilot_H0'])
    new = [r['custom_id'] for b in list(client.messages.batches.created)[before:] for r in client.messages.batches.created[b]]
    pilot_ids = {llm.custom_id(r.permno, r.week_start, 'm') for r in pilot_keys.itertuples()}
    assert sent == len(reqs) - 40 and not set(new) & pilot_ids             # pilot answers never resent
    llm_label.collect(client, rdir, cfg, str(tmp_path / 'ledger.csv'))
    assert set(llm_label.run_records(rdir)) == {r['custom_id'] for r in reqs}
    again = len(client.messages.batches.created)                          # a later plain submit (no reuse
    assert llm_label.submit(client, reqs, rdir, cfg, 'H0', 'm', str(tmp_path / 'ledger.csv')) == 0   # argument) resends nothing
    assert len(client.messages.batches.created) == again
    args = lambda run, arm='H0', variant='m', reuse=None: SimpleNamespace(run=run, arm=arm, variant=variant, reuse=reuse,
                                                                          base=str(tmp_path / 'llm'))
    assert llm_label.default_reuse(args('m'), cfg) == ['pilot_H0'] and llm_label.default_reuse(args('pilot_H0'), cfg) == []
    assert llm_label.default_reuse(args('u', variant='u'), cfg) == [] and llm_label.default_reuse(args('m', reuse=[]), cfg) == []
    # a different arm (or a changed request) is not reused
    assert llm_label.reusable([os.path.join(os.path.dirname(rdir), 'pilot_H0')], reqs, 'H1', 'm', 'claude-haiku-5-5') == {}
    changed = [{**r, 'params': {**r['params'], 'max_tokens': 999}} for r in reqs]
    assert llm_label.reusable([os.path.join(os.path.dirname(rdir), 'pilot_H0')], changed, 'H0', 'm', 'claude-haiku-5-5') == {}


def test_agreement_ci():
    hand = {f'k{i}': {'events': ['labor'] if i % 2 else [], 'uncertainty': 1} for i in range(40)}
    same = {k: dict(v) for k, v in hand.items()}
    off = {k: {'events': ['labor'], 'uncertainty': 4} for k in hand}
    ci = llm.agreement_ci(off, same, hand, 200, SPEC['seed']).set_index(['arm', 'metric'])
    assert ci.loc[('H1', 'events_micro_f1'), 'estimate'] == 1.0 and ci.loc[('H1', 'events_micro_f1'), 'ci_lo'] == 1.0
    assert ci.loc[('H0', 'uncertainty_within1'), 'estimate'] == 0.0
    d = ci.loc[('H1 - H0', 'events_micro_f1')]
    assert d['ci_lo'] <= d['estimate'] <= d['ci_hi'] and d['estimate'] == pytest.approx(100 * (1 - 2 * 20 / (2 * 20 + 20)))


def test_run_without_hand_labels_then_label_later(pilot_env):
    """Section C 2026-11-24: n_hand 0 runs; H001..H<n> stay hidden; labels added later need no API call."""
    cfg, sample, tmp_path = pilot_env
    cfg0 = {**cfg, 'pilot': {**cfg['pilot'], 'n_hand': 0}}
    client = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(lambda r: result(r['custom_id'], GOOD))))
    out = llm_pilot.run(client, cfg0, str(tmp_path / 'llm'), str(tmp_path / 'ledger.csv'))
    assert out['hand_labels'].startswith('deferred') and out['hand_labels_valid'] == 0 and 'rule_would_choose' not in out
    assert out['h0_n'] == 40 and out['h0_truncated'] == 0 and 'h0_vs_h1_events_micro_f1' in out and out['probe_n'] == 8
    assert not (tmp_path / 'results' / 'p7_llm_pilot_agreement.csv').exists()
    reserved = llm_pilot.reserved_keys(sample)                            # the first 10 here (n_hand 10)
    assert len(reserved) == 10
    spot = (tmp_path / 'private' / 'spot_check.md').read_text()
    assert spot.count('## S') == 20 and 'H0 answer' in spot
    shown = llm_pilot.spot_check(cfg0, str(tmp_path / 'llm'))
    assert len(shown) == 20 and not set(shown) & reserved
    probe = pd.read_csv(tmp_path / 'private' / 'probe_answers.csv')
    assert probe.empty                                                    # probe = first 8: all reserved
    before = len(client.messages.batches.created)
    fill_hand(tmp_path, 10)
    later = llm_pilot.report(cfg, str(tmp_path / 'llm'), str(tmp_path / 'ledger.csv'))
    assert len(client.messages.batches.created) == before                 # no API call
    assert later['hand_labels_valid'] == 10 and later['rule_would_choose'] == 'H0'
    assert (tmp_path / 'results' / 'p7_llm_pilot_agreement.csv').exists()
    assert llm_pilot.ready(cfg0)                                          # ready with no hand labels


def test_n_hand_zero_reads_no_file(pilot_env):
    _, _, tmp_path = pilot_env
    (tmp_path / 'private' / 'hand_labels.csv').unlink()
    assert llm_pilot.check_hand(str(tmp_path / 'pilot'), str(tmp_path / 'private'), 0) == ({}, [])


def test_main_run_loads_env_before_building_the_client(monkeypatch, tmp_path):
    """The real client reads ANTHROPIC_API_KEY when it is built, so .env must be loaded first."""
    import anthropic
    order = []
    monkeypatch.setattr(llm_pilot, 'load_dotenv', lambda *a, **k: order.append('env'))
    monkeypatch.setattr(anthropic, 'Anthropic', lambda **k: order.append('client'))
    monkeypatch.setattr(llm_pilot, 'run', lambda client, cfg: order.append('run'))
    monkeypatch.setattr(llm_pilot, 'ROOT', str(tmp_path))
    llm_pilot.main(['run'])
    assert order[:3] == ['env', 'client', 'run']


def test_gate_and_label_spread(pilot_env):
    """Overnight-rules gates (Section C, 2026-11-24): each rule and its direction."""
    cfg, _, tmp_path = pilot_env
    client = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches(lambda r: result(r['custom_id'], GOOD))))
    cfg0 = {**cfg, 'pilot': {**cfg['pilot'], 'n_hand': 0}}
    out = llm_pilot.run(client, cfg0, str(tmp_path / 'llm'), str(tmp_path / 'ledger.csv'))
    spread = llm_pilot.label_spread(llm_pilot.parsed_run(str(tmp_path / 'llm'), cfg0, 'pilot_H0', llm.parse_record))
    assert spread == {'n_labels': 40, 'event_types': 1, 'uncertainty_values': 1, 'top_label_share': 1.0}
    ok, t = llm_pilot.gate(cfg0, out, str(tmp_path / 'llm'))
    assert not ok and list(t['pass']) == [True, True, False, False, False, True]   # one identical label
    ok, t = llm_pilot.gate(cfg0, {**out, 'full_run_projected_usd': 35.01}, str(tmp_path / 'llm'))
    assert not t.set_index('gate')['pass'].iloc[1]                        # $35.01 > $35 fails
    assert (tmp_path / 'results' / 'p7_llm_gate.csv').exists()
