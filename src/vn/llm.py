"""LLM labels: prompts, requests, parsing and features, exactly as notes/llm_prompt_v1.md (with its
2026-11-23 amendment) says. Pure functions; jobs/llm_label.py does the API calls and the caching.

- One request per firm-week with news; custom_id f"{permno}_{week_start:%Y%m%d}_{variant}".
- Input: the week's deduplicated headlines (masked for variant m, original for u), capped at 40
  (highest relevance first, then earliest), shown in time order. The prompt template adds no dates;
  template_has_no_dates() checks it. (Headlines themselves can contain years: see predata2_summary.)
- JSON through structured outputs: output_config.format with transform_schema(WeekLabel).
- Thinking and effort per pilot arm (config LLM['arms']): H0 sends thinking disabled; H1 and S send
  no thinking field (adaptive by default). Sonnet 5.5 rejects thinking disabled: never sent there.
"""
import json, re
from typing import Literal, get_args
import pandas as pd
from anthropic import transform_schema
from pydantic import BaseModel, ValidationError

Event = Literal["earnings_results", "guidance_change", "analyst_action", "litigation_legal",
                "regulatory_government", "mna_deal", "management_change", "product_news",
                "operational_disruption", "financing_capital", "labor",
                "macro_or_market_only", "routine_other"]
EVENTS = list(get_args(Event))


class WeekLabel(BaseModel):
    events: list[Event]
    uncertainty: Literal[0, 1, 2, 3, 4]
    tone: Literal[-2, -1, 0, 1, 2]
    material: Literal[0, 1, 2]
    pending: bool


SYSTEM_M = """You label business news for an academic study. You will see every headline about one company
from one week. The company's name and ticker are replaced with [FIRM]. Describe only what the
headlines themselves say. Do not use outside knowledge about what happened later, and do not
predict stock prices or volatility.

events: every category that applies (it can be empty).
  earnings_results: reported results
  guidance_change: outlook raised, cut, or withdrawn
  analyst_action: rating or price-target changes
  litigation_legal: lawsuits, settlements, court rulings
  regulatory_government: investigations, fines, approvals, policy
  mna_deal: mergers, acquisitions, divestitures, stake changes
  management_change: executive or board changes
  product_news: launches, approvals, trial results
  operational_disruption: recalls, accidents, outages, cyberattacks, supply problems
  financing_capital: debt or equity issuance, buybacks, dividends
  labor: strikes, layoffs, union news
  macro_or_market_only: market roundups or macro news with nothing specific to [FIRM]
  routine_other: anything else routine
uncertainty: how much unresolved uncertainty about [FIRM]'s business or value the headlines reveal.
  0 = nothing new or routine, 1 = minor, 2 = notable, 3 = major, 4 = extreme (for example fraud
  allegations, bankruptcy risk, a sudden CEO exit, a failed pivotal drug trial).
tone: direction of the news for [FIRM], from -2 (very negative) to 2 (very positive).
material: 0 = no firm-specific news (roundups, routine filings, passing mentions),
  1 = minor firm news, 2 = major firm news.
pending: true if any headline describes an outcome that is still unresolved (an investigation
  opened, a deal announced but not closed, a ruling or vote still to come).

Example 1
Headlines: [FIRM] declares quarterly dividend || Stocks to watch: [FIRM], others
Label: {"events": ["financing_capital", "macro_or_market_only"], "uncertainty": 0, "tone": 0,
        "material": 1, "pending": false}

Example 2
Headlines: [FIRM] faces DOJ antitrust probe || [FIRM] CFO to step down, search under way
Label: {"events": ["regulatory_government", "management_change"], "uncertainty": 3, "tone": -2,
        "material": 2, "pending": true}"""
MASK_SENTENCE = "The company's name and ticker are replaced with [FIRM]."
UNMASK_SENTENCE = "The headlines show the company's real name; [FIRM] below refers to that company."
SYSTEM = {'m': SYSTEM_M, 'u': SYSTEM_M.replace(MASK_SENTENCE, UNMASK_SENTENCE)}
CUSTOM_ID = re.compile(r'^[a-zA-Z0-9_-]{1,64}$')
DATE_LIKE = re.compile(r'\b(19|20)\d\d\b|\d{1,2}/\d{1,2}/\d{2,4}|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|'
                       r'Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b', re.IGNORECASE)


def select_headlines(doc, cap, column):
    """One firm-week's headlines: at most `cap`, highest relevance first then earliest, returned in
    time order. doc: rows of vn.docs.build_docs for one (week_start, permno)."""
    top = doc.sort_values(['relevance', 'ts'], ascending=[False, True], kind='stable').head(cap)
    return list(top.sort_values('ts', kind='stable')[column])


def user_message(headlines):
    """The user turn: 'Headlines:' and a numbered list. Adds nothing else (no dates)."""
    return 'Headlines:\n' + '\n'.join(f'{i}. {h}' for i, h in enumerate(headlines, 1))


def template_has_no_dates(variant):
    """True if the system prompt and the user-message template add no date-like text."""
    return not DATE_LIKE.search(SYSTEM[variant]) and not DATE_LIKE.search(user_message(['x']))


def custom_id(permno, week_start, variant):
    cid = f'{int(permno)}_{pd.Timestamp(week_start):%Y%m%d}_{variant}'
    if not CUSTOM_ID.match(cid):
        raise ValueError(f'invalid custom_id {cid!r}')
    return cid


def build_request(cid, headlines, arm, variant):
    """One Message Batches request: {'custom_id', 'params'} for a pilot arm (config LLM['arms'])."""
    output_config = {'format': {'type': 'json_schema', 'schema': transform_schema(WeekLabel)}}
    if arm.get('effort'):
        output_config['effort'] = arm['effort']
    params = {'model': arm['model'], 'max_tokens': arm['max_tokens'], 'system': SYSTEM[variant],
              'messages': [{'role': 'user', 'content': user_message(headlines)}],
              'output_config': output_config}
    if arm.get('thinking') is not None:
        if arm['model'].startswith('claude-sonnet-5-5') and arm['thinking'].get('type') == 'disabled':
            raise ValueError('claude-sonnet-5-5 rejects thinking disabled (400)')
        params['thinking'] = arm['thinking']
    return {'custom_id': cid, 'params': params}


def requests_for_docs(docs, arm, variant, cap):
    """One request per firm-week in docs (long table from build_docs). Variant m uses the masked
    headlines, u the original ones; selection and order are identical."""
    column = 'headline_masked' if variant == 'm' else 'headline'
    return [build_request(custom_id(p, w, variant), select_headlines(doc, cap, column), arm, variant)
            for (w, p), doc in docs.groupby(['week_start', 'permno'])]


def parse_record(rec):
    """Parsed label from one cached batch result (a dict, result.to_dict()). status is one of
    ok | truncated | refusal | unparseable (final) or errored | expired | canceled (retry)."""
    out = {'custom_id': rec['custom_id'], 'status': rec['result']['type'], 'label': None,
           'input_tokens': 0, 'output_tokens': 0}
    if out['status'] != 'succeeded':
        return out
    msg = rec['result']['message']
    out['input_tokens'], out['output_tokens'] = msg['usage']['input_tokens'], msg['usage']['output_tokens']
    if msg.get('stop_reason') in ('max_tokens', 'refusal'):
        out['status'] = 'truncated' if msg['stop_reason'] == 'max_tokens' else 'refusal'
        return out
    text = next((b['text'] for b in msg['content'] if b.get('type') == 'text'), None)
    try:
        raw = json.loads(text)
        raw['events'] = [str(e).lower() for e in raw.get('events', [])]     # casing not guaranteed
        out['label'], out['status'] = WeekLabel.model_validate(raw).model_dump(), 'ok'
    except (TypeError, ValueError, ValidationError):
        out['status'] = 'unparseable'
    return out


RETRY = {'errored', 'expired', 'canceled'}


def label_features(label):
    """R7 features from one label: 13 event dummies, uncertainty, tone, abs_tone, material, pending."""
    f = {f'ev_{e}': float(e in label['events']) for e in EVENTS}
    f.update(uncertainty=float(label['uncertainty']), tone=float(label['tone']),
             abs_tone=float(abs(label['tone'])), material=float(label['material']),
             pending=float(label['pending']))
    return f


def cost(input_tokens, output_tokens, model, prices):
    """Dollar cost at batch prices ($ per million tokens: input, output)."""
    p_in, p_out = prices[model]
    return input_tokens / 1e6 * p_in + output_tokens / 1e6 * p_out


# ---- pilot: the thinking rule fixed on 2026-11-23 (llm_prompt_v1.md amendment) ----------------------
def arm_quality(parsed):
    """From parse_record rows (DataFrame): n, share truncated, share unparseable (refusals counted
    there too), mean input and output tokens per answered request."""
    n = len(parsed)
    answered = parsed[parsed['output_tokens'] > 0]
    return {'n': n, 'truncated': (parsed['status'] == 'truncated').mean() if n else 0.0,
            'unparseable': parsed['status'].isin(['unparseable', 'refusal']).mean() if n else 0.0,
            'mean_input_tokens': answered['input_tokens'].mean(), 'mean_output_tokens': answered['output_tokens'].mean()}


def agreement(a, b):
    """Agreement of two label sets ({firm-week key: label dict}) on their common keys: events as an
    exact set, each event separately, uncertainty exact and within 1, tone exact."""
    keys = sorted(set(a) & set(b))
    ev = lambda lab: frozenset(lab['events'])
    out = {'n': len(keys), 'events_exact': sum(ev(a[k]) == ev(b[k]) for k in keys) / max(len(keys), 1),
           'uncertainty_exact': sum(a[k]['uncertainty'] == b[k]['uncertainty'] for k in keys) / max(len(keys), 1),
           'uncertainty_within1': sum(abs(a[k]['uncertainty'] - b[k]['uncertainty']) <= 1 for k in keys) / max(len(keys), 1),
           'tone_exact': sum(a[k]['tone'] == b[k]['tone'] for k in keys) / max(len(keys), 1)}
    for e in EVENTS:
        out[f'event_{e}'] = sum((e in a[k]['events']) == (e in b[k]['events']) for k in keys) / max(len(keys), 1)
    return out


def choose_thinking_arm(h0, h1, hand, rule):
    """The fixed rule: use H0 unless H1 beats it on agreement with the hand labels by at least
    rule['h1_margin_pp'] points on events (exact set) or on uncertainty within 1, or H0 has more than
    rule['h0_max_bad_share'] of responses truncated or unparseable.
    h0, h1: parse_record DataFrames; hand: {firm-week key: label}. Returns (arm, evidence)."""
    lab = lambda p: {k.rsplit('_', 1)[0]: v for k, v in zip(p['custom_id'], p['label']) if v is not None}
    q0, g0, g1 = arm_quality(h0), agreement(lab(h0), hand), agreement(lab(h1), hand)
    bad0 = q0['truncated'] + q0['unparseable']
    gain = {m: 100 * (g1[m] - g0[m]) for m in ['events_exact', 'uncertainty_within1']}
    reasons = [f'H1 +{v:.1f} pp on {m}' for m, v in gain.items() if v >= rule['h1_margin_pp']]
    if bad0 > rule['h0_max_bad_share']:
        reasons.append(f'H0 {100 * bad0:.1f}% truncated or unparseable')
    return ('H1' if reasons else 'H0'), {'h0_bad_share': bad0, 'gain_pp': gain, 'reasons': reasons,
                                         'agree_h0': g0, 'agree_h1': g1}
