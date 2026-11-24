"""Phase 1b data diagnosis (SETUP.md). Pure functions returning AGGREGATE tables (by year or overall);
vol.ipynb shows them and save() writes results/p1_*.csv. Nothing here relates text to volatility.
"""
import os, re
from collections import Counter
import numpy as np, pandas as pd
from vn.docs import doc_week, filter_news
from vn.masking import compile_firm, leftover_counts, mask
from vn.panel import effective_dates

YEAR = lambda s: s.dt.year.rename('year')


def save(df, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f'p1_{name}.csv'))
    return df


def panel_overview(panel, docs):
    """By year: weeks, firm-weeks, firms per week, headlines per firm-week (quantiles incl. zeros),
    no-news share."""
    wk = panel.index.get_level_values('week_start')
    n = np.expm1(panel['log1p_n_news'])
    g = pd.DataFrame({'year': wk.year, 'week': wk, 'n': n.to_numpy(), 'no_news': panel['no_news'].to_numpy()}).groupby('year')
    out = pd.DataFrame({'weeks': g['week'].nunique(), 'firm_weeks': g.size(),
                        'firms_per_week': g.size() / g['week'].nunique(), 'no_news_share': g['no_news'].mean()})
    for q in (0.25, 0.5, 0.75, 0.9, 0.99):
        out[f'headlines_q{int(q * 100)}'] = g['n'].quantile(q)
    out['headlines_mean'] = g['n'].mean()
    return out


def news_funnel(news, docs, spec):
    """By year: RavenPack rows on member-weeks (relevance >= 75), the share below 90, the share
    not COMP, rows after filters, unique headlines after exact-duplicate removal."""
    yr = YEAR(news['ts'].dt.tz_localize(None))
    kept = filter_news(news, spec['news_filters'])
    out = pd.DataFrame({'rows_rel75': news.groupby(yr).size(),
                        'share_rel_75_89': (news['relevance'] < 90).groupby(yr).mean(),
                        'share_not_comp': (news['entity_type'] != 'COMP').groupby(yr).mean(),
                        'rows_after_filters': kept.groupby(YEAR(kept['ts'].dt.tz_localize(None))).size(),
                        'headlines_after_dedup': docs.groupby(YEAR(docs['week_start'])).size()})
    out['dup_share_of_filtered'] = 1 - out['headlines_after_dedup'] / out['rows_after_filters']
    return out


def target_checks(panel):
    """By year: y mean / sd, corr(y, rv_w), mean y in earnings weeks vs others; plus 'all'."""
    p = panel.assign(year=panel.index.get_level_values('week_start').year)
    def one(g):
        return pd.Series({'y_mean': g['y'].mean(), 'y_sd': g['y'].std(), 'corr_y_rv_w': g['y'].corr(g['rv_w']),
                          'y_earn_weeks': g.loc[g['earn_next'] == 1, 'y'].mean(),
                          'y_other_weeks': g.loc[g['earn_next'] == 0, 'y'].mean(), 'y_floored': g['y_floored'].sum()})
    out = p.groupby('year').apply(one, include_groups=False)
    out.loc['all'] = one(p)
    return out


def price_checks(prices, members, panel, weeks):
    """By year: member firm-weeks, zero-return weeks (every return 0), member-weeks dropped for
    fewer than 3 returns, member-days without a return, and member-weeks holding a permno's last
    CRSP trading day before the end of the pulled data (where a delisting return would fall; delisting
    returns are ignored). A firm still trading on the last pulled day did not stop: not counted."""
    p = prices.assign(week_start=prices['date'] - pd.to_timedelta(prices['date'].dt.weekday, unit='D'),
                      is0=prices['ret'] == 0)
    wk = p.groupby(['week_start', 'permno']).agg(n=('ret', 'count'), z=('is0', 'sum'))
    wk = wk.assign(zero=(wk['n'] > 0) & (wk['z'] == wk['n']))[['n', 'zero']]
    mem = pd.DataFrame({'week_start': weeks}).merge(members, how='cross')
    mem = mem[(mem['start'] <= mem['week_start']) & (mem['week_start'] <= mem['ending'])][['week_start', 'permno']]
    m = mem.merge(wk.reset_index(), on=['week_start', 'permno'], how='left')
    cal = pd.Series(np.sort(prices['date'].unique()))
    tdays = cal.groupby(cal - pd.to_timedelta(cal.dt.weekday, unit='D')).size().rename('tdays')
    m = m.join(tdays, on='week_start')
    last = prices.groupby('permno')['date'].max()
    last = last[last < prices['date'].max()]                         # stopped trading before the data end
    lastwk = (last - pd.to_timedelta(last.dt.weekday, unit='D')).rename('week_start').reset_index()
    n = m['n'].where(m['n'].notna(), 0)                               # member-week with no CRSP row: 0 returns
    m = m.assign(year=m['week_start'].dt.year, short=n < 3, zero=m['zero'].where(m['zero'].notna(), False).astype(bool),
                 missing_days=(m['tdays'] - n).clip(lower=0))
    m = m.merge(lastwk.assign(last_day=True), on=['week_start', 'permno'], how='left')
    g = m.groupby('year')
    return pd.DataFrame({'member_weeks': g.size(), 'member_days_without_return': g['missing_days'].sum(),
                         'zero_return_weeks': g['zero'].sum(),
                         'under_3_returns': g['short'].sum(), 'last_trading_week': g['last_day'].sum(),
                         'panel_rows': panel.groupby(panel.index.get_level_values('week_start').year).size()})


def utc_midnight(t):
    """Rows stamped exactly 00:00:00.000 UTC (a date-only time would look like this)."""
    u = t.dt.tz_convert('UTC')
    return (u.dt.hour == 0) & (u.dt.minute == 0) & (u.dt.second == 0) & (u.dt.microsecond == 0)


def timestamp_profile(news):
    """Share of rows by New York hour of day, and odd stamps (exact midnight, whole minutes,
    weekends, DST-change weekends), by year."""
    t = news['ts']
    local = t.dt.tz_localize(None)
    yr = YEAR(local)
    hours = pd.crosstab(yr, local.dt.hour, normalize='index')
    hours.columns = [f'h{h:02d}' for h in hours.columns]
    odd = pd.DataFrame({'midnight_exact': ((local.dt.hour == 0) & (local.dt.minute == 0) & (local.dt.second == 0)).groupby(yr).mean(),
                        'whole_minute': ((local.dt.second == 0) & (local.dt.microsecond == 0)).groupby(yr).mean(),
                        'weekend': (local.dt.weekday >= 5).groupby(yr).mean(),
                        # date-only stamps at 00:00:00 UTC land on the previous evening in New York
                        'utc_midnight': utc_midnight(t).groupby(yr).mean(),
                        'utc_midnight_monday': (utc_midnight(t) & (t.dt.tz_convert('UTC').dt.weekday == 0)).groupby(yr).mean(),
                        'utc_offset_hours': (t.dt.tz_localize(None) - t.dt.tz_convert('UTC').dt.tz_localize(None))
                        .dt.total_seconds().div(3600).groupby(yr).agg(lambda s: '/'.join(map(str, sorted(s.unique()))))})
    return odd.join(hours)


def earnings_timing(earn, calendar):
    """IBES announcement times (anntims): hour-of-day profile (which time zone?), share after 16:00,
    share on non-trading days, and the share whose effective date (next trading day if after 16:00
    or on a non-trading day) falls in a different week than the raw date. Only dates up to the last
    trading day pulled are counted (later dates have no known trading calendar). Report only."""
    e = earn[earn['source'] == 'ibes'].dropna(subset=['anntims'])
    beyond = int((e['date'] > calendar[-1]).sum())                   # after the last trading day pulled
    e = e[e['date'] <= calendar[-1]]                                 # only there are trading days known
    hour = pd.to_numeric(e['anntims'].astype(str).str.slice(0, 2), errors='coerce')
    after = hour >= 16
    trading = e['date'].isin(calendar)
    eff = effective_dates(e, calendar, 16)                       # the panel's rule (vn.panel)
    monday = lambda d: d - pd.to_timedelta(d.dt.weekday, unit='D')
    summary = pd.Series({'ibes_with_time': len(e), 'ibes_after_calendar_end': beyond, 'share_after_1600': after.mean(),
                         'share_non_trading_day': (~trading).mean(),
                         'share_effective_week_differs': (monday(eff) != monday(e['date'])).mean(),
                         'compustat_only_rows': int((earn['source'] == 'compustat').sum())})
    profile = hour.value_counts(normalize=True).sort_index().rename('share').rename_axis('hour')
    return summary, profile


LEFTOVER = {   # forms the year/date masking rule does not cover (decisions.md row), searched in headline_masked
    'prefix_space_2digit': re.compile(r"(?i)\b(?:FY|CY|Q[1-4]|[1-4]Q|H[12]|[12]H)\s+(?:9\d|[0-3]\d)\b(?!\s*(?:%|percent|pct))"),
    'lowercase_month_date': re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b(?!\s*(?:%|percent))"),
    'day_first_date': re.compile(r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\b"),
    'year_2040_plus': re.compile(r"(?<![\d$.,])20[4-9]\d(?![\d%])"),
    'decade': re.compile(r"\b(?:19[0-9]0|20[0-2]0)s\b|['’][0-9]0s\b"),
}


def masking_leftovers(docs):
    """By year: share of headlines whose masked text still holds each leftover year/date form."""
    yr = YEAR(docs['week_start'])
    out = {name: docs['headline_masked'].str.contains(rx).groupby(yr).mean() for name, rx in LEFTOVER.items()}
    return pd.DataFrame(out).assign(headlines=docs.groupby(yr).size())


def entity_name_history(news):
    """Does RavenPack's entity_name change over time within an entity? Per entity: distinct names
    and the years each name appears. Returns (summary, per-entity table of the entities with >1 name)."""
    n = news[['rp_entity_id', 'entity_name', 'ts']] if 'rp_entity_id' in news else news[['permno', 'entity_name', 'ts']]
    key = n.columns[0]
    g = n.assign(year=n['ts'].dt.tz_localize(None).dt.year).groupby([key, 'entity_name'])['year'].agg(['min', 'max', 'size'])
    per = g.reset_index().groupby(key)
    names = per.size()
    multi = g.reset_index()[g.reset_index()[key].isin(names[names > 1].index)]
    summary = pd.Series({'entities': len(names), 'entities_with_2plus_names': int((names > 1).sum()),
                         'share_with_2plus': float((names > 1).mean())})
    return summary, multi


def filtered_in_sample(news, spec):
    """News after the relevance and company filters but NOT the novelty rule (the novelty diagnostics
    compare rules, so their baseline must be before any of them), with its document week, in sample."""
    k = filter_news(news, {**spec['news_filters'], 'novelty': None})
    k = k.assign(week_start=doc_week(k['ts']))
    return k[(k['week_start'] >= pd.Timestamp(spec['sample_first'])) & (k['week_start'] <= pd.Timestamp(spec['sample_last']))]


def novelty_missing(news, spec):
    """What a missing event_similarity_days goes with (RavenPack's guide does not define it): shares
    of rows with ESD missing, similarity key missing, category missing, and their overlaps."""
    k = filtered_in_sample(news, spec)
    esd, key, cat = k['event_similarity_days'].isna(), k['event_similarity_key'].isna(), k['category'].isna()
    return pd.Series({'rows': len(k), 'esd_missing': esd.mean(), 'key_missing': key.mean(), 'category_missing': cat.mean(),
                      'esd_missing_and_key_missing': (esd & key).mean(), 'esd_missing_key_present': (esd & ~key).mean(),
                      'esd_present_key_missing': (~esd & key).mean(), 'esd_missing_and_category_missing': (esd & cat).mean()})


def novelty_options(news, spec):
    """Candidate novelty rules (NOT chosen): rows, unique headlines and news firm-weeks each keeps, by
    year. event_similarity_days = days since a similar event for the entity, 0..365 (365: none in the
    past year). A headline survives if any of its rows passes the rule."""
    k = filtered_in_sample(news, spec)
    esd = k['event_similarity_days']
    rules = {'R0 exact duplicates only': pd.Series(True, index=k.index),
             'R1 drop ESD < 1 day, keep missing (frozen rule)': ~(esd < 1), 'R2 drop ESD < 7 days, keep missing': ~(esd < 7),
             'R3 drop ESD < 1 day and missing': esd >= 1, 'R4 drop ESD < 7 days and missing': esd >= 7,
             'R5 drop ESD < 30 days, keep missing': ~(esd < 30)}
    rows = []
    for name, keep in rules.items():
        kept = k[keep.to_numpy()]
        heads = kept.drop_duplicates(['permno', 'week_start', 'headline'])
        yr = YEAR(heads['week_start'])
        for y, g in heads.groupby(yr):
            rows.append({'rule': name, 'year': y, 'rows': int((YEAR(kept['week_start']) == y).sum()),
                         'headlines': len(g), 'news_firm_weeks': g.groupby(['week_start', 'permno']).ngroups})
    out = pd.DataFrame(rows)
    base = out[out['rule'].str.startswith('R0')].set_index('year')
    out['headline_share_of_R0'] = out['headlines'] / out['year'].map(base['headlines'])
    out['firm_week_share_of_R0'] = out['news_firm_weeks'] / out['year'].map(base['news_firm_weeks'])
    return out


def rule_hits(rows, aliases, rule, limit, rng):
    """Up to `limit` (row, rules fired) pairs, sampled from rows whose focal-firm masking fires `rule`."""
    firms = set(aliases.loc[aliases['rule'] == rule, 'permno'])
    cand = rows[rows['permno'].isin(firms)]
    cand = cand.sample(min(len(cand), 20 * limit), random_state=int(rng.integers(1 << 31)))
    hits = []
    for idx, r in cand.iterrows():
        a = aliases[(aliases['permno'] == r['permno']) & (aliases['valid_from'] < r['week_start'])]
        c = Counter()
        if len(a):
            mask(r['headline'], compile_firm(a), c)
        if c[rule]:
            hits.append((idx, dict(c)))
        if len(hits) == limit:
            break
    return hits


def masking_sample(docs, aliases, n, seed):
    """Markdown with n headlines (original / masked / R7u text): about 15% each where the
    capitalized-only name rule, the $TICK-only rule, the derived short-name rule and the derived
    fused-name rule fired (decisions.md Section C, 2026-11-24), the rest random. Firm-level:
    results/private."""
    rng = np.random.default_rng(seed)
    rules = ['name_capital', 'ticker_dollar', 'name_short', 'name_fused']
    k = max(1, int(0.15 * n))
    picks = []
    for rule in rules:
        picks += rule_hits(docs, aliases, rule, k, rng)
    rest = docs.drop(index=[i for i, _ in picks]).sample(n - len(picks), random_state=seed)
    picks += [(i, {}) for i in rest.index]
    lines = ['# Masking spot check (50 headlines; firm-level, never committed)', '']
    for j, (i, fired) in enumerate(picks, 1):
        r = docs.loc[i]
        lines += [f'{j}. week {r["week_start"]:%Y-%m-%d}, permno {r["permno"]}, rules fired: {fired or "random pick"}',
                  f'   - original: {r["headline"]}', f'   - masked:   {r["headline_masked"]}',
                  f'   - R7u text: {r["headline_u"]}', '']
    return '\n'.join(lines), len(picks)


def name_leftovers(docs, pairs):
    """Masking leftovers of company-name words (the Phase 6 audit's measure). pairs: (label, permno,
    WORD). Per word: headlines whose masked text still holds it with a capital first letter, how many
    are that firm's own, and the share. Before vs after the derived aliases (Section C, 2026-11-24)."""
    total, own = leftover_counts(docs, {w for _, _, w in pairs})
    rows = [(lab, total[w], own[(p, w)], own[(p, w)] / total[w] if total[w] else np.nan) for lab, p, w in pairs]
    return pd.DataFrame(rows, columns=['name', 'headlines', 'own_firm', 'own_share']).set_index('name')


def masking_fix_tables(before, after, derived, names):
    """Leftover focal-firm names before vs after the derived aliases. before / after: documents
    (permno, headline_masked); derived: aliases_derived.csv; names: (label, permno, WORD) for the words
    the Phase 6 audit flagged. Returns (aggregate table for results/, per-name table for
    results/private/). The aggregate counts own-firm headlines that still hold any derived word
    (short words, and fused forms written as one word)."""
    pairs = [(f'{p}:{a}', p, a.replace(' ', '').upper()) for p, a in zip(derived['permno'], derived['alias'])]
    rule = dict(zip([lab for lab, _, _ in pairs], derived['rule']))
    out = {}
    for when, docs in [('before', before), ('after', after)]:
        t = name_leftovers(docs, pairs)
        out[when] = t['own_firm'].groupby(t.index.map(rule)).sum()
    agg = pd.DataFrame(out).rename_axis('derived_rule')
    agg.loc['all'] = agg.sum()
    per_name = pd.concat({'before': name_leftovers(before, names), 'after': name_leftovers(after, names)}, axis=1)
    return agg, per_name

