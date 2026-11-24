"""Phase 1b pieces (panel, documents, masking) on SYNTHETIC clean frames (synth.make_synthetic_raw).
No real data is read. Run: .venv/bin/python -m pytest tests/test_phase1b.py -v -s
"""
import numpy as np, pandas as pd, pytest
from collections import Counter

from vn.config import SPEC
from vn.synth import make_synthetic_raw, CLOSURE_WEEK
from vn.panel import build_panel, price_features, target, week_list, last_day_before
from vn.docs import build_docs, doc_features, doc_week
from vn.masking import compile_firm, mask
from vn.subsample import firm_subsample
from canary import canary_test

STATIC = ('info', 'members', 'aliases')
T = pd.Timestamp
NY = 'America/New_York'


@pytest.fixture(scope='session')
def raw():
    return make_synthetic_raw(SPEC['seed'], SPEC)


@pytest.fixture(scope='session')
def panel(raw):
    return build_panel(raw, SPEC)


@pytest.fixture(scope='session')
def sub(raw):
    return firm_subsample(raw, SPEC['canary_n_firms'], SPEC['seed'])


def wide_ret(d):
    return d['prices'].pivot(index='date', columns='permno', values='ret').sort_index()


# ---- look-ahead canary ----------------------------------------------------------------------------
def test_canary_passes_on_panel_features(sub):
    build = lambda d: build_panel(d, SPEC)[SPEC['r2_cols']]
    assert canary_test(build, sub, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


def test_canary_passes_on_document_features(sub):
    build = lambda d: doc_features(build_docs(d, SPEC)[0])
    assert canary_test(build, sub, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


def test_canary_passes_on_r7u_document_features(sub):
    """The R7u text (names shown, years and dates masked) gets the same coverage as headline_masked."""
    build = lambda d: doc_features(build_docs(d, SPEC)[0], column='headline_u')
    assert canary_test(build, sub, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


def test_canary_fails_when_price_window_includes_target_week(sub):
    """Planted leak: price features computed for W + 7 days and relabeled W (windows include W)."""
    cols = list(SPEC['rv_windows']) + ['ret_w', 'ret_w_neg']
    def leaky(d):
        p = build_panel(d, SPEC)
        f = price_features(wide_ret(d), week_list(SPEC) + pd.Timedelta(days=7), SPEC)
        f = f.rename(index=lambda w: w - pd.Timedelta(days=7), level='week_start')
        return p[SPEC['r2_cols']].assign(**{c: f[c].reindex(p.index).to_numpy() for c in cols})
    assert not canary_test(leaky, sub, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


def test_canary_fails_when_monday_headlines_enter_that_mondays_document(sub):
    """Planted leak: timestamps moved back 12 hours, so Monday-morning headlines join that Monday."""
    def leaky(d):
        d2 = {**d, 'news': d['news'].assign(ts=d['news']['ts'] - pd.Timedelta(hours=12))}
        return doc_features(build_docs(d2, SPEC)[0])
    assert not canary_test(leaky, sub, SPEC['canary_cutoffs'], static=STATIC, seed=SPEC['seed'])


# ---- target ----------------------------------------------------------------------------------------
def test_y_matches_direct_computation_on_week_days(raw, panel):
    px = raw['prices']
    for (w, p) in panel.sample(25, random_state=SPEC['seed']).index:
        r = px.loc[(px['permno'] == p) & (px['date'] >= w) & (px['date'] < w + pd.Timedelta(days=7)), 'ret']
        want = np.log(np.sqrt(np.mean(r.dropna() ** 2)))
        assert np.isclose(panel.loc[(w, p), 'y'], want, rtol=1e-12)


def test_y_ignores_returns_outside_week(raw):
    ret, weeks = wide_ret(raw), week_list(SPEC)
    w = weeks[400]
    rng = np.random.default_rng(SPEC['seed'])
    outside = (ret.index < w) | (ret.index >= w + pd.Timedelta(days=7))
    ret2 = ret.copy()
    ret2.loc[outside] = ret.loc[outside].to_numpy() * rng.uniform(-5, 5, ret.loc[outside].shape)
    a = target(ret, weeks, SPEC).xs(w, level='week_start')['y']
    b = target(ret2, weeks, SPEC).xs(w, level='week_start')['y']
    assert np.array_equal(a.to_numpy(), b.reindex(a.index).to_numpy())


def test_short_weeks_are_dropped(raw, panel):
    weeks = week_list(SPEC)
    closed = weeks[CLOSURE_WEEK]                                    # Mon-Wed closed: 2 trading days
    assert closed not in panel.index.get_level_values('week_start')
    assert (panel['n_days'] >= SPEC['target']['min_days']).all()
    firm5 = panel.xs(10006, level='permno')                         # four missing returns in one week
    ret = wide_ret(raw)[10006]
    gap_week = ret[ret.isna()].index[0] - pd.Timedelta(days=ret[ret.isna()].index[0].weekday())
    assert gap_week not in firm5.index and gap_week in panel.index.get_level_values('week_start')


# ---- universe ----------------------------------------------------------------------------------------
def test_universe_is_point_in_time_with_one_permno_per_permco(raw, panel):
    cal = pd.DatetimeIndex(np.sort(raw['prices']['date'].unique()))
    idx = panel.index.to_frame(index=False)
    idx['asof'] = last_day_before(cal, pd.DatetimeIndex(idx['week_start']))
    m = idx.merge(raw['members'], on='permno')
    member = m[(m['start'] <= m['asof']) & (m['asof'] <= m['ending'])].drop_duplicates(['week_start', 'permno'])
    assert len(member) == len(idx)                                   # every row is a member at W
    assert not set(idx['permno']) & {10003, 10010}                   # share code 48; never a member
    assert 10011 in set(idx['permno'])                                # share code 18 (REIT) is in
    permco = raw['info'].drop_duplicates('permno').set_index('permno')['permco']
    assert idx.assign(pc=idx['permno'].map(permco)).groupby(['week_start', 'pc']).size().max() == 1
    rejoin = raw['members'][raw['members']['permno'] == 10005]
    gap = idx[(idx['permno'] == 10005) & (idx['asof'] > rejoin['ending'].min()) & (idx['asof'] < rejoin['start'].max())]
    assert gap.empty


def test_share_class_with_larger_market_cap_is_chosen(raw, panel):
    cal = pd.DatetimeIndex(np.sort(raw['prices']['date'].unique()))
    px = raw['prices'].assign(mcap=raw['prices']['prc'].abs() * raw['prices']['shrout'])
    mc = px[px['permno'].isin([10001, 10002])].pivot(index='date', columns='permno', values='mcap')
    chosen = panel.index.to_frame(index=False).query('permno in [10001, 10002]')
    asof = last_day_before(cal, pd.DatetimeIndex(chosen['week_start']))
    larger = mc.loc[asof].idxmax(axis=1).to_numpy()
    assert (chosen['permno'].to_numpy() == larger).all()
    assert set(chosen['permno']) == {10001, 10002}                   # both chosen at some point


# ---- documents and masking -------------------------------------------------------------------------
def test_document_week_boundaries():
    ts = pd.Series(pd.DatetimeIndex(['2020-06-01 00:00:00', '2020-05-31 23:59:59', '2020-06-01 08:30',
                                     '2021-03-14 03:30', '2021-11-07 01:30']).tz_localize(
        NY, ambiguous=[False] * 4 + [True]))
    want = pd.DatetimeIndex(['2020-06-08', '2020-06-01', '2020-06-08', '2021-03-15', '2021-11-08'])
    assert (pd.DatetimeIndex(doc_week(ts)) == want).all()


def test_filters_and_exact_duplicates(raw):
    docs, _ = build_docs(raw, SPEC)
    kept = raw['news'].merge(docs[['permno', 'ts', 'headline']], on=['permno', 'ts', 'headline'])
    assert (kept['relevance'] >= 90).all() and (kept['entity_type'] == 'COMP').all()
    assert not docs.duplicated(['permno', 'week_start', 'headline']).any()


def firm_mask(raw, permno, text):
    counts = Counter()
    return mask(text, compile_firm(raw['aliases'][raw['aliases']['permno'] == permno]), counts), counts


@pytest.mark.parametrize('permno, text, want', [
    (10001, "Alphabeta's CEO to step down", "[FIRM]'s CEO to step down"),
    (10001, 'ALPHABETA INC SHARES RISE', '[FIRM] SHARES RISE'),
    (10001, 'Alphabeta Inc. beats estimates', '[FIRM] beats estimates'),
    (10001, '$ABTA jumps; ABTA downgraded; ABTAX unchanged', '[FIRM] jumps; [FIRM] downgraded; ABTAX unchanged'),
    (10001, 'Alphabeta and Gartnerly in merger talks', '[FIRM] and Gartnerly in merger talks'),
    (10007, 'Analysts raise price target on Target', 'Analysts raise price target on [FIRM]'),
    (10007, 'TARGET CORP SHARES FALL', '[FIRM] SHARES FALL'),
    (10008, 'IT spending slows, Gartnerly says', 'IT spending slows, [FIRM] says'),
    (10008, 'Is it time to buy Gartnerly? (IT) $IT', 'Is it time to buy [FIRM]? ([FIRM]) [FIRM]'),
    (10009, 'A look at Agilux Technologies ahead of earnings', 'A look at [FIRM] ahead of earnings'),
    (10009, '$A rallies after NYSE: A listing news', '[FIRM] rallies after [FIRM] listing news'),
    (10004, 'Prism Platforms (PRSM) and Facet Networks', '[FIRM] ([FIRM]) and [FIRM]'),
])
def test_masking_cases(raw, permno, text, want):
    assert firm_mask(raw, permno, text)[0] == want


def test_every_alias_rule_fires_and_is_counted(raw):
    _, counts = build_docs(raw, SPEC)
    print(counts)
    assert all(counts.get(r, 0) > 0 for r in ['name', 'name_stripped', 'name_capital', 'ticker', 'ticker_dollar'])
    assert firm_mask(raw, 10008, '$IT and (IT)')[1]['ticker_dollar'] == 2
    assert firm_mask(raw, 10007, 'Target rises')[1]['name_capital'] == 1


def test_future_names_and_tickers_are_not_masked_early(raw):
    """Point-in-time aliases: firm 3 becomes Prism Platforms (PRSM) mid-sample. Before that week the
    new name and ticker stay visible (masking them would reveal the rename); afterwards both the new
    and the old name are masked."""
    from vn.masking import mask_headlines
    change = raw['info'].loc[raw['info']['permno'] == 10004, 'namedt'].max()
    first_new = raw['aliases'].query("permno == 10004 and alias == 'PRSM'")['valid_from'].iloc[0]
    assert first_new == change
    text = 'Facet Networks to trade as PRSM under the Prism Platforms name'
    before = change - pd.Timedelta(days=change.weekday()) - pd.Timedelta(weeks=4)
    after = change - pd.Timedelta(days=change.weekday()) + pd.Timedelta(weeks=4)
    news = pd.DataFrame({'permno': [10004, 10004], 'week_start': [before, after], 'headline': [text, text]})
    masked, _ = mask_headlines(news, raw['aliases'])
    assert masked.iloc[0] == '[FIRM] to trade as PRSM under the Prism Platforms name'
    assert masked.iloc[1] == '[FIRM] to trade as [FIRM] under the [FIRM] name'


# ---- years and dates (decisions.md "Years and dates in documents") --------------------------------
@pytest.mark.parametrize('text, want', [
    ('Results for Q3 2019 beat', 'Results for Q3 [YEAR] beat'),
    ('In 2020, revenue fell', 'In [YEAR], revenue fell'),
    ('Q4 2029 target; 1990 low', 'Q4 [YEAR] target; [YEAR] low'),
    ('Meeting on Nov. 23', 'Meeting on [DATE]'),
    ('Since March 2020, sales fell', 'Since [DATE], sales fell'),
    ('Nov. 23, 2020 filing', '[DATE] filing'),
    ('NOV 23 RALLY', '[DATE] RALLY'),
    ('December 1st meeting; Sept 2021 quarter', '[DATE] meeting; [DATE] quarter'),
    # not standalone years / not dates: unchanged
    ('$2019 million deal', '$2019 million deal'),
    ('2,019 jobs cut', '2,019 jobs cut'),
    ('Sales up 2019%', 'Sales up 2019%'),
    ('Up 2019.5 points; order 20195', 'Up 2019.5 points; order 20195'),
    ('1990s low; 1989 crash; 2040 plan', '1990s low; 1989 crash; 2040 plan'),
    ('2035 target; FY35; 2030s', '[YEAR] target; FY[YEAR]; 2030s'),
    ("'20s boom; 1/2 stake; 24/7 service; Q3 19 percent; Q1 sales", "'20s boom; 1/2 stake; 24/7 service; Q3 19 percent; Q1 sales"),
    # prefixed, two-digit and apostrophe years; numeric dates (added after the leakage audit)
    ('FY2019 guidance; 1Q2020 results; H1-2021 outlook', 'FY[YEAR] guidance; 1Q[YEAR] results; H1-[YEAR] outlook'),
    ("FY19 outlook; Q3'19 sales; 2Q20 beat; Class of '19", "FY[YEAR] outlook; Q3'[YEAR] sales; 2Q[YEAR] beat; Class of [YEAR]"),
    ('Filed 11/23/20; 11/23/2020; 2020-11-23 report', 'Filed [DATE]; [DATE]; [DATE] report'),
    ('1H2020 sales; 2H19 outlook; 2019Q3 revenue; 2020E EPS', '1H[YEAR] sales; 2H[YEAR] outlook; [YEAR]Q3 revenue; [YEAR]E EPS'),
    ('2019-20 season; 2019/20 budget; 2019-2020 plan', '[YEAR]-[YEAR] season; [YEAR]/[YEAR] budget; [YEAR]-[YEAR] plan'),
    ('2019-200 units; 2019Q3x; 2020s', '[YEAR]-200 units; [YEAR]Q3x; 2020s'),
    ("Q3’19 sales; FY’20 plan; Class of ’19", "Q3’[YEAR] sales; FY’[YEAR] plan; Class of [YEAR]"),
    ('Q3FY20 results; 1QFY2020 beat; fy2020 guidance; q3 fy20', 'Q3FY[YEAR] results; 1QFY[YEAR] beat; fy[YEAR] guidance; q3 fy[YEAR]'),
    ('A320 jets; Win10; H1 profit', 'A320 jets; Win10; H1 profit'),
    ('Outlook for next year', 'Outlook for next year'),
    ('Sales may 5x; Mar 3 percent', 'Sales may 5x; Mar 3 percent'),
])
def test_year_and_date_masking(text, want):
    from vn.masking import mask_dates
    assert mask_dates(text) == want


def test_documents_mask_years_and_dates_for_every_variant(raw):
    from vn.masking import YEAR_RE
    from vn.docs import date_mask_report
    docs, counts = build_docs(raw, SPEC)
    assert counts['year'] > 0 and not docs['headline_masked'].str.contains(YEAR_RE).any()
    assert not docs['headline_u'].str.contains(YEAR_RE).any()
    hit = docs[docs['headline'].str.contains('sets 2021 targets')].iloc[0]
    assert hit['headline_u'] == hit['headline'].replace('2021', '[YEAR]') and hit['n_year'] == 1
    assert '[FIRM] sets [YEAR] targets' == hit['headline_masked']
    report = date_mask_report(docs)
    print(report.head())
    assert report['headlines'].sum() == len(docs) and (report['share_with_year'] > 0).all()



def test_extra_aliases_need_their_own_valid_from(raw):
    """Manual aliases are point in time too: without valid_from they are refused; with it, they are
    not applied to earlier documents."""
    from vn.masking import make_aliases, mask_headlines
    extra = pd.DataFrame({'permno': [10002], 'alias': ['Alphabet Next']})
    with pytest.raises(ValueError):
        make_aliases(raw['info'], raw['news'], SPEC, extra=extra)
    since = pd.Timestamp(SPEC['canary_cutoffs'][0])
    al = make_aliases(raw['info'], raw['news'], SPEC, extra=extra.assign(valid_from=since))
    news = pd.DataFrame({'permno': [10002, 10002], 'headline': ['Alphabet Next unveiled'] * 2,
                         'week_start': [since - pd.Timedelta(weeks=1), since + pd.Timedelta(weeks=1)]})
    masked, _ = mask_headlines(news, al)
    assert list(masked) == ['Alphabet Next unveiled', '[FIRM] unveiled']



# ---- design-freeze features ------------------------------------------------------------------------
def test_masking_year_range_matches_config():
    from vn.masking import mask_dates
    lo, hi = SPEC['mask']['year_range']
    assert mask_dates(f'{lo} {hi} {lo - 1} {hi + 1}') == f'[YEAR] [YEAR] {lo - 1} {hi + 1}'


def test_effective_earnings_dates():
    """After 16:00 or on a non-trading day -> next trading day; no time (Compustat) or beyond the
    calendar -> raw date. earn_next / earn_last then use the effective date."""
    from vn.panel import effective_dates, earn_features
    cal = pd.bdate_range('2015-01-05', '2015-01-30')
    e = pd.DataFrame({'permno': [1, 2, 3, 4, 5],
                      'date': pd.to_datetime(['2015-01-09', '2015-01-09', '2015-01-10', '2015-01-10', '2015-02-07']),
                      'anntims': ['16:05:00', '07:00:00', '09:00:00', None, '16:30:00']})
    eff = effective_dates(e, cal, 16)
    assert list(eff.dt.strftime('%m-%d')) == ['01-12', '01-09', '01-12', '01-10', '02-07']
    nxt, last = earn_features(e, cal, SPEC['earn'])
    assert (T('2015-01-12'), 1) in nxt.index and (T('2015-01-05'), 1) not in nxt.index   # moved to next week
    assert (T('2015-01-05'), 2) in nxt.index and (T('2015-01-19'), 1) in last.index


def test_turnover_matches_direct_computation(raw, panel):
    px = raw['prices'].sort_values('date')
    for (w, p) in panel.sample(15, random_state=SPEC['seed']).index:
        d = px[(px['permno'] == p) & (px['date'] < w)].tail(21)
        t = d['vol'] / (d['shrout'] * 1000)
        assert np.isclose(panel.loc[(w, p), 'log_turn_w'], np.log(t.tail(5).mean()), rtol=1e-10)
        assert np.isclose(panel.loc[(w, p), 'log_turn_m'], np.log(t.mean()), rtol=1e-10)


def test_relative_news_volume_averages_zero_over_the_universe(raw):
    from vn.panel import universe, news_volume, week_list
    docs, _ = build_docs(raw, SPEC)
    cal = pd.DatetimeIndex(np.sort(raw['prices']['date'].unique()))
    uni = universe(raw, week_list(SPEC), cal, SPEC).set_index(['week_start', 'permno'])
    nv = news_volume(uni.index, docs)
    assert nv['news_rel'].groupby(level='week_start').mean().abs().max() < 1e-12
    p = build_panel(raw, SPEC, docs=docs)
    assert np.allclose(p['news_rel'], nv['news_rel'].reindex(p.index))      # computed before the y drop


def test_novelty_rule_drops_same_day_repeats_and_keeps_no_event_rows(raw):
    docs, _ = build_docs(raw, SPEC)
    kept = raw['news'].merge(docs[['permno', 'ts', 'headline']], on=['permno', 'ts', 'headline'])
    esd = kept['event_similarity_days']
    assert not (esd < 1).any() and esd.isna().any() and (esd >= 1).any()
