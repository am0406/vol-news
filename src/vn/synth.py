"""Synthetic data with the schema of the real data dict, for testing the harness before WRDS data
arrives. Nothing here reads or fits real data.

make_synthetic(seed, spec) returns a data dict whose frames all keep week_start and permno as COLUMNS
(the canary needs the timing column as a column):
  features : the R1 and R2 columns of config.R2_COLS, one row per firm-week in the universe
  target   : y, log weekly realized volatility of week W
  tfidf    : 150 sparse, nonnegative, L2-normalized columns (tf-idf-like)
  emb      : 32 dense Gaussian columns (embedding-like)
  llm_m    : 8 integer labels in -2..2 (LLM-label-like)
Every text block is exactly 0 in no-news weeks. synth_panel / synth_blocks set the (week_start, permno)
index; they stand in for build_panel / build_block until real data arrives.

Planted effect: in news weeks a signal s ~ N(0, 1), independent of every R2 feature, adds beta * s to y.
Only `signal_block` carries a noisy copy of s; the other two blocks are built the same way from pure
noise. Timing mirrors the real design: the row dated W holds features known before W (last week's y,
return, news count and text) and y realized during W.
"""
import numpy as np, pandas as pd
from vn.masking import make_aliases

BLOCK_WIDTH = {'tfidf': 150, 'emb': 32, 'llm_m': 8}
VIX_MEAN = np.log(18.0)                  # long-run log VIX level
EARN_EVERY = 13                          # weeks between earnings announcements


def _firms(rng, n_firms, n_weeks):
    """Static firm traits and the [start, end) week indices each firm spends in the universe."""
    start, end = np.zeros(n_firms, int), np.full(n_firms, n_weeks)
    late = rng.choice(n_firms, n_firms // 5, replace=False)             # 20% enter later
    start[late] = rng.integers(26, n_weeks // 2, late.size)
    others = np.setdiff1d(np.arange(n_firms), late)
    leave = rng.choice(others, n_firms // 7, replace=False)            # about 14% leave early
    end[leave] = rng.integers(n_weeks // 2, n_weeks - 26, leave.size)
    ind = np.r_[np.arange(12), rng.integers(0, 12, n_firms - 12)] + 1  # every FF12 industry present
    size = rng.normal(10.0, 1.0, n_firms)                              # log market cap at the start
    ind_effect = rng.normal(0.0, 0.15, 12)
    mu = -3.9 - 0.1 * (size - 10.0) + ind_effect[ind - 1] + rng.normal(0.0, 0.15, n_firms)
    return pd.DataFrame({'permno': 10001 + np.arange(n_firms), 'start': start, 'end': end,
                         'ind': ind, 'size': size, 'mu': mu,
                         'news_rate': rng.normal(0.8, 0.7, n_firms),      # log baseline headlines
                         'earn_off': rng.integers(0, EARN_EVERY, n_firms)})


def _market(rng, n_weeks):
    """log VIX known before each week W: a persistent AR(1) around log(18)."""
    v = np.empty(n_weeks)
    v[0] = VIX_MEAN
    for t in range(1, n_weeks):
        v[t] = VIX_MEAN + 0.95 * (v[t - 1] - VIX_MEAN) + 0.12 * rng.standard_normal()
    return v


def _paths(rng, firms, v, beta):
    """(weeks x firms) arrays: latent log vol h, return, headline count, signal s, earnings flag, y."""
    T, N = len(v), len(firms)
    mu, rate = firms['mu'].to_numpy(), firms['news_rate'].to_numpy()
    earn = ((np.arange(T)[:, None] - firms['earn_off'].to_numpy()) % EARN_EVERY == 0).astype(float)
    h, ret, n_news = np.empty((T, N)), np.empty((T, N)), np.empty((T, N))
    h_prev, z_prev, e_prev = mu.copy(), np.zeros(N), np.zeros(N)
    for t in range(T):
        # headlines in [W-7, W) respond to last week's volatility and last week's earnings
        n_news[t] = rng.poisson(np.exp(rate + 0.8 * (h_prev - mu) + 0.7 * e_prev))
        # leverage effect through last week's standardized shock z (bounded, so h cannot explode)
        h[t] = (mu + 0.6 * (h_prev - mu) + 0.5 * (v[t] - VIX_MEAN)
                - 0.1 * np.minimum(z_prev, 0.0) + 0.2 * rng.standard_normal(N))
        z = rng.standard_normal(N)
        ret[t] = np.exp(h[t] + 0.3 * earn[t]) * np.sqrt(5.0) * z
        h_prev, z_prev, e_prev = h[t], z, earn[t]
    s = rng.standard_normal((T, N)) * (n_news > 0)                     # text exists only with news
    y = h + 0.3 * earn + beta * s + 0.3 * rng.standard_normal((T, N))
    return {'h': h, 'ret': ret, 'n_news': n_news, 's': s, 'earn': earn, 'y': y}


def _lagged(a, active, window=1, min_obs=1):
    """Mean of the previous `window` weeks of a (weeks x firms) array, using in-universe weeks only."""
    past = pd.DataFrame(np.where(active, a, np.nan)).shift(1)
    return past.rolling(window, min_periods=min_obs).mean().to_numpy()


def _features(p, firms, v, active):
    """The R2 columns as (weeks x firms) arrays; row W uses only information from before W."""
    T, N = active.shape
    ret_w = _lagged(p['ret'], active)
    size = firms['size'].to_numpy() + np.vstack([np.zeros(N), np.cumsum(p['ret'], axis=0)[:-1]])
    f = {'rv_w': _lagged(p['y'], active), 'rv_m': _lagged(p['y'], active, 4, 3),
         'rv_y': _lagged(p['y'], active, 52, 40), 'ret_w': ret_w,
         'ret_w_neg': np.minimum(ret_w, 0.0), 'log_mcap': size}
    for k in range(1, 12):
        f[f'ff12_{k}'] = np.tile((firms['ind'].to_numpy() == k).astype(float), (T, 1))
    f['log_vix'] = np.tile(v[:, None], (1, N))
    f['earn_next'] = p['earn']                                         # scheduled: known at W
    f['earn_last'] = np.vstack([np.zeros(N), p['earn'][:-1]])
    f['log1p_n_news'] = np.log1p(p['n_news'])
    week_mean = np.nanmean(np.where(active, f['log1p_n_news'], np.nan), axis=1, keepdims=True)
    f['news_rel'] = f['log1p_n_news'] - week_mean                     # minus the week's cross-firm mean
    f['no_news'] = (p['n_news'] == 0).astype(float)
    f['log_turn_w'] = np.log(_lagged(p['turn'], active))
    f['log_turn_m'] = np.log(_lagged(p['turn'], active, 4, 3))
    return f


def _block(rng, kind, s, news, planted, gamma):
    """One text block for the in-universe firm-weeks (1-D s and news); exactly 0 without news."""
    n, k = len(s), BLOCK_WIDTH[kind]
    sig = gamma * s if planted else np.zeros(n)
    if kind == 'tfidf':                  # about 10 terms per week; terms 0-9 "risky", 10-19 "calm"
        X = rng.exponential(1.0, (n, k)) * (rng.random((n, k)) < 0.07)
        X[:, :10] += np.maximum(sig, 0.0)[:, None]
        X[:, 10:20] += np.maximum(-sig, 0.0)[:, None]
        norm = np.sqrt((X ** 2).sum(axis=1, keepdims=True))
        X = X / np.where(norm > 0, norm, 1.0)
    elif kind == 'emb':                  # the signal lies along one fixed direction u
        u = rng.standard_normal(k)
        X = rng.standard_normal((n, k)) + sig[:, None] * (u / np.linalg.norm(u))
    else:                                # llm_m: label 0 reads the signal, rounded to -2..2
        X = rng.standard_normal((n, k))
        X[:, 0] += sig
        X = np.clip(np.round(X), -2, 2)
    X[~news] = 0.0
    return X


def make_synthetic(seed, spec, n_firms=100, signal_block='emb', beta=0.15, gamma=1.0):
    """Synthetic data dict (see the module docstring). beta: effect of s on y; gamma: strength of s
    inside the planted block (its noise has unit scale)."""
    if signal_block not in BLOCK_WIDTH:
        raise ValueError(f'signal_block must be one of {list(BLOCK_WIDTH)}')
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(spec['sample_first'], spec['sample_last'], freq='W-MON')
    firms, v = _firms(rng, n_firms, len(weeks)), _market(rng, len(weeks))
    t_idx = np.arange(len(weeks))[:, None]
    active = (t_idx >= firms['start'].to_numpy()) & (t_idx < firms['end'].to_numpy())
    p = _paths(rng, firms, v, beta)
    extra = np.random.default_rng([seed, 1])     # own stream: the draws above stay as before the freeze
    p['turn'] = np.exp(-5.5 + 0.5 * (p['h'] - firms['mu'].to_numpy()) + 0.2 * extra.standard_normal(p['h'].shape))
    feats = _features(p, firms, v, active)
    ti, fi = np.nonzero(active)                                       # long format: in-universe cells
    keys = {'week_start': weeks[ti], 'permno': firms['permno'].to_numpy()[fi]}
    data = {'features': pd.DataFrame({**keys, **{c: feats[c][ti, fi] for c in spec['r2_cols']}}),
            'target': pd.DataFrame({**keys, 'y': p['y'][ti, fi]})}
    news = p['n_news'][ti, fi] > 0
    for kind, k in BLOCK_WIDTH.items():
        X = _block(rng, kind, p['s'][ti, fi], news, kind == signal_block, gamma)
        cols = {f'{kind}_{j}': X[:, j] for j in range(k)}
        data[kind] = pd.DataFrame({**keys, **cols})
    return data


def synth_panel(data):
    """Stand-in for build_panel: features joined with y, indexed (week_start, permno), sorted."""
    panel = data['features'].merge(data['target'], on=['week_start', 'permno'], how='left',
                                   validate='one_to_one')
    return panel.set_index(['week_start', 'permno']).sort_index()


def synth_blocks(data, names=tuple(BLOCK_WIDTH)):
    """Stand-in for build_block: each text block indexed (week_start, permno), sorted like the panel."""
    return {n: data[n].set_index(['week_start', 'permno']).sort_index() for n in names}


# =====================================================================================================
# Raw clean frames (Phase 1b inputs): make_synthetic_raw(seed, spec) -> prices, vix, earn, news,
# members, info, aliases. Same columns as data/clean/*.parquet will have. Built-in edge cases:
#   firms 0 and 1  two share classes of one permco; their market caps cross mid-sample
#   firm 2         share code 48 (outside 10/11/12/18): never in the universe
#   firm 10        share code 18 (a REIT): in the universe
#   firm 3         name and ticker change mid-sample (two name records)
#   firm 4         leaves the S&P 500 and rejoins;  firms 70-79: join late; 60-69: leave early
#   firm 5         missing returns on four days of one week (that week drops for firm 5)
#   firm 6         'Target Corp' (stripped name is a common word: capitalized-only masking)
#   firms 7, 8     tickers 'IT' and 'A' (masked only as $IT, (IT), NYSE: IT)
#   firm 9         never an S&P 500 member
#   calendar       holidays, plus a market closure leaving a 2-trading-day week (dropped for all)
#   news           tz-aware New York timestamps over all 7 days, headlines at exactly Monday 00:00,
#                  Sunday 23:59:59 and Monday 08:30, relevance below 90, exact duplicates, other
#                  firms' names, a year inside a headline, a few non-company entities
# =====================================================================================================
NY = 'America/New_York'
SPECIAL_NAMES = {0: ('Alphabeta Inc', 'ABTA'), 1: ('Alphabeta Inc', 'ABTC'), 6: ('Target Corp', 'TGT'),
                 7: ('Gartnerly Inc', 'IT'), 8: ('Agilux Technologies Inc', 'A')}
NAME_CHANGE = (('Facet Networks Inc', 'FCTN'), ('Prism Platforms Inc', 'PRSM'))   # firm 3
SYLLABLES = ['bor', 'cal', 'den', 'fio', 'gar', 'hel', 'jun', 'kor', 'lum', 'mer', 'nov', 'pax',
             'quin', 'ros', 'sol', 'tav', 'ul', 'ven', 'wex', 'zan']
KINDS = ['Industries', 'Systems', 'Foods', 'Energy', 'Financial', 'Health', 'Retail', 'Motors']
CLOSURE_WEEK = 150                    # index of the week whose Mon-Wed are closed (2 trading days left)
HEADLINES = ['{full} reports quarterly results', '{upper} SHARES RISE AFTER UPGRADE',
             "{short}'s chief executive to step down", '${tic} jumps in premarket trading',
             '{tic} downgraded at broker', '{short} and {other} in merger talks',
             'Analysts raise price target on {short}', 'A look at {short} ahead of earnings',
             'IT spending slows, {short} says', 'Stocks to watch: {short}, {other}',
             'Is it time to buy {short}? ({tic})', 'NYSE: {tic} hits a new high',
             '{short} faces probe over accounting', '{short} sets 2021 targets']


def _calendar(spec, n_weeks_after=1):
    """Weekday trading days with fixed holidays, Thanksgiving, and one 3-day market closure."""
    last = pd.Timestamp(spec['sample_last']) + pd.Timedelta(days=7 * n_weeks_after)
    days = pd.bdate_range(spec['prices_first'], last)
    md = days.month * 100 + days.day
    thanksgiving = (days.month == 11) & (days.weekday == 3) & (days.day >= 22) & (days.day <= 28)
    keep = ~(np.isin(md, [101, 704, 1225]) | thanksgiving)
    closed = pd.Timestamp(spec['sample_first']) + pd.Timedelta(weeks=CLOSURE_WEEK)
    keep &= ~days.isin(pd.date_range(closed, periods=3))
    return days[keep]


def _firm_names(rng, n_firms):
    """(name, ticker) for every firm: the special ones, then made-up names with unique tickers."""
    out, used = {}, {t for _, t in SPECIAL_NAMES.values()} | {t for _, t in NAME_CHANGE}
    for i in range(n_firms):
        if i in SPECIAL_NAMES:
            out[i] = SPECIAL_NAMES[i]
            continue
        while True:
            stem = ''.join(rng.choice(SYLLABLES, 2)).capitalize()
            tic = stem[:4].upper()
            if tic not in used:
                break
        used.add(tic)
        out[i] = (f'{stem} {rng.choice(KINDS)} Inc', tic)
    out[3] = NAME_CHANGE[0]
    return out


def _info(rng, names, calendar):
    """CRSP-style names history: one record per firm, two for firm 3 (name change mid-sample)."""
    first, last, mid = calendar[0] - pd.Timedelta(days=3650), calendar[-1] + pd.Timedelta(days=365), \
        calendar[len(calendar) // 2]
    sic = rng.choice([2000, 2510, 3560, 1311, 2810, 3570, 4813, 4911, 5311, 2834, 6020, 7011], len(names))
    rows = []
    for i, (name, tic) in names.items():
        permco = 20001 if i in (0, 1) else 20000 + i + 2
        base = {'permno': 10001 + i, 'permco': permco, 'shrcd': {2: 48, 10: 18}.get(i, 11), 'siccd': int(sic[i]),
                'exchcd': 1, 'ncusip': f'{10001 + i:05d}{i:03d}'}
        start = first
        if i == 3:
            rows.append({**base, 'namedt': start, 'nameenddt': mid - pd.Timedelta(days=1),
                         'comnam': name.upper(), 'ticker': tic})
            (name, tic), start = NAME_CHANGE[1], mid
        rows.append({**base, 'namedt': start, 'nameenddt': last, 'comnam': name.upper(), 'ticker': tic})
    return pd.DataFrame(rows)


def _members(rng, n_firms, calendar):
    """S&P 500 membership spells (permno, start, end): late joiners, early leavers, a rejoiner."""
    a, z, rows = calendar[0], calendar[-1], []
    n = len(calendar)
    for i in range(n_firms):
        p = 10001 + i
        if i == 9:
            continue                                                   # never a member
        if i == 4:                                                     # leaves and rejoins
            rows += [(p, a, calendar[n // 3]), (p, calendar[n // 2], z)]
        elif 60 <= i < 70:
            rows.append((p, a, calendar[rng.integers(n // 4, 3 * n // 4)]))
        elif 70 <= i < 80:
            rows.append((p, calendar[rng.integers(n // 4, 3 * n // 4)], z))
        else:
            rows.append((p, a, z))
    return pd.DataFrame(rows, columns=['permno', 'start', 'ending'])


def _earn(rng, n_firms, calendar, extra):
    """Quarterly announcements (permno, date, anntims, source): IBES-like Eastern times before the open,
    midday or after the close (16:00+), some on a Saturday, and 5% Compustat-only rows with no time."""
    rows = []
    for i in range(n_firms):
        k = int(rng.integers(0, 63))
        while k < len(calendar):
            rows.append((10001 + i, calendar[k]))
            k += int(rng.integers(58, 68))                               # about every 13 weeks
    e = pd.DataFrame(rows, columns=['permno', 'date'])
    e['anntims'] = extra.choice(['07:00:00', '08:30:00', '12:00:00', '16:05:00', '16:30:00'], len(e))
    sat = extra.random(len(e)) < 0.02
    e.loc[sat, 'date'] = e.loc[sat, 'date'] + pd.to_timedelta(5 - e.loc[sat, 'date'].dt.weekday, unit='D')
    comp = extra.random(len(e)) < 0.05
    e['source'] = np.where(comp, 'compustat', 'ibes')
    e.loc[comp, 'anntims'] = None
    return e


def _returns(rng, n_firms, calendar, earn):
    """(days x firms) daily returns: AR(1) log volatility, bigger moves on announcement days; firm 1
    tracks firm 0 (share classes); firm 5 misses four days of one week."""
    T = len(calendar)
    mu = rng.normal(np.log(0.017), 0.25, n_firms)
    h, r = mu.copy(), np.empty((T, n_firms))
    jump = np.zeros((T, n_firms))
    pos = calendar.get_indexer(earn['date'])                         # -1 for a non-trading day
    ok = pos >= 0
    jump[pos[ok], earn['permno'].to_numpy()[ok] - 10001] = 1.0
    for t in range(T):
        h = mu + 0.97 * (h - mu) + 0.12 * rng.standard_normal(n_firms)
        r[t] = np.exp(h) * (1 + 2.0 * jump[t]) * rng.standard_normal(n_firms)
    r[:, 1] = r[:, 0] + 0.002 * rng.standard_normal(T)
    week = (calendar - pd.to_timedelta(calendar.weekday, unit='D'))
    target_week = week.unique()[300]
    r[np.flatnonzero(week == target_week)[:4], 5] = np.nan
    return np.clip(r, -0.5, 0.5)


def _prices(rng, r, calendar, extra):
    """Long prices frame (permno, date, ret, prc, shrout); firm 1's share count jumps mid-sample so
    the two share classes swap which one is larger."""
    T, n = r.shape
    prc = 40.0 * np.exp(np.nancumsum(np.log1p(np.nan_to_num(r)), axis=0)) * rng.uniform(0.5, 2, n)
    shrout = np.tile(rng.uniform(1e5, 2e6, n), (T, 1))
    shrout[:, 0], shrout[:, 1] = 9e5, 5e5
    shrout[T // 2:, 1] = 2e6
    idx = pd.MultiIndex.from_product([calendar, 10001 + np.arange(n)], names=['date', 'permno'])
    vol = shrout * 1000 * np.exp(extra.normal(-5.5, 0.4, (T, n)))        # daily turnover about 0.4%
    df = pd.DataFrame({'ret': r.reshape(-1), 'prc': prc.reshape(-1), 'shrout': shrout.reshape(-1),
                       'vol': vol.reshape(-1).round()}, index=idx).reset_index()
    return df[['permno', 'date', 'ret', 'prc', 'shrout', 'vol']]


def _vix(rng, calendar):
    """FRED-like VIXCLS: AR(1) around 18, about 2% of days missing."""
    v = np.empty(len(calendar))
    v[0] = 18.0
    for t in range(1, len(calendar)):
        v[t] = 18.0 + 0.97 * (v[t - 1] - 18.0) + 1.2 * rng.standard_normal()
    v = np.clip(v, 9.0, 80.0)
    v[rng.random(len(calendar)) < 0.02] = np.nan
    return pd.DataFrame({'date': calendar, 'vix': v})


def _headline(rng, full, short, tic, other):
    t = HEADLINES[rng.integers(len(HEADLINES))]
    return t.format(full=full, upper=full.upper(), short=short, tic=tic, other=other)


def _news_times(rng, spec, counts):
    """UTC-uniform timestamps over the 7 days before each Monday, converted to New York time."""
    weeks = pd.date_range(pd.Timestamp(spec['sample_first']) - pd.Timedelta(days=7),
                          spec['sample_last'], freq='W-MON')
    starts = (weeks - pd.Timedelta(days=7)).tz_localize(NY).tz_convert('UTC')   # midnights: unambiguous
    wk = np.repeat(np.arange(len(weeks)), counts.reshape(len(weeks), -1).sum(axis=1))  # week-major
    secs = rng.integers(0, 7 * 86400, wk.size)
    return (starts[wk] + pd.to_timedelta(secs, unit='s')).tz_convert(NY), weeks, wk


def _news(rng, spec, names, info):
    """Clean news frame: permno, ts (New York), headline, relevance, entity_name, entity_type."""
    n_firms = len(names)
    rate = rng.uniform(0.8, 4.0, n_firms)
    n_weeks = len(pd.date_range(pd.Timestamp(spec['sample_first']) - pd.Timedelta(days=7),
                                spec['sample_last'], freq='W-MON'))
    counts = rng.poisson(np.tile(rate, n_weeks))                        # (week, firm) flattened
    ts, weeks, wk = _news_times(rng, spec, counts)
    firm = np.tile(np.arange(n_firms), n_weeks).repeat(counts)
    change = info.loc[info['permno'] == 10004, 'namedt'].max()          # firm 3's new name from here
    rows = []
    for t, f in zip(ts, firm):
        full, tic = NAME_CHANGE[1] if (f == 3 and t.tz_localize(None) >= change) else names[f]
        short = full.rsplit(' ', 1)[0]
        other = names[(f + 1 + rng.integers(n_firms - 1)) % n_firms][0].rsplit(' ', 1)[0]
        rows.append((10001 + f, t, _headline(rng, full, short, tic, other), full + '.'))
    news = pd.DataFrame(rows, columns=['permno', 'ts', 'headline', 'entity_name'])
    news['relevance'] = np.where(rng.random(len(news)) < 0.15, rng.uniform(20, 89, len(news)),
                                 rng.uniform(90, 100, len(news))).round()
    news['entity_type'] = np.where(rng.random(len(news)) < 0.02, 'PROD', 'COMP')
    return news


def _novelty(extra, news):
    """event_similarity_days: 35% no event (missing), 25% same-day repeats (< 1 day), the rest 1-365."""
    u = extra.random(len(news))
    esd = np.where(u < 0.35, np.nan, np.where(u < 0.60, extra.uniform(0, 1, len(news)), extra.uniform(1, 365, len(news))))
    return news.assign(event_similarity_days=esd)


def _news_edges(news, spec):
    """Headlines at the week boundaries: Monday 00:00:00 exactly (next week's document), Sunday
    23:59:59 and Monday 08:30 (a Monday-morning headline), plus exact duplicates within a week."""
    base = news.iloc[:3].copy()
    monday = pd.Timestamp(spec['canary_cutoffs'][0])
    stamps = [monday, monday - pd.Timedelta(seconds=1), monday + pd.Timedelta(hours=8, minutes=30)]
    edges = base.assign(ts=pd.DatetimeIndex(stamps).tz_localize(NY), relevance=100.0, entity_type='COMP',
                        headline=['Edge midnight story', 'Edge sunday story', 'Edge monday story'])
    dups = news.sample(frac=0.05, random_state=0)
    dups = dups.assign(ts=dups['ts'] - pd.Timedelta(seconds=30))       # same headline, same week
    return pd.concat([news, edges, dups], ignore_index=True)


def make_synthetic_raw(seed, spec, n_firms=80):
    """Clean daily frames for testing build_panel / build_docs (see the block comment above)."""
    rng = np.random.default_rng(seed)
    calendar = _calendar(spec)
    names = _firm_names(rng, n_firms)
    info = _info(rng, names, calendar)
    extra = np.random.default_rng([seed, 2])     # own stream for fields added at the freeze
    earn = _earn(rng, n_firms, calendar, extra)
    prices = _prices(rng, _returns(rng, n_firms, calendar, earn), calendar, extra)
    news = _novelty(extra, _news_edges(_news(rng, spec, names, info), spec))
    data = {'prices': prices, 'vix': _vix(rng, calendar), 'earn': earn, 'news': news,
            'members': _members(rng, n_firms, calendar), 'info': info}
    data['aliases'] = make_aliases(info, news, spec)
    return data
