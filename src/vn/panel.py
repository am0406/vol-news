"""The weekly panel (decisions.md Section B: "Universe", "Week and timing", "Target", "Benchmark (R1)",
"News volume (R2)", "rv_w and rv_m minimum observations").

The row dated W (a Monday) holds what is known before Monday 00:00 New York time, plus the target y
realized over the trading days of W. Inputs are the clean frames of the data dict:
  prices  permno, date, ret, prc, shrout, vol (CRSP daily; |prc| because CRSP marks bid/ask midpoints
          with a negative sign)          vix   date, vix (FRED VIXCLS)
  earn    permno, date, anntims (announcement, treated as scheduled; anntims Eastern, may be missing)
  members permno, start, ending (S&P 500 membership spells)            [static]
  info    CRSP names history: permno, permco, namedt, nameenddt, ticker, comnam, shrcd, siccd [static]
  news / aliases: see vn.docs
Universe at W: S&P 500 member on the last trading day before W, share code 10, 11, 12 or 18 in the
name record valid that day, one permno per permco (largest market cap that day).
"""
import numpy as np, pandas as pd
from vn.docs import build_docs, news_counts

# Fama-French 12 industries from 4-digit SIC: Ken French's Siccodes12.txt (Data Library, "Download
# industry definitions"), checked against the downloaded file on 2026-11-23. Unlisted codes -> 12 Other.
FF12_SIC = {1: [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],
            2: [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716),
                (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)],
            3: [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629),
                (3700, 3709), (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799),
                (3830, 3839), (3860, 3899)],
            4: [(1200, 1399), (2900, 2999)], 5: [(2800, 2829), (2840, 2899)],
            6: [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],
            7: [(4800, 4899)], 8: [(4900, 4949)], 9: [(5000, 5999), (7200, 7299), (7600, 7699)],
            10: [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)], 11: [(6000, 6999)]}


def ff12(sic):
    """FF12 industry number (1-12) for an array of SIC codes."""
    sic = np.asarray(sic, float)
    out = np.full(sic.shape, 12)
    for k, ranges in FF12_SIC.items():
        for lo, hi in ranges:
            out[(sic >= lo) & (sic <= hi)] = k
    return out


def week_list(spec):
    return pd.date_range(spec['sample_first'], spec['sample_last'], freq='W-MON')


def last_day_before(calendar, weeks):
    """For each Monday W, the last trading day strictly before W."""
    return calendar[prior_positions(calendar, weeks)]


def prior_positions(calendar, weeks):
    """Position of the last trading day strictly before each W. Refuses weeks with no earlier
    trading day: position -1 would silently pick the LAST (future) row."""
    pos = np.searchsorted(calendar, weeks, side='left') - 1
    if (pos < 0).any():
        raise ValueError('a week starts before the first trading day in prices')
    return pos


def universe(data, weeks, calendar, spec):
    """(week_start, permno) rows of the point-in-time universe, with permco, siccd and market cap."""
    asof = pd.DataFrame({'week_start': weeks, 'asof': last_day_before(calendar, weeks)})
    m = asof.merge(data['members'], how='cross')
    m = m[(m['start'] <= m['asof']) & (m['asof'] <= m['ending'])][['week_start', 'asof', 'permno']]
    m = m.merge(data['info'], on='permno')
    m = m[(m['namedt'] <= m['asof']) & (m['asof'] <= m['nameenddt'])]      # name record valid that day
    m = m[m['shrcd'].isin(spec['share_codes'])]
    px = data['prices'][['permno', 'date', 'prc', 'shrout']].rename(columns={'date': 'asof'})
    m = m.merge(px, on=['permno', 'asof'])
    m = m.assign(mcap=m['prc'].abs() * m['shrout']).dropna(subset=['mcap'])
    m = m.sort_values(['week_start', 'permco', 'mcap', 'permno'], ascending=[True, True, False, True])
    m = m.drop_duplicates(['week_start', 'permco'])                       # one permno per permco
    return m[['week_start', 'permno', 'permco', 'siccd', 'mcap']].drop_duplicates(['week_start', 'permno'])


def log_rv(mean_sq, floor):
    """log of sqrt(mean squared return), with a zero mean floored (the target formula)."""
    return np.log(np.sqrt(np.maximum(mean_sq, floor)))


def target(ret, weeks, spec):
    """y for each (week_start, permno): trading days d with W <= d < W + 7 only; rows with fewer than
    min_days returns are dropped; y_floored flags a zero mean. ret: wide (date x permno)."""
    wk = ret.index - pd.to_timedelta(ret.index.weekday, unit='D')         # Monday of each date's week
    g = (ret ** 2).groupby(wk)
    mean_sq, n = g.mean().stack(future_stack=True), g.count().stack(future_stack=True)
    t = pd.DataFrame({'mean_sq': mean_sq, 'n_days': n.reindex(mean_sq.index)})
    t.index.names = ['week_start', 'permno']
    t = t[t.index.get_level_values('week_start').isin(weeks) & (t['n_days'] >= spec['target']['min_days'])]
    floor = spec['target']['floor']
    return t.assign(y=log_rv(t['mean_sq'], floor), y_floored=(t['mean_sq'] <= 0).astype(float))[
        ['y', 'y_floored', 'n_days']]


def price_features(ret, weeks, spec):
    """rv_w, rv_m, rv_y, ret_w, ret_w_neg from the trading days strictly before W (wide ret)."""
    pos = prior_positions(ret.index, weeks)                               # last trading day < W
    floor, out = spec['target']['floor'], {}
    for name, (n, min_obs) in spec['rv_windows'].items():
        roll = (ret ** 2).rolling(n, min_periods=min_obs).mean()
        out[name] = log_rv(roll.iloc[pos].to_numpy(), floor)
    n5, min5 = spec['rv_windows']['rv_w']
    with np.errstate(invalid='ignore'):          # returns below -100% exist only in canary-scrambled data
        cum = np.log1p(ret).rolling(n5, min_periods=min5).sum().iloc[pos].to_numpy()
    out['ret_w'] = np.expm1(cum)
    out['ret_w_neg'] = np.minimum(out['ret_w'], 0.0)
    idx = pd.MultiIndex.from_product([weeks, ret.columns], names=['week_start', 'permno'])
    return pd.DataFrame({k: v.reshape(-1) for k, v in out.items()}, index=idx)


def vix_feature(vix, weeks):
    """log VIX at the last FRED value dated strictly before W (missing days carry the last value)."""
    v = vix.dropna(subset=['vix']).sort_values('date')
    pos = np.searchsorted(v['date'].to_numpy(), weeks.to_numpy(), side='left') - 1
    vals = np.where(pos >= 0, v['vix'].to_numpy()[np.maximum(pos, 0)], np.nan)
    return pd.Series(np.log(vals), index=weeks, name='log_vix')


def effective_dates(earn, calendar, after_hour):
    """Effective announcement date: the next trading day if announced at or after `after_hour`
    Eastern (IBES anntims is Eastern time, Phase 1b) or on a non-trading day; otherwise the raw date.
    Dates without a time (Compustat-only), and dates after the calendar's last trading day (whose next
    trading day is unknown), keep their raw date."""
    d = earn['date'].dt.normalize()
    hour = pd.to_numeric(earn['anntims'].astype('string').str.slice(0, 2), errors='coerce')
    pos = np.searchsorted(calendar, d.to_numpy(), side='right')              # first trading day > d
    inside = pos < len(calendar)
    move = hour.notna() & ((hour >= after_hour) | ~d.isin(calendar)) & inside
    nxt = pd.Series(calendar[np.minimum(pos, len(calendar) - 1)], index=earn.index)
    return d.where(~move, nxt)


def earn_features(earn, calendar, cfg):
    """earn_next (effective date in [W, W + lead_days]) and earn_last (in [W - 7, W - 1]), as sets of
    (week_start, permno) flags. Dates and times are treated as scheduled, so W + lead_days is known at W."""
    d = effective_dates(earn, calendar, cfg['after_hour'])
    monday = d - pd.to_timedelta(d.dt.weekday, unit='D')
    nxt = earn.assign(week_start=monday)[(d - monday).dt.days <= cfg['lead_days']]
    last = earn.assign(week_start=monday + pd.Timedelta(days=7))
    flag = lambda f, name: f.drop_duplicates(['week_start', 'permno']).set_index(
        ['week_start', 'permno']).assign(**{name: 1.0})[name]
    return flag(nxt, 'earn_next'), flag(last, 'earn_last')


def turnover_features(prices, weeks, cfg):
    """log of the average daily turnover vol / (shrout * shrout_unit) over the last 5 and 21 trading
    days strictly before W (same minimum days as rv_w / rv_m); a zero average is missing."""
    p = prices.assign(turn=prices['vol'] / (prices['shrout'] * cfg['shrout_unit']))
    turn = p.pivot(index='date', columns='permno', values='turn').sort_index()
    pos, out = prior_positions(turn.index, weeks), {}
    for name, (n, min_obs) in cfg['windows'].items():
        avg = turn.rolling(n, min_periods=min_obs).mean().iloc[pos].to_numpy()
        out[name] = np.log(np.where(avg > 0, avg, np.nan))
    idx = pd.MultiIndex.from_product([weeks, turn.columns], names=['week_start', 'permno'])
    return pd.DataFrame({k: v.reshape(-1) for k, v in out.items()}, index=idx)


def news_volume(uni_index, docs):
    """log1p(headlines) and news_rel = log1p minus that week's mean across the universe at W (all panel
    firms at W, before rows without a target are dropped, so week-W returns cannot shape it)."""
    n = news_counts(docs).reindex(uni_index, fill_value=0)                # no headline -> 0 headlines
    log1p = np.log1p(n.astype(float))
    rel = log1p - log1p.groupby(level='week_start').transform('mean')
    return pd.DataFrame({'log1p_n_news': log1p, 'news_rel': rel, 'no_news': (n == 0).astype(float)})


def build_panel(data, spec, docs=None):
    """Panel indexed (week_start, permno): y, y_floored, n_days, log1p_n_news (reporting only) and the
    R2 feature columns. docs: build_docs output for the same data, if already built."""
    weeks, prices = week_list(spec), data['prices']
    calendar = pd.DatetimeIndex(np.sort(prices['date'].unique()))
    ret = prices.pivot(index='date', columns='permno', values='ret').sort_index()
    uni = universe(data, weeks, calendar, spec).set_index(['week_start', 'permno'])
    if docs is None:
        docs, _ = build_docs(data, spec)
    uni = uni.join(news_volume(uni.index, docs))
    p = uni.join(target(ret, weeks, spec), how='inner').join(price_features(ret, weeks, spec))
    p = p.join(turnover_features(prices, weeks, spec['turnover']))
    p['log_mcap'] = np.log(p['mcap'])
    ind = ff12(p['siccd'])
    for k in range(1, 12):
        p[f'ff12_{k}'] = (ind == k).astype(float)
    p['log_vix'] = vix_feature(data['vix'], weeks).reindex(p.index.get_level_values('week_start')).to_numpy()
    for flag in earn_features(data['earn'], calendar, spec['earn']):
        p[flag.name] = flag.reindex(p.index, fill_value=0.0).to_numpy()
    p = p[['y', 'y_floored', 'n_days', 'log1p_n_news', *spec['r2_cols']]].sort_index()
    print(f'panel: {p.shape[0]:,} firm-weeks x {p.shape[1]} columns; '
          f'{p.index.get_level_values("permno").nunique()} permnos; {len(weeks)} weeks')
    return p
