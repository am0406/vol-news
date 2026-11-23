"""Perturbation look-ahead test (the "canary"), weekly version.

Idea: the forecast for week W (a Monday) is made before Monday 00:00 New York time. Scramble exactly
the information that did not exist yet at a cutoff Monday, rerun the pipeline, and require every row
with week_start <= cutoff (features, text blocks, forecasts) to be bit-for-bit identical. Any
look-ahead, wherever it hides (a price window that includes the target week, a news window that
includes Monday, a vocabulary or scaler fit on later data, a full-sample z-score, a block joined a
week late, a model tuned on the test year), changes some earlier row and makes the test FAIL.

Every frame in the data dict gets a timing rule (column, rule, lead_days):
  'ge'    rows with column >= cutoff are unknown: their values are scrambled
          (daily prices and VIX by date, news by timestamp)
  'gt'    rows with column >  cutoff are unknown: their values are scrambled
          (precomputed weekly blocks: the row dated W is already known at W)
  'sched' scheduled events: dates up to cutoff + lead_days count as known in advance; later
          dates are moved 1-90 days further into the future (earnings announcements)
Frames named in static (firm info, index membership) pass through unchanged.
Numeric columns are multiplied by random factors (strictly positive columns stay positive, so logs
stay defined). Text columns are replaced by random tokens, so a vocabulary fit on unknown text changes.
"""
import numpy as np, pandas as pd

DEFAULT_TIMING = {
    'prices': ('date', 'ge', 0),
    'vix':    ('date', 'ge', 0),
    'news':   ('ts', 'ge', 0),
    'earn':   ('date', 'sched', 4),
}
DEFAULT_IDS = ('permno', 'permco')
NY = 'America/New_York'


def _unknown_rows(df, col, rule, lead, cutoff):
    """Boolean mask of rows whose information did not exist at the cutoff Monday 00:00 New York time."""
    t, c = df[col], pd.Timestamp(cutoff)
    if getattr(t.dt, 'tz', None) is not None:
        c = c.tz_localize(NY)
    if rule == 'ge':
        return (t >= c).to_numpy()
    if rule == 'gt':
        return (t > c).to_numpy()
    if rule == 'sched':
        return (t > c + pd.Timedelta(days=lead)).to_numpy()
    raise ValueError(f"canary: unknown timing rule {rule!r}")


def _perturb(df, col, rule, lead, cutoff, ids, rng):
    """Scramble what was not yet known at the cutoff, leaving everything known untouched."""
    df = df.copy()
    m = _unknown_rows(df, col, rule, lead, cutoff)
    if not m.any():
        return df
    if rule == 'sched':                     # move unknown event dates further into the future
        df.loc[m, col] = df.loc[m, col] + pd.to_timedelta(rng.integers(1, 91, m.sum()), unit='D')
        return df
    other = [c for c in df.columns if c != col and c not in ids]
    num = [c for c in other if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    flags = [c for c in other if pd.api.types.is_bool_dtype(df[c])]
    text = [c for c in other if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]
    for c in num:                           # keep strictly positive columns positive (logs stay defined)
        df[c] = df[c].astype(float)
        lo = 0.2 if (df[c].dropna() > 0).all() else -5.0
        df.loc[m, c] = df.loc[m, c].to_numpy() * rng.uniform(lo, 5, m.sum())
    for c in flags:
        df.loc[m, c] = rng.integers(0, 2, m.sum()).astype(bool)
    for c in text:
        df.loc[m, c] = [' '.join(f'zz{k}' for k in rng.integers(0, 10**6, rng.integers(3, 9)))
                        for _ in range(int(m.sum()))]
    return df


def canary_test(build_fn, data, cutoffs, timing=None, static=('info', 'members'),
                ids=DEFAULT_IDS, index_time='week_start', seed=0):
    """build_fn(data) -> numeric DataFrame indexed by (week_start, permno); the row dated W holds what
    is used to forecast week W. Rows with week_start <= cutoff must be identical after scrambling.
    timing: extra or overriding rules, e.g. {'llm_m': ('week_start', 'gt', 0)} for a weekly block.
    Never include the realized target y in build_fn's output: it is not known at W."""
    timing = {**DEFAULT_TIMING, **(timing or {})}
    for k, v in data.items():               # a frame without its timing column would hide a leak
        if k in static:
            continue
        if k not in timing:
            raise ValueError(f"canary: no timing rule for data['{k}']. Add it to timing= or static=.")
        if timing[k][0] not in v.columns:
            raise ValueError(f"canary: data['{k}'] has no '{timing[k][0]}' column. Use reset_index() "
                             f"so it is a column, or add '{k}' to static= if it has no timing.")
    rng = np.random.default_rng(seed)
    base = build_fn(data)
    if index_time not in base.index.names:
        raise ValueError(f"canary: build_fn output must be indexed by '{index_time}' (and permno)")
    ok = True
    for c in cutoffs:
        c = pd.Timestamp(c)
        if c.dayofweek != 0:
            raise ValueError(f"canary: cutoff {c.date()} is not a Monday")
        alt = build_fn({k: (v if k in static else _perturb(v, *timing[k], c, ids, rng))
                        for k, v in data.items()})
        keep = base.index.get_level_values(index_time) <= c
        a = base[keep].to_numpy(float)
        b = alt.reindex(index=base.index[keep], columns=base.columns).to_numpy(float)
        both = ~(np.isnan(a) | np.isnan(b))
        diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        same_nan = bool((np.isnan(a) == np.isnan(b)).all())
        passed = (diff == 0) and same_nan
        ok &= passed
        print(f"cutoff {c.date()}: {int(keep.sum()):,} rows dated <= cutoff, max change = {diff:.3g}"
              f"{'' if same_nan else ', missing-value pattern changed'}  "
              f"{'PASS' if passed else 'FAIL  <-- look-ahead'}")
    return ok
