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
    f['no_news'] = (p['n_news'] == 0).astype(float)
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
