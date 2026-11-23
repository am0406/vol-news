"""Phase 0 acceptance test: proves the environment works and the safety tools catch look-ahead in a
weekly pipeline built from daily prices, timestamped news, scheduled earnings and a precomputed
weekly text block. It uses SYNTHETIC data, so it runs before any WRDS file exists.
Run from the project root:  .venv/bin/python checks/selftest.py
Expected: every line starts with OK (WARN lines are advisory) and the script ends with ALL CHECKS PASSED.
"""
import contextlib, importlib.util, io, json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd, sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from canary import canary_test, NY
from leak_lint import lint, BLOCK

ok_all = True
def check(name, cond, required=True):
    global ok_all
    if required:
        ok_all &= bool(cond)
    print(f"{'OK  ' if cond else ('FAIL' if required else 'WARN')}  {name}")

# ---- 1. Environment ----------------------------------------------------------------------------
print(f"python {sys.version.split()[0]}, pandas {pd.__version__}, numpy {np.__version__}, "
      f"scikit-learn {sklearn.__version__}")
check('Python 3.12 (the wrds package supports 3.8-3.12)', sys.version_info[:2] == (3, 12), required=False)
for mod in ['pyarrow', 'scipy', 'statsmodels', 'matplotlib', 'nbconvert', 'ipykernel', 'dotenv',
            'wrds', 'anthropic', 'pydantic', 'sentence_transformers']:
    check(f'{mod} is installed', importlib.util.find_spec(mod) is not None)
def wrds_version():
    import importlib.metadata
    try:
        v = importlib.metadata.version('wrds')
    except importlib.metadata.PackageNotFoundError:
        return 'missing', False
    return v, tuple(int(x) for x in v.split('.')[:2]) >= (3, 5)
v, new_enough = wrds_version()
check(f'wrds is 3.5 or newer (found {v}; older wrds needs SQLAlchemy < 2)', new_enough)
def sql_roundtrip_ok():
    # The path wrds.raw_sql uses: pd.read_sql_query on a SQLAlchemy connection.
    import sqlalchemy as sa
    try:
        engine = sa.create_engine('sqlite://')                      # in-memory database
        with engine.begin() as con:
            pd.DataFrame({'permno': [10107, 14593], 'ret': [0.01, -0.02]}).to_sql('t', con, index=False)
        with engine.connect() as con:
            back = pd.read_sql_query(sa.text('select permno, ret from t order by permno'), con)
    except Exception as e:
        print(f'      SQL round trip raised {type(e).__name__}: {e}')
        return False
    return back['permno'].tolist() == [10107, 14593] and back['ret'].tolist() == [0.01, -0.02]
check('pandas reads SQL through a SQLAlchemy engine (the wrds.raw_sql path)', sql_roundtrip_ok())
def chained_assignment_caught():
    import warnings
    with pd.option_context('mode.copy_on_write', True), warnings.catch_warnings():
        warnings.filterwarnings('error', category=pd.errors.ChainedAssignmentError)
        df = pd.DataFrame({'a': [1.0, 2.0]})
        try:
            df['a'][0] = 9.0
        except pd.errors.ChainedAssignmentError:
            return True
    return False
check('copy-on-write + guard turn chained assignment into an error (CLAUDE.md setup cell)',
      chained_assignment_caught())
gi = open('.gitignore').read() if os.path.exists('.gitignore') else ''
check('.gitignore keeps data/, reference/, .env and results/private/ out of git',
      all(s in gi for s in ['data/', 'reference/', '.env', 'results/private/']))

# ---- 2. Linter catches the fatal patterns and passes clean code -------------------------------
bad = """from sklearn.model_selection import train_test_split
Xtr, Xte = train_test_split(X)
panel['rv_w'] = panel['rv_w'].bfill()
print(r2_score(y, p))
panel.rv_w.fillna(0, inplace=True)
client = Anthropic(api_key="sk-ant-api03-abcdefghijklmnop")
print(r2_score(y_tr, m.predict(X_tr)))   # lint-ok: in-sample
"""
good = """p = prices.sort_values(['permno', 'date'])
p['rv5'] = p.groupby('permno')['r2'].transform(lambda s: s.rolling(5).mean())
w = w.ffill()
"""
with tempfile.TemporaryDirectory() as d:
    open(f'{d}/bad.py', 'w').write(bad); open(f'{d}/good.py', 'w').write(good)
    nb = f'{d}/bad.ipynb'
    json.dump({'cells': [{'cell_type': 'code', 'source': bad}]}, open(nb, 'w'))
    n_bad = sum(s == BLOCK for s, *_ in lint(f'{d}/bad.py'))
    check(f'linter blocks 6 fatal lines in the bad sample (found {n_bad})', n_bad == 6)
    check('linter reads notebooks too', sum(s == BLOCK for s, *_ in lint(nb)) == 6)
    check('linter passes the clean sample', not any(s == BLOCK for s, *_ in lint(f'{d}/good.py')))
    # ---- 3. Hook mode: exit 2 + message on a bad file, exit 0 on a good file ----------------------
    run = lambda p: subprocess.run([sys.executable, 'checks/leak_lint.py', '--hook'],
                                   input=json.dumps({'tool_input': {'file_path': p}}),
                                   capture_output=True, text=True)
    rb, rg = run(f'{d}/bad.py'), run(f'{d}/good.py')
    check('hook exits 2 and explains on a bad edit', rb.returncode == 2 and 'FATAL' in rb.stderr)
    check('hook exits 0 on a clean edit', rg.returncode == 0)
cfg = json.load(open('.claude/settings.json')) if os.path.exists('.claude/settings.json') else {}
check('.claude/settings.json wires leak_lint.py as a PostToolUse hook',
      'leak_lint.py' in json.dumps(cfg.get('hooks', {}).get('PostToolUse', [])))

# ---- 4. Synthetic data with the real project's timing structure ---------------------------------
NEG = {'lawsuit', 'probe', 'recall', 'cuts'}
GRID = pd.date_range('2016-03-07', '2021-12-27', freq='W-MON')     # week_start Mondays

def make_data(seed=35137):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range('2016-01-04', '2021-12-31')
    firms = np.arange(10001, 10021)
    frames = []
    for p in firms:                                   # persistent log-volatility per firm
        x, e = np.zeros(len(days)), rng.normal(0, 0.15, len(days))
        for t in range(1, len(days)):
            x[t] = 0.98 * x[t - 1] + e[t]
        r = np.exp(-4.2 + x) * rng.standard_normal(len(days))
        frames.append(pd.DataFrame({'permno': p, 'date': days, 'ret': r,
                                    'prc': 40 * np.exp(np.cumsum(r)), 'shrout': np.full(len(days), 1e5)}))
    prices = pd.concat(frames, ignore_index=True)
    vix = pd.DataFrame({'date': days, 'vix': 15 * np.exp(0.3 * np.cumsum(rng.normal(0, 0.03, len(days))))})
    start = pd.Timestamp('2016-01-01', tz=NY)
    span = (pd.Timestamp('2022-01-01', tz=NY) - start).total_seconds()
    n = 20 * 313 * 4                                  # about 4 headlines per firm-week, weekends included
    words = np.array([f'w{i}' for i in range(300)] + sorted(NEG) + ['beats'])
    news = pd.DataFrame({'permno': rng.choice(firms, n),
                         'ts': start + pd.to_timedelta(np.sort(rng.uniform(0, span, n)), unit='s'),
                         'headline': [' '.join(rng.choice(words, rng.integers(4, 10))) for _ in range(n)],
                         'relevance': rng.integers(50, 101, n)})
    earn = []
    for p in firms:                                   # quarterly announcements on business days
        for q in pd.date_range('2016-01-01', '2021-12-31', freq='QS'):
            earn.append((p, pd.bdate_range(q + pd.Timedelta(days=20), periods=40)[rng.integers(0, 40)]))
    earn = pd.DataFrame(earn, columns=['permno', 'date'])
    info = pd.DataFrame({'permno': firms, 'ff12': rng.integers(1, 13, len(firms))})
    data = {'prices': prices, 'vix': vix, 'news': news, 'earn': earn, 'info': info}
    n2 = news.assign(week_start=week_of_news(news['ts']))       # precomputed weekly block
    data['llm'] = (n2.assign(k=n2['headline'].str.count('probe'))
                     .groupby(['week_start', 'permno'], as_index=False)['k'].sum()
                     .rename(columns={'k': 'llm_unc'}))
    return data

def week_of_news(ts, include_monday=False):
    """First Monday 00:00 New York time after the headline: the forecast week it may feed."""
    local = ts.dt.tz_convert(NY).dt.tz_localize(None)
    if include_monday:                                # LEAK: Monday headlines feed that Monday
        local = local - pd.Timedelta(days=1)
    return local.dt.normalize() - pd.to_timedelta(local.dt.dayofweek, unit='D') + pd.Timedelta(days=7)

def asof_before(keys, frame, col, leak_days=0, exact=False):
    """Value of col on the last trading day strictly before week_start (+ leak_days if leaking)."""
    k = keys.assign(asof=keys['week_start'] + pd.Timedelta(days=leak_days)).sort_values('asof')
    f = frame.sort_values('date')
    by = 'permno' if 'permno' in f.columns else None
    m = pd.merge_asof(k, f, left_on='asof', right_on='date', by=by, allow_exact_matches=exact)
    return m.set_index(['week_start', 'permno'])[col]

def feats(d, leak=None):
    """Weekly features indexed by (week_start, permno). leak= switches on one deliberate bug."""
    keys = pd.MultiIndex.from_product([GRID, sorted(d['info']['permno'])],
                                      names=['week_start', 'permno']).to_frame(index=False)
    p = d['prices'].sort_values(['permno', 'date']).copy()
    p['rv5'] = p.assign(r2=p['ret'] ** 2).groupby('permno')['r2'].transform(lambda s: s.rolling(5).mean())
    late = leak == 'price_window'                     # LEAK: window ends on the target week's Friday
    X = pd.DataFrame({'log_rv_w': 0.5 * np.log(asof_before(keys, p[['permno', 'date', 'rv5']], 'rv5',
                                                           4 if late else 0, late))})
    if leak == 'fullsample_z':                        # LEAK: z-score with full-sample mean and std
        X['log_rv_w'] = (X['log_rv_w'] - X['log_rv_w'].mean()) / X['log_rv_w'].std()
    vk = keys.assign(permno=0)
    v = asof_before(vk, d['vix'].assign(permno=0), 'vix', exact=(leak == 'vix_monday'))
    X['log_vix'] = np.log(v.to_numpy())               # LEAK above: vix_monday uses Monday's close
    news = d['news'].assign(week_start=week_of_news(d['news']['ts'], leak == 'news_monday'))
    docs = news.groupby(['week_start', 'permno'])['headline'].agg(' '.join)
    fit_docs = docs if leak == 'vocab_all_years' else docs[docs.index.get_level_values(0).year <= 2018]
    vec = TfidfVectorizer(max_features=40, min_df=2).fit(fit_docs)
    tf = pd.DataFrame(vec.transform(docs).toarray(), index=docs.index,
                      columns=[f'tf_{w}' for w in vec.get_feature_names_out()])
    tf['neg_share'] = docs.str.split().apply(lambda ws: sum(w in NEG for w in ws) / len(ws))
    tf['n_head'] = news.groupby(['week_start', 'permno']).size()
    X = X.join(tf).fillna(0.0)
    e = d['earn'].copy()
    horizon = 30 if leak == 'earn_30d' else 4         # LEAK: announcements a month ahead
    e['week_start'] = [pd.date_range(t - pd.Timedelta(days=horizon), t, freq='W-MON') for t in e['date']]
    flag = e.explode('week_start').dropna().groupby(['week_start', 'permno']).size().gt(0)
    X['earn_next'] = flag.reindex(X.index, fill_value=False).astype(float)
    b = d['llm'].copy()
    if leak == 'block_late':                          # LEAK: next week's block joined to this week
        b['week_start'] = b['week_start'] - pd.Timedelta(days=7)
    X['llm_unc'] = b.set_index(['week_start', 'permno'])['llm_unc'].reindex(X.index).fillna(0.0)
    return X.sort_index()

def target(d):
    p = d['prices'].assign(week_start=lambda q: q['date'] - pd.to_timedelta(q['date'].dt.dayofweek, unit='D'))
    return 0.5 * np.log(p.assign(r2=p['ret'] ** 2).groupby(['week_start', 'permno'])['r2'].mean())

def forecasts(d, leak=None):
    """Annual walk-forward ridge: fit through Y-3, tune on Y-2..Y-1, forecast Y with the training fit."""
    X = feats(d)
    y = target(d).reindex(X.index)
    yrs = X.index.get_level_values('week_start').year
    out = []
    for Y in (2019, 2020, 2021):
        tr, va, te = yrs <= Y - 3, (yrs >= Y - 2) & (yrs <= Y - 1), yrs == Y
        sc = StandardScaler().fit(X if leak == 'scaler_all' else X[tr])   # LEAK: scaler sees the test year
        Xs = sc.transform(X)
        mse = [np.mean((Ridge(alpha=a).fit(Xs[tr], y[tr]).predict(Xs[va]) - y[va]) ** 2)
               for a in np.logspace(-2, 4, 40)]
        m = Ridge(alpha=np.logspace(-2, 4, 40)[int(np.argmin(mse))]).fit(Xs[tr], y[tr])
        out.append(pd.Series(m.predict(Xs[te]), index=X.index[te]))
    return pd.concat(out).rename('yhat').to_frame()

def quiet(fn, d, cuts=(pd.Timestamp('2020-06-01'), pd.Timestamp('2021-03-01'))):
    with contextlib.redirect_stdout(io.StringIO()):
        return canary_test(fn, d, cuts, timing={'llm': ('week_start', 'gt', 0)})

# ---- 5. Canary passes a correct pipeline and fails each kind of look-ahead ---------------------
data = make_data()
check('canary PASSES the correct feature pipeline', quiet(lambda d: feats(d), data))
for leak, what in [('price_window', 'the price window includes the target week'),
                   ('vix_monday', "VIX is taken at Monday's close"),
                   ('news_monday', "Monday's headlines feed that Monday's forecast"),
                   ('vocab_all_years', 'the tf-idf vocabulary is fit on all years'),
                   ('fullsample_z', 'a feature is z-scored with full-sample statistics'),
                   ('block_late', "next week's text block is joined to this week"),
                   ('earn_30d', 'earnings a month ahead enter a feature')]:
    check(f'canary FAILS when {what}', not quiet(lambda d, k=leak: feats(d, k), data))
check('canary PASSES the correct walk-forward forecasts', quiet(lambda d: forecasts(d), data))
check('canary FAILS when the scaler is fit on all years', not quiet(lambda d: forecasts(d, 'scaler_all'), data))
print('NOTE  the canary cannot reliably catch tuning on the test year: a chosen hyper-parameter often\n'
      '      does not move when later data are scrambled. walk_forward logs its blocks and chosen values,\n'
      '      and the leakage auditor checks tuning explicitly (item 7).')

# ---- 6. A frame whose time column is in the index cannot hide a leak ---------------------------
hidden = {**data, 'prices': data['prices'].set_index('date')}
try:
    quiet(lambda d: feats(d), hidden); raised = False
except ValueError:
    raised = True
check('canary raises ValueError when a frame has its time column in the index', raised)

print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED: fix before Phase 1')
sys.exit(0 if ok_all else 1)
