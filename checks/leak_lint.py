"""Static check for patterns that leak the future, break on pandas 3, or expose secrets.

CLI:   python checks/leak_lint.py vol.ipynb src/vn/*.py  -> full report; exit 1 if any BLOCKING finding
Hook:  python checks/leak_lint.py --hook                -> reads Claude Code PostToolUse JSON on stdin;
                                                           exit 2 (stderr shown to Claude) if BLOCKING
A line that is genuinely safe can carry  # lint-ok: <reason>  and is skipped (the auditor reviews these).
Only the standard library is used, so the hook runs with any python3.
"""
import json, os, re, sys

BLOCK, WARN = 'BLOCKING', 'check'
RULES = [
    (BLOCK, r'train_test_split',                  'FATAL: shuffles by default; use the time-ordered blocks in walk_forward'),
    (BLOCK, r'shuffle\s*=\s*True',                'FATAL: shuffled split on time-ordered data'),
    (BLOCK, r'bfill|backfill|fillna\([^)]*method|\.interpolate\(',
                                                  'FATAL: backfill/interpolation uses the future; ffill or drop only'),
    (BLOCK, r'\br2_score\b',                      'WRONG METRIC for OOS: use r2_oos() vs R0 or R2 '
                                                  '(add "# lint-ok: in-sample" if this is an in-sample R2)'),
    (BLOCK, r'inplace\s*=\s*True',                'SILENT BUG on pandas 3: use df[col] = df[col].method(...)'),
    (BLOCK, r'iteritems\(|(Lasso|Ridge|ElasticNet|LinearRegression|LassoCV|RidgeCV)\([^)]*normalize',
                                                  'CRASH on pandas 3 / recent scikit-learn'),
    (BLOCK, r'sk-ant-[A-Za-z0-9_\-]{8,}',         'SECRET: never hard-code an API key; read ANTHROPIC_API_KEY from .env'),
    (BLOCK, r'''password\s*=\s*['"][^'"]+['"]''', 'SECRET: credentials go in .env or ~/.pgpass, never in code'),
    (WARN,  r'\bKFold\(|StratifiedKFold\(|TimeSeriesSplit\(|cross_val_score|cross_validate\(|GridSearchCV|'
            r'RandomizedSearchCV|RidgeCV\(|LassoCV\(|ElasticNetCV\(',
                                                  'tune on the validation block in walk_forward, never with CV folds'),
    (WARN,  r'\.fit_transform\(',                 'fit only inside the fit window (vocabularies and topics: 2010-2018)'),
    (WARN,  r'(Tfidf|Count)Vectorizer\(|LatentDirichletAllocation\(',
                                                  'vocabulary/topics must be fit on pre-test (2010-2018) news weeks only'),
    (WARN,  r'\.shift\(\s*-',                     'negative shift pulls future values backward'),
    (WARN,  r'\.append\(',                        'if this is a DataFrame/Series, use pd.concat (pandas 3)'),
    (WARN,  r'LogisticRegression\(\s*\)',         'default is L2-penalised, not plain logistic'),
]

def iter_lines(path):
    if path.endswith('.ipynb'):
        with open(path) as f:
            nb = json.load(f)
        for i, cell in enumerate(nb.get('cells', [])):
            if cell.get('cell_type') == 'code':
                src = cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])
                for n, line in enumerate(src.splitlines(), 1):
                    yield f'cell {i} line {n}', line
    else:
        with open(path) as f:
            for n, line in enumerate(f, 1):
                yield f'line {n}', line.rstrip('\n')

def lint(path, include_warnings=True):
    found = []
    for loc, line in iter_lines(path):
        s = line.strip()
        if not s or s.startswith('#') or 'lint-ok' in line:
            continue
        code = line.split('#', 1)[0]           # ignore trailing comments
        for sev, pat, msg in RULES:
            if sev == WARN and not include_warnings:
                continue
            if re.search(pat, code):
                found.append((sev, loc, msg, s))
    return found

def report(path, found):
    return '\n'.join(f'[{sev}] {path} {loc}: {msg}\n    {src}' for sev, loc, msg, src in found)

def hook_mode():
    try:
        payload = json.load(sys.stdin)
    except Exception:
        sys.exit(0)
    tool_input = payload.get('tool_input', {}) or {}
    paths = [v for v in tool_input.values() if isinstance(v, str) and v.endswith(('.ipynb', '.py'))]
    blocking = []
    for p in paths:
        if f'{os.sep}checks{os.sep}' in p or p.startswith('checks') or not os.path.exists(p):
            continue
        blocking += [(p, f) for f in lint(p, include_warnings=False)]
    if blocking:
        msg = '\n'.join(report(p, [f]) for p, f in blocking)
        print('leak_lint found BLOCKING patterns. Fix them before continuing '
              '(see CLAUDE.md):\n' + msg, file=sys.stderr)
        sys.exit(2)
    sys.exit(0)

if __name__ == '__main__':
    if '--hook' in sys.argv:
        hook_mode()
    paths = [a for a in sys.argv[1:] if not a.startswith('--')]
    total_block = 0
    for p in paths:
        f = lint(p)
        if f:
            print(report(p, f))
        total_block += sum(sev == BLOCK for sev, *_ in f)
        print(f'\n{p}: {sum(s == BLOCK for s, *_ in f)} blocking, {sum(s == WARN for s, *_ in f)} to check.')
    sys.exit(1 if total_block else 0)
