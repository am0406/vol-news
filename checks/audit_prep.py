"""Build a small audit bundle so the leakage-auditor reads the code once instead of the notebook and
data, and run every MECHANICAL check here, so the auditor spends its time only on judgment.

Run from the project root, before invoking the leakage-auditor:
    python checks/audit_prep.py               # changed code = vs the last commit (HEAD)
    python checks/audit_prep.py --since <commit>
Writes audit/code.py, audit/changed.txt, audit/mechanical.txt (audit/ is git-ignored).
Standard library only.
"""
import ast, builtins, csv, glob, json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(__file__))
from leak_lint import lint, BLOCK

NB, OUT = 'vol.ipynb', 'audit'
CONFIG = 'src/vn/config.py'          # the only file allowed to hold dates (copied from decisions.md)
TUNING_LOG = 'results/tuning_log.csv'
DATE_RE = r"""['"](19|20)\d\d-\d\d"""
SKIP = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
        ast.GeneratorExp, ast.ClassDef)

def cell_src(cell):
    return cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])

def git(*args):
    return subprocess.run(['git', *args], capture_output=True, text=True).stdout

def units():
    """(label, source) for every module in src/vn and jobs, then every notebook code cell."""
    out = [(p, open(p).read()) for p in sorted(glob.glob('src/vn/*.py') + glob.glob('jobs/*.py'))]
    nb = json.load(open(NB)) if os.path.exists(NB) else {'cells': []}
    out += [(f'{NB} cell {i}', cell_src(c)) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    return out, nb

def globals_read(fn, known):
    """Names a function loads that are neither its arguments/locals, builtins, imports nor known names."""
    local = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.arg):
            local.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            local.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not fn:
            local.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:       # `except X as e` binds a local
            local.add(n.name)
    loads = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return sorted(loads - local - known - set(dir(builtins)))

def defined_names(tree):
    """Imports, functions, classes and UPPER_CASE constants defined at the top level."""
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split('.')[0] for a in n.names}
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            names |= {t.id for t in targets if isinstance(t, ast.Name) and t.id.isupper()}
    return names

def main():
    since = sys.argv[sys.argv.index('--since') + 1] if '--since' in sys.argv else 'HEAD'
    us, nb = units()
    os.makedirs(OUT, exist_ok=True)
    rep = []

    # 1. Code-only bundle (markdown headings kept as one-line comments)
    with open(f'{OUT}/code.py', 'w') as f:
        for label, s in us:
            f.write(f'# ==== {label} ====\n{s}\n\n')
        for i, c in enumerate(nb['cells']):
            s = cell_src(c)
            if c['cell_type'] == 'markdown' and s.strip():
                f.write(f'# ---- {NB} markdown cell {i}: {s.strip().splitlines()[0][:100]}\n')
    rep.append(f'BUNDLE: audit/code.py {os.path.getsize(OUT + "/code.py"):,} bytes ({len(us)} units)')

    # 2. Changed modules and notebook cells since the reference commit
    changed = [p for p in git('diff', '--name-only', since, '--', 'src', 'jobs').split() if p.endswith('.py')]
    changed += [p for p in git('ls-files', '--others', '--exclude-standard', 'src', 'jobs').split() if p.endswith('.py')]
    try:
        old = json.loads(subprocess.run(['git', 'show', f'{since}:{NB}'], capture_output=True,
                                        text=True, check=True).stdout)
        old_src = {cell_src(c) for c in old['cells'] if c['cell_type'] == 'code'}
    except Exception:
        old_src = set()                      # notebook did not exist at `since`: every cell is new
    changed += [label for label, s in us if label.startswith(NB) and s not in old_src]
    open(f'{OUT}/changed.txt', 'w').write(f'New or changed since {since}:\n' +
                                          ('\n'.join(sorted(set(changed))) or 'none') + '\n')
    rep.append(f'CHANGED since {since}: {sorted(set(changed)) or "none"}')

    # 3. Lint, plus every lint-ok line and every negative shift (item 14)
    files = sorted(glob.glob('src/vn/*.py') + glob.glob('jobs/*.py')) + ([NB] if os.path.exists(NB) else [])
    found = [(p, f) for p in files for f in lint(p)]
    rep.append(f'LINT: {sum(f[0] == BLOCK for _, f in found)} blocking, '
               f'{sum(f[0] != BLOCK for _, f in found)} to check')
    rep += [f'  [{f[0]}] {p} {f[1]}: {f[3][:110]}' for p, f in found]
    rep.append('LINT-OK LINES AND NEGATIVE SHIFTS (judge each: diagnostic only?):')
    for label, s in us:
        for n, line in enumerate(s.splitlines(), 1):
            if 'lint-ok' in line or re.search(r'shift\(\s*-', line):
                rep.append(f'  {label} line {n}: {line.strip()[:130]}')

    # 4. Purity (item 13) and fits (items 5-7)
    nb_trees, known_nb = {}, set()
    rep.append('FUNCTIONS READING GLOBALS (pipeline functions must not; constants/helpers may):')
    for label, s in us:
        try:
            t = ast.parse(s)
        except SyntaxError as e:
            rep.append(f'  {label}: does not parse ({e.msg}); checked by lint only')
            continue
        if label.startswith(NB):
            nb_trees[label] = t
            known_nb |= defined_names(t)
            continue
        known = defined_names(t)
        for n in ast.walk(t):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                g = globals_read(n, known)
                if g:
                    rep.append(f'  {label} {n.name}(): {", ".join(g)}')
    for label, t in nb_trees.items():
        for n in t.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                g = globals_read(n, known_nb)
                if g:
                    rep.append(f'  {label} {n.name}(): {", ".join(g)}')
    rep.append('MODEL / SCALER / VECTORIZER FITS (judge: fit only on rows allowed for that forecast):')
    for label, s in us:
        for n, line in enumerate(s.splitlines(), 1):
            if re.search(r'\.fit(_transform)?\(|\.partial_fit\(', line.split('#', 1)[0]):
                rep.append(f'  {label} line {n}: {line.strip()[:130]}')

    # 5. Hard-coded dates outside the config module (item 11 of CLAUDE.md's rules)
    dates = [f'  {label} line {n}: {line.strip()[:120]}' for label, s in us if label != CONFIG
             for n, line in enumerate(s.splitlines(), 1) if re.search(DATE_RE, line.split('#', 1)[0])]
    rep.append(f'HARD-CODED DATES OUTSIDE {CONFIG}:' + ('' if dates else ' none'))
    rep += dates

    # 6. Prompt-building code that mentions dates (item 10: no dates in LLM prompts)
    hits = [f'  {label} line {n}: {line.strip()[:120]}' for label, s in us if 'llm' in label
            for n, line in enumerate(s.splitlines(), 1)
            if re.search(r'week_start|\bdate\b|\byear\b|strftime|isoformat', line.split('#', 1)[0])]
    rep.append('LLM CODE LINES THAT MENTION DATES (judge: never inside prompt text; custom_id is fine):'
               + ('' if hits else ' none'))
    rep += hits

    # 7. Tuning log (item 7): validation strictly before the test year, training before validation.
    #    Window fields are ISO dates (YYYY-MM-DD), so string order is date order. One row per rung and
    #    test year; columns c, alpha, at_grid_edge, max_shrinkage (CLAUDE.md). at_grid_edge
    #    (src/vn/walk.py choose_c): no | n/a (OLS) | top (widened up once) | bottom (widened down once)
    #    | bottom_still. max_shrinkage=True (still at the top after widening = no text signal) is
    #    reported separately from the edge rows, which need a look.
    if os.path.exists(TUNING_LOG):
        rows = list(csv.DictReader(open(TUNING_LOG)))
        iso = re.compile(r'\d{4}-\d{2}-\d{2}$')
        bad = [r for r in rows if not (all(iso.match(r[k]) for k in ('train_last', 'val_first', 'val_last'))
                                       and r['train_last'] < r['val_first']
                                       and r['val_last'] < f"{r['test_year']}-01-01")]
        maxs = [r for r in rows if r.get('max_shrinkage', '').lower() == 'true']
        edge = [r for r in rows if r not in maxs and r.get('at_grid_edge', '').lower() not in ('no', 'n/a', '')]
        rep.append(f'TUNING LOG: {len(rows)} rows; ordering violations: {len(bad)}; '
                   f'grid-edge rows: {len(edge)}; max_shrinkage rows: {len(maxs)}')
        rep += [f'  ORDER {r}' for r in bad]
        rep += [f'  EDGE {r["rung"]} {r["test_year"]} c={r["c"]} alpha={r["alpha"]} ({r["at_grid_edge"]})'
                for r in edge]
        rep += [f'  MAX_SHRINKAGE {r["rung"]} {r["test_year"]} c={r["c"]} alpha={r["alpha"]}' for r in maxs]
    else:
        rep.append(f'TUNING LOG: {TUNING_LOG} not found (expected once walk_forward exists)')

    # 8. Canary output saved in the notebook
    rep.append('CANARY OUTPUT (saved in the notebook):')
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code' and 'canary_test(' in cell_src(c):
            txt = ''.join(''.join(o.get('text', '')) for o in c.get('outputs', []) if o.get('output_type') == 'stream')
            rep += [f'  cell {i}: {l}' for l in (txt.strip().splitlines() or ['NO SAVED OUTPUT'])]

    # 9. Numbers in the latest phase summary that no output or results/*.csv contains (item 15)
    summaries = sorted(glob.glob('notes/phase*_summary.md'), key=lambda p: int(re.findall(r'\d+', p)[0]))
    if summaries:
        corpus = ''
        for c in nb['cells']:
            for o in c.get('outputs', []):
                corpus += ''.join(o.get('text', '')) + ''.join(o.get('data', {}).get('text/plain', '')) \
                          + ''.join(o.get('data', {}).get('text/html', ''))
        for p in glob.glob('results/*.csv'):
            corpus += ' ' + open(p).read()
        nums = [float(x) for x in re.findall(r'-?\d+\.?\d*(?:e-?\d+)?', corpus)]
        def traced(tok):
            s = tok.replace('\u2212', '-').rstrip('% ').strip(); x = float(s)
            tol = 0.5 * 10 ** -len(s.split('.')[1]) + 1e-9
            return any(abs(abs(v) - abs(c)) <= t for v in nums for c, t in ((x, tol), (x / 100, tol / 100)))
        toks = re.findall(r'(?<![\w.\-])[\u2212-]?\d+\.\d+\s?%?', open(summaries[-1]).read())
        miss = sorted({t.strip() for t in toks if not traced(t)})
        rep.append(f'UNTRACED NUMBERS in {summaries[-1]}: {len(miss)} of {len(toks)} decimals '
                   f'{miss if miss else ""}'.rstrip())

    open(f'{OUT}/mechanical.txt', 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep))

if __name__ == '__main__':
    main()
