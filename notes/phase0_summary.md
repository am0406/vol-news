# Phase 0 summary: environment, selftest, repo

Date: 2026-11-23. Commit: see `git log` (first commit d47d2cb, then this summary).

## What was done
1. `.venv` created with uv on CPython 3.12.10 (`uv venv --python 3.12`); requirements.txt installed;
   exact versions frozen to requirements.lock (157 packages, `uv pip freeze`).
2. Jupyter kernel: `ipykernel install --sys-prefix --name vol-news` registers
   `.venv/bin/python` as kernel `vol-news`. The default `python3` kernel that `.venv/bin/jupyter` sees
   is also the venv's own. No user-level kernels exist to shadow it. Checked by executing a scratch
   notebook with `.venv/bin/jupyter nbconvert --execute` under both kernel names: `sys.executable` was
   `.venv/bin/python` both times.
3. `checks/selftest.py`: **ALL CHECKS PASSED** (exit code 0), 33 OK lines (31 original plus the 2
   added in the review fixes), 0 FAIL, 0 WARN, no warnings of any kind, plus the expected NOTE that
   the canary cannot catch tuning on the test year.
4. git repo on `main`; private GitHub repo https://github.com/am0406/vol-news created and pushed.
   `git ls-files` shows only the kit files (.claude/, checks/, notes/, CLAUDE.md, README.md, SETUP.md,
   .gitignore, .env.example, requirements.txt/.lock). No data/, reference/, .env or results/private/.

## Key versions (full list in requirements.lock)
| package | version | package | version |
|---|---|---|---|
| python | 3.12.10 | wrds | 3.5.0 |
| pandas | 2.2.3 | sqlalchemy | 2.0.58 |
| numpy | 2.4.6 | psycopg2-binary | 2.9.13 |
| scikit-learn | 1.9.1 | anthropic | 2.12.0 |
| scipy | 1.18.1 | pydantic | 2.14.4 |
| statsmodels | 0.15.0 | sentence-transformers | 6.3.0 |
| pyarrow | 26.0.1 | torch | 2.15.0 |
| matplotlib | 3.11.2 | ipython | 9.8.0 |
| nbconvert | 7.17.2 | ipykernel | 7.4.0 |

## What was repaired
- **wrds / pandas resolution.** With an unpinned requirements.txt, uv chose pandas 3.1.1 and fell
  back to wrds 3.1.6. That old wrds has no pandas pin but requires SQLAlchemy < 2. pandas 3 does not
  accept SQLAlchemy 1.4 connections: a test `pd.read_sql_query` raised
  `TypeError: Query must be a string unless using sqlalchemy`, so `wrds.raw_sql` would have failed in
  Phase 1a. The selftest passed anyway because it never runs SQL.
  Fix: one line in requirements.txt, `wrds>=3.5`. wrds 3.5.0 pins pandas 2.2.x and SQLAlchemy 2.0,
  which is the environment CLAUDE.md describes. No new package was added. Rechecked after the
  fix: read_sql works, a tz-aware parquet round-trip works, and the selftest passes.
- Nothing in checks/ was edited to make the selftest pass. (checks/selftest.py was later extended with two checks at the student's request; see below.)

## Phase 0 review fixes
- **Decision (chosen by the student): `numpy<2.5`** in requirements.txt. pandas 2.2.3 predates
  numpy 2.5, and its internal Timestamp/Timedelta arithmetic raised 128 copies of `DeprecationWarning:
  The 'generic' unit for NumPy timedelta is deprecated` per selftest run. uv resolved the pin with no
  other change (numpy 2.5.5 -> 2.4.6; `uv pip check`: all compatible), and requirements.lock was
  regenerated. The selftest now prints no warnings at all.
- **Two new checks in section 1 of checks/selftest.py:**
  - `wrds is 3.5 or newer`, read with importlib.metadata (older wrds needs SQLAlchemy < 2).
  - `pandas reads SQL through a SQLAlchemy engine`: writes a 2-row table to an in-memory SQLite
    engine, reads it back with `pd.read_sql_query`, and compares the values. This is the path
    `wrds.raw_sql` uses. Checked both ways: it passes in .venv, and it FAILS in a throwaway venv with
    the broken pandas 3.1.1 + SQLAlchemy 1.4.54 combination (`AttributeError: 'Connection' object
    has no attribute 'cursor'`).
- CLAUDE.md, Environment: one line saying why wrds>=3.5 and numpy<2.5 are pinned.

## Open questions / what to check
- `pd.options.mode.copy_on_write = True` and the ChainedAssignmentError guard work on pandas 2.2.3
  (selftest check passes).
- Student: open the GitHub repo page and confirm it is Private and that data/ and reference/ are absent.
