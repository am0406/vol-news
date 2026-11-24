"""Walk-forward estimation: the residual approach with annual tuning (Gu-Kelly-Xiu, Lecture 2).

For each test year Y in scheme['test_years'] (years are calendar years of week_start):
  train = years <= Y-1-val_years, validation = Y-val_years..Y-1, test = Y   (val_years = 2)
  1. OLS of y on the rung's base columns (R1 or R2) on the train rows. The benchmark is never penalized.
  2. Text rungs: ridge of the train OLS residuals on the text block (no intercept), for each c in the
     grid, alpha = c * mean(diag(X'X)) of the train block. c is chosen by the validation MSE of the
     total forecast (OLS part + text part). Edge rule in choose_c.
  3. Forecast Y with the train fit. No refit on train + validation.

Penalty scaling. scikit-learn's Ridge minimizes ||r - Xb||^2 + alpha ||b||^2, which is Lecture 1's
lambda (sum of squared errors, not the mean). Lecture 2 writes ridge as b = (X'X/T + zI)^-1 X'r/T,
so alpha = T z and
    z = c * mean(diag(X'X)) / T = c * (average squared text feature on the train rows).
For a dense block standardized on the news rows, mean(diag(X'X))/T is the share of news rows, so
z = c * news share; c = 1 means a penalty as large as an average column's own sum of squares.
"""
import os
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Tuning log, one row per rung and test year (CLAUDE.md). OLS rungs leave c, alpha, max_shrinkage
# empty and have at_grid_edge 'n/a'. Text rungs: at_grid_edge is 'no', 'top' (top edge of the base grid
# hit, widened up once), 'bottom' (bottom edge hit, widened down once: flagged) or 'bottom_still'
# (still at the bottom after widening); max_shrinkage is True when c is still at the top after widening.
LOG_COLS = ['rung', 'test_year', 'train_first', 'train_last', 'val_first', 'val_last',
            'c', 'alpha', 'at_grid_edge', 'max_shrinkage']


def split_masks(weeks, year, val_years):
    """Boolean train / validation / test masks for test year `year` (calendar year of week_start)."""
    yr = np.asarray(weeks.year)
    train = yr <= year - 1 - val_years
    val = (yr >= year - val_years) & (yr <= year - 1)
    return train, val, yr == year


def fit_ols(X, y):
    """Plain OLS with an intercept (numpy least squares). Returns [intercept, slopes...]."""
    Z = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return coef


def block_matrix(block, news, train, scale):
    """Text block as a model matrix (decisions.md, "Text-block scaling and no-news rows").
    scale=True: StandardScaler fit on the NEWS rows of the train window only; news rows are
    transformed and no-news rows stay exactly 0. scale=False (tf-idf): unscaled, sparse."""
    B = block.to_numpy(float)
    if not scale:
        return sparse.csr_matrix(B)
    scaler = StandardScaler().fit(B[train & news])
    X = np.zeros_like(B)
    X[news] = scaler.transform(B[news])
    return X


def penalty_unit(X):
    """mean(diag(X'X)): the average column sum of squares of the train block (alpha = c * this)."""
    if sparse.issparse(X):
        return float(X.multiply(X).sum(axis=0).mean())
    return float((X ** 2).sum(axis=0).mean())


def fit_ridge(X, r, alpha):
    """Ridge without an intercept: R2 (intercept + no_news) leaves residuals that already average
    zero within news rows and within no-news rows."""
    solver = 'sparse_cg' if sparse.issparse(X) else 'cholesky'
    return Ridge(alpha=alpha, fit_intercept=False, solver=solver).fit(X, r)


def validation_path(Xtr, rtr, Xva, rva, unit, ks):
    """{k: (validation MSE, fitted ridge)} for c = 10**k, alpha = c * unit, fit on the train rows."""
    path = {}
    for k in ks:
        model = fit_ridge(Xtr, rtr, 10.0 ** k * unit)
        path[k] = (float(np.mean((rva - model.predict(Xva)) ** 2)), model)
    return path


def choose_c(Xtr, rtr, Xva, rva, grid):
    """Choose c = 10**k by validation MSE. Edge rule (decisions.md, "Ridge penalty grid"):
    top edge -> widen up by widen_decades once ('top'); still top -> max_shrinkage (no text signal).
    bottom edge -> widen down once and flag ('bottom'; 'bottom_still' if still there).
    Returns (c, penalty unit, fitted model, edge label, max_shrinkage, (lo, hi) finally searched)."""
    unit = penalty_unit(Xtr)
    lo, hi, w = grid['log10_lo'], grid['log10_hi'], grid['widen_decades']
    path = validation_path(Xtr, rtr, Xva, rva, unit, range(lo, hi + 1))
    best, label, max_shrinkage = min(path, key=lambda k: path[k][0]), 'no', False
    if best == hi:                                         # widen up once
        path |= validation_path(Xtr, rtr, Xva, rva, unit, range(hi + 1, hi + w + 1))
        hi += w
        best, label = min(path, key=lambda k: path[k][0]), 'top'
        max_shrinkage = bool(best == hi)
    elif best == lo:                                       # widen down once
        path |= validation_path(Xtr, rtr, Xva, rva, unit, range(lo - w, lo))
        lo -= w
        best = min(path, key=lambda k: path[k][0])
        label = 'bottom_still' if best == lo else 'bottom'
    return 10.0 ** best, unit, path[best][1], label, max_shrinkage, (lo, hi)


def fit_year(X, y, Xb, news, masks, scale, grid):
    """One test year: OLS on the train rows, then (text rungs) ridge on the train residuals.
    Returns test-row forecasts (base, text) and a dict describing the fit."""
    tr, va, te = masks
    coef = fit_ols(X[tr], y[tr])
    base = coef[0] + X @ coef[1:]                          # OLS part for every row
    fit, text_te, text_tr = {'coef': coef, 'edge': 'n/a'}, np.zeros(te.sum()), 0.0
    if Xb is not None:
        Xs = block_matrix(Xb, news, tr, scale)
        r = y - base                                       # R2 residuals (used on tr and va only)
        c, unit, model, edge, max_s, grid_used = choose_c(Xs[tr], r[tr], Xs[va], r[va], grid)
        text_te, text_tr = model.predict(Xs[te]), model.predict(Xs[tr])
        fit.update(c=c, alpha=c * unit, edge=edge, max_shrinkage=max_s, grid=grid_used,
                   text_coef=model.coef_)
    resid_tr = y[tr] - base[tr] - text_tr                  # in-sample R2 (a sanity check only)
    fit['train_mean'] = float(y[tr].mean())                # the in-sample R2's benchmark, kept for the
    fit['train_r2'] = 1 - np.sum(resid_tr ** 2) / np.sum((y[tr] - fit['train_mean']) ** 2)   # like-for-like OOS R2
    fit['train_mse'] = float(np.mean(resid_tr ** 2))
    return base[te], text_te, fit


def log_row(label, year, weeks, masks, fit):
    """Tuning-log row for one rung-year: the actual first/last train and validation weeks used."""
    tr, va, _ = masks
    d = lambda m, f: getattr(weeks[m], f)().date().isoformat()
    win = [label, year, d(tr, 'min'), d(tr, 'max'), d(va, 'min'), d(va, 'max')]
    if 'c' not in fit:
        return win + ['', '', 'n/a', '']
    return win + [f"{fit['c']:.0e}", f"{fit['alpha']:.6g}", fit['edge'], fit['max_shrinkage']]


def write_tuning_log(rows, path, label):
    """Replace this rung's rows in the tuning log at `path` (other rungs' rows are kept)."""
    new = pd.DataFrame(rows, columns=LOG_COLS).astype(str)
    if os.path.exists(path):
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = pd.concat([old[old['rung'] != label], new], ignore_index=True)
    new.to_csv(path, index=False)


def walk_forward(rung, panel, blocks, scheme, log_path, label=None, verbose=True):
    """Forecasts of one rung for every test year.
    panel: indexed (week_start, permno), with y, no_news and the rung's base columns.
    blocks: {name: DataFrame on exactly panel's index}. label: name in the tuning log (placebos).
    Returns (forecasts indexed (week_start, permno) with yhat_base, yhat_text, yhat; fits by year)."""
    spec, label = scheme['rungs'][rung], label or rung
    weeks = panel.index.get_level_values('week_start')
    X, y = panel[spec['base']].to_numpy(float), panel['y'].to_numpy(float)
    ok = ~np.isnan(X).any(axis=1)                          # rows with every base feature (drop only)
    Xb = blocks[spec['block']] if spec.get('block') else None
    if Xb is not None and not Xb.index.equals(panel.index):
        raise ValueError(f"block '{spec['block']}' is not aligned with the panel index")
    news = (panel['no_news'] == 0).to_numpy()
    out, fits, rows = [], {}, []
    for year in scheme['test_years']:
        tr, va, te = split_masks(weeks, year, scheme['val_years'])
        masks = (tr & ok & ~np.isnan(y), va & ok & ~np.isnan(y), te & ok)
        base, text, fits[year] = fit_year(X, y, Xb, news, masks, spec.get('scale'), scheme['c_grid'])
        out.append(pd.DataFrame({'yhat_base': base, 'yhat_text': text, 'yhat': base + text},
                                index=panel.index[masks[2]]))
        rows.append(log_row(label, year, weeks, masks, fits[year]))
        if verbose:
            f = fits[year]
            print(f"{label} {year}: train {masks[0].sum():,} / val {masks[1].sum():,} / test "
                  f"{masks[2].sum():,} rows" + (f"; c={f['c']:.0e} alpha={f['alpha']:.4g} "
                                                f"edge={f['edge']} max_shrinkage={f['max_shrinkage']}"
                                                if 'c' in f else ''))
    write_tuning_log(rows, log_path, label)
    return pd.concat(out).sort_index(), fits
