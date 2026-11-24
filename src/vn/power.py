"""Power check (decisions.md Section C, 2026-11-24, a diagnostic): the smallest gain vs R2 that the
Clark-West test detects 80% of the time (one-sided, 5%), given the real panel's R2 noise.

Calibration, with no test-year outcome: R2's out-of-sample errors on the validation years of the first
test year (2017-2018), from the OLS fit on weeks through 2016 (walk_forward's split for test year 2019).
Noise model for the R2 error:  e_it = mu + a_t + u_it
  a_t   common to all firms in week t; AR(1) over weeks (phi_a, sd_a). sd_a^2 = variance of the weekly
        mean error minus the part the firm noise leaves in a mean over N_t firms (sd_u^2 / N_t).
  u_it  firm part; AR(1) over a firm's consecutive weeks (phi_u, sd_u).
Layout: the firm-weeks of the real evaluation sample (test years) and which of them have news. Only the
index and no_news are used, never an outcome.
Signal: in news rows s_it, AR(1) over weeks (phi_s), unit variance; 0 in no-news rows. A share rho_s of
its variance can be common to all firms in the week (market-wide news); the firm part and the common
part are independent AR(1)s with the same phi_s. rho_s matters: a common part of the signal meets the
common part a_t of the noise in every firm, so it does not average out across firms. The true
y minus the R2 forecast is beta * s + e. The text rung's forecast minus R2's is
  oracle  beta * s                       the signal known exactly (best case)
  noisy   (beta / 2) * (s + eta)         a read of s with as much noise as signal, best linear weight
  null    0.1 * sd(e) * eta, beta = 0    pure noise: the rejection rate is the test's size (about 5%)
(eta ~ N(0, 1) in news rows.) Every simulated sample goes through evaluate.weekly_losses and
evaluate.significance, the code that tests the real rungs.
"""
import numpy as np, pandas as pd
from vn.evaluate import significance, weekly_losses
from vn.walk import fit_ols, split_masks


def calibration_errors(panel, spec, year):
    """R2's out-of-sample errors on the validation years of test year `year` (fit on its train years)."""
    weeks = panel.index.get_level_values('week_start')
    X, y = panel[spec['r2_cols']].to_numpy(float), panel['y'].to_numpy(float)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    tr, va, _ = split_masks(weeks, year, spec['val_years'])
    coef = fit_ols(X[tr & ok], y[tr & ok])
    keep = va & ok
    return pd.Series(y[keep] - coef[0] - X[keep] @ coef[1:], index=panel.index[keep], name='e')


def ar1_coef(m):
    """Pooled AR(1) coefficient of a (weeks x units) array with gaps (NaN): pairs of consecutive weeks."""
    a, b = m[1:], m[:-1]
    both = ~(np.isnan(a) | np.isnan(b))
    return float((a[both] * b[both]).sum() / (b[both] ** 2).sum())


def noise_params(e):
    """mu, sd_a, phi_a, sd_u, phi_u (module docstring) from errors indexed (week_start, permno)."""
    wk = e.index.get_level_values('week_start')
    weekly = e.groupby(wk).mean().sort_index()
    n_t = e.groupby(wk).size().reindex(weekly.index)
    u = e - weekly.reindex(wk).to_numpy()
    sd_u2 = float(u.var())
    var_a = max(float(weekly.var()) - float((sd_u2 / n_t).mean()), 0.0)
    a = (weekly - weekly.mean()).to_numpy()[:, None]
    grid = u.unstack('permno').sort_index().to_numpy()
    return {'mu': float(weekly.mean()), 'sd_a': np.sqrt(var_a), 'phi_a': ar1_coef(a),
            'sd_u': np.sqrt(sd_u2), 'phi_u': ar1_coef(grid), 'n_weeks': len(weekly), 'n_rows': len(e),
            'sd_e': float(e.std())}


def make_layout(index, no_news):
    """Positions of the evaluation firm-weeks on a (weeks x firms) grid, and their news flags."""
    weeks = index.get_level_values('week_start')
    firms = index.get_level_values('permno')
    w_u, f_u = np.sort(weeks.unique()), np.sort(firms.unique())
    return {'index': index, 't': np.searchsorted(w_u, weeks), 'f': np.searchsorted(f_u, firms),
            'T': len(w_u), 'N': len(f_u), 'news': np.asarray(no_news) == 0}


def ar1_grid(rng, T, N, phi, sd):
    """(T x N) stationary AR(1) paths along the week axis with standard deviation sd."""
    x = np.empty((T, N))
    x[0] = sd * rng.standard_normal(N)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * sd * rng.standard_normal(N)
    return x


def simulate_once(layout, prm, beta, variant, phi_s, rng, rho_s=0.0):
    """One simulated evaluation sample: (Clark-West t, one-sided p, realized gain vs R2)."""
    t, f, news = layout['t'], layout['f'], layout['news']
    a = ar1_grid(rng, layout['T'], 1, prm['phi_a'], prm['sd_a'])[:, 0]
    u = ar1_grid(rng, layout['T'], layout['N'], prm['phi_u'], prm['sd_u'])
    firm = ar1_grid(rng, layout['T'], layout['N'], phi_s, np.sqrt(1 - rho_s))
    common = ar1_grid(rng, layout['T'], 1, phi_s, np.sqrt(rho_s))
    s = (firm + common)[t, f] * news
    eta = rng.standard_normal(len(t)) * news
    e = prm['mu'] + a[t] + u[t, f]
    fx = {'oracle': beta * s, 'noisy': beta / 2 * (s + eta), 'null': 0.1 * prm['sd_e'] * eta}[variant]
    y = beta * s + e                                      # y minus the R2 forecast (R2 forecast = 0)
    tab = pd.DataFrame({'y': y, 'R0': 0.0, 'R2': 0.0, 'T': fx}, index=layout['index'])
    sig = significance(weekly_losses(tab, ['R2', 'T']), ['T'], [])
    gain = 1 - float(((y - fx) ** 2).sum() / (y ** 2).sum())
    return float(sig['t'].iloc[0]), float(sig['p'].iloc[0]), gain


def beta_for_gain(g, variant, prm, news_share):
    """beta giving an expected gain vs R2 of g (E e^2 = mu^2 + sd_a^2 + sd_u^2; signal in news rows only).
    oracle: g = q b^2 / (q b^2 + s2); noisy: g = (q b^2 / 2) / (q b^2 + s2)."""
    s2 = prm['mu'] ** 2 + prm['sd_a'] ** 2 + prm['sd_u'] ** 2
    k = 1 if variant == 'oracle' else 2
    return float(np.sqrt(k * g * s2 / (news_share * (1 - k * g))))


def power_curve(layout, prm, gains, signals, n_sims, seed, log=print):
    """Rejection rates (p < 0.05) by variant, signal (phi_s, rho_s) and target gain. signals: list of
    (phi_s, rho_s); the first is also used for the null rows, which give the size."""
    rows, q = [], float(layout['news'].mean())
    cases = [('null', *signals[0], 0.0)] + [(v, p, r, g) for p, r in signals for v in ('oracle', 'noisy') for g in gains]
    for i, (variant, phi_s, rho_s, g) in enumerate(cases):
        rng = np.random.default_rng([seed, i])
        beta = 0.0 if variant == 'null' else beta_for_gain(g, variant, prm, q)
        sims = np.array([simulate_once(layout, prm, beta, variant, phi_s, rng, rho_s) for _ in range(n_sims)])
        rows.append({'variant': variant, 'phi_s': phi_s, 'rho_s': rho_s, 'target_gain': g, 'beta': beta,
                     'mean_gain': sims[:, 2].mean(), 'mean_t': sims[:, 0].mean(),
                     'power': (sims[:, 1] < 0.05).mean(), 'n_sims': n_sims})
        log(f"{variant} phi_s={phi_s} rho_s={rho_s} gain={g:.4%}: power {rows[-1]['power']:.3f} (mean gain {rows[-1]['mean_gain']:.5f})")
    return pd.DataFrame(rows)


def min_detectable_gain(curve, target=0.8):
    """Per (variant, phi_s, rho_s): the mean realized gain where power first reaches `target`, by linear
    interpolation between grid points (NaN if the grid never reaches it)."""
    rows = []
    for (v, p, r), g in curve[curve['variant'] != 'null'].groupby(['variant', 'phi_s', 'rho_s']):
        g = g.sort_values('target_gain')
        x, pw = g['mean_gain'].to_numpy(), g['power'].to_numpy()
        hit = np.nonzero(pw >= target)[0]
        if not len(hit):
            mdg = np.nan
        elif hit[0] == 0:
            mdg = x[0]
        else:
            j = hit[0]
            mdg = x[j - 1] + (target - pw[j - 1]) * (x[j] - x[j - 1]) / (pw[j] - pw[j - 1])
        rows.append({'variant': v, 'phi_s': p, 'rho_s': r, f'min_gain_power_{int(target * 100)}': mdg})
    return pd.DataFrame(rows)
