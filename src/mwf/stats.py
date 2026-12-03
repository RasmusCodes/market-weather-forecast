r"""Statistical tests used to judge forecasts.

* Newey-West long-run variance (Bartlett kernel) for serially correlated series.
* Diebold-Mariano test of equal predictive accuracy, with the Harvey-Leybourne-
  Newbold small-sample correction. For loss differential d_t = L1_t - L2_t:
      DM = mean(d) / sqrt( LRV(d) / n ),   LRV with h-1 lags for h-step forecasts.
  Equivalent to regressing d on a constant with HAC standard errors (tested
  against statsmodels).
* Holm step-down adjustment for a family of tests.
* Kupiec proportion-of-failures and Christoffersen independence /
  conditional-coverage likelihood-ratio tests for interval hits.
* Berkowitz (2001) test: z = Phi^{-1}(PIT) should be iid N(0, 1); LR test of
  mean 0, variance 1 and no AR(1) dependence (chi-square, 3 df).
* Stationary bootstrap (Politis & Romano 1994) for Sharpe-ratio differences.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def newey_west_lrv(x, lags: int | None = None) -> float:
    """Long-run variance sum_{l=-L}^{L} w_l gamma_l of a series (gamma with 1/n)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if lags is None:
        lags = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    e = x - x.mean()
    lrv = float(e @ e) / n
    for l in range(1, min(lags, n - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        lrv += 2.0 * w * float(e[l:] @ e[:-l]) / n
    return lrv


def diebold_mariano(loss1, loss2, h: int = 1, lags: int | None = None, hln: bool = True) -> dict:
    """Two-sided DM test. Negative statistic: model 1 has the lower loss."""
    d = np.asarray(loss1, float) - np.asarray(loss2, float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 10:
        return {"stat": np.nan, "pvalue": np.nan, "mean_diff": np.nan, "n": n}
    L = (h - 1) if lags is None else lags
    L = max(L, 0)
    lrv = newey_west_lrv(d, L) if L > 0 else float(np.var(d))
    if lrv <= 0:
        lrv = float(np.var(d)) or 1e-300
    stat = d.mean() / math.sqrt(lrv / n)
    if hln:
        k = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        stat *= k
        p = 2 * stats.t.sf(abs(stat), df=n - 1)
    else:
        p = 2 * stats.norm.sf(abs(stat))
    return {"stat": float(stat), "pvalue": float(p), "mean_diff": float(d.mean()), "n": int(n)}


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pv[idx])
        adj[idx] = min(1.0, running)
    out[ok] = adj
    return out


def kupiec_pof(hits, p: float) -> dict:
    """hits = 1 when the outcome falls OUTSIDE the interval; p = nominal miss rate."""
    h = np.asarray(hits, float)
    h = h[np.isfinite(h)]
    n, x = h.size, float(h.sum())
    if n == 0:
        return {"lr": np.nan, "pvalue": np.nan, "rate": np.nan, "n": 0}
    phat = x / n

    def ll(q):
        q = min(max(q, 1e-12), 1 - 1e-12)
        return (n - x) * math.log(1 - q) + x * math.log(q)

    lr = -2.0 * (ll(p) - ll(phat))
    return {"lr": float(lr), "pvalue": float(stats.chi2.sf(lr, 1)), "rate": phat, "n": int(n)}


def christoffersen(hits, p: float) -> dict:
    """Independence and conditional-coverage LR tests from the 2x2 transition counts."""
    h = np.asarray(hits, float)
    h = h[np.isfinite(h)].astype(int)
    if h.size < 3:
        return {"lr_ind": np.nan, "p_ind": np.nan, "lr_cc": np.nan, "p_cc": np.nan}
    a, b = h[:-1], h[1:]
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n11 = int(np.sum((a == 1) & (b == 1)))

    def lg(k, q):
        q = min(max(q, 1e-12), 1 - 1e-12)
        return k * math.log(q)

    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    l_null = lg(n00 + n10, 1 - pi) + lg(n01 + n11, pi)
    l_alt = lg(n00, 1 - pi0) + lg(n01, pi0) + lg(n10, 1 - pi1) + lg(n11, pi1)
    lr_ind = -2.0 * (l_null - l_alt)
    pof = kupiec_pof(h[1:], p)
    lr_cc = pof["lr"] + lr_ind
    return {"lr_ind": float(lr_ind), "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "lr_cc": float(lr_cc), "p_cc": float(stats.chi2.sf(lr_cc, 2)),
            "n01": n01, "n11": n11}


def berkowitz(pit) -> dict:
    """LR test that Phi^{-1}(PIT) is iid N(0,1) against a Gaussian AR(1)."""
    u = np.clip(np.asarray(pit, float), 1e-6, 1 - 1e-6)
    u = u[np.isfinite(u)]
    z = stats.norm.ppf(u)
    if z.size < 20:
        return {"lr": np.nan, "pvalue": np.nan}
    y, x = z[1:], z[:-1]
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / y.size
    ll_alt = -0.5 * y.size * (math.log(2 * math.pi * s2) + 1.0)
    ll_null = -0.5 * y.size * math.log(2 * math.pi) - 0.5 * float(y @ y)
    lr = -2.0 * (ll_null - ll_alt)
    mu = beta[0] / (1 - beta[1]) if abs(beta[1]) < 1 else np.nan
    return {"lr": float(lr), "pvalue": float(stats.chi2.sf(lr, 3)), "mu": float(mu), "rho": float(beta[1]),
            "sigma": math.sqrt(s2 / max(1 - beta[1] ** 2, 1e-12))}


def ks_uniform(pit) -> dict:
    u = np.asarray(pit, float)
    u = u[np.isfinite(u)]
    r = stats.kstest(u, "uniform")
    return {"stat": float(r.statistic), "pvalue": float(r.pvalue)}


def sharpe(r, periods_per_year: float = 52.0) -> float:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan")


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    """Stationary-bootstrap resamples of 0..n-1 (Politis & Romano 1994): geometric block lengths, wrap-around.

    At each step a new block starts with probability 1/mean_block (always at t = 0) at a uniform
    random position; otherwise the index advances by one. Vectorised: for every t find the last
    block start s <= t, then idx_t = (start_s + t - s) mod n. Returns shape (n,) or (size, n).
    """
    B = 1 if size is None else int(size)
    t = np.arange(n)
    jumps = rng.random((B, n)) < (1.0 / mean_block)
    jumps[:, 0] = True
    starts = rng.integers(n, size=(B, n))
    last = np.maximum.accumulate(np.where(jumps, t, 0), axis=1)
    idx = (np.take_along_axis(starts, last, axis=1) + (t - last)) % n
    return idx[0] if size is None else idx


def bootstrap_sharpe_diff(r1, r2, periods_per_year: float = 52.0, n_boot: int = 2000,
                          mean_block: float = 10.0, seed: int = 0) -> dict:
    """Sharpe(r1) - Sharpe(r2) with a stationary-bootstrap CI and two-sided p-value (paired resampling)."""
    r1 = np.asarray(r1, float)
    r2 = np.asarray(r2, float)
    ok = np.isfinite(r1) & np.isfinite(r2)
    r1, r2 = r1[ok], r2[ok]
    n = r1.size
    est = sharpe(r1, periods_per_year) - sharpe(r2, periods_per_year)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    ann = math.sqrt(periods_per_year)
    done = 0
    while done < n_boot:                         # chunks keep memory bounded (chunk x n indices)
        m = min(500, n_boot - done)
        I = stationary_bootstrap_indices(n, mean_block, rng, size=m)
        a, b = r1[I], r2[I]
        sa, sb = a.std(axis=1, ddof=1), b.std(axis=1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            diffs[done:done + m] = a.mean(axis=1) / sa * ann - b.mean(axis=1) / sb * ann
        done += m
    diffs = np.where(np.isfinite(diffs), diffs, 0.0)
    centred = diffs - diffs.mean()
    p = float(np.mean(np.abs(centred) >= abs(est)))
    p_greater = float(np.mean(centred >= est))          # H0: diff <= 0 against diff > 0
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": float(est), "ci_low": float(lo), "ci_high": float(hi), "pvalue": p, "p_greater": p_greater,
            "n": int(n)}
