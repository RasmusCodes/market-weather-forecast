r"""Predictive distributions: what every forecaster in this lab returns.

A point forecast says "4.1%". A predictive distribution says "4.1% with a
standard deviation of 0.3, and here is the whole curve". All forecasters return
one of three vectorised families, so every model is scored the same way:

* NormalPred(mu, sigma)          - GP, Bayesian ridge, AR, GARCH (one-step)
* StudentTPred(mu, scale, df)    - conjugate Bayesian regression (s2 integrated out)
* EmpiricalPred(samples)         - conformal predictive distributions, simulations

Each provides mean/std, cdf (for PIT values), ppf (for intervals), logpdf
(log score) and crps (continuous ranked probability score), all in closed form
where one exists. Closed forms are checked against numerical integration in
tests/test_scoring.py.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.special import beta as beta_fn

QUANTILE_LEVELS = (0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99)
INTERVAL_LEVELS = (0.50, 0.80, 0.90, 0.95, 0.98)


class Predictive:
    kind = "abstract"

    def __len__(self) -> int:
        return int(np.size(self.mean))

    def interval(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        a = 0.5 * (1.0 - level)
        return self.ppf(a), self.ppf(1.0 - a)

    def quantiles(self, levels=QUANTILE_LEVELS) -> np.ndarray:
        """Array of shape (n, len(levels))."""
        return np.column_stack([self.ppf(q) for q in levels])

    def summary(self, y=None, levels=QUANTILE_LEVELS) -> dict[str, np.ndarray]:
        out = {"mean": np.asarray(self.mean, float).ravel(), "std": np.asarray(self.std, float).ravel()}
        Q = self.quantiles(levels)
        for j, q in enumerate(levels):
            out[f"q{q:.3f}"] = Q[:, j]
        if y is not None:
            y = np.asarray(y, float).ravel()
            out["y"] = y
            out["pit"] = self.cdf(y)
            out["crps"] = self.crps(y)
            out["logscore"] = -self.logpdf(y)
        return out


class NormalPred(Predictive):
    kind = "normal"

    def __init__(self, mu, sigma):
        self.mu = np.atleast_1d(np.asarray(mu, dtype=float))
        self.sigma = np.broadcast_to(np.atleast_1d(np.asarray(sigma, dtype=float)), self.mu.shape).copy()
        if np.any(self.sigma <= 0):
            self.sigma = np.maximum(self.sigma, 1e-300)

    @property
    def mean(self):
        return self.mu

    @property
    def std(self):
        return self.sigma

    def cdf(self, y):
        return stats.norm.cdf((np.asarray(y, float) - self.mu) / self.sigma)

    def ppf(self, q):
        return self.mu + self.sigma * stats.norm.ppf(q)

    def logpdf(self, y):
        return stats.norm.logpdf(np.asarray(y, float), self.mu, self.sigma)

    def crps(self, y):
        """sigma * [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ]  (Gneiting & Raftery 2007)."""
        z = (np.asarray(y, float) - self.mu) / self.sigma
        return self.sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))

    def sample(self, m: int, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        return self.mu[:, None] + self.sigma[:, None] * rng.standard_normal((len(self.mu), m))


class StudentTPred(Predictive):
    kind = "student_t"

    def __init__(self, mu, scale, df):
        self.mu = np.atleast_1d(np.asarray(mu, dtype=float))
        self.scale = np.broadcast_to(np.atleast_1d(np.asarray(scale, dtype=float)), self.mu.shape).copy()
        self.df = np.broadcast_to(np.atleast_1d(np.asarray(df, dtype=float)), self.mu.shape).copy()

    @property
    def mean(self):
        return np.where(self.df > 1, self.mu, np.nan)

    @property
    def std(self):
        return np.where(self.df > 2, self.scale * np.sqrt(self.df / np.maximum(self.df - 2, 1e-12)), np.inf)

    def cdf(self, y):
        return stats.t.cdf((np.asarray(y, float) - self.mu) / self.scale, self.df)

    def ppf(self, q):
        return self.mu + self.scale * stats.t.ppf(q, self.df)

    def logpdf(self, y):
        return stats.t.logpdf((np.asarray(y, float) - self.mu) / self.scale, self.df) - np.log(self.scale)

    def crps(self, y):
        """Closed form for df > 1 (Jordan, Krueger & Lerch 2019)."""
        nu = self.df
        z = (np.asarray(y, float) - self.mu) / self.scale
        F = stats.t.cdf(z, nu)
        f = stats.t.pdf(z, nu)
        term = (2.0 * np.sqrt(nu) / (nu - 1.0)) * beta_fn(0.5, nu - 0.5) / beta_fn(0.5, 0.5 * nu) ** 2
        return self.scale * (z * (2 * F - 1) + 2 * f * (nu + z ** 2) / (nu - 1.0) - term)

    def sample(self, m: int, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        return self.mu[:, None] + self.scale[:, None] * rng.standard_t(self.df[:, None], size=(len(self.mu), m))


class EmpiricalPred(Predictive):
    """Equally weighted samples per row (n rows x m samples)."""
    kind = "empirical"

    def __init__(self, samples):
        S = np.asarray(samples, dtype=float)
        if S.ndim == 1:
            S = S[None, :]
        self.samples = np.sort(S, axis=1)

    @property
    def mean(self):
        return self.samples.mean(axis=1)

    @property
    def std(self):
        return self.samples.std(axis=1, ddof=1) if self.samples.shape[1] > 1 else np.zeros(self.samples.shape[0])

    def cdf(self, y):
        y = np.broadcast_to(np.asarray(y, float), (self.samples.shape[0],))
        m = self.samples.shape[1]
        # mid-point convention at ties gives an unbiased PIT for continuous targets
        lo = np.array([np.searchsorted(s, v, side="left") for s, v in zip(self.samples, y)])
        hi = np.array([np.searchsorted(s, v, side="right") for s, v in zip(self.samples, y)])
        return (lo + hi) / (2.0 * m)

    def ppf(self, q):
        return np.quantile(self.samples, q, axis=1, method="linear")

    def logpdf(self, y):
        """Gaussian kernel density (Silverman bandwidth); a smoothed score, not comparable to parametric log scores."""
        y = np.broadcast_to(np.asarray(y, float), (self.samples.shape[0],))
        m = self.samples.shape[1]
        sd = np.maximum(self.std, 1e-12)
        iqr = (np.quantile(self.samples, 0.75, axis=1) - np.quantile(self.samples, 0.25, axis=1)) / 1.349
        spread = np.where(iqr > 0, np.minimum(sd, iqr), sd)
        bw = 0.9 * spread * m ** (-0.2)
        z = (y[:, None] - self.samples) / bw[:, None]
        dens = np.mean(np.exp(-0.5 * z ** 2), axis=1) / (bw * math.sqrt(2 * math.pi))
        return np.log(np.maximum(dens, 1e-300))

    def crps(self, y):
        """E|X - y| - E|X - X'|/2 for the empirical distribution (sorted-sample identity)."""
        y = np.broadcast_to(np.asarray(y, float), (self.samples.shape[0],))
        S = self.samples
        m = S.shape[1]
        k = np.arange(1, m + 1)
        t1 = np.mean(np.abs(S - y[:, None]), axis=1)
        t2 = (S @ (2 * k - m - 1)) / (m * m)
        return t1 - t2


def concat(preds: list[Predictive]) -> Predictive:
    """Stack predictive objects of the same family row-wise."""
    kinds = {p.kind for p in preds}
    if len(kinds) != 1:
        raise ValueError("cannot concatenate different families")
    k = kinds.pop()
    if k == "normal":
        return NormalPred(np.concatenate([p.mu for p in preds]), np.concatenate([p.sigma for p in preds]))
    if k == "student_t":
        return StudentTPred(np.concatenate([p.mu for p in preds]), np.concatenate([p.scale for p in preds]),
                            np.concatenate([p.df for p in preds]))
    m = min(p.samples.shape[1] for p in preds)
    return EmpiricalPred(np.vstack([p.samples[:, :m] for p in preds]))
