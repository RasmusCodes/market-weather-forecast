r"""Proper scoring rules and calibration diagnostics.

A scoring rule S(F, y) is *proper* if, when the truth is G, the expected score
is optimised by reporting F = G: a forecaster cannot gain by hedging. The lab
uses three:

* CRPS (continuous ranked probability score), in the units of y:
      CRPS(F, y) = integral (F(x) - 1{x >= y})^2 dx = E|X - y| - E|X - X'|/2.
  For a point forecast it reduces to absolute error, so it compares
  probabilistic and point forecasts on one scale. Lower is better.
* Log score  -log f(y): punishes confident misses without limit. Lower is better.
* Interval (Winkler) score for a central (1 - a) interval [l, u]:
      IS = (u - l) + (2/a)(l - y) 1{y < l} + (2/a)(y - u) 1{y > u}.
  Rewards narrow intervals, charges for misses.

Calibration (separate from sharpness):
* PIT u = F(y): if the forecasts are calibrated the u's are Uniform(0, 1).
* Coverage of central intervals vs their nominal level.
* QLIKE for variance forecasts:  rv/f - log(rv/f) - 1  (robust to noise in the proxy;
  Patton 2011).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def crps_normal(y, mu, sigma):
    z = (np.asarray(y, float) - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))


def crps_empirical(y, samples):
    """CRPS of an ensemble; samples shape (n, m) or (m,)."""
    S = np.sort(np.atleast_2d(np.asarray(samples, float)), axis=1)
    y = np.broadcast_to(np.asarray(y, float), (S.shape[0],))
    m = S.shape[1]
    k = np.arange(1, m + 1)
    return np.mean(np.abs(S - y[:, None]), axis=1) - (S @ (2 * k - m - 1)) / (m * m)


def crps_numeric(cdf, y, lo, hi, points=None):
    """Reference CRPS: adaptive quadrature of F^2 on [lo, y] plus (1 - F)^2 on [y, hi] (tests only).

    Splitting at y removes the jump of the step function, so the quadrature is accurate.
    """
    from scipy.integrate import quad

    f = lambda x: float(np.asarray(cdf(np.asarray(x)))) ** 2  # noqa: E731
    g = lambda x: (1.0 - float(np.asarray(cdf(np.asarray(x))))) ** 2  # noqa: E731
    a, _ = quad(f, lo, y, limit=500, epsabs=1e-12, epsrel=1e-11)
    b, _ = quad(g, y, hi, limit=500, epsabs=1e-12, epsrel=1e-11)
    return float(a + b)


def interval_score(y, lo, hi, alpha):
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return (hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)


def pinball(y, q, tau):
    d = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(tau * d, (tau - 1.0) * d)


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def pit_histogram(pit, bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    counts, edges = np.histogram(np.clip(pit, 0, 1), bins=bins, range=(0, 1))
    return counts, edges


def calibration_curve(pit, levels=np.linspace(0.05, 0.95, 19)) -> tuple[np.ndarray, np.ndarray]:
    """Empirical frequency of PIT <= p against nominal p (the reliability diagram)."""
    pit = np.asarray(pit, float)
    pit = pit[np.isfinite(pit)]
    return levels, np.array([np.mean(pit <= p) for p in levels])


def central_coverage_from_pit(pit, level: float) -> float:
    a = 0.5 * (1 - level)
    pit = np.asarray(pit, float)
    pit = pit[np.isfinite(pit)]
    return float(np.mean((pit >= a) & (pit <= 1 - a)))
