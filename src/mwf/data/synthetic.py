"""Synthetic series with known data-generating processes (no data needed; fresh-clone demo and tests).

* garch_returns: r_t = mu + s_t z_t, s2_t = omega + alpha e2_{t-1} + beta s2_{t-1}, z ~ t(nu) scaled to unit variance.
  The true conditional variance is returned, so variance forecasts can be scored against the truth.
* ou_level: z_t = m + phi (z_{t-1} - m) + sigma e_t (an AR(1) / sampled Ornstein-Uhlenbeck process), in
  percent, e.g. a yield; daily changes are reported in basis points like the real rate series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import DailySeries


def business_days(n: int, start: str = "1990-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def garch_returns(n: int = 6000, omega: float = 2e-6, alpha: float = 0.08, beta: float = 0.90, mu: float = 3e-4,
                  nu: float = 7.0, seed: int = 0) -> tuple[DailySeries, np.ndarray]:
    rng = np.random.default_rng(seed)
    s2 = np.empty(n)
    r = np.empty(n)
    v = omega / (1 - alpha - beta)
    e_prev = 0.0
    for t in range(n):
        v = omega + alpha * e_prev ** 2 + beta * v if t else v
        z = rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
        e_prev = np.sqrt(v) * z
        s2[t] = v
        r[t] = mu + e_prev
    return DailySeries("SYN_GARCH", business_days(n), r, None, {}), s2


def ou_level(n: int = 6000, mean: float = 4.0, phi: float = 0.999, sigma: float = 0.06, seed: int = 1) -> DailySeries:
    rng = np.random.default_rng(seed)
    z = np.empty(n + 1)
    z[0] = mean
    for t in range(1, n + 1):
        z[t] = mean + phi * (z[t - 1] - mean) + sigma * rng.standard_normal()
    return DailySeries("SYN_OU", business_days(n), np.diff(z) * 100.0, z[1:], {})
