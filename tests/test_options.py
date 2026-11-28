"""Breeden-Litzenberger density: a flat smile must give back the lognormal density exactly."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from mwf.options import black76_call, rnd_from_smile, rnd_summary


def test_black76_put_call_parity_and_limits():
    F, T = 100.0, 0.25
    K = np.array([80.0, 100.0, 120.0])
    c = black76_call(F, K, T, 0.2)
    # put via parity P = C - (F - K); both positive
    p = c - (F - K)
    assert np.all(c > 0) and np.all(p > 0)
    assert abs(black76_call(F, 1e-6, T, 0.2) - F) < 1e-4


def test_flat_smile_recovers_lognormal():
    F, T, sig = 4000.0, 30 / 365, 0.2
    k_pts = np.linspace(-0.25, 0.12, 18)
    rnd = rnd_from_smile(k_pts, np.full(18, sig), F, T, n_grid=6001)
    v = sig * math.sqrt(T)
    true_pdf_k = stats.norm.pdf(rnd["k"], -0.5 * v * v, v)       # log(S_T/F) ~ N(-w/2, w)
    assert np.max(np.abs(rnd["pdf_k"] - true_pdf_k)) < 1e-6 * true_pdf_k.max()
    assert abs(rnd["mean_K"] / F - 1) < 1e-6
    assert rnd["neg_mass"] < 1e-12
    # the closed form agrees with Breeden-Litzenberger finite differences of Black-76 prices
    K = np.linspace(F * 0.7, F * 1.25, 4001)
    C = black76_call(F, K, T, sig)
    dK = K[1] - K[0]
    q_fd = (C[2:] - 2 * C[1:-1] + C[:-2]) / dK ** 2
    q_cf = np.interp(np.log(K[1:-1] / F), rnd["k"], rnd["pdf_k"]) / K[1:-1]   # density in K = p(k)/K
    assert np.max(np.abs(q_fd - q_cf)) < 1e-4 * q_cf.max()
    s = rnd_summary(rnd, S=F, y=0.0)
    assert abs(s["std"] - v) < 1e-3
    assert abs(s["pit"] - stats.norm.cdf(0.5 * v)) < 2e-3


def test_near_duplicate_atm_quotes_are_merged():
    """Regression: +-50-delta put/call quotes 0.0002 apart with different vols made the spline explode."""
    import pandas as pd
    from mwf.options import smile_points
    F = 1165.0
    deltas = [-50, -45, -40, -35, -30, -25, -20, -15, -10, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    k = np.array([0.0030, -0.007, -0.017, -0.028, -0.040, -0.053, -0.069, -0.088, -0.120,
                  0.091, 0.072, 0.059, 0.049, 0.040, 0.030, 0.021, 0.012, 0.0028])
    iv = np.where(np.array(deltas) < 0, 0.27 - 0.6 * k, 0.262 - 0.3 * k)
    day = pd.DataFrame({"delta": deltas, "cp_flag": ["P" if x < 0 else "C" for x in deltas],
                        "impl_volatility": iv, "impl_strike": F * np.exp(k)})
    kp, vp = smile_points(day, F)
    assert np.all(np.diff(kp) >= 0.002)
    rnd = rnd_from_smile(kp, vp, F, 30 / 365)
    assert rnd["neg_mass"] < 1e-3
    s = rnd_summary(rnd, S=F, y=None)
    assert 0.06 < s["std"] < 0.09          # close to 0.27 * sqrt(30/365) = 0.077


def test_skewed_smile_has_fat_left_tail():
    F, T = 4000.0, 30 / 365
    k_pts = np.linspace(-0.25, 0.12, 18)
    iv = 0.18 - 0.6 * k_pts          # downward-sloping skew like the index market
    rnd = rnd_from_smile(k_pts, iv, F, T)
    s = rnd_summary(rnd, S=F, y=None)
    assert s["skew"] < -0.3
