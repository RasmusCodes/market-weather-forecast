"""Conformal prediction: guarantees on synthetic data, agreement with MAPIE, no look-ahead."""
from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from mwf.conformal import ACI, SplitConformal, conformal_quantile, conformalize_stream
from mwf.hetgp import HeteroscedasticGP
from mwf.gp import GaussianProcessRegressor
from mwf.kernels import make_kernel


def test_quantile_rank_convention():
    s = np.arange(1, 20, dtype=float)       # n = 19
    assert conformal_quantile(s, 0.1) == 18.0   # ceil(20 * 0.9) = 18th smallest
    assert math.isinf(conformal_quantile(s, 0.01))  # rank 20 > n


def test_split_conformal_marginal_coverage_exchangeable():
    rng = np.random.default_rng(0)
    covers = []
    n_cal, alpha = 49, 0.1
    for _ in range(4000):
        r_cal = rng.standard_t(3, n_cal)
        r_new = rng.standard_t(3)
        q = conformal_quantile(np.abs(r_cal), alpha)
        covers.append(abs(r_new) <= q)
    cov = np.mean(covers)
    # guarantee: 1 - alpha <= coverage < 1 - alpha + 1/(n+1)  (up to Monte Carlo error)
    assert 0.9 - 0.012 <= cov <= 0.9 + 1 / 50 + 0.012


def test_split_conformal_matches_mapie():
    from mapie.regression import SplitConformalRegressor
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 2))
    y = X @ np.array([1.0, -1.0]) + rng.standard_t(4, 300)
    est = LinearRegression().fit(X[:100], y[:100])
    mapie = SplitConformalRegressor(est, confidence_level=0.9, prefit=True)
    mapie.conformalize(X[100:250], y[100:250])
    _, pis = mapie.predict_interval(X[250:])
    sc = SplitConformal().fit(y[100:250], est.predict(X[100:250]))
    lo, hi = sc.interval(est.predict(X[250:]), alpha=0.1)
    np.testing.assert_allclose(lo, pis[:, 0, 0], atol=1e-10)
    np.testing.assert_allclose(hi, pis[:, 1, 0], atol=1e-10)


def test_aci_update_matches_mapie():
    """Same algorithm as MAPIE's TimeSeriesRegressor(method='aci') with its symmetric absolute score."""
    from mapie.conformity_scores import AbsoluteConformityScore
    from mapie.regression import TimeSeriesRegressor
    rng = np.random.default_rng(2)
    n = 700
    X = rng.normal(size=(n, 1))
    scale = np.where(np.arange(n) < 550, 1.0, 1.6)   # a volatility break
    y = 2 * X[:, 0] + scale * rng.standard_normal(n)
    est = LinearRegression().fit(X[:100], y[:100])
    ts = TimeSeriesRegressor(est, method="aci", cv="prefit", conformity_score=AbsoluteConformityScore(sym=True))
    ts.fit(X[100:400], y[100:400])
    gamma, alpha = 0.005, 0.1
    scores = np.abs(y[100:400] - est.predict(X[100:400]))
    aci = ACI(alpha=alpha, gamma=gamma)
    compared = 0
    for i in range(400, n):
        if aci.alpha_t <= 1.0 / (scores.size + 1):
            break   # MAPIE's symmetric score cannot return an infinite interval; ours can
        compared += 1
        _, pis = ts.predict(X[i:i + 1], confidence_level=1 - alpha, allow_infinite_bounds=True)
        lo, hi = aci.interval(est.predict(X[i:i + 1])[0], scores)
        assert abs(lo - pis[0, 0, 0]) < 1e-9 and abs(hi - pis[0, 1, 0]) < 1e-9
        aci.update(y[i], lo, hi)
        ts.adapt_conformal_inference(X[i:i + 1], y[i:i + 1], gamma=gamma, confidence_level=1 - alpha)
        assert abs(ts.current_alpha[alpha] - aci.alpha_t) < 1e-12
    assert compared > 150


def test_aci_long_run_coverage_under_shift():
    rng = np.random.default_rng(3)
    T = 3000
    sig = np.where(np.arange(T) < 1500, 1.0, 4.0)
    y = sig * rng.standard_normal(T)
    calib = list(np.abs(rng.standard_normal(200)))   # calibrated on the calm regime only
    aci = ACI(alpha=0.1, gamma=0.01)
    miss_aci, miss_static = [], []
    q_static = conformal_quantile(calib, 0.1)
    for t in range(T):
        lo, hi = aci.interval(0.0, calib)
        miss_aci.append(not (lo < y[t] < hi))
        aci.update(y[t], lo, hi)
        miss_static.append(abs(y[t]) > q_static)
    # Gibbs & Candes (2021), Prop. 4.1: |miss rate - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T)
    bound = (max(0.1, 0.9) + 0.01) / (0.01 * T)
    assert abs(np.mean(miss_aci) - 0.1) <= bound
    assert np.mean(miss_static[1500:]) > 0.5           # split conformal breaks after the shift


@pytest.mark.parametrize("method", ["split", "normalized", "aci"])
def test_stream_has_no_look_ahead(method):
    rng = np.random.default_rng(4)
    n, h = 300, 5
    origin = np.arange(n)
    realized = origin + h
    y = rng.standard_normal(n)
    yhat = np.zeros(n)
    scale = np.ones(n) * 1.1
    a = conformalize_stream(origin, realized, y, yhat, scale, window=100, min_calib=20, method=method)
    y2 = y.copy()
    y2[200:] += 50.0                     # change the future
    b = conformalize_stream(origin, realized, y2, yhat, scale, window=100, min_calib=20, method=method)
    # forecasts made before origin 200 + h cannot have seen the change
    for key in a:
        if key.startswith(("lo", "hi")):
            np.testing.assert_array_equal(a[key][:200 + h], b[key][:200 + h])


def test_heteroscedastic_gp_tracks_noise_level():
    rng = np.random.default_rng(5)
    n = 250
    X = np.sort(rng.uniform(0, 1, n))[:, None]
    sd = 0.05 + 0.6 * X[:, 0]
    y = np.sin(4 * X[:, 0]) + sd * rng.standard_normal(n)
    het = HeteroscedasticGP(make_kernel("rbf", 1, length_scale=0.3), n_iter=3, random_state=0).fit(X, y)
    xs = np.array([[0.1], [0.5], [0.9]])
    est_sd = np.sqrt(het.noise_variance(xs))
    true_sd = 0.05 + 0.6 * xs[:, 0]
    assert np.all(np.abs(est_sd - true_sd) / true_sd < 0.45)
    assert est_sd[2] > 2.5 * est_sd[0]
    # conditional coverage is much better than a homoscedastic GP at the noisy end
    homo = GaussianProcessRegressor(make_kernel("rbf", 1, length_scale=0.3), noise_variance=0.1).fit(X, y)
    xt = np.full((2000, 1), 0.9)
    yt = np.sin(3.6) + (0.05 + 0.54) * rng.standard_normal(2000)
    m1, s1 = het.predict(xt, return_std=True)
    m0, s0 = homo.predict(xt, return_std=True, include_noise=True)
    cov_het = np.mean(np.abs(yt - m1) <= 1.645 * s1)
    cov_homo = np.mean(np.abs(yt - m0) <= 1.645 * s0)
    assert abs(cov_het - 0.9) < abs(cov_homo - 0.9)
