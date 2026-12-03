"""AR against statsmodels AutoReg; GARCH against the arch package; parameter recovery on synthetic data."""
from __future__ import annotations

import numpy as np
import pytest
from arch import arch_model
from statsmodels.tsa.ar_model import AutoReg

from mwf.timeseries import AR, GARCH11, ewma_variance, psi_weights, select_ar_order


def _ar2(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.2 + 0.5 * y[t - 1] - 0.2 * y[t - 2] + rng.standard_normal()
    return y


def _garch(n=3000, omega=0.05, alpha=0.08, beta=0.9, mu=0.03, seed=1, nu=None):
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    e_prev = 0.0
    for t in range(n):
        s2 = omega + alpha * e_prev ** 2 + beta * s2 if t else s2
        z = rng.standard_normal() if nu is None else rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
        e_prev = np.sqrt(s2) * z
        r[t] = mu + e_prev
    return r


def test_ar_matches_autoreg():
    y = _ar2()
    mine = AR(2).fit(y)
    ref = AutoReg(y, lags=2, trend="c").fit()
    np.testing.assert_allclose(mine.params_, ref.params, rtol=1e-10)
    assert abs(mine.sigma2_ - ref.sigma2) < 1e-12
    np.testing.assert_allclose(mine.forecast_path(5), ref.forecast(5), rtol=1e-10)
    pr = ref.get_prediction(start=len(y), end=len(y) + 4)
    ci = pr.conf_int(alpha=0.05)
    for h in range(1, 6):
        lo, hi = mine.forecast(h).interval(0.95)
        np.testing.assert_allclose([lo[0], hi[0]], ci[h - 1], rtol=1e-8)


def test_ar_sum_variance_monte_carlo():
    y = _ar2(seed=3)
    m = AR(2).fit(y)
    h = 7
    pred = m.forecast(h, aggregate="sum")
    rng = np.random.default_rng(0)
    sims = np.empty(40_000)
    s = np.sqrt(m.sigma2_)
    for i in range(sims.size):
        last = list(y[-2:])
        tot = 0.0
        for _ in range(h):
            v = m.const_ + m.phi_[0] * last[-1] + m.phi_[1] * last[-2] + s * rng.standard_normal()
            tot += v
            last.append(v)
        sims[i] = tot
    assert abs(sims.mean() - pred.mean[0]) < 0.05
    assert abs(sims.std() - pred.std[0]) / pred.std[0] < 0.02


def test_psi_weights_ar1_and_order_selection():
    np.testing.assert_allclose(psi_weights(np.array([0.6]), 5), 0.6 ** np.arange(5))
    assert select_ar_order(_ar2(n=3000, seed=5), max_p=6) == 2


@pytest.mark.parametrize("dist", ["normal", "t"])
def test_garch_matches_arch(dist):
    r = _garch(nu=6 if dist == "t" else None, seed=4)
    mine = GARCH11(dist=dist).fit(r)
    ref = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal" if dist == "normal" else "t",
                     rescale=False).fit(disp="off")
    keys = ["mu", "omega", "alpha[1]", "beta[1]"] + (["nu"] if dist == "t" else [])
    mine_vals = [mine.mu_, mine.omega_, mine.alpha_, mine.beta_] + ([mine.nu_] if dist == "t" else [])
    assert abs(mine.loglik_ - ref.loglikelihood) < 1e-3
    for k, v in zip(keys, mine_vals):
        assert abs(v - ref.params[k]) <= 2e-3 * max(1.0, abs(ref.params[k])), (k, v, ref.params[k])
    # conditional variances and multi-step forecasts with the same parameters
    np.testing.assert_allclose(mine.sigma2_, ref.conditional_volatility ** 2, rtol=5e-3)
    fc = ref.forecast(horizon=10, reindex=False).variance.values[0]
    np.testing.assert_allclose(mine.variance_path(10), fc, rtol=5e-3)


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
def test_garch_is_scale_equivariant_and_matches_arch_on_decimal_returns(scale):
    """Regression: on decimal returns (omega ~ 1e-6) the optimiser used to stay at its starting values."""
    r = _garch(seed=12, nu=6) * scale
    mine = GARCH11(dist="t").fit(r)
    ref = arch_model(r / scale, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
    assert abs(mine.alpha_ - ref.params["alpha[1]"]) < 3e-3
    assert abs(mine.beta_ - ref.params["beta[1]"]) < 3e-3
    assert abs(mine.omega_ / scale ** 2 - ref.params["omega"]) < 3e-3 * max(1.0, ref.params["omega"])
    assert abs(mine.loglik_ - (ref.loglikelihood - r.size * np.log(scale))) < 1e-2


def test_garch_parameter_recovery_and_simulation():
    r = _garch(n=8000, omega=0.02, alpha=0.1, beta=0.85, mu=0.0, seed=7)
    m = GARCH11().fit(r)
    assert abs(m.alpha_ - 0.1) < 0.025 and abs(m.beta_ - 0.85) < 0.04
    paths = m.simulate(20, n_paths=20000, rng=0, innovations="normal")
    np.testing.assert_allclose(np.mean(paths ** 2, axis=0), m.variance_path(20) + m.mu_ ** 2, rtol=0.05)


def test_ewma_recursion():
    r = np.array([0.01, -0.02, 0.015, 0.0])
    s2 = ewma_variance(r, lam=0.9, init_window=2)
    s0 = np.mean(r[:2] ** 2)
    exp1 = 0.9 * s0 + 0.1 * r[0] ** 2
    assert abs(s2[0] - exp1) < 1e-15
    assert abs(s2[1] - (0.9 * exp1 + 0.1 * r[1] ** 2)) < 1e-15
