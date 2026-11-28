"""OLS against statsmodels; Bayesian regression against scikit-learn, statsmodels and known identities."""
from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.linear_model import BayesianRidge as SkBR

from mwf import kernels as K
from mwf.bayes import BayesianRidge, ConjugateBayesianRegression, GaussianLinearModel
from mwf.gp import GaussianProcessRegressor
from mwf.linear import OLS, add_constant


def _reg(n=120, p=3, seed=1, ar=0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    e = rng.standard_normal(n)
    for t in range(1, n):
        e[t] += ar * e[t - 1]
    y = 0.5 + X @ np.array([1.0, -2.0, 0.3])[:p] + 0.7 * e
    return X, y


def test_ols_matches_statsmodels():
    X, y = _reg()
    mine = OLS().fit(X, y)
    ref = sm.OLS(y, sm.add_constant(X)).fit()
    np.testing.assert_allclose(mine.params_, ref.params, rtol=1e-10)
    np.testing.assert_allclose(mine.bse_, ref.bse, rtol=1e-10)
    assert abs(mine.sigma2_ - ref.scale) < 1e-12
    assert abs(mine.r2_ - ref.rsquared) < 1e-12
    Xn = np.random.default_rng(5).normal(size=(6, 3))
    frame = ref.get_prediction(sm.add_constant(Xn, has_constant="add")).summary_frame(alpha=0.1)
    m, lo, hi = mine.predict_interval(Xn, alpha=0.1, kind="obs")
    np.testing.assert_allclose(lo, frame["obs_ci_lower"], rtol=1e-10)
    np.testing.assert_allclose(hi, frame["obs_ci_upper"], rtol=1e-10)
    m, lo, hi = mine.predict_interval(Xn, alpha=0.1, kind="mean")
    np.testing.assert_allclose(lo, frame["mean_ci_lower"], rtol=1e-10)


@pytest.mark.parametrize("corr", [True, False])
def test_hac_matches_statsmodels(corr):
    X, y = _reg(n=200, ar=0.6, seed=4)
    mine = OLS().fit(X, y)
    ref = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": corr})
    np.testing.assert_allclose(mine.hac_cov(5, use_correction=corr), ref.cov_params(), rtol=1e-9)


def test_bayesian_ridge_matches_sklearn():
    X, y = _reg(n=80, p=3, seed=2)
    mine = BayesianRidge().fit(X, y)
    ref = SkBR().fit(X, y)
    np.testing.assert_allclose(mine.coef_, ref.coef_, rtol=1e-8)
    assert abs(mine.intercept_ - ref.intercept_) < 1e-9
    assert abs(mine.alpha_ - ref.alpha_) / ref.alpha_ < 1e-8
    assert abs(mine.lambda_ - ref.lambda_) / ref.lambda_ < 1e-8
    np.testing.assert_allclose(mine.sigma_, ref.sigma_, rtol=1e-8)
    Xn = np.random.default_rng(3).normal(size=(7, 3))
    m1, s1 = mine.predict(Xn, return_std=True)
    m2, s2 = ref.predict(Xn, return_std=True)
    np.testing.assert_allclose(m1, m2, rtol=1e-9)
    np.testing.assert_allclose(s1, s2, rtol=1e-9)


def test_reference_prior_predictive_equals_ols_interval():
    X, y = _reg(n=40, seed=8)
    bayes = ConjugateBayesianRegression(prior="reference").fit(X, y)
    ref = sm.OLS(y, sm.add_constant(X)).fit()
    Xn = np.random.default_rng(1).normal(size=(5, 3))
    pred = bayes.predictive(Xn)
    lo, hi = pred.interval(0.9)
    frame = ref.get_prediction(sm.add_constant(Xn, has_constant="add")).summary_frame(alpha=0.1)
    np.testing.assert_allclose(lo, frame["obs_ci_lower"], rtol=1e-10)
    np.testing.assert_allclose(hi, frame["obs_ci_upper"], rtol=1e-10)
    assert np.all(pred.df == 40 - 4)


def test_conjugate_ridge_predictive_matches_monte_carlo():
    X, y = _reg(n=30, seed=12)
    b = ConjugateBayesianRegression(prior="ridge", tau2=2.0, a0=2.0, b0=1.0).fit(X, y)
    beta, s2 = b.sample_posterior(200_000, rng=0)
    x0 = np.array([0.3, -1.0, 0.5])
    z = add_constant(x0[None, :])[0]
    draws = beta @ z + np.sqrt(s2) * np.random.default_rng(1).standard_normal(s2.size)
    pred = b.predictive(x0[None, :])
    assert abs(draws.mean() - pred.mean[0]) < 0.01
    assert abs(draws.std() - pred.std[0]) / pred.std[0] < 0.01
    assert np.isfinite(b.log_evidence())


def test_sequential_updates_equal_batch_and_gp_linear_kernel():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 25)
    y = -0.3 + 0.5 * x + 0.2 * rng.standard_normal(25)
    Phi = np.column_stack([np.ones_like(x), x])
    c, s0, noise = 2.0, 0.5, 0.04
    prior_cov = np.diag([c * s0 ** 2, c])
    batch = GaussianLinearModel(np.zeros(2), prior_cov, noise).fit(Phi, y)
    seq = GaussianLinearModel(np.zeros(2), prior_cov, noise)
    for p_, yy in zip(Phi, y):
        seq.update(p_, yy)
    np.testing.assert_allclose(seq.mean_, batch.mean_, atol=1e-10)
    np.testing.assert_allclose(seq.cov_, batch.cov_, atol=1e-10)
    # function-space view: GP with kernel c (s0^2 + x x') and the same noise
    gp = GaussianProcessRegressor(K.ConstantKernel(c, "fixed") * K.DotProduct(s0, "fixed"),
                                  noise_variance=noise, learn_noise=False, normalize_y=False, jitter=0.0)
    gp.fit(x[:, None], y, optimize=False)
    xs = np.linspace(-1.5, 1.5, 9)
    mu, sd = gp.predict(xs[:, None], return_std=True, include_noise=True)
    pred = batch.predict(np.column_stack([np.ones_like(xs), xs]))
    np.testing.assert_allclose(mu, pred.mean, atol=1e-9)
    np.testing.assert_allclose(sd, pred.std, atol=1e-9)
    assert abs(gp.log_marginal_likelihood_value_ - batch.log_evidence(Phi, y)) < 1e-8
