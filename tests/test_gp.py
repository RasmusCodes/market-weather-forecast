"""Gaussian process regression against scikit-learn and against known answers."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor as SkGPR
from sklearn.gaussian_process import kernels as sk

from mwf import kernels as K
from mwf.gp import GaussianProcessRegressor

from ._sk import to_sklearn


def _data(n=40, d=2, seed=3, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, d))
    f = np.sin(2 * X[:, 0]) + (0.5 * X[:, 1] ** 2 if d > 1 else 0.0)
    y = f + noise * rng.standard_normal(n) + 3.0
    return X, y


def _pair(kernel, noise=0.05, normalize=True):
    mine = GaussianProcessRegressor(kernel, noise_variance=noise, normalize_y=normalize, jitter=1e-10)
    skk = to_sklearn(kernel) + sk.WhiteKernel(noise, (1e-6, 10.0))
    ref = SkGPR(skk, alpha=1e-10, normalize_y=normalize, optimizer=None)
    return mine, ref


@pytest.mark.parametrize("kname", ["rbf", "matern52", "matern12", "rq"])
def test_lml_gradient_prediction_match_sklearn(kname):
    X, y = _data()
    kern = K.make_kernel(kname, n_features=2, length_scale=0.8, amplitude=1.3)
    mine, ref = _pair(kern)
    mine.fit(X, y, optimize=False)
    ref.fit(X, y)
    lml_m, g_m = mine.log_marginal_likelihood(mine.phi, eval_gradient=True)
    lml_s, g_s = ref.log_marginal_likelihood(ref.kernel_.theta, eval_gradient=True)
    assert abs(lml_m - lml_s) < 1e-8
    np.testing.assert_allclose(g_m, g_s, rtol=1e-7, atol=1e-8)
    Xs = np.random.default_rng(9).uniform(-2.5, 2.5, size=(15, 2))
    mu_m, sd_m = mine.predict(Xs, return_std=True, include_noise=True)
    mu_s, sd_s = ref.predict(Xs, return_std=True)
    np.testing.assert_allclose(mu_m, mu_s, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(sd_m, sd_s, rtol=1e-7, atol=1e-8)
    _, cov_m = mine.predict(Xs, return_cov=True, include_noise=True)
    _, cov_s = ref.predict(Xs, return_cov=True)
    np.testing.assert_allclose(cov_m, cov_s, rtol=1e-6, atol=1e-8)


def test_optimizer_reaches_same_optimum_as_sklearn():
    X, y = _data(n=50, d=2, seed=11, noise=0.2)
    kern = K.ConstantKernel(1.0, (1e-3, 1e3)) * K.RBF([1.0, 1.0], (1e-2, 1e2))
    mine = GaussianProcessRegressor(kern, noise_variance=0.1, noise_bounds=(1e-6, 10.0), normalize_y=True)
    mine.fit(X, y)
    skk = to_sklearn(kern) + sk.WhiteKernel(0.1, (1e-6, 10.0))
    ref = SkGPR(skk, alpha=1e-10, normalize_y=True, n_restarts_optimizer=0).fit(X, y)
    assert abs(mine.log_marginal_likelihood_value_ - ref.log_marginal_likelihood_value_) < 1e-5
    np.testing.assert_allclose(mine.phi, ref.kernel_.theta, atol=2e-3)


def test_lml_parts_and_original_scale():
    X, y = _data(n=30, d=1)
    gp = GaussianProcessRegressor(K.make_kernel("rbf"), noise_variance=0.05).fit(X, y, optimize=False)
    parts = gp.log_marginal_likelihood(return_parts=True)
    assert abs(parts["data_fit"] + parts["complexity"] + parts["constant"] - parts["lml"]) < 1e-10
    # the LML of raw y equals the LML of an unnormalised GP whose kernel/noise are scaled by std^2
    s2 = gp._y_std ** 2
    k_raw = K.ConstantKernel(s2) * gp.kernel
    raw = GaussianProcessRegressor(k_raw, noise_variance=gp.noise_variance * s2, normalize_y=False, jitter=1e-10 * s2)
    yc = y - y.mean()
    raw.fit(X, yc, optimize=False)
    assert abs(raw.log_marginal_likelihood_value_ - gp.log_marginal_likelihood_original()) < 1e-6


def test_recovers_known_function_with_calibrated_bands():
    rng = np.random.default_rng(0)
    n, sigma = 200, 0.3
    X = rng.uniform(0, 10, size=(n, 1))
    f = lambda x: np.sin(x) + 0.3 * x  # noqa: E731
    y = f(X[:, 0]) + sigma * rng.standard_normal(n)
    gp = GaussianProcessRegressor(K.make_kernel("rbf+linear", 1), noise_variance=0.1, n_restarts=2, random_state=1).fit(X, y)
    Xs = np.linspace(0.5, 9.5, 300)[:, None]
    mu, sd_f = gp.predict(Xs, return_std=True)
    assert np.sqrt(np.mean((mu - f(Xs[:, 0])) ** 2)) < 0.12
    assert abs(np.sqrt(gp.noise_variance_original) - sigma) < 0.06
    # new noisy observations should fall inside the 95% predictive band about 95% of the time
    ynew = f(Xs[:, 0]) + sigma * rng.standard_normal(Xs.shape[0])
    _, sd_y = gp.predict(Xs, return_std=True, include_noise=True)
    cover = np.mean(np.abs(ynew - mu) <= 1.96 * sd_y)
    assert 0.90 <= cover <= 0.99


def test_prior_and_posterior_sampling_shapes_and_interpolation():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 0.0])
    gp = GaussianProcessRegressor(K.RBF(0.5), noise_variance=1e-6, learn_noise=False, normalize_y=False)
    prior = gp.sample_y(np.linspace(0, 2, 11)[:, None], 4, rng=1)
    assert prior.shape == (11, 4)
    gp.fit(X, y, optimize=False)
    post = gp.sample_y(X, 200, rng=2)
    # nearly noise-free observations pin every posterior sample to the data
    np.testing.assert_allclose(post.mean(axis=1), y, atol=0.01)
    assert post.std(axis=1).max() < 0.01


def test_heteroscedastic_fixed_noise_weights_points():
    X = np.array([[0.0], [0.0]])
    y = np.array([0.0, 10.0])
    gp = GaussianProcessRegressor(K.ConstantKernel(100.0, "fixed") * K.RBF(1.0, "fixed"),
                                  fixed_noise=np.array([1e-4, 100.0]), normalize_y=False)
    gp.fit(X, y, optimize=False)
    m = gp.predict(np.array([[0.0]]))
    assert abs(m[0]) < 0.2   # the precise observation dominates


def test_explain_returns_consistent_intermediates():
    X, y = _data(n=20, d=1)
    gp = GaussianProcessRegressor(K.make_kernel("matern32"), noise_variance=0.05).fit(X, y)
    ex = gp.explain(np.linspace(-2, 2, 7)[:, None])
    L = ex["L"]
    Kfull = ex["K_signal"] + np.eye(20) * (gp.noise_variance + gp.jitter + ex["jitter_used"])
    np.testing.assert_allclose(L @ L.T, Kfull, atol=1e-8)
    np.testing.assert_allclose(Kfull @ ex["alpha"], gp._y_norm, atol=1e-8)
