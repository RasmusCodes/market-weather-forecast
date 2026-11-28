r"""Heteroscedastic GP: a second GP for the log noise level.

A standard GP assumes one noise variance s2 for every observation, so its
predictive band for y has (almost) the same width everywhere: it knows where
it lacks DATA (epistemic uncertainty) but not where the world is NOISIER
(aleatoric uncertainty). For returns, nearly all uncertainty is aleatoric and
changes with the volatility regime - a homoscedastic GP cannot express that.

"Most likely heteroscedastic GP" (Kersting, Plagemann, Pfaff & Burgard 2007):

  1. fit a standard GP G1 to (X, y);
  2. estimate the noise at each training point from the residual,
         z_i = log( (y_i - m_i)^2 + v_i ) + 1.2704,
     where m_i, v_i are G1's latent mean and variance. The constant corrects
     the bias of a log squared Gaussian: E[log(chi2_1)] = psi(1/2) + log 2 = -1.2704;
  3. fit a GP G2 to (X, z): a smooth model of log noise variance;
  4. refit G3 to (X, y) with per-point noise exp(G2 mean) and re-optimised
     signal hyperparameters; set G1 = G3 and repeat (2-4) a few times.

Prediction at x*: latent mean/variance from G3, plus noise exp(m2(x*) + v2(x*)/2)
(the lognormal mean of the noise variance).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .distributions import NormalPred
from .gp import GaussianProcessRegressor
from .kernels import Kernel, make_kernel

LOG_CHI2_BIAS = 1.2703628454614782   # -(psi(1/2) + log 2)


class HeteroscedasticGP:
    def __init__(self, kernel: Kernel, noise_kernel: Kernel | None = None, n_iter: int = 3,
                 n_restarts: int = 0, random_state: int | None = None, min_log_noise: float = -30.0):
        self.kernel = kernel
        self.noise_kernel = noise_kernel
        self.n_iter = int(n_iter)
        self.n_restarts = int(n_restarts)
        self.random_state = random_state
        self.min_log_noise = float(min_log_noise)

    def fit(self, X, y) -> "HeteroscedasticGP":
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        y = np.asarray(y, float).ravel()
        nk = self.noise_kernel if self.noise_kernel is not None else make_kernel("rbf", X.shape[1], length_scale=2.0)
        g1 = GaussianProcessRegressor(copy.deepcopy(self.kernel), noise_variance=0.5, n_restarts=self.n_restarts,
                                      random_state=self.random_state).fit(X, y)
        self.history_ = [{"iter": 0, "lml": g1.log_marginal_likelihood_value_}]
        g2 = g3 = None
        for it in range(1, self.n_iter + 1):
            m, v = g1.predict(X, return_std=True)
            z = np.log((y - m) ** 2 + v ** 2) + LOG_CHI2_BIAS
            z = np.maximum(z, self.min_log_noise)
            g2 = GaussianProcessRegressor(copy.deepcopy(nk), noise_variance=1.0, random_state=self.random_state).fit(X, z)
            noise = np.exp(g2.predict(X))
            g3 = GaussianProcessRegressor(copy.deepcopy(g1.kernel), fixed_noise=noise, n_restarts=0,
                                          random_state=self.random_state).fit(X, y)
            self.history_.append({"iter": it, "lml": g3.log_marginal_likelihood_value_,
                                  "mean_log_noise": float(np.mean(np.log(noise)))})
            g1 = g3
        self.mean_gp_, self.noise_gp_ = g3, g2
        return self

    def condition(self, X, y) -> "HeteroscedasticGP":
        """Re-condition on new data with all hyperparameters (and the noise model) held fixed."""
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        noise = np.exp(self.noise_gp_.predict(X))
        g = GaussianProcessRegressor(copy.deepcopy(self.mean_gp_.kernel), fixed_noise=noise, n_restarts=0)
        self.mean_gp_ = g.fit(X, np.asarray(y, float).ravel(), optimize=False)
        return self

    def noise_variance(self, X) -> np.ndarray:
        m, s = self.noise_gp_.predict(X, return_std=True)
        return np.exp(m + 0.5 * s ** 2)

    def predict(self, X, return_std: bool = False, include_noise: bool = True):
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        if not return_std:
            return self.mean_gp_.predict(X)
        noise = self.noise_variance(X) if include_noise else None
        return self.mean_gp_.predict(X, return_std=True, include_noise=include_noise, noise_at_X=noise)

    def predictive(self, X) -> NormalPred:
        m, s = self.predict(X, return_std=True)
        return NormalPred(m, s)

    def decompose(self, X) -> dict[str, np.ndarray]:
        """Split predictive variance into epistemic (latent f) and aleatoric (noise) parts."""
        m, s_f = self.mean_gp_.predict(X, return_std=True, include_noise=False)
        nv = self.noise_variance(X)
        return {"mean": m, "epistemic_var": s_f ** 2, "aleatoric_var": nv, "total_std": np.sqrt(s_f ** 2 + nv)}
