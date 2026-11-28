r"""Ordinary least squares from scratch, with honest uncertainty.

Model: y = X beta + e,  E[e] = 0,  Var(e) = s^2 I.

Estimator via the thin QR decomposition X = Q R (Q has orthonormal columns,
R is upper triangular):

    beta_hat = R^{-1} Q^T y            (never forms X^T X, which squares the condition number)
    s^2      = ||y - X beta_hat||^2 / (n - p)
    Var(beta_hat) = s^2 (X^T X)^{-1} = s^2 R^{-1} R^{-T}

Prediction at a new row x0 (Gaussian errors):

    mean interval:        x0 beta_hat +/- t_{n-p} * s * sqrt(x0 (X^T X)^{-1} x0^T)
    observation interval: x0 beta_hat +/- t_{n-p} * s * sqrt(1 + x0 (X^T X)^{-1} x0^T)

The second is the frequentist forecast interval; under the reference prior it
coincides exactly with the Bayesian posterior predictive (see mwf.bayes).

For time series with autocorrelated or heteroscedastic errors the classical
Var(beta_hat) is wrong; `hac_cov` gives the Newey-West estimator

    Var_HAC = (X^T X)^{-1} [ sum_{l=-L}^{L} w_l sum_t x_t e_t e_{t-l} x_{t-l}^T ] (X^T X)^{-1},
    w_l = 1 - |l| / (L + 1)  (Bartlett weights, positive semi-definite by construction).
"""
from __future__ import annotations

import numpy as np
from scipy import linalg as sla
from scipy import stats


def add_constant(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.column_stack([np.ones(X.shape[0]), X])


class OLS:
    """Least squares by QR with classical and HAC standard errors and t prediction intervals."""

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept

    def _design(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return add_constant(X) if self.fit_intercept else X

    def fit(self, X, y) -> "OLS":
        Z = self._design(X)
        y = np.asarray(y, dtype=float).ravel()
        n, p = Z.shape
        if n <= p:
            raise ValueError("need more observations than parameters")
        Q, R = np.linalg.qr(Z, mode="reduced")
        dR = np.abs(np.diag(R))
        if dR.min() <= 1e-10 * dR.max():
            raise ValueError("rank-deficient design: a column is (nearly) a linear combination of the others")
        self.params_ = sla.solve_triangular(R, Q.T @ y, lower=False)
        self.Rinv_ = sla.solve_triangular(R, np.eye(p), lower=False)
        self.xtx_inv_ = self.Rinv_ @ self.Rinv_.T
        self.fitted_ = Z @ self.params_
        self.resid_ = y - self.fitted_
        self.n_, self.p_ = n, p
        self.df_resid_ = n - p
        self.ssr_ = float(self.resid_ @ self.resid_)
        self.sigma2_ = self.ssr_ / self.df_resid_
        self.cov_ = self.sigma2_ * self.xtx_inv_
        self.bse_ = np.sqrt(np.diag(self.cov_))
        tss = float(np.sum((y - y.mean()) ** 2)) if self.fit_intercept else float(y @ y)
        self.r2_ = 1.0 - self.ssr_ / tss if tss > 0 else np.nan
        self._Z = Z
        return self

    @property
    def tvalues_(self) -> np.ndarray:
        return self.params_ / self.bse_

    def predict(self, X, return_std: bool = False, kind: str = "obs"):
        """Point forecast; with return_std the standard error of the mean ('mean') or of a new observation ('obs')."""
        Z = self._design(X)
        mean = Z @ self.params_
        if not return_std:
            return mean
        h = np.einsum("ij,jk,ik->i", Z, self.xtx_inv_, Z)
        var = self.sigma2_ * (h + (1.0 if kind == "obs" else 0.0))
        return mean, np.sqrt(var)

    def predict_interval(self, X, alpha: float = 0.05, kind: str = "obs") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean, se = self.predict(X, return_std=True, kind=kind)
        q = stats.t.ppf(1.0 - alpha / 2.0, self.df_resid_)
        return mean, mean - q * se, mean + q * se

    def hac_cov(self, maxlags: int, use_correction: bool = True) -> np.ndarray:
        """Newey-West covariance of the coefficients (Bartlett kernel)."""
        Z, e = self._Z, self.resid_
        U = Z * e[:, None]                 # scores x_t e_t
        S = U.T @ U
        for lag in range(1, maxlags + 1):
            w = 1.0 - lag / (maxlags + 1.0)
            G = U[lag:].T @ U[:-lag]
            S += w * (G + G.T)
        cov = self.xtx_inv_ @ S @ self.xtx_inv_
        if use_correction:
            cov *= self.n_ / self.df_resid_
        return cov

    def summary(self) -> dict:
        return {"params": self.params_.tolist(), "bse": self.bse_.tolist(), "sigma2": self.sigma2_,
                "r2": self.r2_, "n": self.n_, "p": self.p_}
