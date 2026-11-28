r"""Bayesian linear regression from scratch: three views of the same model.

1. GaussianLinearModel - known noise variance (Bishop 2006, sec. 3.3).
   Prior w ~ N(m0, S0), likelihood y | w ~ N(Phi w, s2 I):

       S_N^{-1} = S0^{-1} + Phi^T Phi / s2
       m_N      = S_N (S0^{-1} m0 + Phi^T y / s2)
       predictive at phi*:  N(phi*^T m_N,  s2 + phi*^T S_N phi*)
                             (noise)      (parameter uncertainty)

   Updating one observation at a time gives exactly the batch posterior, which
   the teaching plots use to show the posterior over (w0, w1) contracting.
   A GP with a linear kernel is the same model seen in function space.

2. BayesianRidge - evidence (type-II ML) choice of the weight precision lambda
   and noise precision alpha (MacKay 1992; mirrors scikit-learn's BayesianRidge,
   including its vague Gamma hyperpriors and intercept handling):

       gamma  = sum_i alpha e_i / (lambda + alpha e_i)        (effective no. of parameters)
       lambda = (gamma + 2 l1) / (||m_N||^2 + 2 l2)
       alpha  = (n - gamma + 2 a1) / (||y - X m_N||^2 + 2 a2)

3. ConjugateBayesianRegression - unknown noise variance with the conjugate
   Normal-Inverse-Gamma prior  beta | s2 ~ N(m0, s2 V0),  s2 ~ IG(a0, b0):

       V_n = (V0^{-1} + X^T X)^{-1}
       m_n = V_n (V0^{-1} m0 + X^T y)
       a_n = a0 + n/2
       b_n = b0 + (y^T y + m0^T V0^{-1} m0 - m_n^T V_n^{-1} m_n) / 2
       predictive:  Student-t( df = 2 a_n, loc = x*^T m_n, scale^2 = (b_n/a_n)(1 + x*^T V_n x*) )

   Integrating out s2 is what turns the Gaussian into a Student-t: fat tails
   that shrink toward the normal as data accumulate. With the reference prior
   p(beta, s2) ~ 1/s2 the predictive interval equals the OLS prediction
   interval exactly (tested against statsmodels).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import linalg as sla
from scipy.special import gammaln

from .distributions import NormalPred, StudentTPred
from .linear import add_constant


# =================================================================================
class GaussianLinearModel:
    """Known-noise Bayesian linear regression with an arbitrary Gaussian prior."""

    def __init__(self, prior_mean: np.ndarray, prior_cov: np.ndarray, noise_var: float):
        self.m0 = np.asarray(prior_mean, dtype=float).ravel()
        self.S0 = np.asarray(prior_cov, dtype=float)
        self.noise_var = float(noise_var)
        self.mean_ = self.m0.copy()
        self.cov_ = self.S0.copy()

    def fit(self, Phi, y) -> "GaussianLinearModel":
        Phi = np.atleast_2d(np.asarray(Phi, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        P0 = np.linalg.inv(self.S0)
        PN = P0 + Phi.T @ Phi / self.noise_var
        self.cov_ = np.linalg.inv(PN)
        self.cov_ = 0.5 * (self.cov_ + self.cov_.T)
        self.mean_ = self.cov_ @ (P0 @ self.m0 + Phi.T @ y / self.noise_var)
        return self

    def update(self, phi, y) -> "GaussianLinearModel":
        """Sequential (one-observation) Bayes update: yesterday's posterior is today's prior."""
        phi = np.asarray(phi, dtype=float).ravel()
        S = self.cov_
        Sphi = S @ phi
        denom = self.noise_var + phi @ Sphi
        gain = Sphi / denom
        self.mean_ = self.mean_ + gain * (float(y) - phi @ self.mean_)
        self.cov_ = S - np.outer(gain, Sphi)
        self.cov_ = 0.5 * (self.cov_ + self.cov_.T)
        return self

    def predict(self, Phi, include_noise: bool = True) -> NormalPred:
        Phi = np.atleast_2d(np.asarray(Phi, dtype=float))
        mu = Phi @ self.mean_
        var = np.einsum("ij,jk,ik->i", Phi, self.cov_, Phi) + (self.noise_var if include_noise else 0.0)
        return NormalPred(mu, np.sqrt(var))

    def log_evidence(self, Phi, y) -> float:
        """log N(y | Phi m0, s2 I + Phi S0 Phi^T)."""
        Phi = np.atleast_2d(np.asarray(Phi, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        C = self.noise_var * np.eye(len(y)) + Phi @ self.S0 @ Phi.T
        L = np.linalg.cholesky(C)
        r = y - Phi @ self.m0
        z = sla.solve_triangular(L, r, lower=True)
        return float(-0.5 * z @ z - np.sum(np.log(np.diag(L))) - 0.5 * len(y) * math.log(2 * math.pi))


# =================================================================================
class BayesianRidge:
    """Evidence-maximising Bayesian ridge regression (same algorithm as scikit-learn)."""

    def __init__(self, max_iter: int = 300, tol: float = 1e-3, alpha_1: float = 1e-6, alpha_2: float = 1e-6,
                 lambda_1: float = 1e-6, lambda_2: float = 1e-6, fit_intercept: bool = True):
        self.max_iter, self.tol = int(max_iter), float(tol)
        self.alpha_1, self.alpha_2, self.lambda_1, self.lambda_2 = alpha_1, alpha_2, lambda_1, lambda_2
        self.fit_intercept = fit_intercept

    def fit(self, X, y) -> "BayesianRidge":
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        y = np.asarray(y, dtype=float).ravel()
        n, p = X.shape
        if self.fit_intercept:
            self.X_offset_ = X.mean(axis=0)
            self.y_offset_ = float(y.mean())
        else:
            self.X_offset_ = np.zeros(p)
            self.y_offset_ = 0.0
        Xc = X - self.X_offset_
        yc = y - self.y_offset_
        eps = np.finfo(float).eps
        alpha = 1.0 / (np.var(yc) + eps)    # noise precision
        lam = 1.0                            # weight precision
        U, S, Vh_full = np.linalg.svd(Xc, full_matrices=(n < p))
        k = len(S)
        eig = S ** 2
        eig_full = np.zeros(p)
        eig_full[:k] = eig
        Vh = Vh_full[:k]
        XTy = Xc.T @ yc

        def coef_of(alpha, lam):
            if n > p:
                c = Vh.T @ ((Vh @ XTy) / (eig + lam / alpha))
            else:
                c = Xc.T @ (U / (eig + lam / alpha)[None, :]) @ (U.T @ yc)
            return c, float(np.sum((yc - Xc @ c) ** 2))

        coef_old = None
        self.history_ = []
        for it in range(self.max_iter):
            coef, sse = coef_of(alpha, lam)
            gamma = float(np.sum(alpha * eig / (lam + alpha * eig)))
            lam = (gamma + 2 * self.lambda_1) / (float(np.sum(coef ** 2)) + 2 * self.lambda_2)
            alpha = (n - gamma + 2 * self.alpha_1) / (sse + 2 * self.alpha_2)
            self.history_.append({"iter": it, "alpha": alpha, "lambda": lam, "gamma": gamma})
            if it != 0 and np.sum(np.abs(coef_old - coef)) < self.tol:
                break
            coef_old = coef.copy()
        self.n_iter_ = it + 1
        self.alpha_, self.lambda_ = float(alpha), float(lam)
        self.coef_, _ = coef_of(alpha, lam)
        self.sigma_ = Vh_full.T @ (Vh_full / (alpha * eig_full + lam)[:, None])
        self.intercept_ = self.y_offset_ - float(self.X_offset_ @ self.coef_)
        self.gamma_ = float(np.sum(alpha * eig / (lam + alpha * eig)))
        return self

    def predict(self, X, return_std: bool = False):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        mean = X @ self.coef_ + self.intercept_
        if not return_std:
            return mean
        Xc = X - self.X_offset_
        var = np.einsum("ij,jk,ik->i", Xc, self.sigma_, Xc) + 1.0 / self.alpha_
        return mean, np.sqrt(var)

    def predictive(self, X) -> NormalPred:
        m, s = self.predict(X, return_std=True)
        return NormalPred(m, s)


# =================================================================================
class ConjugateBayesianRegression:
    """Normal-Inverse-Gamma conjugate regression with a Student-t predictive.

    prior='reference'  p(beta, s2) ~ 1/s2 (improper; predictive = OLS interval)
    prior='g'          Zellner g-prior: m0 = 0, V0 = g (X^T X)^{-1}, a0 = b0 = small
    prior='ridge'      m0 = 0, V0 = tau2 I (intercept left nearly flat), a0 = b0 = small
    """

    def __init__(self, prior: str = "reference", g: float | None = None, tau2: float = 10.0,
                 a0: float = 1e-3, b0: float = 1e-3, fit_intercept: bool = True):
        self.prior = prior
        self.g = g
        self.tau2 = float(tau2)
        self.a0, self.b0 = float(a0), float(b0)
        self.fit_intercept = fit_intercept

    def _design(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return add_constant(X) if self.fit_intercept else X

    def fit(self, X, y) -> "ConjugateBayesianRegression":
        Z = self._design(X)
        y = np.asarray(y, dtype=float).ravel()
        n, p = Z.shape
        ZtZ = Z.T @ Z
        Zty = Z.T @ y
        if self.prior == "reference":
            if n <= p:
                raise ValueError("reference prior needs n > p")
            Vn = np.linalg.inv(ZtZ)
            mn = Vn @ Zty
            resid = y - Z @ mn
            an = 0.5 * (n - p)
            bn = 0.5 * float(resid @ resid)
            self.V0_inv_, self.m0_ = np.zeros((p, p)), np.zeros(p)
        else:
            if self.prior == "g":
                g = float(self.g if self.g is not None else n)
                V0_inv = ZtZ / g
            elif self.prior == "ridge":
                d = np.full(p, 1.0 / self.tau2)
                if self.fit_intercept:
                    d[0] = 1e-8
                V0_inv = np.diag(d)
            else:
                raise ValueError(self.prior)
            m0 = np.zeros(p)
            Vn = np.linalg.inv(V0_inv + ZtZ)
            mn = Vn @ (V0_inv @ m0 + Zty)
            an = self.a0 + 0.5 * n
            quad = float(y @ y + m0 @ V0_inv @ m0 - mn @ np.linalg.solve(Vn, mn))
            bn = self.b0 + 0.5 * max(quad, 1e-300)
            self.V0_inv_, self.m0_ = V0_inv, m0
        self.Vn_ = 0.5 * (Vn + Vn.T)
        self.mn_ = mn
        self.an_, self.bn_ = float(an), float(bn)
        self.n_, self.p_ = n, p
        return self

    @property
    def sigma2_mean_(self) -> float:
        """Posterior mean of the noise variance, b_n / (a_n - 1)."""
        return self.bn_ / (self.an_ - 1.0) if self.an_ > 1 else np.inf

    def predictive(self, X) -> StudentTPred:
        Z = self._design(X)
        loc = Z @ self.mn_
        h = np.einsum("ij,jk,ik->i", Z, self.Vn_, Z)
        scale = np.sqrt(self.bn_ / self.an_ * (1.0 + h))
        return StudentTPred(loc, scale, 2.0 * self.an_)

    def predict(self, X, return_std: bool = False):
        pred = self.predictive(X)
        return (pred.mean, pred.std) if return_std else pred.mean

    def sample_posterior(self, n_samples: int, rng=None) -> tuple[np.ndarray, np.ndarray]:
        """Draw (beta, s2) pairs: s2 ~ IG(a_n, b_n), beta | s2 ~ N(m_n, s2 V_n)."""
        rng = np.random.default_rng(rng)
        s2 = self.bn_ / rng.gamma(self.an_, 1.0, size=n_samples)
        L = np.linalg.cholesky(self.Vn_)
        z = rng.standard_normal((n_samples, self.p_))
        beta = self.mn_[None, :] + np.sqrt(s2)[:, None] * (z @ L.T)
        return beta, s2

    def log_evidence(self) -> float:
        """log p(y) under a proper NIG prior (undefined for the reference prior)."""
        if self.prior == "reference":
            return float("nan")
        sign0, logdet0inv = np.linalg.slogdet(self.V0_inv_)
        signn, logdetn = np.linalg.slogdet(self.Vn_)
        return float(-0.5 * self.n_ * math.log(2 * math.pi) + 0.5 * (logdetn + logdet0inv)
                     + self.a0 * math.log(self.b0) - self.an_ * math.log(self.bn_)
                     + gammaln(self.an_) - gammaln(self.a0))
