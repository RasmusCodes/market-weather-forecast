r"""Gaussian process regression from scratch (Rasmussen & Williams 2006, ch. 2 and 5).

Model:  y_i = f(x_i) + eps_i,   f ~ GP(0, k_theta),   eps_i ~ N(0, s2_i).

With K = k(X, X) + diag(s2) (training covariance), K* = k(X*, X) and
K** = k(X*, X*), conditioning the joint Gaussian of (y, f*) on y gives

    mean(f*) = K* K^{-1} y
    cov(f*)  = K** - K* K^{-1} K*^T.

Computed with a Cholesky factor K = L L^T, never with an explicit inverse:

    alpha = L^T \ (L \ y),        mean = K* alpha
    v     = L \ K*^T,             var  = diag(K**) - sum(v^2, axis=0).

Hyperparameters theta (kernel) and the noise variance are chosen by maximising
the log marginal likelihood (type-II maximum likelihood):

    log p(y | X, theta) = -1/2 y^T alpha  -  sum_i log L_ii  -  n/2 log(2 pi)
                          (data fit)        (complexity)        (constant)

    d/d theta_j = 1/2 tr( (alpha alpha^T - K^{-1}) dK/dtheta_j ).

Conventions follow scikit-learn's GaussianProcessRegressor (normalize_y
standardises y; a tiny `jitter` is always added to the diagonal) so that
tests/test_gp.py can compare means, variances, log marginal likelihoods,
gradients and optimised hyperparameters against it. Unlike scikit-learn the
observation noise is a separate hyperparameter rather than a WhiteKernel, so
"latent f" and "observed y" predictive bands are explicit.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .kernels import Kernel, _as2d
from .linalg import NotPositiveDefinite, chol_inverse, chol_solve, logdet_from_chol, stable_cholesky, tri_solve

LOG2PI = math.log(2.0 * math.pi)


@dataclass
class OptimizationTrace:
    """Record of one hyperparameter optimisation (kept for diagnostics and plots)."""
    starts: list[np.ndarray] = field(default_factory=list)
    ends: list[np.ndarray] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    n_evals: list[int] = field(default_factory=list)
    converged: list[bool] = field(default_factory=list)


class GaussianProcessRegressor:
    """Exact GP regression with type-II maximum likelihood hyperparameters.

    Parameters
    ----------
    kernel : Kernel
        Signal covariance (see mwf.kernels).
    noise_variance : float
        Initial (or fixed) observation-noise variance, on the normalised scale
        when normalize_y=True.
    learn_noise : bool
        Optimise log(noise_variance) together with the kernel hyperparameters.
    fixed_noise : array, optional
        Per-observation noise variances in ORIGINAL units (heteroscedastic GP);
        overrides noise_variance/learn_noise.
    normalize_y : bool
        Standardise y before fitting (mean 0, std 1) and undo it in predictions.
    jitter : float
        Constant added to the diagonal (numerical safety), like scikit-learn's alpha.
    n_restarts : int
        Extra optimiser starts drawn log-uniformly inside the bounds.
    """

    def __init__(self, kernel: Kernel, noise_variance: float = 1e-2, noise_bounds: tuple[float, float] = (1e-6, 10.0),
                 learn_noise: bool = True, fixed_noise: np.ndarray | None = None, normalize_y: bool = True,
                 jitter: float = 1e-10, n_restarts: int = 0, random_state: int | None = None, max_iter: int = 200):
        self.kernel = copy.deepcopy(kernel)
        self.noise_variance = float(noise_variance)
        self.noise_bounds = (float(noise_bounds[0]), float(noise_bounds[1]))
        self.learn_noise = bool(learn_noise) and fixed_noise is None
        self.fixed_noise = None if fixed_noise is None else np.asarray(fixed_noise, dtype=float).ravel()
        self.normalize_y = bool(normalize_y)
        self.jitter = float(jitter)
        self.n_restarts = int(n_restarts)
        self.random_state = random_state
        self.max_iter = int(max_iter)
        self.fitted_ = False

    # ------------------------------------------------------------------------------
    # parameter vector phi = [kernel.theta, log noise_variance (if learned)]
    # ------------------------------------------------------------------------------
    @property
    def phi(self) -> np.ndarray:
        t = self.kernel.theta
        return np.append(t, math.log(self.noise_variance)) if self.learn_noise else t

    @property
    def phi_bounds(self) -> np.ndarray:
        b = self.kernel.bounds
        if self.learn_noise:
            b = np.vstack([b, np.log(np.asarray(self.noise_bounds))[None, :]]) if b.size else np.log(np.asarray(self.noise_bounds))[None, :]
        return b

    @property
    def phi_names(self) -> list[str]:
        return self.kernel.theta_names + (["noise_variance"] if self.learn_noise else [])

    def _set_phi(self, phi: np.ndarray) -> None:
        phi = np.asarray(phi, dtype=float)
        k = self.kernel.n_dims
        self.kernel.theta = phi[:k]
        if self.learn_noise:
            self.noise_variance = float(math.exp(phi[k]))

    def _noise_diag(self, n: int) -> np.ndarray:
        if self.fixed_noise is not None:
            if self.fixed_noise.size != n:
                raise ValueError("fixed_noise must have one entry per training point")
            return self.fixed_noise / (self._y_std ** 2)
        return np.full(n, self.noise_variance)

    # ------------------------------------------------------------------------------
    def _prepare(self, X: Any, y: Any) -> None:
        X = _as2d(X)
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different numbers of rows")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must be finite")
        self.X_train_ = X
        self.y_train_ = y
        if self.normalize_y:
            self._y_mean = float(np.mean(y))
            s = float(np.std(y))
            self._y_std = s if s > 0 else 1.0
        else:
            self._y_mean, self._y_std = 0.0, 1.0
        self._y_norm = (y - self._y_mean) / self._y_std

    def log_marginal_likelihood(self, phi: np.ndarray | None = None, eval_gradient: bool = False,
                                return_parts: bool = False):
        """Log marginal likelihood of the (normalised) training targets at phi.

        Returns lml, or (lml, grad) if eval_gradient, or a dict of the three parts
        if return_parts (data_fit, complexity, constant).
        """
        if not hasattr(self, "X_train_"):
            raise RuntimeError("call fit() (optimize=False is fine) before evaluating the likelihood")
        if phi is not None:
            saved = (copy.deepcopy(self.kernel), self.noise_variance)
            self._set_phi(phi)
        try:
            X, y = self.X_train_, self._y_norm
            n = y.size
            K = self.kernel(X)
            noise = self._noise_diag(n)
            K = K + np.diag(noise + self.jitter)
            try:
                L, _ = stable_cholesky(K, max_tries=0)
            except NotPositiveDefinite:
                return (-np.inf, np.zeros(len(self.phi))) if eval_gradient else -np.inf
            alpha = chol_solve(L, y)
            data_fit = -0.5 * float(y @ alpha)
            complexity = -0.5 * logdet_from_chol(L)
            const = -0.5 * n * LOG2PI
            lml = data_fit + complexity + const
            if return_parts:
                return {"data_fit": data_fit, "complexity": complexity, "constant": const, "lml": lml}
            if not eval_gradient:
                return lml
            # d lml / d theta_k = 1/2 sum_ij W_ij dK_ij/dtheta_k  with  W = alpha alpha^T - K^{-1}
            W = np.outer(alpha, alpha) - chol_inverse(L)
            grad = 0.5 * self.kernel.grad_contract(X, W)
            if self.learn_noise:
                grad = np.append(grad, 0.5 * np.trace(W) * self.noise_variance)
            return lml, grad
        finally:
            if phi is not None:
                self.kernel, self.noise_variance = saved

    # ------------------------------------------------------------------------------
    def fit(self, X: Any, y: Any, optimize: bool = True) -> "GaussianProcessRegressor":
        self._prepare(X, y)
        self.trace_ = OptimizationTrace()
        if optimize and len(self.phi):
            self._optimize()
        self._finalize()
        return self

    def _optimize(self) -> None:
        bounds = self.phi_bounds

        def obj(p):
            v, g = self.log_marginal_likelihood(p, eval_gradient=True)
            if not np.isfinite(v):
                return 1e25, np.zeros_like(p)
            return -v, -g

        rng = np.random.default_rng(self.random_state)
        starts = [self.phi.copy()]
        for _ in range(self.n_restarts):
            starts.append(rng.uniform(bounds[:, 0], bounds[:, 1]))
        best = (np.inf, None)
        for s in starts:
            s = np.clip(s, bounds[:, 0], bounds[:, 1])
            res = minimize(obj, s, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": self.max_iter})
            self.trace_.starts.append(s)
            self.trace_.ends.append(res.x)
            self.trace_.values.append(-float(res.fun))
            self.trace_.n_evals.append(int(res.nfev))
            self.trace_.converged.append(bool(res.success))
            if res.fun < best[0]:
                best = (float(res.fun), res.x)
        if best[1] is not None:
            self._set_phi(best[1])

    def _finalize(self) -> None:
        X, y = self.X_train_, self._y_norm
        n = y.size
        K = self.kernel(X) + np.diag(self._noise_diag(n) + self.jitter)
        self.L_, self.jitter_used_ = stable_cholesky(K)
        self.alpha_ = chol_solve(self.L_, y)
        self.log_marginal_likelihood_value_ = (-0.5 * float(y @ self.alpha_) - 0.5 * logdet_from_chol(self.L_)
                                               - 0.5 * n * LOG2PI)
        self.fitted_ = True

    # ------------------------------------------------------------------------------
    def predict(self, X: Any, return_std: bool = False, return_cov: bool = False,
                include_noise: bool = False, noise_at_X: np.ndarray | None = None):
        """Posterior predictive at X.

        include_noise=False gives the latent function f*; True adds the
        observation noise (the distribution of a new y*). For a heteroscedastic
        model pass noise_at_X (original units) with include_noise=True.
        """
        X = _as2d(X)
        m = X.shape[0]
        if not self.fitted_:
            mean = np.zeros(m)
            if return_cov:
                return mean, self.kernel(X)
            if return_std:
                return mean, np.sqrt(np.maximum(self.kernel.diag(X), 0.0))
            return mean
        Ks = self.kernel(X, self.X_train_)
        mean_n = Ks @ self.alpha_
        mean = mean_n * self._y_std + self._y_mean
        if not (return_std or return_cov):
            return mean
        v = tri_solve(self.L_, Ks.T)
        s2 = self._y_std ** 2
        if include_noise:
            if noise_at_X is not None:
                noise = np.asarray(noise_at_X, dtype=float).ravel() / s2
            elif self.fixed_noise is not None:
                raise ValueError("heteroscedastic model: pass noise_at_X to include noise")
            else:
                noise = np.full(m, self.noise_variance)
        else:
            noise = np.zeros(m)
        if return_cov:
            cov = self.kernel(X) - v.T @ v + np.diag(noise)
            return mean, cov * s2
        var = self.kernel.diag(X) - np.einsum("ij,ij->j", v, v)
        var = np.maximum(var, 0.0) + noise
        return mean, np.sqrt(var * s2)

    def sample_y(self, X: Any, n_samples: int = 1, rng: np.random.Generator | int | None = None,
                 include_noise: bool = False) -> np.ndarray:
        """Draw functions from the prior (unfitted) or posterior (fitted); shape (len(X), n_samples)."""
        rng = np.random.default_rng(rng)
        mean, cov = self.predict(X, return_cov=True, include_noise=include_noise)
        L, _ = stable_cholesky(0.5 * (cov + cov.T), base=1e-10)
        z = rng.standard_normal((len(mean), n_samples))
        return mean[:, None] + L @ z

    # ------------------------------------------------------------------------------
    @property
    def noise_variance_original(self) -> float:
        """Noise variance in the units of y (undoes normalize_y)."""
        return self.noise_variance * (self._y_std ** 2 if hasattr(self, "_y_std") else 1.0)

    def log_marginal_likelihood_original(self) -> float:
        """LML of the raw y: the normalised value minus n*log(std(y))."""
        return float(self.log_marginal_likelihood_value_ - self.y_train_.size * math.log(self._y_std))

    def explain(self, X_star: Any) -> dict[str, Any]:
        """Every intermediate quantity of a prediction, for teaching plots."""
        if not self.fitted_:
            raise RuntimeError("fit first")
        X_star = _as2d(X_star)
        K_signal = self.kernel(self.X_train_)
        Ks = self.kernel(X_star, self.X_train_)
        v = tri_solve(self.L_, Ks.T)
        mean, std_f = self.predict(X_star, return_std=True)
        _, std_y = self.predict(X_star, return_std=True, include_noise=self.fixed_noise is None)
        parts = self.log_marginal_likelihood(return_parts=True)
        return {
            "K_signal": K_signal, "L": self.L_, "alpha": self.alpha_, "K_star": Ks, "v": v,
            "mean": mean, "std_f": std_f, "std_y": std_y, "lml_parts": parts,
            "y_mean": self._y_mean, "y_std": self._y_std, "noise_variance": self.noise_variance,
            "jitter_used": self.jitter_used_,
        }

    def summary(self) -> dict[str, Any]:
        """JSON-friendly description of the fitted model."""
        return {
            "kernel": self.kernel.to_dict(),
            "kernel_str": self.kernel.describe(),
            "noise_variance": self.noise_variance,
            "noise_variance_original": self.noise_variance_original if self.fitted_ else None,
            "lml": float(self.log_marginal_likelihood_value_) if self.fitted_ else None,
            "n_train": int(self.y_train_.size) if hasattr(self, "y_train_") else 0,
            "y_mean": getattr(self, "_y_mean", 0.0), "y_std": getattr(self, "_y_std", 1.0),
            "phi_names": self.phi_names, "phi": self.phi.tolist(),
        }
