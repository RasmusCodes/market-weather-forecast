r"""Covariance functions (kernels) for Gaussian processes, written from scratch.

A kernel k(x, x') says how strongly the function values f(x) and f(x') move
together. Stacking k over a set of inputs gives the covariance matrix K of a
multivariate normal; a valid kernel must make every such K symmetric positive
semi-definite.

Conventions (chosen to match scikit-learn so every value and gradient can be
checked against it in tests/test_kernels.py):

* stationary kernels have unit variance, k(x, x) = 1; an amplitude is a
  separate ConstantKernel multiplied in: ``ConstantKernel(2.0) * RBF(0.5)``;
* hyperparameters are optimised on the log scale; ``kernel.theta`` is the
  vector of log-values of all non-fixed hyperparameters and
  ``kernel(X, eval_gradient=True)`` returns dK/d(theta) analytically;
* ``k1 + k2`` and ``k1 * k2`` build composite kernels (sums and products of
  valid kernels are valid kernels).

Scaled distance used throughout: with length scales l (one per input dimension
for ARD, "automatic relevance determination", or one shared value),

    D_i = (x_i - x'_i) / l_i,     d^2 = sum_i D_i^2.

Formulas (unit variance):

    RBF                 k = exp(-d^2 / 2)
    Matern nu=1/2       k = exp(-d)                         (Ornstein-Uhlenbeck)
    Matern nu=3/2       k = (1 + sqrt3 d) exp(-sqrt3 d)
    Matern nu=5/2       k = (1 + sqrt5 d + 5 d^2/3) exp(-sqrt5 d)
    Matern general      k = 2^{1-nu}/Gamma(nu) (sqrt(2 nu) d)^nu K_nu(sqrt(2 nu) d)
    RationalQuadratic   k = (1 + d^2 / (2 alpha))^{-alpha}
    ExpSineSquared      k = exp(-2 sin^2(pi r / p) / l^2)     (periodic, r = |x - x'|)
    DotProduct          k = sigma_0^2 + x . x'                  (linear, non-stationary)
    Constant            k = c
    White               k = s * 1[x == x']                      (only on K(X, X))

Derivations of every gradient are in docs/math/03_kernels.md.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import gamma as gamma_fn
from scipy.special import kv

__all__ = [
    "Hyperparameter", "Kernel", "ConstantKernel", "WhiteKernel", "RBF", "Matern",
    "RationalQuadratic", "ExpSineSquared", "DotProduct", "Sum", "Product",
    "kernel_from_dict", "make_kernel",
]


def _as2d(X: Any) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return X


@dataclass
class Hyperparameter:
    name: str
    value: np.ndarray          # 1-d array of positive values
    bounds: np.ndarray         # (len(value), 2) positive bounds
    fixed: bool = False

    @property
    def n_elements(self) -> int:
        return int(self.value.size)


def _bounds_array(bounds: Any, n: int) -> tuple[np.ndarray, bool]:
    if isinstance(bounds, str):
        if bounds != "fixed":
            raise ValueError("bounds must be a (low, high) pair or 'fixed'")
        return np.tile([1e-5, 1e5], (n, 1)).astype(float), True
    b = np.asarray(bounds, dtype=float)
    if b.ndim == 1:
        b = np.tile(b, (n, 1))
    if b.shape != (n, 2):
        raise ValueError(f"bounds shape {b.shape} does not match {n} values")
    return b, False


class Kernel:
    """Base class. Leaf kernels implement _hyperparameter_specs/_call/_diag."""

    # ----- hyperparameter plumbing -------------------------------------------------
    def get_hyperparameters(self) -> list[Hyperparameter]:
        raise NotImplementedError

    def _assign(self, name: str, value: np.ndarray) -> None:
        raise NotImplementedError

    @property
    def theta(self) -> np.ndarray:
        hs = [np.log(h.value) for h in self.get_hyperparameters() if not h.fixed]
        return np.concatenate(hs) if hs else np.empty(0)

    @theta.setter
    def theta(self, theta: np.ndarray) -> None:
        theta = np.asarray(theta, dtype=float).ravel()
        rest = self._consume_theta(theta)
        if rest.size:
            raise ValueError("theta has more entries than free hyperparameters")

    def _consume_theta(self, theta: np.ndarray) -> np.ndarray:
        i = 0
        for h in self.get_hyperparameters():
            if h.fixed:
                continue
            k = h.n_elements
            if theta.size < i + k:
                raise ValueError("theta has fewer entries than free hyperparameters")
            self._assign(h.name, np.exp(theta[i:i + k]))
            i += k
        return theta[i:]

    @property
    def bounds(self) -> np.ndarray:
        bs = [np.log(h.bounds) for h in self.get_hyperparameters() if not h.fixed]
        return np.vstack(bs) if bs else np.empty((0, 2))

    @property
    def n_dims(self) -> int:
        return int(self.theta.size)

    @property
    def theta_names(self) -> list[str]:
        out = []
        for h in self.get_hyperparameters():
            if h.fixed:
                continue
            if h.n_elements == 1:
                out.append(h.name)
            else:
                out.extend(f"{h.name}[{j}]" for j in range(h.n_elements))
        return out

    def clone_with_theta(self, theta: np.ndarray) -> "Kernel":
        k = copy.deepcopy(self)
        k.theta = theta
        return k

    # ----- algebra -----------------------------------------------------------------
    def __add__(self, other: Any) -> "Kernel":
        if not isinstance(other, Kernel):
            other = ConstantKernel(float(other))
        return Sum(self, other)

    def __radd__(self, other: Any) -> "Kernel":
        if not isinstance(other, Kernel):
            other = ConstantKernel(float(other))
        return Sum(other, self)

    def __mul__(self, other: Any) -> "Kernel":
        if not isinstance(other, Kernel):
            other = ConstantKernel(float(other))
        return Product(self, other)

    def __rmul__(self, other: Any) -> "Kernel":
        if not isinstance(other, Kernel):
            other = ConstantKernel(float(other))
        return Product(other, self)

    # ----- evaluation ----------------------------------------------------------------
    def __call__(self, X, Y=None, eval_gradient: bool = False):
        raise NotImplementedError

    def diag(self, X) -> np.ndarray:
        raise NotImplementedError

    def grad_contract(self, X, W: np.ndarray) -> np.ndarray:
        """sum_ij W_ij dK_ij/dtheta_k for every free hyperparameter k, i.e. einsum('ij,ijk->k', W, G).

        The GP likelihood gradient only ever needs this contraction, so kernels can
        compute it without materialising the (n, n, n_theta) gradient array.
        The default falls back to the full gradient.
        """
        _, G = self(X, eval_gradient=True)
        return np.einsum("ij,ijk->k", W, G)

    @property
    def is_stationary(self) -> bool:
        return True

    def contains_white(self) -> bool:
        return False

    # ----- serialisation (used by the browser engine and result files) ----------------
    def to_dict(self) -> dict:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.describe()

    def describe(self) -> str:
        raise NotImplementedError


class _Leaf(Kernel):
    _names: tuple[str, ...] = ()

    def __init__(self) -> None:
        self._bounds: dict[str, np.ndarray] = {}
        self._fixed: dict[str, bool] = {}

    def _register(self, name: str, value: Any, bounds: Any) -> None:
        v = np.atleast_1d(np.asarray(value, dtype=float)).copy()
        if np.any(v <= 0):
            raise ValueError(f"{name} must be positive")
        b, fixed = _bounds_array(bounds, v.size)
        setattr(self, "_" + name, v)
        self._bounds[name] = b
        self._fixed[name] = fixed

    def get_hyperparameters(self) -> list[Hyperparameter]:
        return [Hyperparameter(n, getattr(self, "_" + n), self._bounds[n], self._fixed[n]) for n in self._names]

    def _assign(self, name: str, value: np.ndarray) -> None:
        setattr(self, "_" + name, np.asarray(value, dtype=float).copy())

    def _value(self, name: str) -> np.ndarray:
        return getattr(self, "_" + name)

    def _free(self, name: str) -> bool:
        return not self._fixed[name]

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"type": type(self).__name__}
        for n in self._names:
            v = self._value(n)
            d[n] = v.tolist() if v.size > 1 else float(v[0])
            d[n + "_bounds"] = "fixed" if self._fixed[n] else self._bounds[n][0].tolist()
        return d

    def _fmt(self, n: str) -> str:
        v = self._value(n)
        return ("[" + ", ".join(f"{x:.3g}" for x in v) + "]") if v.size > 1 else f"{v[0]:.3g}"


# =================================================================================
# Leaf kernels
# =================================================================================
class ConstantKernel(_Leaf):
    """k(x, x') = c. Multiplying by it sets a kernel's variance (amplitude^2)."""
    _names = ("constant_value",)

    def __init__(self, constant_value: float = 1.0, constant_value_bounds: Any = (1e-5, 1e5)):
        super().__init__()
        self._register("constant_value", constant_value, constant_value_bounds)

    @property
    def constant_value(self) -> float:
        return float(self._constant_value[0])

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = _as2d(X)
        Yn = X if Y is None else _as2d(Y)
        c = self.constant_value
        K = np.full((X.shape[0], Yn.shape[0]), c)
        if not eval_gradient:
            return K
        if Y is not None:
            raise ValueError("gradient only available when Y is None")
        G = K[:, :, None].copy() if self._free("constant_value") else np.empty((X.shape[0], X.shape[0], 0))
        return K, G

    def diag(self, X) -> np.ndarray:
        return np.full(_as2d(X).shape[0], self.constant_value)

    def describe(self) -> str:
        return f"{math.sqrt(self.constant_value):.3g}**2"


class WhiteKernel(_Leaf):
    """k(x, x') = s on the diagonal of K(X, X) only: independent noise."""
    _names = ("noise_level",)

    def __init__(self, noise_level: float = 1.0, noise_level_bounds: Any = (1e-5, 1e5)):
        super().__init__()
        self._register("noise_level", noise_level, noise_level_bounds)

    @property
    def noise_level(self) -> float:
        return float(self._noise_level[0])

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = _as2d(X)
        n = X.shape[0]
        if Y is not None:
            if eval_gradient:
                raise ValueError("gradient only available when Y is None")
            return np.zeros((n, _as2d(Y).shape[0]))
        K = self.noise_level * np.eye(n)
        if not eval_gradient:
            return K
        G = K[:, :, None].copy() if self._free("noise_level") else np.empty((n, n, 0))
        return K, G

    def diag(self, X) -> np.ndarray:
        return np.full(_as2d(X).shape[0], self.noise_level)

    def contains_white(self) -> bool:
        return True

    def describe(self) -> str:
        return f"WhiteKernel(noise_level={self._fmt('noise_level')})"


class _Stationary(_Leaf):
    """Shared distance code for kernels that depend on (x - x') / l only."""

    def _ls(self, n_features: int) -> np.ndarray:
        l = self._length_scale
        if l.size not in (1, n_features):
            raise ValueError(f"length_scale has {l.size} entries for {n_features} input dimensions")
        return l if l.size > 1 else l[0] * np.ones(1)

    @property
    def anisotropic(self) -> bool:
        return self._length_scale.size > 1

    def _scaled_sqdist(self, X: np.ndarray, Y: np.ndarray | None) -> np.ndarray:
        l = self._ls(X.shape[1])
        if Y is None:
            return squareform(pdist(X / l, metric="sqeuclidean"))
        return cdist(X / l, Y / l, metric="sqeuclidean")

    def _per_dim_sq(self, X: np.ndarray) -> np.ndarray:
        """D_i^2 for every pair, shape (n, n, d) - used by ARD gradients."""
        l = self._ls(X.shape[1])
        return (X[:, None, :] - X[None, :, :]) ** 2 / (l ** 2)

    def _contract_radial(self, X: np.ndarray, M: np.ndarray, d2: np.ndarray) -> np.ndarray:
        """Contract dK/dlog(l) = R(d) * D_k^2 with W, given M = W * R(d) (elementwise).

        Isotropic: sum_ij M_ij d2_ij.  ARD: sum_ij M_ij (x_ik - x_jk)^2 / l_k^2
          = 2 [ (x_k^2)^T (M 1) - x_k^T M x_k ] / l_k^2   (M symmetric) - no (n, n, d) array needed.
        """
        if not self.anisotropic:
            return np.array([float(np.sum(M * d2))])
        l = self._ls(X.shape[1])
        row = M.sum(axis=1)
        quad = np.einsum("ik,ik->k", X, M @ X)
        return 2.0 * ((X ** 2).T @ row - quad) / l ** 2

    def diag(self, X) -> np.ndarray:
        return np.ones(_as2d(X).shape[0])


class RBF(_Stationary):
    """Squared-exponential kernel k = exp(-d^2/2): infinitely smooth functions."""
    _names = ("length_scale",)

    def __init__(self, length_scale: Any = 1.0, length_scale_bounds: Any = (1e-5, 1e5)):
        super().__init__()
        self._register("length_scale", length_scale, length_scale_bounds)

    @property
    def length_scale(self):
        v = self._length_scale
        return v.copy() if v.size > 1 else float(v[0])

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = _as2d(X)
        d2 = self._scaled_sqdist(X, None if Y is None else _as2d(Y))
        K = np.exp(-0.5 * d2)
        if not eval_gradient:
            return K
        if Y is not None:
            raise ValueError("gradient only available when Y is None")
        n = X.shape[0]
        if not self._free("length_scale"):
            return K, np.empty((n, n, 0))
        if not self.anisotropic:
            return K, (K * d2)[:, :, None]
        return K, self._per_dim_sq(X) * K[:, :, None]

    def grad_contract(self, X, W):
        X = _as2d(X)
        if not self._free("length_scale"):
            return np.empty(0)
        d2 = self._scaled_sqdist(X, None)
        return self._contract_radial(X, W * np.exp(-0.5 * d2), d2)

    def describe(self) -> str:
        return f"RBF(length_scale={self._fmt('length_scale')})"


class Matern(_Stationary):
    """Matern kernel: nu controls smoothness (1/2 rough OU path ... inf = RBF)."""
    _names = ("length_scale",)

    def __init__(self, length_scale: Any = 1.0, length_scale_bounds: Any = (1e-5, 1e5), nu: float = 1.5):
        super().__init__()
        self._register("length_scale", length_scale, length_scale_bounds)
        self.nu = float(nu)

    @property
    def length_scale(self):
        v = self._length_scale
        return v.copy() if v.size > 1 else float(v[0])

    def _k_of_d(self, d: np.ndarray) -> np.ndarray:
        nu = self.nu
        if nu == 0.5:
            return np.exp(-d)
        if nu == 1.5:
            t = math.sqrt(3.0) * d
            return (1.0 + t) * np.exp(-t)
        if nu == 2.5:
            t = math.sqrt(5.0) * d
            return (1.0 + t + t ** 2 / 3.0) * np.exp(-t)
        if math.isinf(nu):
            return np.exp(-0.5 * d ** 2)
        t = math.sqrt(2.0 * nu) * d
        t = np.where(t == 0.0, np.finfo(float).eps, t)
        with np.errstate(invalid="ignore", over="ignore"):
            K = (2.0 ** (1.0 - nu) / gamma_fn(nu)) * t ** nu * kv(nu, t)
        bad = ~np.isfinite(K)
        if np.any(bad):  # K_nu(t) overflows for large nu and tiny t, where k -> 1
            K[bad] = np.where(t[bad] < 1.0 + nu, 1.0, 0.0)
        return np.where(d == 0.0, 1.0, K)

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = _as2d(X)
        d2 = self._scaled_sqdist(X, None if Y is None else _as2d(Y))
        d = np.sqrt(np.maximum(d2, 0.0))
        K = self._k_of_d(d)
        if not eval_gradient:
            return K
        if Y is not None:
            raise ValueError("gradient only available when Y is None")
        n = X.shape[0]
        if not self._free("length_scale"):
            return K, np.empty((n, n, 0))
        nu = self.nu
        if nu in (0.5, 1.5, 2.5) or math.isinf(nu):
            # D_i^2 for ARD, d^2 for isotropic (sum over i of D_i^2)
            Dsq = self._per_dim_sq(X) if self.anisotropic else d2[:, :, None]
            if nu == 0.5:
                with np.errstate(invalid="ignore", divide="ignore"):
                    G = K[:, :, None] * Dsq / d[:, :, None]
                G[~np.isfinite(G)] = 0.0
            elif nu == 1.5:
                G = 3.0 * Dsq * np.exp(-math.sqrt(3.0) * d)[:, :, None]
            elif nu == 2.5:
                t = math.sqrt(5.0) * d
                G = (5.0 / 3.0) * Dsq * ((1.0 + t) * np.exp(-t))[:, :, None]
            else:
                G = Dsq * K[:, :, None]
            return K, G
        # general nu: exact derivative from the Bessel identity d/dt[t^nu K_nu(t)] = -t^nu K_{nu-1}(t).
        # With t = sqrt(2 nu) d and dd/dlog(l_i) = -D_i^2/d:
        #   dk/dlog(l_i) = c sqrt(2 nu) t^nu K_{nu-1}(t) D_i^2 / d,   c = 2^{1-nu}/Gamma(nu).
        # (scikit-learn approximates this one with a forward finite difference.)
        c = 2.0 ** (1.0 - nu) / gamma_fn(nu)
        t = math.sqrt(2.0 * nu) * d
        with np.errstate(invalid="ignore", divide="ignore"):
            core = c * math.sqrt(2.0 * nu) * t ** nu * kv(nu - 1.0, t) / d
        core[~np.isfinite(core)] = 0.0
        core[d == 0.0] = 0.0
        Dsq = self._per_dim_sq(X) if self.anisotropic else d2[:, :, None]
        return K, Dsq * core[:, :, None]

    def _radial_factor(self, d: np.ndarray) -> np.ndarray:
        """R(d) such that dk/dlog(l_i) = R(d) * D_i^2 (see the gradient derivations above)."""
        nu = self.nu
        if nu == 0.5:
            with np.errstate(invalid="ignore", divide="ignore"):
                R = np.exp(-d) / d
            R[~np.isfinite(R)] = 0.0
            return R
        if nu == 1.5:
            return 3.0 * np.exp(-math.sqrt(3.0) * d)
        if nu == 2.5:
            t = math.sqrt(5.0) * d
            return (5.0 / 3.0) * (1.0 + t) * np.exp(-t)
        if math.isinf(nu):
            return np.exp(-0.5 * d ** 2)
        c = 2.0 ** (1.0 - nu) / gamma_fn(nu)
        t = math.sqrt(2.0 * nu) * d
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            R = c * math.sqrt(2.0 * nu) * t ** nu * kv(nu - 1.0, t) / d
        R[~np.isfinite(R)] = 0.0
        R[d == 0.0] = 0.0
        return R

    def grad_contract(self, X, W):
        X = _as2d(X)
        if not self._free("length_scale"):
            return np.empty(0)
        d2 = self._scaled_sqdist(X, None)
        d = np.sqrt(np.maximum(d2, 0.0))
        return self._contract_radial(X, W * self._radial_factor(d), d2)

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["nu"] = self.nu
        return d

    def describe(self) -> str:
        return f"Matern(length_scale={self._fmt('length_scale')}, nu={self.nu:g})"


class RationalQuadratic(_Stationary):
    """Scale mixture of RBFs: k = (1 + d^2/(2 alpha))^-alpha (isotropic only).

    Hyperparameter order is (alpha, length_scale), as in scikit-learn.
    """
    _names = ("alpha", "length_scale")

    def __init__(self, length_scale: float = 1.0, alpha: float = 1.0,
                 length_scale_bounds: Any = (1e-5, 1e5), alpha_bounds: Any = (1e-5, 1e5)):
        super().__init__()
        if np.size(length_scale) != 1:
            raise ValueError("RationalQuadratic supports an isotropic length scale only")
        self._register("alpha", alpha, alpha_bounds)
        self._register("length_scale", length_scale, length_scale_bounds)

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = _as2d(X)
        d2 = self._scaled_sqdist(X, None if Y is None else _as2d(Y))
        a = float(self._alpha[0])
        base = 1.0 + d2 / (2.0 * a)
        K = base ** (-a)
        if not eval_gradient:
            return K
        if Y is not None:
            raise ValueError("gradient only available when Y is None")
        grads = []
        if self._free("alpha"):
            grads.append(K * (-a * np.log(base) + d2 / (2.0 * base)))
        if self._free("length_scale"):
            grads.append(d2 * K / base)
        n = X.shape[0]
        return K, (np.stack(grads, axis=2) if grads else np.empty((n, n, 0)))

    def describe(self) -> str:
        return f"RationalQuadratic(length_scale={self._fmt('length_scale')}, alpha={self._fmt('alpha')})"


class ExpSineSquared(_Stationary):
    """Periodic kernel k = exp(-2 sin^2(pi r / p) / l^2)."""
    _names = ("length_scale", "periodicity")

    def __init__(self, length_scale: float = 1.0, periodicity: float = 1.0,
                 length_scale_bounds: Any = (1e-5, 1e5), periodicity_bounds: Any = (1e-5, 1e5)):
        super().__init__()
        self._register("length_scale", length_scale, length_scale_bounds)
        self._register("periodicity", periodicity, periodicity_bounds)

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = _as2d(X)
        r = squareform(pdist(X, metric="euclidean")) if Y is None else cdist(X, _as2d(Y), metric="euclidean")
        l = float(self._length_scale[0])
        p = float(self._periodicity[0])
        arg = np.pi * r / p
        s = np.sin(arg)
        K = np.exp(-2.0 * (s / l) ** 2)
        if not eval_gradient:
            return K
        if Y is not None:
            raise ValueError("gradient only available when Y is None")
        grads = []
        if self._free("length_scale"):
            grads.append(4.0 / l ** 2 * s ** 2 * K)
        if self._free("periodicity"):
            grads.append(4.0 * arg / l ** 2 * np.cos(arg) * s * K)
        n = X.shape[0]
        return K, (np.stack(grads, axis=2) if grads else np.empty((n, n, 0)))

    def describe(self) -> str:
        return f"ExpSineSquared(length_scale={self._fmt('length_scale')}, periodicity={self._fmt('periodicity')})"


class DotProduct(_Leaf):
    """Linear kernel k = sigma_0^2 + x . x'. A GP with this kernel is Bayesian linear regression."""
    _names = ("sigma_0",)

    def __init__(self, sigma_0: float = 1.0, sigma_0_bounds: Any = (1e-5, 1e5)):
        super().__init__()
        self._register("sigma_0", sigma_0, sigma_0_bounds)

    @property
    def is_stationary(self) -> bool:
        return False

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = _as2d(X)
        s2 = float(self._sigma_0[0]) ** 2
        K = (X @ X.T if Y is None else X @ _as2d(Y).T) + s2
        if not eval_gradient:
            return K
        if Y is not None:
            raise ValueError("gradient only available when Y is None")
        n = X.shape[0]
        G = np.full((n, n, 1), 2.0 * s2) if self._free("sigma_0") else np.empty((n, n, 0))
        return K, G

    def diag(self, X) -> np.ndarray:
        X = _as2d(X)
        return np.einsum("ij,ij->i", X, X) + float(self._sigma_0[0]) ** 2

    def describe(self) -> str:
        return f"DotProduct(sigma_0={self._fmt('sigma_0')})"


# =================================================================================
# Composite kernels
# =================================================================================
class _Binary(Kernel):
    op = "?"

    def __init__(self, k1: Kernel, k2: Kernel):
        self.k1 = k1
        self.k2 = k2

    def get_hyperparameters(self) -> list[Hyperparameter]:
        return self.k1.get_hyperparameters() + self.k2.get_hyperparameters()

    def _consume_theta(self, theta: np.ndarray) -> np.ndarray:
        return self.k2._consume_theta(self.k1._consume_theta(theta))

    @property
    def theta_names(self) -> list[str]:
        return ([f"k1.{n}" for n in self.k1.theta_names] + [f"k2.{n}" for n in self.k2.theta_names])

    @property
    def is_stationary(self) -> bool:
        return self.k1.is_stationary and self.k2.is_stationary

    def contains_white(self) -> bool:
        return self.k1.contains_white() or self.k2.contains_white()

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, "k1": self.k1.to_dict(), "k2": self.k2.to_dict()}


class Sum(_Binary):
    """k = k1 + k2: e.g. a slow trend plus fast wiggles."""
    op = "+"

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        if not eval_gradient:
            return self.k1(X, Y) + self.k2(X, Y)
        K1, G1 = self.k1(X, Y, eval_gradient=True)
        K2, G2 = self.k2(X, Y, eval_gradient=True)
        return K1 + K2, np.concatenate([G1, G2], axis=2)

    def grad_contract(self, X, W):
        return np.concatenate([self.k1.grad_contract(X, W), self.k2.grad_contract(X, W)])

    def diag(self, X) -> np.ndarray:
        return self.k1.diag(X) + self.k2.diag(X)

    def describe(self) -> str:
        return f"{self.k1.describe()} + {self.k2.describe()}"


class Product(_Binary):
    """k = k1 * k2 (elementwise): e.g. amplitude * shape, or a decaying periodicity."""
    op = "*"

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        if not eval_gradient:
            return self.k1(X, Y) * self.k2(X, Y)
        K1, G1 = self.k1(X, Y, eval_gradient=True)
        K2, G2 = self.k2(X, Y, eval_gradient=True)
        return K1 * K2, np.concatenate([G1 * K2[:, :, None], G2 * K1[:, :, None]], axis=2)

    def grad_contract(self, X, W):
        # d(K1*K2)/dtheta1 = G1 * K2, so sum W*(G1*K2) = k1.grad_contract(X, W*K2); likewise for k2
        K1 = self.k1(X)
        K2 = self.k2(X)
        return np.concatenate([self.k1.grad_contract(X, W * K2), self.k2.grad_contract(X, W * K1)])

    def diag(self, X) -> np.ndarray:
        return self.k1.diag(X) * self.k2.diag(X)

    def describe(self) -> str:
        a = self.k1.describe()
        b = self.k2.describe()
        if isinstance(self.k1, Sum):
            a = f"({a})"
        if isinstance(self.k2, Sum):
            b = f"({b})"
        return f"{a} * {b}"


# =================================================================================
# Construction helpers
# =================================================================================
_LEAVES = {c.__name__: c for c in (ConstantKernel, WhiteKernel, RBF, Matern, RationalQuadratic, ExpSineSquared, DotProduct)}


def kernel_from_dict(d: dict) -> Kernel:
    """Inverse of Kernel.to_dict()."""
    t = d["type"]
    if t == "Sum":
        return Sum(kernel_from_dict(d["k1"]), kernel_from_dict(d["k2"]))
    if t == "Product":
        return Product(kernel_from_dict(d["k1"]), kernel_from_dict(d["k2"]))
    cls = _LEAVES[t]
    kwargs: dict[str, Any] = {}
    for n in cls._names:
        kwargs[n] = d[n]
        kwargs[n + "_bounds"] = d.get(n + "_bounds", (1e-5, 1e5))
    if t == "Matern":
        kwargs["nu"] = d.get("nu", 1.5)
    return cls(**kwargs)


def make_kernel(name: str, n_features: int = 1, ard: bool = True, length_scale: float = 1.0,
                amplitude: float = 1.0, ls_bounds=(1e-2, 1e3), amp_bounds=(1e-4, 1e2)) -> Kernel:
    """Named kernel families used by the research scripts and the terminal.

    'rbf', 'matern12', 'matern32', 'matern52', 'rq', 'linear', 'rbf+linear',
    'matern32+rbf' (short + long memory), 'periodic' (1-d time only).
    """
    ls = np.full(n_features, length_scale) if (ard and n_features > 1) else length_scale
    amp = ConstantKernel(amplitude, amp_bounds)
    name = name.lower()
    if name == "rbf":
        return amp * RBF(ls, ls_bounds)
    if name in ("matern12", "ou", "exponential"):
        return amp * Matern(ls, ls_bounds, nu=0.5)
    if name == "matern32":
        return amp * Matern(ls, ls_bounds, nu=1.5)
    if name == "matern52":
        return amp * Matern(ls, ls_bounds, nu=2.5)
    if name == "rq":
        return amp * RationalQuadratic(length_scale, 1.0, ls_bounds, (1e-2, 1e3))
    if name == "linear":
        return ConstantKernel(amplitude, amp_bounds) * DotProduct(1.0, (1e-3, 1e3))
    if name == "rbf+linear":
        return amp * RBF(ls, ls_bounds) + ConstantKernel(0.1, amp_bounds) * DotProduct(1.0, (1e-3, 1e3))
    if name == "matern32+rbf":
        return (amp * Matern(ls, ls_bounds, nu=1.5)
                + ConstantKernel(0.5 * amplitude, amp_bounds) * RBF(np.asarray(ls) * 10.0, (ls_bounds[0], ls_bounds[1] * 10)))
    if name == "periodic":
        return amp * ExpSineSquared(length_scale, 1.0, ls_bounds, (1e-2, 1e2))
    raise ValueError(f"unknown kernel family {name!r}")
