"""Numerically careful dense linear algebra for Gaussian models.

Everything a Gaussian process or a Bayesian regression needs reduces to three
operations on a symmetric positive-definite matrix K:

* factorise it, K = L L^T (Cholesky), instead of ever forming K^{-1};
* solve K x = b with two triangular solves, L z = b then L^T x = z;
* compute log|K| = 2 * sum(log diag L).

A covariance matrix that is positive definite on paper can be numerically
singular (two almost identical inputs give two almost identical rows). The
standard remedy is a small "jitter" added to the diagonal; `stable_cholesky`
adds the smallest jitter that works and reports it, so callers can see when
the problem was ill-conditioned.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg as sla


class NotPositiveDefinite(np.linalg.LinAlgError):
    """Raised when no jitter up to the limit makes the matrix factorisable."""


def symmetrize(K: np.ndarray) -> np.ndarray:
    """Return (K + K^T)/2; removes the round-off asymmetry of computed kernels."""
    return 0.5 * (K + K.T)


def stable_cholesky(K: np.ndarray, jitter: float = 0.0, max_tries: int = 8,
                    base: float = 1e-10) -> tuple[np.ndarray, float]:
    """Lower Cholesky factor of K with an automatic diagonal jitter.

    Tries K + jitter*I first; on failure multiplies the jitter by 10 (starting
    from `base` times the mean diagonal) up to `max_tries` times.

    Returns (L, jitter_used).
    """
    K = np.asarray(K, dtype=float)
    n = K.shape[0]
    scale = float(np.mean(np.diag(K))) if n else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    add = float(jitter)
    for attempt in range(max_tries + 1):
        try:
            L = np.linalg.cholesky(K + add * np.eye(n)) if add else np.linalg.cholesky(K)
            return L, add
        except np.linalg.LinAlgError:
            add = (base * scale) if add == 0.0 else add * 10.0
    raise NotPositiveDefinite(f"matrix not positive definite even with jitter {add:.3g}")


def chol_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve (L L^T) x = b given the lower Cholesky factor L."""
    z = sla.solve_triangular(L, b, lower=True, check_finite=False)
    return sla.solve_triangular(L.T, z, lower=False, check_finite=False)


def tri_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve L z = b for lower-triangular L (one triangular solve)."""
    return sla.solve_triangular(L, b, lower=True, check_finite=False)


def logdet_from_chol(L: np.ndarray) -> float:
    """log|L L^T| = 2 sum log L_ii."""
    return 2.0 * float(np.sum(np.log(np.diag(L))))


def chol_inverse(L: np.ndarray) -> np.ndarray:
    """(L L^T)^{-1} from the Cholesky factor (LAPACK potri); only for likelihood gradients."""
    inv, info = sla.lapack.dpotri(L, lower=1)
    if info != 0:
        n = L.shape[0]
        Linv = sla.solve_triangular(L, np.eye(n), lower=True, check_finite=False)
        return Linv.T @ Linv
    inv = np.tril(inv)
    return inv + np.tril(inv, -1).T


def condition_number(K: np.ndarray) -> float:
    """2-norm condition number via the symmetric eigenvalues (for diagnostics)."""
    w = np.linalg.eigvalsh(symmetrize(K))
    w = np.clip(w, 1e-300, None)
    return float(w[-1] / w[0])
