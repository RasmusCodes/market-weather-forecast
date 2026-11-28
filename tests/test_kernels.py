"""Kernel values, gradients and diagonals against scikit-learn and finite differences."""
from __future__ import annotations

import numpy as np
import pytest

from mwf import kernels as K
from mwf.kernels import kernel_from_dict, make_kernel

from ._sk import to_sklearn

RNG = np.random.default_rng(7)
X3 = RNG.normal(size=(23, 3))
X1 = np.sort(RNG.uniform(0, 5, size=(19, 1)), axis=0)


def _cases():
    return [
        ("rbf-iso", K.RBF(0.7), X3),
        ("rbf-ard", K.RBF([0.5, 1.3, 2.0]), X3),
        ("m12-iso", K.Matern(0.9, nu=0.5), X3),
        ("m12-ard", K.Matern([0.6, 1.0, 1.7], nu=0.5), X3),
        ("m32-iso", K.Matern(1.1, nu=1.5), X3),
        ("m32-ard", K.Matern([0.6, 1.0, 1.7], nu=1.5), X3),
        ("m52-iso", K.Matern(0.8, nu=2.5), X3),
        ("m52-ard", K.Matern([0.6, 1.0, 1.7], nu=2.5), X3),
        ("m-general", K.Matern(1.2, nu=0.8), X1),
        ("rq", K.RationalQuadratic(0.9, 2.3), X3),
        ("periodic", K.ExpSineSquared(1.4, 2.2), X1),
        ("dot", K.DotProduct(0.6), X3),
        ("const", K.ConstantKernel(2.5), X3),
        ("white", K.WhiteKernel(0.3), X3),
        ("amp*rbf+white", K.ConstantKernel(1.7) * K.RBF([0.5, 1.3, 2.0]) + K.WhiteKernel(0.2), X3),
        ("m32+rbf", K.ConstantKernel(0.8) * K.Matern(0.4, nu=1.5) + K.ConstantKernel(0.3) * K.RBF(3.0), X1),
        ("periodic*rbf", K.ConstantKernel(1.2) * K.ExpSineSquared(1.0, 1.5) * K.RBF(4.0), X1),
        ("rbf+linear", K.ConstantKernel(1.0) * K.RBF(1.0) + K.ConstantKernel(0.1) * K.DotProduct(1.0), X3),
    ]


@pytest.mark.parametrize("name,kern,X", _cases(), ids=[c[0] for c in _cases()])
def test_matches_sklearn(name, kern, X):
    skk = to_sklearn(kern)
    np.testing.assert_allclose(kern.theta, skk.theta, rtol=0, atol=1e-12)
    np.testing.assert_allclose(kern.bounds, skk.bounds, rtol=0, atol=1e-12)
    Km, Gm = kern(X, eval_gradient=True)
    Ks, Gs = skk(X, eval_gradient=True)
    np.testing.assert_allclose(Km, Ks, rtol=1e-10, atol=1e-12)
    # scikit-learn differentiates the general-nu Matern by a forward finite difference (error ~1e-5);
    # ours is the exact Bessel derivative, checked against a central difference below.
    tol = 5e-5 if (isinstance(kern, K.Matern) and kern.nu == 0.8) else 1e-9
    np.testing.assert_allclose(Gm, Gs, rtol=tol, atol=tol)
    np.testing.assert_allclose(kern.diag(X), skk.diag(X), rtol=1e-12, atol=1e-12)
    Y = X[:5] + 0.1
    np.testing.assert_allclose(kern(X, Y), skk(X, Y), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name,kern,X", _cases(), ids=[c[0] for c in _cases()])
def test_gradient_finite_difference(name, kern, X):
    if kern.n_dims == 0:
        return
    _, G = kern(X, eval_gradient=True)
    th = kern.theta
    eps = 1e-6
    for j in range(th.size):
        tp, tm = th.copy(), th.copy()
        tp[j] += eps
        tm[j] -= eps
        fd = (kern.clone_with_theta(tp)(X) - kern.clone_with_theta(tm)(X)) / (2 * eps)
        np.testing.assert_allclose(G[:, :, j], fd, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("name,kern,X", _cases(), ids=[c[0] for c in _cases()])
def test_gradient_contraction_identity(name, kern, X):
    """The fast likelihood path (no n x n x p array) equals einsum over the full gradient."""
    W = RNG.normal(size=(X.shape[0], X.shape[0]))
    W = W + W.T
    _, G = kern(X, eval_gradient=True)
    np.testing.assert_allclose(kern.grad_contract(X, W), np.einsum("ij,ijk->k", W, G), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("name,kern,X", _cases(), ids=[c[0] for c in _cases()])
def test_positive_semidefinite_and_roundtrip(name, kern, X):
    Km = kern(X)
    np.testing.assert_allclose(Km, Km.T, atol=1e-12)
    assert np.linalg.eigvalsh(0.5 * (Km + Km.T)).min() > -1e-9 * max(1.0, np.abs(Km).max())
    k2 = kernel_from_dict(kern.to_dict())
    np.testing.assert_allclose(k2(X), Km, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(k2.theta, kern.theta)


def test_theta_setter_and_fixed():
    k = K.ConstantKernel(2.0, "fixed") * K.RBF([1.0, 2.0])
    assert k.n_dims == 2
    k.theta = np.log([3.0, 4.0])
    assert np.allclose(k.k2.length_scale, [3.0, 4.0])
    assert k.k1.constant_value == 2.0
    with pytest.raises(ValueError):
        k.theta = np.zeros(3)


def test_matern_limits():
    # nu = 1/2 is the exponential (OU) kernel; large nu approaches the RBF
    x = np.linspace(0, 3, 30)[:, None]
    np.testing.assert_allclose(K.Matern(0.7, nu=0.5)(x), np.exp(-np.abs(x - x.T) / 0.7), atol=1e-14)
    np.testing.assert_allclose(K.Matern(0.7, nu=60.0)(x), K.RBF(0.7)(x), atol=5e-3)


def test_make_kernel_families():
    for name in ["rbf", "matern12", "matern32", "matern52", "rq", "linear", "rbf+linear", "matern32+rbf"]:
        k = make_kernel(name, n_features=3)
        Km = k(X3)
        assert Km.shape == (23, 23)
    k = make_kernel("periodic", n_features=1)
    assert k(X1).shape == (19, 19)
