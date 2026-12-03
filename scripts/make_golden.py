"""Golden test vectors: Python GP engine outputs that the browser engine (web/js/gp.js) must reproduce.

Writes web/data/gp_golden.json (and tests/golden/gp_golden.json). Inputs are 1-d (time) like the
forecast explorer. Every case records the kernel as a dict (mwf.kernels.Kernel.to_dict), the log
hyperparameters theta, the noise variance, K(X, X), the log marginal likelihood and its gradient
with respect to [theta, log noise], and predictive mean / latent sd / observation sd at test points.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mwf import kernels as K
from mwf.gp import GaussianProcessRegressor

REPO = Path(__file__).resolve().parents[1]


def case(name, kern, X, y, Xs, noise=0.05, normalize=True):
    gp = GaussianProcessRegressor(kern, noise_variance=noise, normalize_y=normalize, jitter=1e-10)
    gp.fit(X, y, optimize=False)
    lml, grad = gp.log_marginal_likelihood(gp.phi, eval_gradient=True)
    parts = gp.log_marginal_likelihood(return_parts=True)
    mu, sf = gp.predict(Xs, return_std=True)
    _, sy = gp.predict(Xs, return_std=True, include_noise=True)
    return {"name": name, "kernel": kern.to_dict(), "theta": kern.theta.tolist(), "theta_names": kern.theta_names,
            "noise_variance": noise, "normalize_y": normalize, "X": X[:, 0].tolist(), "y": y.tolist(),
            "K": kern(X).tolist(), "lml": lml, "lml_grad": grad.tolist(), "lml_parts": parts,
            "Xs": Xs[:, 0].tolist(), "mean": mu.tolist(), "std_f": sf.tolist(), "std_y": sy.tolist()}


def main() -> None:
    rng = np.random.default_rng(42)
    X = np.sort(rng.uniform(0, 4, 25))[:, None]
    y = np.sin(2 * X[:, 0]) + 0.3 * X[:, 0] + 0.15 * rng.standard_normal(25) + 1.0
    Xs = np.linspace(-0.5, 5.0, 40)[:, None]
    C = K.ConstantKernel
    cases = [
        case("rbf", C(1.3) * K.RBF(0.6), X, y, Xs),
        case("matern12", C(0.9) * K.Matern(0.8, nu=0.5), X, y, Xs),
        case("matern32", C(1.1) * K.Matern(0.7, nu=1.5), X, y, Xs),
        case("matern52", C(1.2) * K.Matern(0.65, nu=2.5), X, y, Xs),
        case("rq", C(1.0) * K.RationalQuadratic(0.7, 1.8), X, y, Xs),
        case("periodic", C(0.8) * K.ExpSineSquared(1.1, 3.1), X, y, Xs),
        case("linear", C(0.5) * K.DotProduct(1.2), X, y, Xs, noise=0.2),
        case("matern32+rbf", C(0.6) * K.Matern(0.3, nu=1.5) + C(0.7) * K.RBF(2.5), X, y, Xs),
        case("periodic*rbf", C(1.0) * K.ExpSineSquared(1.0, 3.0) * K.RBF(4.0), X, y, Xs),
        case("rbf_raw", C(2.0) * K.RBF(0.5), X, y, Xs, noise=0.1, normalize=False),
    ]
    # one optimised fit, so the browser optimiser can be checked against a known optimum
    gp = GaussianProcessRegressor(C(1.0, (1e-3, 1e3)) * K.Matern(1.0, (1e-2, 1e2), nu=1.5), noise_variance=0.1,
                                  noise_bounds=(1e-6, 10.0), normalize_y=True).fit(X, y)
    opt = {"kernel_start": (C(1.0, (1e-3, 1e3)) * K.Matern(1.0, (1e-2, 1e2), nu=1.5)).to_dict(), "noise_start": 0.1,
           "noise_bounds": [1e-6, 10.0], "phi_opt": gp.phi.tolist(), "lml_opt": gp.log_marginal_likelihood_value_}
    out = {"schema": "mwf.gp_golden/1", "cases": cases, "optimised": opt, "X": X[:, 0].tolist(), "y": y.tolist()}
    for p in (REPO / "web" / "data" / "gp_golden.json", REPO / "tests" / "golden" / "gp_golden.json"):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out), encoding="utf-8")
    print("cases", len(cases), "opt lml", round(gp.log_marginal_likelihood_value_, 6))


if __name__ == "__main__":
    main()
