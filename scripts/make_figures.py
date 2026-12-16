"""Figures for docs/ (intermediate calculations on synthetic data with known answers + headline results).

python scripts/make_figures.py [--only math|results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal, stats  # noqa: E402

from mwf import kernels as K  # noqa: E402
from mwf.bayes import GaussianLinearModel  # noqa: E402
from mwf.conformal import ACI, conformal_quantile  # noqa: E402
from mwf.gp import GaussianProcessRegressor  # noqa: E402
from mwf.linear import OLS  # noqa: E402
from mwf.options import rnd_from_smile  # noqa: E402
from mwf.scoring import crps_normal  # noqa: E402
from mwf.timeseries import GARCH11  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "docs" / "figures"
RES = REPO / "results"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "text.parse_math": True})
C1, C2, C3, C4, C5 = "#1f5f8b", "#d1495b", "#2a9d8f", "#e9a03b", "#6d597a"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_kernels():
    x = np.linspace(-3, 3, 241)[:, None]
    ks = [("RBF", K.RBF(0.8)), ("Matern 1/2 (OU)", K.Matern(0.8, nu=0.5)), ("Matern 3/2", K.Matern(0.8, nu=1.5)),
          ("Matern 5/2", K.Matern(0.8, nu=2.5)), ("Rational quadratic a=0.5", K.RationalQuadratic(0.8, 0.5)),
          ("Periodic p=2", K.ExpSineSquared(1.0, 2.0)), ("Linear", K.DotProduct(0.5)), ("Periodic x RBF", K.ExpSineSquared(1.0, 2.0) * K.RBF(2.0))]
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.2))
    rng = np.random.default_rng(3)
    for j, (name, k) in enumerate(ks):
        kv = k(np.zeros((1, 1)), x)[0]
        axes[0, j].plot(x[:, 0], kv, color=C1)
        axes[0, j].set_title(name, fontsize=8)
        Kx = k(x) + 1e-8 * np.eye(len(x))
        L = np.linalg.cholesky(Kx)
        axes[1, j].plot(x[:, 0], L @ rng.standard_normal((len(x), 3)), lw=1)
    axes[0, 0].set_ylabel("k(0, x)")
    axes[1, 0].set_ylabel("prior samples")
    fig.suptitle("Kernels: covariance with x = 0 (top) and functions drawn from the GP prior (bottom)")
    save(fig, "kernels_prior_samples.png")


def _toy(n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0, 10, n))[:, None]
    y = np.sin(X[:, 0]) + 0.3 * X[:, 0] + 0.25 * rng.standard_normal(n)
    return X, y


def fig_conditioning():
    X, y = _toy(30)
    xs = np.linspace(-1, 12, 300)[:, None]
    kern = K.ConstantKernel(2.0) * K.RBF(1.2)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, n in zip(axes, (0, 2, 6, 30)):
        gp = GaussianProcessRegressor(kern, noise_variance=0.0625, learn_noise=False, normalize_y=False)
        if n:
            gp.fit(X[:n], y[:n], optimize=False)
        mu, sd = gp.predict(xs, return_std=True)
        samp = gp.sample_y(xs, 3, rng=1)
        ax.fill_between(xs[:, 0], mu - 1.645 * sd, mu + 1.645 * sd, color=C1, alpha=0.18, label="90% band for f")
        ax.plot(xs[:, 0], samp, color=C1, lw=0.6, alpha=0.7)
        ax.plot(xs[:, 0], mu, color=C1, lw=1.8)
        ax.plot(xs[:, 0], np.sin(xs[:, 0]) + 0.3 * xs[:, 0], color="k", ls=":", lw=1, label="true f")
        if n:
            ax.scatter(X[:n, 0], y[:n], color=C2, s=14, zorder=3)
        ax.set_title(f"{n} observations")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Conditioning a GP: the posterior band collapses near data and stays wide where data are missing")
    save(fig, "gp_conditioning.png")


def fig_mechanics():
    X, y = _toy(12, seed=4)
    gp = GaussianProcessRegressor(K.ConstantKernel(1.5) * K.Matern(1.0, nu=1.5), noise_variance=0.1, normalize_y=False).fit(X, y)
    xs = np.linspace(-0.5, 10.5, 300)[:, None]
    ex = gp.explain(xs)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    im = axes[0].imshow(ex["K_signal"], cmap="viridis")
    axes[0].set_title("K = k(X, X)")
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    im = axes[1].imshow(np.where(np.tril(np.ones_like(ex["L"])) > 0, ex["L"], np.nan), cmap="magma")
    axes[1].set_title("Cholesky factor L (K + s2 I = L L^T)")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].bar(range(len(ex["alpha"])), ex["alpha"], color=C3)
    axes[2].set_title("weights alpha = (K + s2 I)^-1 y")
    comps = ex["K_star"] * ex["alpha"][None, :]
    for i in range(comps.shape[1]):
        axes[3].plot(xs[:, 0], comps[:, i], lw=0.8, alpha=0.6)
    axes[3].plot(xs[:, 0], ex["mean"], color="k", lw=2, label="mean = sum of alpha_i k(x, x_i)")
    axes[3].scatter(X[:, 0], y, color=C2, s=14, zorder=3)
    axes[3].legend(fontsize=7)
    axes[3].set_title("posterior mean as a weighted sum of kernels")
    save(fig, "gp_mechanics.png")


def fig_lml():
    X, y = _toy(40, seed=7)
    gp = GaussianProcessRegressor(K.ConstantKernel(1.0, "fixed") * K.RBF(1.0), noise_variance=0.1, normalize_y=True)
    gp.fit(X, y, optimize=False)
    ls = np.linspace(np.log(0.1), np.log(20), 70)
    ns = np.linspace(np.log(1e-3), np.log(2.0), 70)
    Z = np.empty((len(ns), len(ls)))
    fit = np.empty_like(Z)
    comp = np.empty_like(Z)
    for i, a in enumerate(ns):
        for j, b in enumerate(ls):
            gp._set_phi(np.array([b, a]))
            parts = gp.log_marginal_likelihood(return_parts=True)
            Z[i, j], fit[i, j], comp[i, j] = parts["lml"], parts["data_fit"], parts["complexity"]
    # restarts drawn inside the plotted window so every optimiser path is visible
    gp2 = GaussianProcessRegressor(K.ConstantKernel(1.0, "fixed") * K.RBF(0.3, (0.1, 20.0)), noise_variance=1.0,
                                   noise_bounds=(1e-3, 2.0), normalize_y=True, n_restarts=3, random_state=2).fit(X, y)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, M, title in zip(axes, (fit, comp, Z), ("data fit  -y'K^-1 y / 2", "complexity  -log|K| / 2", "log marginal likelihood")):
        cs = ax.contourf(ls, ns, np.clip(M, np.percentile(M, 5), None), levels=30, cmap="viridis")
        plt.colorbar(cs, ax=ax, fraction=0.046)
        ax.set_xlabel("log length scale")
        ax.set_title(title)
    axes[0].set_ylabel("log noise variance")
    for s, e in zip(gp2.trace_.starts, gp2.trace_.ends):
        axes[2].annotate("", xy=(e[0], e[1]), xytext=(s[0], s[1]), arrowprops=dict(arrowstyle="->", color="w", lw=1.2))
        axes[2].plot(*s, "o", color="w", ms=3)
    best = gp2.phi
    axes[2].plot(best[0], best[1], "*", color=C2, ms=12, label="optimum")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xlim(ls[0], ls[-1])
        ax.set_ylim(ns[0], ns[-1])
    fig.suptitle("Occam's razor: the marginal likelihood trades data fit against complexity (white: L-BFGS-B starts -> ends)")
    save(fig, "lml_landscape.png")


def fig_blr():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, 20)
    y = -0.3 + 0.5 * x + 0.2 * rng.standard_normal(20)
    m = GaussianLinearModel(np.zeros(2), np.eye(2) * 0.5, 0.04)
    w0, w1 = np.meshgrid(np.linspace(-1, 1, 160), np.linspace(-1, 1, 160))
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    shown = 0
    for n in range(0, 21):
        if n in (0, 1, 3, 20):
            P = np.linalg.inv(m.cov_)
            d0, d1 = w0 - m.mean_[0], w1 - m.mean_[1]
            q = P[0, 0] * d0 ** 2 + 2 * P[0, 1] * d0 * d1 + P[1, 1] * d1 ** 2
            axes[0, shown].contourf(w0, w1, np.exp(-0.5 * q), levels=20, cmap="Blues")
            axes[0, shown].plot(-0.3, 0.5, "+", color=C2, ms=12, mew=2)
            axes[0, shown].set_title(f"posterior over (w0, w1) after {n}")
            xs = np.linspace(-1, 1, 50)
            pred = m.predict(np.column_stack([np.ones_like(xs), xs]))
            axes[1, shown].fill_between(xs, pred.mean - 1.645 * pred.std, pred.mean + 1.645 * pred.std, color=C1, alpha=0.2)
            axes[1, shown].plot(xs, pred.mean, color=C1)
            axes[1, shown].scatter(x[:n], y[:n], color=C2, s=14)
            axes[1, shown].set_ylim(-1.5, 1)
            shown += 1
        if n < 20:
            m.update([1.0, x[n]], y[n])
    axes[0, 0].set_ylabel("w1")
    axes[1, 0].set_ylabel("y (90% predictive band)")
    fig.suptitle("Bayesian linear regression, one observation at a time (red cross = true weights)")
    save(fig, "blr_sequential.png")


def fig_conformal():
    rng = np.random.default_rng(3)
    T = 1500
    sig = np.where(np.arange(T) < 750, 1.0, 3.0)
    y = sig * rng.standard_normal(T)
    calib = list(np.abs(rng.standard_normal(200)))
    aci = ACI(alpha=0.1, gamma=0.01)
    q = conformal_quantile(calib, 0.1)
    lo_a, hi_a, miss_a, miss_s = [], [], [], []
    for t in range(T):
        lo, hi = aci.interval(0.0, calib)
        lo_a.append(lo)
        hi_a.append(hi)
        miss_a.append(not (lo < y[t] < hi))
        miss_s.append(abs(y[t]) > q)
        aci.update(y[t], lo, hi)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    axes[0].plot(y, color="0.6", lw=0.5)
    axes[0].plot(np.clip(hi_a, -15, 15), color=C2, lw=1, label="ACI 90% interval (infinite ones drawn at ±15)")
    axes[0].plot(np.clip(lo_a, -15, 15), color=C2, lw=1)
    axes[0].axhline(q, color=C1, ls="--", label="split conformal (calm calibration)")
    axes[0].axhline(-q, color=C1, ls="--")
    axes[0].legend(fontsize=7)
    axes[0].set_title("volatility triples at t = 750")
    roll = lambda m: pd.Series(m, dtype=float).rolling(100).mean()  # noqa: E731
    axes[1].plot(1 - roll(miss_s), color=C1, label="split")
    axes[1].plot(1 - roll(miss_a), color=C2, label="ACI")
    axes[1].axhline(0.9, color="k", ls=":")
    axes[1].set_title("rolling 100-step coverage")
    axes[1].legend(fontsize=7)
    axes[2].plot(aci.path_, color=C3)
    axes[2].axhline(0.1, color="k", ls=":")
    axes[2].set_title("ACI working miss level a_t")
    save(fig, "conformal_aci.png")


def fig_rnd():
    F, T = 4000.0, 30 / 365
    k_pts = np.linspace(-0.25, 0.10, 17)
    iv = 0.17 - 0.55 * k_pts + 1.2 * k_pts ** 2
    rnd = rnd_from_smile(k_pts, iv, F, T)
    flat = rnd_from_smile(k_pts, np.full_like(k_pts, iv[np.argmin(np.abs(k_pts))]), F, T)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    m = (rnd["k"] > -0.45) & (rnd["k"] < 0.25)
    axes[0].plot(rnd["k"][m], rnd["iv"][m], color=C1)
    axes[0].scatter(k_pts, iv, color=C2, s=12, zorder=3)
    axes[0].set_title("1. smile sigma(k), k = log(K/F)")
    axes[1].plot(rnd["K"][m], rnd["C"][m], color=C1)
    axes[1].set_title("2. Black-76 call prices C(K)")
    axes[2].plot(rnd["k"][m], rnd["g"][m], color=C3)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_title("3. Durrleman g(k) (< 0 = arbitrage)")
    axes[3].plot(rnd["k"][m], rnd["pdf_k"][m], color=C2, label="skewed smile")
    axes[3].plot(flat["k"][m], flat["pdf_k"][m], color="k", ls=":", label="flat smile (lognormal)")
    axes[3].legend(fontsize=7)
    axes[3].set_title("4. risk-neutral density of log(S_T/F)")
    fig.suptitle("Breeden-Litzenberger on a synthetic index smile: the skew moves probability into the left tail")
    save(fig, "rnd_steps.png")


def _ar1(rng, rho, shape, burn=200):
    """AR(1) paths with unit innovations, started far enough back to be stationary."""
    z = rng.standard_normal((shape[0], shape[1] + burn))
    return signal.lfilter([1.0], [1.0, -rho], z, axis=1)[:, burn:]


def fig_ols():
    rng = np.random.default_rng(11)
    x = np.sort(rng.uniform(0, 10, 40))
    y = 1.0 + 0.5 * x + rng.standard_normal(40)
    m = OLS().fit(x, y)
    xs = np.linspace(-3, 13, 200)
    mean, lo_m, hi_m = m.predict_interval(xs, 0.05, kind="mean")
    _, lo_o, hi_o = m.predict_interval(xs, 0.05, kind="obs")
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    ax = axes[0]
    ax.fill_between(xs, lo_o, hi_o, color=C1, alpha=0.12, label="95% prediction interval (new y)")
    ax.fill_between(xs, lo_m, hi_m, color=C1, alpha=0.35, label="95% confidence interval (mean)")
    ax.plot(xs, mean, color=C1)
    ax.plot(xs, 1.0 + 0.5 * xs, color="k", ls=":", lw=1, label="true line")
    ax.scatter(x, y, color=C2, s=12, zorder=3)
    ax.axvspan(-3, 0, color="0.9", zorder=0)
    ax.axvspan(10, 13, color="0.9", zorder=0)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("1. the mean is known far better than the next value\n(both widen outside the data, shaded)")
    # Monte Carlo with a known slope: AR(1) regressor and AR(1) errors make the classical standard error too small
    n, reps, lags = 200, 1000, int(4 * (200 / 100) ** (2 / 9))
    crit = stats.t.ppf(0.975, n - 2)
    rhos = [0.0, 0.3, 0.6, 0.9]
    rej, tstats = {"classical": [], "HAC (Newey-West)": []}, {}
    for rho in rhos:
        X, E = _ar1(rng, rho, (reps, n)), _ar1(rng, rho, (reps, n))
        tc, th = np.empty(reps), np.empty(reps)
        for i in range(reps):
            f = OLS().fit(X[i], 1.0 + 0.5 * X[i] + E[i])
            tc[i] = (f.params_[1] - 0.5) / f.bse_[1]
            th[i] = (f.params_[1] - 0.5) / np.sqrt(f.hac_cov(lags)[1, 1])
        rej["classical"].append(np.mean(np.abs(tc) > crit))
        rej["HAC (Newey-West)"].append(np.mean(np.abs(th) > crit))
        tstats[rho] = (tc, th)
    print("  rejection rates of a true slope at 5%:", {k: dict(zip(rhos, np.round(v, 3).tolist())) for k, v in rej.items()})
    tc, th = tstats[0.6]
    g = np.linspace(-6, 6, 300)
    axes[1].hist(tc, bins=50, range=(-6, 6), density=True, color=C2, alpha=0.45, label=f"classical (sd {tc.std():.2f})")
    axes[1].hist(th, bins=50, range=(-6, 6), density=True, color=C3, alpha=0.45, label=f"HAC (sd {th.std():.2f})")
    axes[1].plot(g, stats.norm.pdf(g), color="k", lw=1, label="N(0, 1), what the test assumes")
    axes[1].legend(fontsize=7)
    axes[1].set_title(f"2. t statistics of the true slope, rho = 0.6\n({reps} samples of n = {n})")
    w = 0.35
    for j, (lab, col) in enumerate(zip(rej, (C2, C3))):
        axes[2].bar(np.arange(len(rhos)) + (j - 0.5) * w, rej[lab], w, color=col, label=lab)
    axes[2].axhline(0.05, color="k", ls=":", lw=1)
    axes[2].set_xticks(range(len(rhos)), [f"rho = {r}" for r in rhos])
    axes[2].set_ylabel("rejection rate of a true null")
    axes[2].legend(fontsize=7)
    axes[2].set_title(f"3. how often a 5% test rejects the true slope\n"
                      f"classical fails as rho grows; HAC ({lags} lags) helps, not fully")
    fig.suptitle("OLS on simulated data with a known answer: intervals, and why overlapping-horizon regressions need HAC", y=1.06)
    save(fig, "ols_intervals.png")


def _garch_t(n, omega, alpha, beta, nu, rng, r0=None, s20=None, n_paths=None):
    """Simulate GARCH(1,1) with unit-variance Student-t shocks; paths of shape (n_paths, n) when n_paths is set."""
    shape = (n_paths or 1, n)
    z = rng.standard_t(nu, size=shape) * np.sqrt((nu - 2) / nu)
    r, s2 = np.empty(shape), np.empty(shape)
    prev_r = np.zeros(shape[0]) if r0 is None else np.full(shape[0], r0)
    prev_s2 = np.full(shape[0], omega / (1 - alpha - beta) if s20 is None else s20)
    for t in range(n):
        s2[:, t] = omega + alpha * prev_r ** 2 + beta * prev_s2
        r[:, t] = np.sqrt(s2[:, t]) * z[:, t]
        prev_r, prev_s2 = r[:, t], s2[:, t]
    return (r[0], s2[0]) if n_paths is None else (r, s2)


def fig_garch():
    rng = np.random.default_rng(5)
    om, al, be, nu = 0.02, 0.08, 0.90, 6.0        # daily returns in %, unconditional sd 1%
    r, s2 = _garch_t(4000, om, al, be, nu, rng)
    T = 2500 + int(np.argmax(s2[2500:3500]))        # forecast origin on a volatile day, data through T only
    m = GARCH11(dist="t").fit(r[:T + 1])
    true_next = om + al * r[T] ** 2 + be * s2[T]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.7))
    ax = axes[0]
    k = np.arange(T - 600, T + 1)
    ax.plot(k, np.abs(r[k]), color="0.75", lw=0.5, label="|return|")
    ax.plot(k, np.sqrt(s2[k]), color="k", lw=1.2, ls=":", label="true sigma")
    ax.plot(k, np.sqrt(m.sigma2_[k]), color=C2, lw=1, label="filtered sigma (fitted model)")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"1. fit on {T + 1} days: alpha {m.alpha_:.3f}, beta {m.beta_:.3f}, nu {m.nu_:.1f}\n"
                 f"(true {al}, {be}, {nu:.0f})")
    h = 60
    true_path = np.empty(h)
    true_path[0] = true_next
    for j in range(1, h):
        true_path[j] = om + (al + be) * true_path[j - 1]
    axes[1].plot(np.arange(1, h + 1), np.sqrt(true_path), color="k", ls=":", label="true E[sigma2] path")
    axes[1].plot(np.arange(1, h + 1), np.sqrt(m.variance_path(h)), color=C2, label="fitted model")
    axes[1].axhline(np.sqrt(om / (1 - al - be)), color="k", lw=0.8, ls="--", label="true long-run sd")
    axes[1].axhline(np.sqrt(m.unconditional_variance), color=C2, lw=0.8, ls="--", label="fitted long-run sd")
    axes[1].set_xlabel("days ahead")
    axes[1].set_ylabel("sqrt of expected variance (%)")
    axes[1].legend(fontsize=7)
    half = lambda p: np.log(0.5) / np.log(p)  # noqa: E731
    axes[1].set_title(f"2. forecasts revert to the long-run level; half-life\n"
                      f"{half(m.persistence):.0f} days fitted vs {half(al + be):.0f} true (persistence is hard to pin down)")
    p = np.logspace(-3, np.log10(0.25), 40)
    std_q = lambda a: (np.quantile(a, p) - a.mean()) / a.std()  # noqa: E731
    for hh, ls in ((1, "-"), (21, "--")):
        truth = _garch_t(hh, om, al, be, nu, rng, r0=r[T], s20=s2[T], n_paths=200_000)[0].sum(axis=1)
        fhs = m.simulate(hh, 200_000, rng=rng, innovations="fhs").sum(axis=1)
        qt, qf = std_q(truth), std_q(fhs)
        axes[2].plot(p, qt, color="k", ls=ls, lw=1.2, label=f"true model, {hh}-day sum (0.1%: {qt[0]:.2f})")
        axes[2].plot(p, qf, color=C3, ls=ls, lw=1.2, label=f"FHS from the fit, {hh}-day sum ({qf[0]:.2f})")
    axes[2].plot(p, stats.norm.ppf(p), color=C2, lw=1.2, label=f"normal ({stats.norm.ppf(p[0]):.2f})")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("tail probability p")
    axes[2].set_ylabel("p-quantile in sd units")
    axes[2].legend(fontsize=7, loc="lower right")
    axes[2].set_title("3. left tail of the predictive distribution\n(simulated 200,000 paths from the same origin)")
    fig.suptitle("GARCH(1,1) with Student-t shocks, simulated with known parameters", y=1.06)
    save(fig, "garch_fhs.png")


def fig_scoring():
    y_obs = 0.8
    xl, xr = np.linspace(-6, y_obs, 3000), np.linspace(y_obs, 6, 3000)   # split at y: the step has no jump inside either piece
    x = np.concatenate([xl, xr])
    F, H = stats.norm.cdf(x), np.concatenate([np.zeros(xl.size), np.ones(xr.size)])
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    axes[0].plot(x, F, color=C1, label="forecast CDF F(x), N(0, 1)")
    axes[0].plot(x, H, color="k", lw=1, label=f"outcome step 1{{x >= y}}, y = {y_obs}")
    axes[0].fill_between(x, F, H, color=C2, alpha=0.25)
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].set_title("1. CRPS compares the forecast CDF with the outcome's step")
    integrand = (F - H) ** 2
    area = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x)))
    axes[1].fill_between(x, 0, integrand, color=C2, alpha=0.4)
    axes[1].plot(x, integrand, color=C2)
    axes[1].set_title(f"2. CRPS = area under (F(x) - 1{{x >= y}})^2\n"
                      f"numerical {area:.4f}, closed form {float(crps_normal(y_obs, 0.0, 1.0)):.4f}")
    s = np.linspace(0.2, 3.0, 120)
    rng = np.random.default_rng(8)
    ys = rng.standard_normal(20000)

    def expected(mu, sd):                       # E|N(mu, sd^2 + 1)| - sd / sqrt(pi) when y ~ N(0, 1)
        v = np.sqrt(sd ** 2 + 1)
        return v * np.sqrt(2 / np.pi) * np.exp(-mu ** 2 / (2 * v ** 2)) + mu * (1 - 2 * stats.norm.cdf(-mu / v)) - sd / np.sqrt(np.pi)

    for mu, col in ((0.0, C1), (0.5, C4)):
        axes[2].plot(s, expected(mu, s), color=col, label=f"forecast N({mu}, s^2): closed form")
        sd_pts = np.array([0.4, 0.7, 1.0, 1.5, 2.0, 2.5])
        axes[2].scatter(sd_pts, [crps_normal(ys, mu, sd).mean() for sd in sd_pts], color=col, s=14, zorder=3)
    axes[2].axvline(1.0, color="k", ls=":", lw=1)
    axes[2].set_xlabel("forecast sd s (truth: y ~ N(0, 1))")
    axes[2].legend(fontsize=7, title="dots: average over 20,000 draws", title_fontsize=7)
    axes[2].set_title("3. expected CRPS is lowest at the true sd (proper)\na biased mean costs at every s")
    for ax in axes[:2]:
        ax.set_xlim(-4, 4)
    fig.suptitle("The continuous ranked probability score on a case with a known answer", y=1.06)
    save(fig, "scoring_crps.png")
    cases = [("calibrated N(0, 1)", 0.0, 1.0), ("too wide N(0, 1.5^2)", 0.0, 1.5),
             ("too narrow N(0, 0.6^2)", 0.0, 0.6), ("biased N(0.5, 1)", 0.5, 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.0), sharey=True)
    for ax, (name, mu, sd) in zip(axes, cases):
        pit = stats.norm.cdf(ys, mu, sd)
        ax.hist(pit, bins=10, range=(0, 1), density=True, color=C1, alpha=0.7, edgecolor="w")
        ax.axhline(1.0, color="k", ls=":", lw=1)
        cov = np.mean((pit >= 0.05) & (pit <= 0.95))
        ax.set_title(f"{name}\n90% coverage {100 * cov:.0f}%, CRPS {crps_normal(ys, mu, sd).mean():.3f}", fontsize=8)
        ax.set_xlabel("PIT = F(y)")
    axes[0].set_ylabel("density")
    fig.suptitle("PIT histograms for 20,000 outcomes from N(0, 1): flat when calibrated; hump = too wide, U = too narrow, slope = bias",
                 fontsize=9, y=1.08)
    save(fig, "scoring_pit.png")


def fig_results():
    m = pd.read_csv(RES / "metrics" / "test_main.csv")
    models = ["naive", "rolling", "ar", "garch", "ewma", "ols", "blr", "gp", "hetgp", "gp_time", "gp+cp", "ar+cp", "iv_cal", "rnd"]
    piv = m.pivot_table(index="task", columns="model", values="skill_vs_naive").reindex(columns=[c for c in models if c in m.model.unique()])
    fig, ax = plt.subplots(figsize=(11, 8))
    im = ax.imshow(piv.to_numpy(), cmap="RdBu", vmin=-0.25, vmax=0.25, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=45, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5)
    plt.colorbar(im, ax=ax, fraction=0.03, label="CRPS skill vs naive")
    ax.grid(False)
    ax.set_title("Test stage 2015-2026: CRPS skill vs the naive forecast (%, blue = better)")
    save(fig, "results_skill_heatmap.png")
    cal = m[m.model.isin(["gp", "gp+cp", "gp+aci", "garch", "blr", "naive"])]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, mod in enumerate(["naive", "blr", "garch", "gp", "gp+cp", "gp+aci"]):
        v = cal[cal.model == mod]["cov90"]
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=14,
                   color=[C1, C5, C3, C2, C4, "k"][i])
    ax.axhspan(0.875, 0.925, color="0.85", zorder=0)
    ax.axhline(0.9, color="k", lw=0.8)
    ax.set_xticks(range(6), ["naive", "blr", "garch", "gp", "gp+cp", "gp+aci"])
    ax.set_ylabel("90% interval coverage")
    ax.set_title("Test stage: coverage of nominal 90% intervals, one dot per task (grey = within 2.5 pp)")
    save(fig, "results_coverage.png")
    hyp = json.loads((RES / "hypotheses" / "holdout_results.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for row, col in zip(hyp["H4"]["vol"]["event_study"], [C3, C2, C4, C1, C5, "0.5"]):
        path = row.get("path") or []
        wk = [p["week"] for p in path]
        ax.plot(wk, [p["mean"] for p in path], color=col, label=row["measure"])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("weeks relative to stress onset")
    ax.set_ylabel("change in log predictive sd")
    ax.set_title(f"Uncertainty around {hyp['H4']['vol']['n_events']} volatility-stress onsets (1936-1999 and 2015-2026)")
    ax.legend(fontsize=7, ncol=3)
    save(fig, "results_stress.png")
    fig_sizing()


def fig_sizing():
    path = REPO / "web" / "data" / "sizing.json"
    if not path.exists():
        print("skip results_sizing.png (run scripts/export_all.py first)")
        return
    s = json.loads(path.read_text())
    rules = [("constant", "k", "-"), ("vt:naive", "0.55", "-"), ("vt:garch", C3, "-"), ("vt:gp", C2, "-"), ("kelly:gp", C4, "--")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    for ax, stage, label in zip(axes, ("test", "hist"), ("test stage", "history stage")):
        st = s["stages"].get(stage)
        if not st:
            continue
        dates = pd.to_datetime(st["dates"])
        label = f"{label}, weekly {dates[0]:%Y-%m} to {dates[-1]:%Y-%m}"
        sharpe = {r["rule"]: r["sharpe"] for r in st["table"]}
        for rule, col, ls in rules:
            if rule in st["curves"]:
                ax.plot(dates, st["curves"][rule]["wealth"], color=col, ls=ls, lw=1.1,
                        label=f"{rule} (Sharpe {sharpe.get(rule, float('nan')):.2f})")
        ax.set_yscale("log")
        plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain if stage == "test" else matplotlib.ticker.NullFormatter())
        ax.set_title(label)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("wealth, log scale (start = 1)")
    fig.suptitle("H5: sizing the equity index with weekly forecasts, net of 2 bp per unit of turnover "
                 "(vt = volatility targeting, kelly = mean / variance)", y=1.02)
    save(fig, "results_sizing.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["math", "results"])
    a = ap.parse_args()
    if a.only in (None, "math"):
        for f in (fig_kernels, fig_conditioning, fig_mechanics, fig_lml, fig_blr, fig_conformal, fig_rnd,
                  fig_ols, fig_garch, fig_scoring):
            f()
    if a.only in (None, "results"):
        fig_results()


if __name__ == "__main__":
    main()
