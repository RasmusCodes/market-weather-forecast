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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mwf import kernels as K  # noqa: E402
from mwf.bayes import GaussianLinearModel  # noqa: E402
from mwf.conformal import ACI, conformal_quantile  # noqa: E402
from mwf.gp import GaussianProcessRegressor  # noqa: E402
from mwf.options import black76_call, rnd_from_smile  # noqa: E402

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
    axes[0].plot(np.clip(hi_a, -15, 15), color=C2, lw=1, label="ACI 90% interval")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["math", "results"])
    a = ap.parse_args()
    if a.only in (None, "math"):
        for f in (fig_kernels, fig_conditioning, fig_mechanics, fig_lml, fig_blr, fig_conformal, fig_rnd):
            f()
    if a.only in (None, "results"):
        fig_results()


if __name__ == "__main__":
    main()
