r"""The model zoo used in walk-forward experiments.

Every forecaster sees only a `Context` built from data available at the
origin's close: truncated daily arrays (r[:t+1], z[:t+1]), the targets that
were already realised (y[s] for s <= t - h) and training pairs (x_s, y_s)
with s <= t - h. It returns a predictive distribution for y_t and a small
diagnostics dict.

Families (spec section 4):
  naive      random walk (no change / last realised variance) + historical error spread
  rolling    trailing one-year mean and standard deviation of the target
  ar         AR(p) on daily changes (BIC order) or HAR regression for log variance
  ols        linear regression on the HAR features with t prediction intervals
  garch      GARCH(1,1)-t, distribution by filtered historical simulation
  ewma       RiskMetrics variance, calibrated with its own historical errors (variance targets)
  blr        conjugate Bayesian regression (Student-t predictive)
  gp         Gaussian process regression on the HAR features (kernel chosen on the development stage)
  hetgp      heteroscedastic GP (second GP for log noise)
  gp_time    GP on the level series with time as the input (extrapolation)
  iv_raw / iv_cal   implied volatility as the forecast (SPX only)
Conformal wrappers are applied afterwards to stored forecasts (mwf.conformal).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from .bayes import ConjugateBayesianRegression
from .distributions import EmpiricalPred, NormalPred, Predictive, StudentTPred
from .gp import GaussianProcessRegressor
from .hetgp import HeteroscedasticGP
from .kernels import make_kernel
from .linear import OLS
from .timeseries import AR, GARCH11, arch_backcast, ewma_variance, garch_filter, select_ar_order


@dataclass
class Context:
    t: int
    h: int
    kind: str
    r: np.ndarray              # r[:t+1]
    z: np.ndarray | None       # z[:t+1]
    y_known: np.ndarray        # y[:t-h+1]  (targets realised by the origin)
    Xtr: np.ndarray
    ytr: np.ndarray
    x_now: np.ndarray
    level_scale: float = 1.0   # 100 for bp series (levels in %), 1 otherwise
    extra: dict = field(default_factory=dict)   # e.g. iv history up to t
    seed: int = 0


class Forecaster:
    name = "base"
    family = "base"
    kinds = ("chg", "rv")
    max_pairs = 520
    refit_every = 1

    def __init__(self):
        self._n = 0

    def _is_refit(self) -> bool:
        do = (self._n % self.refit_every) == 0
        self._n += 1
        return do

    def predict(self, ctx: Context) -> tuple[Predictive, dict]:
        raise NotImplementedError


def _standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


# ---------------------------------------------------------------------------------
class Naive(Forecaster):
    name, family = "naive", "naive"

    def __init__(self, window: int = 1260):
        super().__init__()
        self.window = window

    def predict(self, ctx):
        yk = ctx.y_known[np.isfinite(ctx.y_known)][-self.window:]
        if ctx.kind == "chg":
            sd = math.sqrt(float(np.mean(yk ** 2)))
            return NormalPred(0.0, sd), {}
        # log RV random walk: last h days' realised variance; spread from its own past errors
        r2 = ctx.r ** 2
        point = math.log(max(float(np.sum(r2[-ctx.h:])), 1e-14))
        c = np.concatenate([[0.0], np.cumsum(r2)])
        n_known = ctx.y_known.size
        s = np.arange(ctx.h - 1, n_known)
        past_point = np.log(np.maximum(c[s + 1] - c[s + 1 - ctx.h], 1e-14))
        err = (ctx.y_known[s] - past_point)[-self.window:]
        err = err[np.isfinite(err)]
        return NormalPred(point, math.sqrt(float(np.mean(err ** 2)))), {}


class Rolling(Forecaster):
    name, family = "rolling", "rolling"

    def __init__(self, window: int = 252):
        super().__init__()
        self.window = window

    def predict(self, ctx):
        yk = ctx.y_known[np.isfinite(ctx.y_known)][-self.window:]
        return NormalPred(float(np.mean(yk)), float(np.std(yk, ddof=1))), {}


class ARDaily(Forecaster):
    """AR(p) on daily changes, BIC order (max 5), trailing 10 years, refit every 13 origins."""
    name, family = "ar", "ar"
    kinds = ("chg",)
    refit_every = 13

    def __init__(self, window: int = 2520, max_p: int = 5):
        super().__init__()
        self.window, self.max_p = window, max_p
        self.model = None

    def predict(self, ctx):
        y = ctx.r[-self.window:]
        if self._is_refit() or self.model is None:
            p = select_ar_order(y, self.max_p)
            self.model = AR(p).fit(y)
        pred = self.model.forecast(ctx.h, history=ctx.r, aggregate="sum")
        return pred, {"p": self.model.p}


class HAR(Forecaster):
    """HAR regression of log realised variance on lagged log variances (the AR family for variance targets)."""
    name, family = "ar", "ar"
    kinds = ("rv",)

    def predict(self, ctx):
        cols = [0, 1, 2]                       # lrv_5, lrv_21, lrv_63
        m = OLS().fit(ctx.Xtr[:, cols], ctx.ytr)
        mean, se = m.predict(ctx.x_now[None, cols], return_std=True)
        return StudentTPred(mean, se, m.df_resid_), {}


class OLSFeatures(Forecaster):
    name, family = "ols", "ols"

    def predict(self, ctx):
        mu, sd = _standardise(ctx.Xtr)
        m = OLS().fit((ctx.Xtr - mu) / sd, ctx.ytr)
        mean, se = m.predict(((ctx.x_now - mu) / sd)[None, :], return_std=True)
        return StudentTPred(mean, se, m.df_resid_), {}


class BLR(Forecaster):
    name, family = "blr", "blr"

    def __init__(self, tau2: float = 1.0):
        super().__init__()
        self.tau2 = tau2

    def predict(self, ctx):
        mu, sd = _standardise(ctx.Xtr)
        m = ConjugateBayesianRegression(prior="ridge", tau2=self.tau2, a0=1e-2, b0=1e-2).fit((ctx.Xtr - mu) / sd, ctx.ytr)
        pred = m.predictive(((ctx.x_now - mu) / sd)[None, :])
        return pred, {"sigma": math.sqrt(m.sigma2_mean_)}


class GARCH(Forecaster):
    name, family = "garch", "garch"
    refit_every = 13

    def __init__(self, window: int = 2520, min_obs: int = 750, n_paths: int = 1000):
        super().__init__()
        self.window, self.min_obs, self.n_paths = window, min_obs, n_paths
        self.model = None

    def predict(self, ctx):
        r = ctx.r[-self.window:]
        if r.size < self.min_obs:
            raise ValueError("not enough history for GARCH")
        if self._is_refit() or self.model is None:
            self.model = GARCH11(dist="t").fit(r)
        m = copy.copy(self.model)
        e = r - m.mu_
        s2 = garch_filter(e, m.omega_, m.alpha_, m.beta_, arch_backcast(e))
        m._last_e2, m._last_s2 = float(e[-1] ** 2), float(s2[-1])
        m.std_resid_ = e / np.sqrt(s2)
        rng = np.random.default_rng(ctx.seed * 1_000_003 + ctx.t)
        pred = m.predictive_log_rv(ctx.h, self.n_paths, rng) if ctx.kind == "rv" else m.predictive_sum(ctx.h, self.n_paths, rng)
        return pred, {"sigma_next": math.sqrt(m.omega_ + m.alpha_ * m._last_e2 + m.beta_ * m._last_s2),
                      "persistence": m.alpha_ + m.beta_}


class EWMA(Forecaster):
    """RiskMetrics variance forecast, recentred and spread with its own historical log errors."""
    name, family = "ewma", "ewma"
    kinds = ("rv",)

    def __init__(self, lam: float = 0.94, window: int = 1260):
        super().__init__()
        self.lam, self.window = lam, window

    def predict(self, ctx):
        s2 = ewma_variance(ctx.r, self.lam)            # s2[i] = forecast for day i+1 made at day i
        point = math.log(ctx.h * s2[-1])
        n_known = ctx.y_known.size
        past = np.log(ctx.h * s2[:n_known])
        err = (ctx.y_known - past)[-self.window:]
        err = err[np.isfinite(err)]
        return NormalPred(point + float(np.mean(err)), float(np.std(err, ddof=1))), {"bias": float(np.mean(err))}


class GP(Forecaster):
    """GP regression on standardised HAR features; hyperparameters re-optimised every 52 origins."""
    name, family = "gp", "gp"
    refit_every = 52

    def __init__(self, kernel: str = "matern52", name: str | None = None, max_pairs: int = 520):
        super().__init__()
        self.kernel_name = kernel
        if name:
            self.name = name
        self.max_pairs = max_pairs
        self.gp = None
        self.scaler = None
        self.ynorm = None
        self.history: list[dict] = []

    def predict(self, ctx):
        X, y = ctx.Xtr, ctx.ytr
        refit = self._is_refit() or self.gp is None
        if refit:
            self.scaler = _standardise(X)
            self.ynorm = (float(np.mean(y)), float(np.std(y)) or 1.0)
            Xs = (X - self.scaler[0]) / self.scaler[1]
            ys = (y - self.ynorm[0]) / self.ynorm[1]
            if self.gp is None:
                gp = GaussianProcessRegressor(make_kernel(self.kernel_name, X.shape[1], length_scale=2.0),
                                              noise_variance=0.5, noise_bounds=(1e-3, 5.0), normalize_y=False,
                                              n_restarts=1, random_state=ctx.seed)
            else:
                gp = GaussianProcessRegressor(copy.deepcopy(self.gp.kernel), noise_variance=self.gp.noise_variance,
                                              noise_bounds=(1e-3, 5.0), normalize_y=False, n_restarts=0)
            self.gp = gp.fit(Xs, ys)
            self.history.append({"t": ctx.t, "phi": self.gp.phi.tolist(), "names": self.gp.phi_names,
                                 "lml": float(self.gp.log_marginal_likelihood_value_)})
        else:
            Xs = (X - self.scaler[0]) / self.scaler[1]
            ys = (y - self.ynorm[0]) / self.ynorm[1]
            self.gp.fit(Xs, ys, optimize=False)
        xs = ((ctx.x_now - self.scaler[0]) / self.scaler[1])[None, :]
        m, s_f = self.gp.predict(xs, return_std=True)
        noise = self.gp.noise_variance
        mean = self.ynorm[0] + self.ynorm[1] * m[0]
        sd_f = self.ynorm[1] * s_f[0]
        sd = self.ynorm[1] * math.sqrt(s_f[0] ** 2 + noise)
        return NormalPred(mean, sd), {"eps_sd": sd_f, "noise_sd": self.ynorm[1] * math.sqrt(noise)}


class HetGP(Forecaster):
    name, family = "hetgp", "gp"
    refit_every = 26
    max_pairs = 300

    def __init__(self, kernel: str = "matern52"):
        super().__init__()
        self.kernel_name = kernel
        self.model = None
        self.scaler = None
        self.ynorm = None

    def predict(self, ctx):
        X, y = ctx.Xtr, ctx.ytr
        if self._is_refit() or self.model is None:
            self.scaler = _standardise(X)
            self.ynorm = (float(np.mean(y)), float(np.std(y)) or 1.0)
            Xs = (X - self.scaler[0]) / self.scaler[1]
            ys = (y - self.ynorm[0]) / self.ynorm[1]
            self.model = HeteroscedasticGP(make_kernel(self.kernel_name, X.shape[1], length_scale=2.0),
                                           noise_kernel=make_kernel("rbf", X.shape[1], length_scale=3.0),
                                           n_iter=2, random_state=ctx.seed).fit(Xs, ys)
        else:
            Xs = (X - self.scaler[0]) / self.scaler[1]
            self.model.condition(Xs, (y - self.ynorm[0]) / self.ynorm[1])
        xs = ((ctx.x_now - self.scaler[0]) / self.scaler[1])[None, :]
        dec = self.model.decompose(xs)
        mean = self.ynorm[0] + self.ynorm[1] * dec["mean"][0]
        sd = self.ynorm[1] * dec["total_std"][0]
        return NormalPred(mean, sd), {"eps_sd": self.ynorm[1] * math.sqrt(dec["epistemic_var"][0]),
                                      "noise_sd": self.ynorm[1] * math.sqrt(dec["aleatoric_var"][0])}


class GPTime(Forecaster):
    """GP on the last `window` daily levels with time (in years) as the only input; forecasts z_{t+h} - z_t."""
    name, family = "gp_time", "gp"
    kinds = ("chg",)
    refit_every = 13

    def __init__(self, kernel: str = "matern32", window: int = 252, name: str | None = None):
        super().__init__()
        self.kernel_name, self.window = kernel, window
        if name:
            self.name = name
        self.gp = None

    def predict(self, ctx):
        if ctx.z is None:
            raise ValueError("gp_time needs a level series")
        zw = ctx.z[-self.window:] * ctx.level_scale
        n = zw.size
        u = (np.arange(n) - (n - 1)) / 252.0
        if self._is_refit() or self.gp is None:
            k0 = make_kernel(self.kernel_name, 1, length_scale=0.1, ls_bounds=(2e-3, 20.0)) if self.gp is None \
                else copy.deepcopy(self.gp.kernel)
            nv = 0.05 if self.gp is None else self.gp.noise_variance
            self.gp = GaussianProcessRegressor(k0, noise_variance=nv, noise_bounds=(1e-5, 2.0), normalize_y=True,
                                               n_restarts=0, random_state=ctx.seed).fit(u[:, None], zw)
        else:
            self.gp.fit(u[:, None], zw, optimize=False)
        m, s = self.gp.predict(np.array([[ctx.h / 252.0]]), return_std=True, include_noise=True)
        return NormalPred(m[0] - zw[-1], s[0]), {}


class ImpliedVol(Forecaster):
    """30-day implied volatility as the forecast. raw: no adjustment; cal: recentred/spread by its own past errors."""
    family = "iv"

    def __init__(self, calibrated: bool, window: int = 1260):
        super().__init__()
        self.calibrated, self.window = calibrated, window
        self.name = "iv_cal" if calibrated else "iv_raw"

    def predict(self, ctx):
        iv = ctx.extra["iv30"]
        n_known = ctx.y_known.size
        if ctx.kind == "rv":
            var_h = np.log(np.maximum(iv ** 2 * ctx.h / 252.0, 1e-14))
            point = var_h[-1]
            err = (ctx.y_known - var_h[:n_known])[-self.window:]
            err = err[np.isfinite(err)]
            if self.calibrated:
                return NormalPred(point + float(np.mean(err)), float(np.std(err, ddof=1))), {}
            return NormalPred(point, math.sqrt(float(np.mean(err ** 2)))), {}
        sd_h = iv * math.sqrt(ctx.h / 252.0)
        if not self.calibrated:
            return NormalPred(0.0, sd_h[-1]), {}
        z = (ctx.y_known / sd_h[:n_known])[-self.window:]
        z = z[np.isfinite(z)]
        k = math.sqrt(float(np.mean(z ** 2)))
        return NormalPred(0.0, sd_h[-1] * k), {"k": k}


def default_models(kind: str, level: bool, spx: bool = False, gp_kernel: str = "matern52",
                   gp_time_kernel: str = "matern32", include_hetgp: bool = True) -> list[Forecaster]:
    ms: list[Forecaster] = [Naive(), Rolling()]
    ms.append(ARDaily() if kind == "chg" else HAR())
    ms += [OLSFeatures(), GARCH(), BLR(), GP(gp_kernel)]
    if kind == "rv":
        ms.insert(3, EWMA())
    if include_hetgp:
        ms.append(HetGP(gp_kernel))
    if level and kind == "chg":
        ms.append(GPTime(gp_time_kernel))
    if spx:
        ms += [ImpliedVol(False), ImpliedVol(True)]
    return ms
