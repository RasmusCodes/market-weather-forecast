r"""Classical time-series forecasters, from scratch: AR(p), GARCH(1,1), EWMA, rolling windows.

AR(p):  y_t = c + phi_1 y_{t-1} + ... + phi_p y_{t-p} + e_t,  e_t ~ N(0, s2).
  Fitted by conditional least squares (OLS on lags; same as statsmodels AutoReg).
  The k-step forecast error is sum_{j<k} psi_j e_{t+k-j} with MA(inf) weights
      psi_0 = 1,  psi_j = sum_{i=1}^{min(j,p)} phi_i psi_{j-i},
  so Var_k = s2 sum_{j=0}^{k-1} psi_j^2. For an h-period SUM (e.g. an h-day
  change built from daily changes) the error is sum_m Psi_{h-m} e_{t+m} with
  Psi_k = sum_{j<=k} psi_j, hence Var = s2 sum_{k=0}^{h-1} Psi_k^2.

GARCH(1,1) (Bollerslev 1986):  r_t = mu + e_t,  e_t = s_t z_t,
      s2_t = omega + alpha e2_{t-1} + beta s2_{t-1}.
  Fitted by maximum likelihood (normal or standardised Student-t z) with the
  same variance back-cast as the `arch` package, so tests can compare
  parameters and log-likelihoods. Multi-step variance forecasts:
      s2_{T+1} = omega + alpha e2_T + beta s2_T,
      s2_{T+k} = omega + (alpha + beta) s2_{T+k-1}.
  The distribution of an h-day return or realized variance is obtained by
  filtered historical simulation: bootstrap the standardised residuals z
  through the recursion (no normality assumption).

EWMA (RiskMetrics):  s2_{t+1} = lam s2_t + (1 - lam) r_t^2, lam = 0.94.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln

from .distributions import EmpiricalPred, NormalPred


# =================================================================================
# AR(p)
# =================================================================================
def lag_matrix(y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows t = p..n-1: X = [1, y_{t-1}, ..., y_{t-p}], target y_t."""
    y = np.asarray(y, float)
    n = y.size
    X = np.ones((n - p, p + 1))
    for i in range(1, p + 1):
        X[:, i] = y[p - i:n - i]
    return X, y[p:]


def psi_weights(phi: np.ndarray, k: int) -> np.ndarray:
    psi = np.zeros(k)
    psi[0] = 1.0
    for j in range(1, k):
        s = 0.0
        for i in range(1, min(j, len(phi)) + 1):
            s += phi[i - 1] * psi[j - i]
        psi[j] = s
    return psi


class AR:
    """AR(p) with intercept by conditional least squares; h-step and h-sum forecasts."""

    def __init__(self, p: int = 1):
        self.p = int(p)

    def fit(self, y) -> "AR":
        y = np.asarray(y, float)
        X, t = lag_matrix(y, self.p)
        beta, *_ = np.linalg.lstsq(X, t, rcond=None)
        resid = t - X @ beta
        self.params_ = beta
        self.const_ = float(beta[0])
        self.phi_ = beta[1:].copy()
        self.nobs_ = t.size
        self.ssr_ = float(resid @ resid)
        self.sigma2_ = self.ssr_ / self.nobs_                 # statsmodels' convention (MLE)
        self.sigma2_unbiased_ = self.ssr_ / max(self.nobs_ - self.p - 1, 1)
        self.resid_ = resid
        self._last = y[-self.p:].copy() if self.p else np.empty(0)
        k = self.p + 1
        self.bic_ = self.nobs_ * math.log(self.sigma2_) + k * math.log(self.nobs_)
        self.aic_ = self.nobs_ * math.log(self.sigma2_) + 2 * k
        return self

    def forecast_path(self, h: int, history: np.ndarray | None = None) -> np.ndarray:
        """Iterated conditional means y_{T+1..T+h}."""
        last = list(self._last if history is None else np.asarray(history, float)[-self.p:])
        out = np.empty(h)
        for k in range(h):
            v = self.const_ + sum(self.phi_[i] * last[-1 - i] for i in range(self.p))
            out[k] = v
            last.append(v)
        return out

    def forecast(self, h: int, history=None, aggregate: str = "point") -> NormalPred:
        """aggregate='point': y_{T+h};  'sum': y_{T+1} + ... + y_{T+h}."""
        path = self.forecast_path(h, history)
        psi = psi_weights(self.phi_, h)
        if aggregate == "point":
            return NormalPred(path[-1], math.sqrt(self.sigma2_ * float(np.sum(psi ** 2))))
        Psi = np.cumsum(psi)
        return NormalPred(path.sum(), math.sqrt(self.sigma2_ * float(np.sum(Psi ** 2))))


def select_ar_order(y, max_p: int = 10, ic: str = "bic") -> int:
    """Order by information criterion on a common estimation sample."""
    y = np.asarray(y, float)
    best, best_p = np.inf, 1
    n_eff = y.size - max_p
    for p in range(1, max_p + 1):
        X, t = lag_matrix(y[max_p - p:], p)
        beta, *_ = np.linalg.lstsq(X, t, rcond=None)
        s2 = float(np.sum((t - X @ beta) ** 2)) / n_eff
        crit = n_eff * math.log(s2) + (p + 1) * (math.log(n_eff) if ic == "bic" else 2.0)
        if crit < best:
            best, best_p = crit, p
    return best_p


# =================================================================================
# GARCH(1,1)
# =================================================================================
def arch_backcast(resid: np.ndarray) -> float:
    """Exponentially weighted mean of the first squared residuals (the arch package's back-cast)."""
    tau = min(75, resid.size)
    w = 0.94 ** np.arange(tau)
    w = w / w.sum()
    return float(np.sum(resid[:tau] ** 2 * w))


def garch_filter(resid: np.ndarray, omega: float, alpha: float, beta: float, backcast: float) -> np.ndarray:
    n = resid.size
    s2 = np.empty(n)
    s2[0] = omega + (alpha + beta) * backcast
    for t in range(1, n):
        s2[t] = omega + alpha * resid[t - 1] ** 2 + beta * s2[t - 1]
    return s2


def _t_loglik(e2_over_s2: np.ndarray, s2: np.ndarray, nu: float) -> float:
    c = gammaln(0.5 * (nu + 1)) - gammaln(0.5 * nu) - 0.5 * math.log(math.pi * (nu - 2))
    return float(np.sum(c - 0.5 * np.log(s2) - 0.5 * (nu + 1) * np.log1p(e2_over_s2 / (nu - 2))))


class GARCH11:
    """GARCH(1,1) by maximum likelihood with a constant (or zero) mean."""

    def __init__(self, dist: str = "normal", mean: str = "constant"):
        if dist not in ("normal", "t"):
            raise ValueError("dist must be 'normal' or 't'")
        self.dist = dist
        self.mean = mean

    def _unpack(self, x):
        i = 0
        mu = 0.0
        if self.mean == "constant":
            mu = x[0]
            i = 1
        omega, alpha, beta = x[i], x[i + 1], x[i + 2]
        nu = x[i + 3] if self.dist == "t" else None
        return mu, omega, alpha, beta, nu

    def _negll(self, x, r):
        mu, omega, alpha, beta, nu = self._unpack(x)
        e = r - mu
        bc = arch_backcast(e)
        s2 = garch_filter(e, omega, alpha, beta, bc)
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return 1e20
        if self.dist == "normal":
            ll = -0.5 * float(np.sum(math.log(2 * math.pi) + np.log(s2) + e ** 2 / s2))
        else:
            ll = _t_loglik(e ** 2 / s2, s2, nu)
        return -ll if np.isfinite(ll) else 1e20

    def fit(self, r, starts: int = 3) -> "GARCH11":
        """Maximum likelihood on standardised returns, parameters mapped back to the data's units.

        Fitting decimal returns directly (omega ~ 1e-6 next to alpha, beta ~ 0.1-0.9) leaves SLSQP stuck at
        its starting values; with r_s = r / s the problem is well scaled, and since the GARCH recursion is
        scale-equivariant: mu = s mu_s, omega = s^2 omega_s, alpha/beta/nu unchanged, loglik = loglik_s - n log s.
        """
        r_orig = np.asarray(r, float)
        scale = float(np.std(r_orig)) or 1.0
        self.scale_ = scale
        r = r_orig / scale
        v = float(np.var(r))
        m = float(np.mean(r))
        cands = [(0.05, 0.90), (0.10, 0.80), (0.03, 0.95), (0.15, 0.70), (0.08, 0.91)][:max(1, starts)]
        best = None
        for a0, b0 in cands:
            x0 = ([m] if self.mean == "constant" else []) + [v * (1 - a0 - b0), a0, b0] + ([8.0] if self.dist == "t" else [])
            bounds = ([(-10 * abs(m) - 10 * math.sqrt(v), 10 * abs(m) + 10 * math.sqrt(v))] if self.mean == "constant" else [])
            bounds += [(1e-12 * v, 10 * v), (0.0, 1.0), (0.0, 1.0)]
            if self.dist == "t":
                bounds += [(2.05, 500.0)]
            k = 1 if self.mean == "constant" else 0
            cons = [{"type": "ineq", "fun": lambda x, k=k: 1.0 - 1e-6 - x[k + 1] - x[k + 2]}]
            res = optimize.minimize(self._negll, np.array(x0), args=(r,), method="SLSQP", bounds=bounds,
                                    constraints=cons, options={"maxiter": 500, "ftol": 1e-11})
            if best is None or res.fun < best.fun:
                best = res
        self.opt_ = best
        mu, omega, alpha, beta, nu = self._unpack(best.x)
        self.mu_, self.omega_ = float(mu) * scale, float(omega) * scale ** 2
        self.alpha_, self.beta_, self.nu_ = float(alpha), float(beta), nu
        self.loglik_ = -float(best.fun) - r.size * math.log(scale)
        r = r_orig
        e = r - self.mu_
        self.backcast_ = arch_backcast(e)
        self.sigma2_ = garch_filter(e, self.omega_, self.alpha_, self.beta_, self.backcast_)
        self.std_resid_ = e / np.sqrt(self.sigma2_)
        self._last_e2 = float(e[-1] ** 2)
        self._last_s2 = float(self.sigma2_[-1])
        return self

    @property
    def persistence(self) -> float:
        return self.alpha_ + self.beta_

    @property
    def unconditional_variance(self) -> float:
        p = self.persistence
        return self.omega_ / (1 - p) if p < 1 else np.inf

    def variance_path(self, h: int) -> np.ndarray:
        """E[s2_{T+k} | F_T] for k = 1..h."""
        out = np.empty(h)
        out[0] = self.omega_ + self.alpha_ * self._last_e2 + self.beta_ * self._last_s2
        for k in range(1, h):
            out[k] = self.omega_ + self.persistence * out[k - 1]
        return out

    def forecast_sum_normal(self, h: int) -> NormalPred:
        """Normal approximation to the h-period summed return."""
        return NormalPred(h * self.mu_, math.sqrt(float(self.variance_path(h).sum())))

    def simulate(self, h: int, n_paths: int = 2000, rng=None, innovations: str = "fhs") -> np.ndarray:
        """Return paths r_{T+1..T+h}, shape (n_paths, h), by filtered historical simulation."""
        rng = np.random.default_rng(rng)
        if innovations == "fhs":
            z = rng.choice(self.std_resid_, size=(n_paths, h), replace=True)
        elif self.dist == "t":
            nu = self.nu_
            z = rng.standard_t(nu, size=(n_paths, h)) * math.sqrt((nu - 2) / nu)
        else:
            z = rng.standard_normal((n_paths, h))
        r = np.empty((n_paths, h))
        s2 = np.full(n_paths, self.omega_ + self.alpha_ * self._last_e2 + self.beta_ * self._last_s2)
        for k in range(h):
            e = np.sqrt(s2) * z[:, k]
            r[:, k] = self.mu_ + e
            s2 = self.omega_ + self.alpha_ * e ** 2 + self.beta_ * s2
        return r

    def predictive_sum(self, h: int, n_paths: int = 2000, rng=None) -> EmpiricalPred:
        return EmpiricalPred(self.simulate(h, n_paths, rng).sum(axis=1)[None, :])

    def predictive_log_rv(self, h: int, n_paths: int = 2000, rng=None, floor: float = 1e-12) -> EmpiricalPred:
        """Distribution of log(sum of squared returns over the next h days)."""
        paths = self.simulate(h, n_paths, rng)
        return EmpiricalPred(np.log(np.maximum(np.sum(paths ** 2, axis=1), floor))[None, :])


# =================================================================================
# EWMA and rolling windows
# =================================================================================
def ewma_variance(r: np.ndarray, lam: float = 0.94, init_window: int = 30) -> np.ndarray:
    """s2[t] = forecast for day t made at t-1 (so s2[t] uses r[:t])."""
    r = np.asarray(r, float)
    n = r.size
    s2 = np.empty(n + 1)
    s2[0] = float(np.mean(r[:min(init_window, n)] ** 2))
    for t in range(n):
        s2[t + 1] = lam * s2[t] + (1 - lam) * r[t] ** 2
    return s2[1:]   # s2[i] is the forecast for day i+1 made with data through day i


def rolling_mean_std(x: np.ndarray, window: int) -> tuple[float, float]:
    x = np.asarray(x, float)[-window:]
    x = x[np.isfinite(x)]
    return float(np.mean(x)), float(np.std(x, ddof=1)) if x.size > 1 else float("nan")


def normal_from_moments(mean: float, std: float) -> NormalPred:
    return NormalPred(mean, max(std, 1e-12))


def gaussian_interval(mean, std, level):
    q = stats.norm.ppf(0.5 + level / 2)
    return mean - q * std, mean + q * std
