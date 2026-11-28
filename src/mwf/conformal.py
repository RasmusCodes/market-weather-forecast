r"""Conformal prediction from scratch: intervals with a coverage guarantee.

Split conformal (Vovk et al. 2005; Lei et al. 2018). Given n calibration
points with conformity scores s_i = |y_i - yhat_i| that are exchangeable with
the next score s_{n+1}, the rank of s_{n+1} among all n+1 scores is uniform,
so with

    q = the ceil((n+1)(1-a))-th smallest of s_1..s_n

the interval yhat_{n+1} +/- q contains y_{n+1} with probability >= 1 - a
(and < 1 - a + 1/(n+1) without ties). No model assumption at all - only
exchangeability, which time series violate.

Normalised (studentised) scores s_i = |y_i - yhat_i| / sigma_i make the
width follow a model's own uncertainty estimate: yhat +/- q * sigma.

Adaptive conformal inference (ACI, Gibbs & Candes 2021) drops the
exchangeability requirement. It tracks a working miss level a_t:

    a_{t+1} = a_t + gamma (a - err_t),   err_t = 1{y_t outside its interval}

Summing the update over T steps gives |mean(err) - a| <= (max(a_1, 1 - a_1) + gamma) / (gamma T),
so long-run coverage converges to 1 - a for ANY data sequence - even an
adversarial one - at the price of intervals whose width can jump.

Conformal predictive distributions turn the calibration residuals into a whole
distribution: F(y) = share of {yhat + r_i} at or below y, which gives CRPS and
PIT values for conformal methods too.

Multi-step note: an h-step forecast made at origin t is only scored at t + h,
so every calibration set and every ACI update uses residuals realised by the
origin - never later ones (see `conformalize_stream`).
"""
from __future__ import annotations

import math

import numpy as np

from .distributions import EmpiricalPred


def conformal_quantile(scores, alpha: float) -> float:
    """ceil((n+1)(1-alpha))-th smallest score; +inf when that rank exceeds n."""
    s = np.sort(np.asarray(scores, float)[np.isfinite(scores)])
    n = s.size
    if n == 0:
        return math.inf
    if alpha >= 1.0:
        return 0.0
    if alpha <= 0.0:
        return math.inf
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return math.inf
    return float(s[max(k, 1) - 1])


class SplitConformal:
    """Symmetric absolute-residual intervals, optionally normalised by a scale estimate."""

    def __init__(self, normalized: bool = False):
        self.normalized = normalized

    def fit(self, y, yhat, scale=None) -> "SplitConformal":
        y, yhat = np.asarray(y, float), np.asarray(yhat, float)
        r = np.abs(y - yhat)
        if self.normalized:
            if scale is None:
                raise ValueError("normalised scores need a scale")
            r = r / np.asarray(scale, float)
        self.scores_ = r[np.isfinite(r)]
        return self

    def interval(self, yhat, alpha: float, scale=None) -> tuple[np.ndarray, np.ndarray]:
        q = conformal_quantile(self.scores_, alpha)
        w = q * (np.asarray(scale, float) if self.normalized else 1.0)
        yhat = np.asarray(yhat, float)
        return yhat - w, yhat + w


class ACI:
    """Adaptive conformal inference around any point forecast (one target level)."""

    def __init__(self, alpha: float = 0.1, gamma: float = 0.005, normalized: bool = False):
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.normalized = normalized
        self.alpha_t = float(alpha)
        self.path_: list[float] = []

    def interval(self, yhat: float, scores, scale: float = 1.0) -> tuple[float, float]:
        q = conformal_quantile(scores, self.alpha_t)
        w = q * (scale if self.normalized else 1.0)
        return yhat - w, yhat + w

    def update(self, y: float, lo: float, hi: float) -> None:
        err = 0.0 if (lo < y < hi) else 1.0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - err), 0.0, 1.0))
        self.path_.append(self.alpha_t)


def predictive_from_residuals(yhat: float, residuals, scale: float | None = None) -> EmpiricalPred:
    """Conformal predictive distribution: yhat + r_i (or yhat + scale * standardised r_i)."""
    r = np.asarray(residuals, float)
    r = r[np.isfinite(r)]
    s = yhat + (r if scale is None else scale * r)
    return EmpiricalPred(s[None, :])


def conformalize_stream(origin_idx: np.ndarray, realized_idx: np.ndarray, y: np.ndarray, yhat: np.ndarray,
                        scale: np.ndarray | None, levels=(0.5, 0.8, 0.9, 0.95), window: int = 250,
                        min_calib: int = 30, method: str = "split", gamma: float = 0.005) -> dict[str, np.ndarray]:
    """Wrap a stream of out-of-sample forecasts with conformal intervals, without look-ahead.

    origin_idx[i]   time index at which forecast i was made
    realized_idx[i] time index at which y[i] became known (origin + horizon)
    For forecast i only residuals j with realized_idx[j] <= origin_idx[i] are used
    (the most recent `window` of them). method: 'split' | 'normalized' | 'aci'
    (ACI uses normalised scores if `scale` is given). Returns lower/upper per level,
    PIT and CRPS of the conformal predictive distribution.
    """
    n = len(y)
    order = np.argsort(origin_idx, kind="stable")
    resid = y - yhat
    use_scale = scale is not None and method in ("normalized", "aci")
    std_resid = resid / scale if use_scale else resid
    out = {f"lo{lv:.2f}": np.full(n, np.nan) for lv in levels}
    out.update({f"hi{lv:.2f}": np.full(n, np.nan) for lv in levels})
    out["pit"] = np.full(n, np.nan)
    out["crps"] = np.full(n, np.nan)
    out["n_calib"] = np.zeros(n, dtype=int)
    acis = {lv: ACI(1 - lv, gamma, normalized=use_scale) for lv in levels}
    pending: dict[float, list] = {lv: [] for lv in levels}   # (realized_idx, y, lo, hi) awaiting the ACI update
    real_sorted = np.argsort(realized_idx, kind="stable")
    for i in order:
        t = origin_idx[i]
        known = real_sorted[realized_idx[real_sorted] <= t]
        known = known[np.isfinite(resid[known])]
        if known.size > window:
            known = known[np.argsort(realized_idx[known], kind="stable")][-window:]
        out["n_calib"][i] = known.size
        if method == "aci":
            for lv in levels:
                still = []
                for (ri, yy, lo, hi) in pending[lv]:
                    if ri <= t:
                        acis[lv].update(yy, lo, hi)
                    else:
                        still.append((ri, yy, lo, hi))
                pending[lv] = still
        if known.size < min_calib or not np.isfinite(yhat[i]):
            continue
        sc = std_resid[known]
        s_i = scale[i] if use_scale else 1.0
        for lv in levels:
            if method == "aci":
                lo, hi = acis[lv].interval(yhat[i], np.abs(sc), s_i)
                pending[lv].append((realized_idx[i], y[i], lo, hi))
            else:
                q = conformal_quantile(np.abs(sc), 1 - lv)
                w = q * s_i
                lo, hi = yhat[i] - w, yhat[i] + w
            out[f"lo{lv:.2f}"][i] = lo
            out[f"hi{lv:.2f}"][i] = hi
        if np.isfinite(y[i]):
            pred = predictive_from_residuals(yhat[i], sc, s_i if use_scale else None)
            out["pit"][i] = pred.cdf(y[i])[0]
            out["crps"][i] = pred.crps(y[i])[0]
    return out
