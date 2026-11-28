r"""Market-implied (risk-neutral) distributions from the S&P 500 volatility surface.

Breeden & Litzenberger (1978): with undiscounted (forward-measure) call prices
C(K) = E_Q[(S_T - K)^+], differentiating twice in the strike gives the density

    dC/dK   = -Q(S_T > K)
    d2C/dK2 =  q(K).

Steps (each one is plotted in docs/math/09_options.md and in the terminal):
  1. OptionMetrics' 30-day surface gives implied vols at deltas +-10..+-50 with their
     strikes; convert to log-moneyness k = log(K / F) using the 30-day forward F.
  2. Interpolate implied vol in k with a natural cubic spline; hold it flat beyond the
     10-delta points (a common, simple tail choice - the tails are an assumption).
  3. Price calls on a fine uniform strike grid with Black-76: C = F N(d1) - K N(d2).
  4. Second differences of C give q(K); negative values (butterfly arbitrage created by
     the interpolation) are reported and clipped, and the density is renormalised.
  5. Map to the 21-trading-day log return of the index: x = log(K / S_t).

This is a Q (pricing) distribution: it embeds risk premia (investors pay for crash
protection), so it is NOT a forecast of the real-world distribution; the lab scores it
against realised returns precisely to measure that gap. Horizon note: the surface is
30 calendar days, the realised target 21 trading days (30.4 calendar days on average).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import CubicSpline

from .distributions import QUANTILE_LEVELS


def black76_call(F, K, T, sigma):
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    v = sigma * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v ** 2) / v
    return F * stats.norm.cdf(d1) - K * stats.norm.cdf(d1 - v)


def smile_points(day: pd.DataFrame, F: float, min_dk: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    """One implied vol per log-moneyness: OTM puts (delta -45..-10), one ATM point, OTM calls (10..45).

    The +-50-delta put and call sit almost at the same strike (0.0002 apart in k) but quote slightly
    different vols; a spline through both oscillates violently and the density turns negative. They
    are merged into one ATM point, and any two points closer than `min_dk` are averaged.
    """
    d = day.copy()
    d["k"] = np.log(d["impl_strike"] / F)
    puts = d[(d["cp_flag"] == "P") & (d["delta"] > -50)]
    calls = d[(d["cp_flag"] == "C") & (d["delta"] < 50)].copy()
    p50 = d[(d["cp_flag"] == "P") & (d["delta"] == -50)]
    c50 = d[(d["cp_flag"] == "C") & (d["delta"] == 50)]
    # OptionMetrics computes put and call vols with its own dividend/rate estimates, so the two sides can
    # disagree by a few tenths of a vol point at the same strike; that step would be a butterfly arbitrage.
    # Assumption: align the call side to the (more liquid) put side at the money.
    offset = 0.0
    if not p50.empty and not c50.empty:
        offset = float(p50["impl_volatility"].iloc[0] - c50["impl_volatility"].iloc[0])
        calls["impl_volatility"] = calls["impl_volatility"] + offset
    k = list(puts["k"]) + list(calls["k"])
    v = list(puts["impl_volatility"]) + list(calls["impl_volatility"])
    if not p50.empty:
        atm_k = float(np.mean([p50["k"].iloc[0]] + ([c50["k"].iloc[0]] if not c50.empty else [])))
        k.append(atm_k)
        v.append(float(p50["impl_volatility"].iloc[0]))
    order = np.argsort(k)
    k, v = np.asarray(k, float)[order], np.asarray(v, float)[order]
    mk, mv = [k[0]], [[v[0]]]
    for kk, vv in zip(k[1:], v[1:]):
        if kk - mk[-1] < min_dk:
            mv[-1].append(vv)
        else:
            mk.append(kk)
            mv.append([vv])
    return np.asarray(mk), np.asarray([np.mean(x) for x in mv])


def rnd_from_smile(k_pts: np.ndarray, iv_pts: np.ndarray, F: float, T: float, n_grid: int = 4001,
                   k_lo: float = -1.5, k_hi: float = 0.8) -> dict:
    """Density of k = log(S_T / F) implied by a smile sigma(k), in closed form.

    With total variance w(k) = sigma(k)^2 T, the second strike derivative of Black-76 prices gives
    (Gatheral 2006; Gatheral & Jacquier 2014)

        p(k) = g(k) / sqrt(2 pi w) * exp(-d_-^2 / 2),     d_- = -k / sqrt(w) - sqrt(w) / 2,
        g(k) = (1 - k w' / (2 w))^2 - (w'^2 / 4)(1 / w + 1/4) + w'' / 2.

    g < 0 marks butterfly arbitrage. For a flat smile g = 1 and p is the lognormal density.
    The finite-difference route (d2C/dK2 on a grid) agrees but loses digits to cancellation in
    deep in-the-money call prices; the call curve is still returned for plots.
    """
    order = np.argsort(k_pts)
    k_pts, iv_pts = k_pts[order], iv_pts[order]
    # Natural cubic spline inside the quoted range, LINEAR continuation outside: sigma'' = 0 at the ends,
    # so the smile is C2 and the density has no spikes. (Flat wings create a kink; a clamped spline
    # overshoots where the skew is steep; both made the density negative on real surfaces.)
    spline = CubicSpline(k_pts, iv_pts, bc_type="natural")
    k = np.linspace(k_lo, k_hi, n_grid)
    k0, k1 = k_pts[0], k_pts[-1]
    sl0, sl1 = float(spline(k0, 1)), float(spline(k1, 1))
    kc = np.clip(k, k0, k1)
    s = np.where(k < k0, iv_pts[0] + sl0 * (k - k0), np.where(k > k1, iv_pts[-1] + sl1 * (k - k1), spline(kc)))
    s1 = np.where(k < k0, sl0, np.where(k > k1, sl1, spline(kc, 1)))
    s2 = np.where((k < k0) | (k > k1), 0.0, spline(kc, 2))
    floor = max(0.25 * float(iv_pts.min()), 0.01)        # far-tail floor keeps sigma positive
    low = s < floor
    s = np.where(low, floor, s)
    s1 = np.where(low, 0.0, s1)
    s2 = np.where(low, 0.0, s2)
    w = s ** 2 * T
    w1 = 2.0 * s * s1 * T
    w2 = 2.0 * T * (s1 ** 2 + s * s2)
    g = (1.0 - k * w1 / (2.0 * w)) ** 2 - (w1 ** 2 / 4.0) * (1.0 / w + 0.25) + w2 / 2.0
    dm = -k / np.sqrt(w) - np.sqrt(w) / 2.0
    p = g / np.sqrt(2.0 * np.pi * w) * np.exp(-0.5 * dm ** 2)
    dk = k[1] - k[0]
    neg_mass = float(-np.sum(np.minimum(p, 0.0)) * dk)
    raw_mass = float(np.sum(p) * dk)
    p = np.maximum(p, 0.0)
    p /= np.sum(p) * dk
    cdf = np.clip(np.cumsum(p) * dk, 0.0, 1.0)
    K = F * np.exp(k)
    C = black76_call(F, K, T, s)
    return {"k": k, "K": K, "iv": s, "C": C, "pdf_k": p, "cdf": cdf, "g": g, "neg_mass": neg_mass,
            "raw_mass": raw_mass, "mean_K": float(np.sum(K * p) * dk), "F": F, "k_pts": k_pts, "iv_pts": iv_pts,
            "arb_points": int(np.sum(g < 0))}


def rnd_summary(rnd: dict, S: float, y: float | None) -> dict:
    """Distribution of x = log(S_T / S_t) = k + log(F / S_t): moments, quantiles, PIT and CRPS of the realised x."""
    x = rnd["k"] + math.log(rnd["F"] / S)
    dx = np.gradient(x)
    pdf_x = rnd["pdf_k"]
    w = pdf_x * dx
    w /= w.sum()
    mean = float(np.sum(w * x))
    sd = float(math.sqrt(max(np.sum(w * (x - mean) ** 2), 0.0)))
    skew = float(np.sum(w * (x - mean) ** 3) / sd ** 3) if sd > 0 else float("nan")
    cdf = np.cumsum(w)
    out = {"mean": mean, "std": sd, "skew": skew}
    for q in QUANTILE_LEVELS:
        out[f"q{q:.3f}"] = float(np.interp(q, cdf, x))
    if y is not None and np.isfinite(y):
        out["y"] = float(y)
        out["pit"] = float(np.interp(y, x, cdf))
        H = (x >= y).astype(float)
        out["crps"] = float(np.sum((cdf - H) ** 2 * dx))
    else:
        out.update({"y": np.nan, "pit": np.nan, "crps": np.nan})
    out["logscore"] = float(-np.log(max(np.interp(y, x, pdf_x), 1e-300))) if (y is not None and np.isfinite(y)) else np.nan
    return out


def rnd_forecasts(stage_origins_dates: pd.DatetimeIndex, h: int = 21, T: float = 30 / 365.0) -> pd.DataFrame:
    """Risk-neutral forecasts of the h-day S&P 500 log return at the given origins (rows in the walk-forward schema)."""
    from .data.build import load
    from .features import load_series, target_sum

    daily = load("spx_daily").set_index("date")
    smile = load("spx_smile30")
    by_day = {d: g for d, g in smile.groupby("date")}
    ds = load_series("SPX")
    y = target_sum(ds.r, h)
    pos = {d: i for i, d in enumerate(ds.dates)}
    rows = []
    for d in stage_origins_dates:
        if d not in by_day or d not in daily.index or d not in pos:
            continue
        F = float(daily.at[d, "fwd30"])
        S = float(daily.at[d, "close"])
        if not (np.isfinite(F) and np.isfinite(S)):
            continue
        k_pts, iv_pts = smile_points(by_day[d], F)
        if k_pts.size < 8:
            continue
        rnd = rnd_from_smile(k_pts, iv_pts, F, T)
        i = pos[d]
        summ = rnd_summary(rnd, S, y[i])
        end = ds.dates[i + h] if i + h < len(ds.dates) else pd.NaT
        summ.update({"task": f"SPX-chg-h{h}", "series": "SPX", "kind": "chg", "h": h, "model": "rnd", "family": "options",
                     "dist": "grid", "origin": d, "target_end": end, "d_neg_mass": rnd["neg_mass"],
                     "d_mean_gap": rnd["mean_K"] / F - 1.0})
        rows.append(summ)
    return pd.DataFrame(rows)
