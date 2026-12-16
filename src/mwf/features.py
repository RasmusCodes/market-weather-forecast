r"""Daily series, targets and point-in-time features for the forecasting applications.

Notation (all on the trading-day grid of one series):
  z_t   level (yield in %, spread in %, log price) - only for level series
  r_t   one-day change in target units (bp for yields/spreads, log return for prices/equity)

Targets for horizon h (realised strictly after the origin t):
  change / return:     y_t = r_{t+1} + ... + r_{t+h}              ( = z_{t+h} - z_t )
  log realised var:    y_t = log( r_{t+1}^2 + ... + r_{t+h}^2 )

Features known at the close of day t (HAR-style averages, Corsi 2009):
  rbar_k = mean(r_{t-k+1..t}),  lrv_k = log mean(r_{t-k+1..t}^2)   for k = 1/5/21/63
  dev_252 = z_t - mean(z_{t-251..t}) and z_t for level series.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data.build import load

# series id -> (table, column, kind of daily change, units label)
SERIES = {
    "EQ": ("equity_market", "ex_log", "logret", "log excess return"),
    "UST2Y": ("rates", "ust2y", "bp", "basis points"),
    "UST10Y": ("rates", "ust10y", "bp", "basis points"),
    "BAA10Y": ("credit", "baa10y", "bp", "basis points"),
    "BRENT": ("commodities", "brent", "price", "log return"),
    "HH": ("commodities", "henry_hub", "price", "log return"),
    "SPX": ("spx_daily", "ret_log", "logret", "log return"),
}
LEVEL_SERIES = {"UST2Y", "UST10Y", "BAA10Y", "BRENT", "HH"}
LONG_NAMES = {
    "EQ": "US equity market (Fama-French Mkt-RF)", "UST2Y": "2-year Treasury yield", "UST10Y": "10-year Treasury yield",
    "BAA10Y": "Moody's Baa minus 10-year Treasury spread", "BRENT": "Brent crude oil", "HH": "Henry Hub natural gas",
    "SPX": "S&P 500 index (OptionMetrics)",
}
VAR_FLOOR = 1e-14


@dataclass
class DailySeries:
    sid: str
    dates: pd.DatetimeIndex
    r: np.ndarray
    z: np.ndarray | None
    extra: dict[str, np.ndarray] = field(default_factory=dict)


def clean_start(dates: pd.Series, min_obs: int = 230, before_year: int = 2012) -> pd.Timestamp | None:
    """1 January after the last thinly covered calendar year (< min_obs prices) before `before_year`.

    EIA's Henry Hub file has only ~60-190 prices a year before 2008 and Brent ~130-190 in 1994-98: a
    'one-day change' across such holes is really a multi-day change, so those years are cut. The first,
    partial year of a series does not count as thin.
    """
    d = pd.to_datetime(pd.Series(dates)).sort_values()
    counts = d.groupby(d.dt.year).size()
    years = counts.index[1:]
    thin = [y for y in years if counts[y] < min_obs and y < before_year]
    return None if not thin else pd.Timestamp(f"{max(thin) + 1}-01-01")


SAMPLE_CUTS: dict[str, str] = {}


def load_series(sid: str, end: str | None = None) -> DailySeries:
    """Daily changes of one series; `end` drops every observation after that date (a data vintage)."""
    table, col, kind, _ = SERIES[sid]
    df = load(table)
    df = df[["date", col] + (["iv30_atm", "vix"] if sid == "SPX" else [])].dropna(subset=[col])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)].reset_index(drop=True)
    if sid in ("BRENT", "HH"):
        cut = clean_start(df["date"])
        if cut is not None:
            df = df[df["date"] >= cut].reset_index(drop=True)
            SAMPLE_CUTS[sid] = str(cut.date())
    extra = {}
    if kind == "logret":
        r = df[col].to_numpy(float)
        z = None
        dates = pd.DatetimeIndex(df["date"])
    elif kind == "bp":
        lvl = df[col].to_numpy(float)
        r = np.diff(lvl) * 100.0
        z = lvl[1:]
        dates = pd.DatetimeIndex(df["date"].iloc[1:])
        df = df.iloc[1:].reset_index(drop=True)
    elif kind == "price":
        lp = np.log(df[col].to_numpy(float))
        r = np.diff(lp)
        z = lp[1:]
        dates = pd.DatetimeIndex(df["date"].iloc[1:])
        df = df.iloc[1:].reset_index(drop=True)
    else:
        raise ValueError(kind)
    if sid == "SPX":
        extra["iv30"] = df["iv30_atm"].to_numpy(float)
        extra["vix"] = df["vix"].to_numpy(float) / 100.0
    return DailySeries(sid, dates, r, z, extra)


def rolling_mean(x: np.ndarray, k: int) -> np.ndarray:
    return pd.Series(x).rolling(k, min_periods=k).mean().to_numpy()


def target_sum(r: np.ndarray, h: int) -> np.ndarray:
    """y[t] = r[t+1] + ... + r[t+h]; NaN where the window runs past the data."""
    c = np.concatenate([[0.0], np.cumsum(r)])
    n = r.size
    y = np.full(n, np.nan)
    idx = np.arange(n - h)
    y[idx] = c[idx + h + 1] - c[idx + 1]
    return y


def target_logrv(r: np.ndarray, h: int) -> np.ndarray:
    s = target_sum(r ** 2, h)
    return np.log(np.maximum(s, VAR_FLOOR))


def har_features(ds: DailySeries, kind: str, use_iv: bool = False) -> tuple[np.ndarray, list[str]]:
    r = ds.r
    r2 = r ** 2
    cols, names = [], []
    if kind == "chg":
        for k in (1, 5, 21):
            cols.append(rolling_mean(r, k) if k > 1 else r.copy())
            names.append(f"rbar_{k}")
        for k in (5, 21, 63):
            cols.append(np.log(np.maximum(rolling_mean(r2, k), VAR_FLOOR)))
            names.append(f"lrv_{k}")
        if ds.z is not None:
            cols.append(ds.z - rolling_mean(ds.z, 252))
            names.append("dev_252")
            cols.append(ds.z.copy())
            names.append("level")
    elif kind == "rv":
        for k in (5, 21, 63):
            cols.append(np.log(np.maximum(rolling_mean(r2, k), VAR_FLOOR)))
            names.append(f"lrv_{k}")
        cols.append(rolling_mean(r, 5))
        names.append("rbar_5")
        cols.append(rolling_mean(r, 21))
        names.append("rbar_21")
    else:
        raise ValueError(kind)
    if use_iv:
        iv = ds.extra["iv30"]
        cols.append(np.log(np.maximum(iv ** 2 / 252.0, VAR_FLOOR)))    # implied daily variance, log
        names.append("liv_30")
    return np.column_stack(cols), names


def weekly_origins(dates: pd.DatetimeIndex, start: str, end: str | None = None) -> np.ndarray:
    """Index of the last trading day of each calendar week inside [start, end]."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    iso = dates.isocalendar()
    key = iso["year"].astype(int).to_numpy() * 100 + iso["week"].astype(int).to_numpy()
    last = s.groupby(key).max().to_numpy()
    d = dates[last]
    mask = d >= pd.Timestamp(start)
    if end is not None:
        mask &= d <= pd.Timestamp(end)
    return last[mask]
