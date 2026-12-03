r"""RQ4: does forecast uncertainty rise before market stress?

Stress onsets are dated from information available at each weekly origin only:

  vol onset   trailing 21-day realised volatility rises above 1.75 x its median over the previous
              52 weeks, after 13 calm weeks (never above 1.25 x that median); re-armed only by another
              13 calm weeks (a first rule using a 10-year 95th percentile found one development-period
              onset and was replaced before the pre-registration);
  dd onset    the market falls 15% below its trailing 252-day high (cumulative log excess
              return), after at least 26 weeks with a drawdown smaller than 5%.

Uncertainty series u_t = log predictive standard deviation of the 21-day return (one per model).
Event study: d_e = u_{t0-1} - u_{t0-9} (the 8-week change before onset t0). Placebo: the same
statistic on every week at least 26 weeks away from any onset; the p-value is the share of
10,000 random placebo samples (same size as the event set) whose mean is >= the event mean.
Early warning: AUC of the 8-week change for "an onset within the next 4 weeks", against the
same statistic computed from trailing realised volatility alone (the benchmark any model must add to).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.build import load


def weekly_market_state(origins: pd.DatetimeIndex) -> pd.DataFrame:
    eq = load("equity_market").set_index("date")
    r = eq["ex_log"]
    rv21 = (r ** 2).rolling(21).sum()
    cum = r.cumsum()
    dd = cum - cum.rolling(252, min_periods=60).max()
    st = pd.DataFrame({"rv21": rv21, "dd": dd}).reindex(origins, method="ffill")
    st["vol"] = np.sqrt(st["rv21"] * 252 / 21)
    return st


def onsets(state: pd.DataFrame, kind: str, calm_weeks: int = 26) -> list[pd.Timestamp]:
    out = []
    if kind == "vol":
        # onset: 21-day vol > 1.75 x its median over the previous 52 weeks, after 13 calm weeks
        # (vol never above 1.25 x that median); re-armed only by another 13 calm weeks
        v = state["vol"]
        med = v.shift(1).rolling(52, min_periods=26).median()
        calm = (v <= 1.25 * med).astype(int)
        run = calm.groupby((calm != calm.shift()).cumsum()).cumsum() * calm
        armed = False
        for i, d in enumerate(v.index):
            if not np.isfinite(med.iloc[i]):
                continue
            if run.iloc[i] >= 13:
                armed = True
            if armed and v.iloc[i] > 1.75 * med.iloc[i]:
                out.append(d)
                armed = False
    elif kind == "dd":
        dd = state["dd"]
        armed, calm = False, 0
        for d, x in dd.items():
            if not np.isfinite(x):
                continue
            calm = calm + 1 if x > np.log(0.95) else 0
            if calm >= calm_weeks:
                armed = True
            if armed and x <= np.log(0.85):
                out.append(d)
                armed, calm = False, 0
    else:
        raise ValueError(kind)
    return out


def event_study(u: pd.Series, events: list[pd.Timestamp], pre: int = 8, window: tuple[int, int] = (-12, 6),
                exclusion: int = 26, n_mc: int = 10000, seed: int = 0) -> dict:
    u = u.dropna()
    idx = {d: i for i, d in enumerate(u.index)}
    ev = [idx[d] for d in events if d in idx and idx[d] - pre - 1 >= 0]
    vals = u.to_numpy()
    delta = vals[pre:] - vals[:-pre]                      # u_t - u_{t-pre}, aligned to t = pre..
    d_full = np.full(len(vals), np.nan)
    d_full[pre:] = delta
    ev_stat = np.array([d_full[i - 1] for i in ev if np.isfinite(d_full[i - 1])])
    far = np.ones(len(vals), dtype=bool)
    for i in ev:
        far[max(0, i - exclusion):i + exclusion] = False
    placebo = d_full[far & np.isfinite(d_full)]
    rng = np.random.default_rng(seed)
    if ev_stat.size == 0 or placebo.size < 10:
        return {"n_events": int(ev_stat.size), "mean_change": np.nan, "pvalue": np.nan}
    sims = rng.choice(placebo, size=(n_mc, ev_stat.size), replace=True).mean(axis=1)
    p = float(np.mean(sims >= ev_stat.mean()))
    path = []
    for k in range(window[0], window[1] + 1):
        xs = [vals[i + k] - vals[i - pre - 1] for i in ev if 0 <= i + k < len(vals)]
        path.append({"week": k, "mean": float(np.mean(xs)) if xs else np.nan, "n": len(xs)})
    return {"n_events": int(ev_stat.size), "mean_change": float(ev_stat.mean()),
            "placebo_mean": float(placebo.mean()), "placebo_sd": float(placebo.std()), "pvalue": p, "path": path}


def auc(score: np.ndarray, label: np.ndarray) -> float:
    ok = np.isfinite(score)
    s, y = score[ok], label[ok].astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(s).rank().to_numpy()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def early_warning(signals: dict[str, pd.Series], events: list[pd.Timestamp], index: pd.DatetimeIndex,
                  horizon: int = 4, pre: int = 8, episode: int = 26, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    pos = {d: i for i, d in enumerate(index)}
    label = np.zeros(len(index), dtype=int)
    exclude = np.zeros(len(index), dtype=bool)
    for d in events:
        if d not in pos:
            continue
        i = pos[d]
        label[max(0, i - horizon):i] = 1
        exclude[i:i + episode] = True
    keep = ~exclude
    rng = np.random.default_rng(seed)
    rows = []
    for name, s in signals.items():
        x = s.reindex(index).to_numpy(float)
        chg = np.full(len(x), np.nan)
        chg[pre:] = x[pre:] - x[:-pre]
        a = auc(chg[keep], label[keep])
        boots = []
        idx = np.where(keep)[0]
        for _ in range(n_boot):
            b = rng.choice(idx, size=idx.size, replace=True)
            boots.append(auc(chg[b], label[b]))
        rows.append({"signal": name, "auc": a, "ci_low": float(np.nanquantile(boots, 0.025)),
                     "ci_high": float(np.nanquantile(boots, 0.975)), "positives": int(label[keep].sum())})
    return pd.DataFrame(rows)


def uncertainty_series(runs: pd.DataFrame) -> dict[str, pd.Series]:
    """log predictive sd per model (and GP/hetGP components) from a stored EQ-chg-h21 run."""
    out = {}
    for m, g in runs.groupby("model"):
        g = g.set_index("origin").sort_index()
        out[f"{m}:sd"] = np.log(g["std"])
        for c in ("d_eps_sd", "d_noise_sd", "d_sigma_next"):
            if c in g and g[c].notna().any():
                out[f"{m}:{c[2:]}"] = np.log(g[c].where(g[c] > 0))
    return out
