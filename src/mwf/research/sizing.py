r"""RQ5: can uncertainty estimates improve position sizing?

One asset: the US equity market (Fama-French Mkt). At each weekly origin t the position w_t
is set from that week's 5-day forecasts (task EQ-chg-h5) and held until the next origin;
P&L = w_t x (simple market excess return between the two origins) - cost x |w_t - w_{t-1}|.

Rules (pre-registered):
  constant        w = 1
  vt:<model>      volatility targeting  w_t = clip( median(sd over the previous 260 weeks) / sd_t , 0, 2 )
  kelly:<model>   mean-variance         m_t = mu_t / sd_t^2,  w_t = clip( m_t / median(m, previous 260 weeks), 0, 2 )
                  (w = 0 when mu_t <= 0; w = 1 while the median is not positive)
The trailing medians make the average exposure close to 1 without looking ahead.
Costs: 2 bp per unit of turnover (base), 10 bp (high). Leverage up to 2x is financed at the
risk-free rate (already in the excess return); no borrowing spread is charged (stated limitation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.build import load
from ..stats import bootstrap_sharpe_diff, sharpe


def holding_returns(origins: pd.DatetimeIndex) -> pd.Series:
    """Simple excess return of the market from each origin's close to the next origin's close."""
    eq = load("equity_market").set_index("date")
    gm = np.log1p(eq["mkt_rf"] + eq["rf"]).cumsum()
    gr = np.log1p(eq["rf"]).cumsum()
    o = pd.DatetimeIndex(origins)
    m0, m1 = gm.reindex(o, method="ffill"), gm.reindex(o, method="ffill").shift(-1)
    r0, r1 = gr.reindex(o, method="ffill"), gr.reindex(o, method="ffill").shift(-1)
    return pd.Series(np.exp(m1.values - m0.values) - np.exp(r1.values - r0.values), index=o)


def trailing_median(x: pd.Series, n: int = 260, min_periods: int = 52) -> pd.Series:
    return x.shift(1).rolling(n, min_periods=min_periods).median()


def vt_weights(sd: pd.Series, cap: float = 2.0) -> pd.Series:
    return (trailing_median(sd) / sd).clip(0, cap)


def kelly_weights(mu: pd.Series, sd: pd.Series, cap: float = 2.0) -> pd.Series:
    m = mu / sd ** 2
    med = trailing_median(m)
    w = (m / med).where(med > 0, 1.0)
    return w.where(mu > 0, 0.0).clip(0, cap)


def backtest(w: pd.Series, ret: pd.Series, cost_bp: float) -> pd.DataFrame:
    w = w.reindex(ret.index)
    turnover = w.diff().abs().fillna(w.abs())
    gross = w * ret
    net = gross - cost_bp * 1e-4 * turnover
    return pd.DataFrame({"w": w, "gross": gross, "net": net, "turnover": turnover})


def summary(bt: pd.DataFrame, periods: float = 52.0) -> dict:
    n = bt["net"].dropna()
    wealth = (1 + n).cumprod()
    dd = float((wealth / wealth.cummax() - 1).min()) if len(wealth) else np.nan
    return {"ann_return": float(n.mean() * periods), "ann_vol": float(n.std() * np.sqrt(periods)),
            "sharpe": sharpe(n.to_numpy(), periods), "max_dd": dd, "avg_w": float(bt["w"].mean()),
            "turnover_pa": float(bt["turnover"].mean() * periods), "n_weeks": int(len(n))}


def run_sizing(fc: pd.DataFrame, models: list[str], cost_bp: float = 2.0) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """fc: stored EQ-chg-h5 forecasts (any stage). Returns the summary table and the per-rule backtests."""
    piv_mu = fc.pivot_table(index="origin", columns="model", values="mean")
    piv_sd = fc.pivot_table(index="origin", columns="model", values="std")
    origins = piv_sd.index.sort_values()
    ret = holding_returns(origins)
    rules: dict[str, pd.Series] = {"constant": pd.Series(1.0, index=origins)}
    for m in models:
        if m not in piv_sd:
            continue
        rules[f"vt:{m}"] = vt_weights(piv_sd[m])
        if m in ("gp", "hetgp", "blr", "ols", "ar"):
            rules[f"kelly:{m}"] = kelly_weights(piv_mu[m], piv_sd[m])
    # common sample: every rule has a weight and the holding return is known
    W = pd.DataFrame(rules)
    ok = W.notna().all(axis=1) & ret.notna()
    W, ret = W[ok], ret[ok]
    bts = {k: backtest(W[k], ret, cost_bp) for k in W}
    rows = []
    for k, bt in bts.items():
        s = summary(bt)
        s["rule"] = k
        if k != "constant":
            t = bootstrap_sharpe_diff(bt["net"].to_numpy(), bts["constant"]["net"].to_numpy(), 52.0, 5000, 8.0, seed=11)
            s.update({"dSharpe_vs_constant": t["diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"], "p_two_sided": t["pvalue"]})
        rows.append(s)
    return pd.DataFrame(rows), bts
