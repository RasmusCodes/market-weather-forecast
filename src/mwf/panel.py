r"""Cross-sectional (panel) forecasting: revenue growth and earnings profitability.

Revenue growth (49 US semiconductor companies, quarterly, SEC filings):
  y = log(revenue_t / revenue_{t-1}) first reported, forecast at the last close
  before the earnings release. History-only models are compared with management
  guidance (the company's own forecast, made before the quarter ends) - the
  revenue-growth analogue of implied volatility.

Earnings variable (S&P 500 members, annual, Compustat):
  y = ROA_{t+1} = income before extraordinary items / total assets, clipped to [-1, 1].
  Profitability mean-reverts, and faster for losses and extreme values
  (Fama & French 2000) - a non-linearity a GP can learn without being told.

Walk-forward by period (quarter / year); training rows must have their target
realised before the period's origin; features are standardised on training
rows only.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd

from .bayes import ConjugateBayesianRegression
from .data.build import load
from .distributions import NormalPred, StudentTPred
from .gp import GaussianProcessRegressor
from .kernels import make_kernel
from .linear import OLS

# g_mean4 is NOT a feature: with log growth rates g_yoy1 = 4 * g_mean4 exactly, which makes OLS singular
SEMIS_FEATURES = ["g_seq1", "g_seq2", "g_yoy1", "seas_g1", "seas_g_avg", "g_std8", "log_rev_l1", "days_ratio"]
ROA_FEATURES = ["roa", "roa_l1", "log_at", "sales_growth"]
# The semis test stage ends with the registered data vintage (last origin 2026-11-10 21:00 UTC), so a newer panel
# download cannot add holdout quarters (see walkforward.REGISTERED_DATA_END).
PANEL_STAGES = {
    "semis": {"dev": ("2013-01-01", "2020-12-31"), "test": ("2021-01-01", "2026-11-10 23:59:59")},
    "roa": {"dev": (1980, 2004), "test": (2005, 2023)},
}


def semis_frame() -> pd.DataFrame:
    p = load("semis")
    p = p[(p["eligible"] == True) & p["y_rev"].notna()].copy()  # noqa: E712
    p = p.dropna(subset=SEMIS_FEATURES)
    p["origin"] = pd.to_datetime(p["origin_utc"], utc=True).dt.tz_convert(None)
    p["realized"] = pd.to_datetime(p["release_utc"], utc=True).dt.tz_convert(None)
    p["period"] = p["origin"].dt.to_period("Q")
    p["guid_ok"] = (p["has_guid"] == True) & p["guid_g"].notna()  # noqa: E712
    return p.sort_values("origin").reset_index(drop=True)


def roa_frame() -> pd.DataFrame:
    f = load("compustat_roa")
    f = f.dropna(subset=ROA_FEATURES + ["roa_next"]).copy()
    f["period"] = f["date"].dt.year
    return f.sort_values("date").reset_index(drop=True)


def _std(X):
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


class PanelGP:
    """GP regression on the most recent `max_rows` training rows; hyperparameters warm-started each period."""

    def __init__(self, kernel: str = "matern52", max_rows: int = 600, seed: int = 0):
        self.kernel, self.max_rows, self.seed = kernel, max_rows, seed
        self.gp = None

    def fit_predict(self, Xtr, ytr, Xte):
        Xtr, ytr = Xtr[-self.max_rows:], ytr[-self.max_rows:]
        mu, sd = _std(Xtr)
        ym, ys = float(ytr.mean()), float(ytr.std()) or 1.0
        Xs, yn = (Xtr - mu) / sd, (ytr - ym) / ys
        if self.gp is None:
            gp = GaussianProcessRegressor(make_kernel(self.kernel, Xtr.shape[1], length_scale=2.0), noise_variance=0.5,
                                          noise_bounds=(1e-3, 5.0), normalize_y=False, n_restarts=1, random_state=self.seed)
        else:
            gp = GaussianProcessRegressor(copy.deepcopy(self.gp.kernel), noise_variance=self.gp.noise_variance,
                                          noise_bounds=(1e-3, 5.0), normalize_y=False, n_restarts=0)
        self.gp = gp.fit(Xs, yn)
        m, s = self.gp.predict((Xte - mu) / sd, return_std=True, include_noise=True)
        _, sf = self.gp.predict((Xte - mu) / sd, return_std=True)
        return NormalPred(ym + ys * m, ys * s), ys * sf


def _rms(e):
    e = e[np.isfinite(e)]
    return math.sqrt(float(np.mean(e ** 2))) if e.size else float("nan")


def run_panel(app: str, stage: str, gp_kernel: str = "matern52", seed: int = 20261127,
              train_years: int | None = None) -> pd.DataFrame:
    if app == "semis":
        df = semis_frame()
        feats, target = SEMIS_FEATURES, "y_rev"
        naive_col, roll_col = "seas_g1", "g_mean4"
        start, end = PANEL_STAGES["semis"][stage]
        df = df[df["origin"] <= pd.Timestamp(end)]        # nothing after the stage's end, not even in its last quarter
        periods = sorted(df.loc[df["origin"] >= start, "period"].unique())
    elif app == "roa":
        df = roa_frame()
        df["roll_point"] = 0.5 * (df["roa"] + df["roa_l1"])
        feats, target = ROA_FEATURES, "roa_next"
        naive_col, roll_col = "roa", "roll_point"
        y0, y1 = PANEL_STAGES["roa"][stage]
        periods = list(range(y0, y1 + 1))
        train_years = train_years or 5
    else:
        raise ValueError(app)
    gp = PanelGP(gp_kernel, max_rows=600 if app == "semis" else 800, seed=seed)
    out = []
    for per in periods:
        te = df[df["period"] == per]
        if te.empty:
            continue
        if app == "semis":
            cutoff = te["origin"].min()
            tr = df[df["realized"] < cutoff]
        else:
            tr = df[(df["period"] <= per - 1) & (df["period"] >= per - train_years)]
        if len(tr) < 100:
            continue
        Xtr, ytr = tr[feats].to_numpy(float), tr[target].to_numpy(float)
        Xte, yte = te[feats].to_numpy(float), te[target].to_numpy(float)
        preds: dict[str, tuple] = {}
        # naive / rolling: point from a rule, spread from the rule's own training errors
        for name, col in (("naive", naive_col), ("rolling", roll_col)):
            s = _rms(ytr - tr[col].to_numpy(float))
            preds[name] = (NormalPred(te[col].to_numpy(float), s), None)
        mu, sd = _std(Xtr)
        ols = OLS().fit((Xtr - mu) / sd, ytr)
        m, se = ols.predict((Xte - mu) / sd, return_std=True)
        preds["ols"] = (StudentTPred(m, se, ols.df_resid_), None)
        blr = ConjugateBayesianRegression(prior="ridge", tau2=1.0, a0=1e-2, b0=1e-2).fit((Xtr - mu) / sd, ytr)
        preds["blr"] = (blr.predictive((Xte - mu) / sd), None)
        gpp, eps = gp.fit_predict(Xtr, ytr, Xte)
        preds["gp"] = (gpp, eps)
        if app == "semis":
            g_tr = tr[tr["guid_ok"]]
            s = _rms(g_tr[target].to_numpy(float) - g_tr["guid_g"].to_numpy(float))
            gmask = te["guid_ok"].to_numpy()
            gp_mean = np.where(gmask, te["guid_g"].to_numpy(float), np.nan)
            preds["guidance"] = (NormalPred(np.nan_to_num(gp_mean), s), None)
        for name, (pred, eps) in preds.items():
            summ = pred.summary(yte)
            frame = pd.DataFrame(summ)
            frame["model"] = name
            frame["period"] = str(per)
            frame["origin"] = te["origin"].to_numpy() if app == "semis" else pd.Timestamp(f"{per + 1}-06-30")
            frame["firm"] = te["ticker"].to_numpy() if app == "semis" else te["gvkey"].to_numpy()
            frame["n_train"] = len(tr)
            if eps is not None:
                frame["d_eps_sd"] = eps
            if app == "semis":
                frame["guid_ok"] = te["guid_ok"].to_numpy()
                frame["guid_width"] = te["guid_width"].to_numpy(float)
                if name == "guidance":
                    frame = frame[frame["guid_ok"]]
            out.append(frame)
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "app", app)
    res.insert(1, "stage", stage)
    return res
