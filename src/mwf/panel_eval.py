"""Scoring the panel applications (many firms per origin).

Comparisons use the rows (period, firm) where every compared model has a
forecast. Cross-sectional errors are correlated within a period, so the
Diebold-Mariano test runs on PERIOD-AVERAGED CRPS differences (one number per
quarter or year).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats as S
from .conformal import conformal_quantile
from .distributions import EmpiricalPred
from .evaluate import LEVELS, QCOLS
from .scoring import interval_score
from .walkforward import RESULTS


def load_panel(stage: str, app: str) -> pd.DataFrame:
    return pd.read_parquet(RESULTS / "runs" / stage / f"panel__{app}.parquet")


def conformal_panel(frames: list[pd.DataFrame], base: str, name: str, window_periods: int = 8,
                    min_rows: int = 100) -> pd.DataFrame:
    """Normalised split conformal around `base`, calibrated on residuals of EARLIER periods only."""
    df = pd.concat(frames, ignore_index=True)
    b = df[df["model"] == base].copy()
    periods = sorted(b["period"].unique(), key=lambda p: pd.Period(p) if "Q" in str(p) else int(p))
    out = []
    for i, per in enumerate(periods):
        cal = b[b["period"].isin(periods[max(0, i - window_periods):i])]
        cal = cal[cal["y"].notna()]
        cur = b[b["period"] == per].copy()
        if len(cal) < min_rows:
            continue
        sc = ((cal["y"] - cal["mean"]) / cal["std"]).to_numpy(float)
        cur["model"] = name
        cur["family"] = "conformal"
        for lv in LEVELS:
            q = conformal_quantile(np.abs(sc), 1 - lv)
            lo, hi = QCOLS[lv]
            cur[lo] = cur["mean"] - q * cur["std"]
            cur[hi] = cur["mean"] + q * cur["std"]
        pit, crps = [], []
        for m, s, y in zip(cur["mean"].to_numpy(float), cur["std"].to_numpy(float), cur["y"].to_numpy(float)):
            pred = EmpiricalPred((m + s * sc)[None, :])
            pit.append(pred.cdf(y)[0])
            crps.append(pred.crps(y)[0])
        cur["pit"] = pit
        cur["crps"] = crps
        cur["logscore"] = np.nan
        out.append(cur)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def panel_table(df: pd.DataFrame, models: list[str], baseline: str = "naive", label: str = "") -> pd.DataFrame:
    d = df[df["model"].isin(models) & df["y"].notna() & df["crps"].notna()].copy()
    d["key"] = d["period"].astype(str) + "|" + d["firm"].astype(str)
    cnt = d.groupby("key")["model"].nunique()
    d = d[d["key"].isin(cnt.index[cnt == len(models)])]
    if d.empty:
        return pd.DataFrame()
    per = d.pivot_table(index="period", columns="model", values="crps", aggfunc="mean")
    base_mean = float(d.loc[d["model"] == baseline, "crps"].mean()) if baseline in models else None
    rows = []
    for m in models:
        g = d[d["model"] == m]
        r = {"table": label, "model": m, "n": int(len(g)), "periods": int(g["period"].nunique()),
             "crps": float(g["crps"].mean()), "logscore": float(g["logscore"].mean()),
             "rmse": float(np.sqrt(np.mean((g["y"] - g["mean"]) ** 2))), "mean_std": float(g["std"].mean()),
             "pit_mean": float(g["pit"].mean())}
        for lv in LEVELS:
            lo, hi = QCOLS[lv]
            r[f"cov{int(lv * 100)}"] = float(((g["y"] >= g[lo]) & (g["y"] <= g[hi])).mean())
            r[f"width{int(lv * 100)}"] = float((g[hi] - g[lo]).mean())
        r["is90"] = float(interval_score(g["y"], g["q0.050"], g["q0.950"], 0.10).mean())
        r["ks_p"] = S.ks_uniform(g["pit"].to_numpy(float))["pvalue"]
        if base_mean and m != baseline:
            res = S.diebold_mariano(per[m].to_numpy(), per[baseline].to_numpy(), h=2, lags=1)
            r["skill_vs_naive"] = 1 - r["crps"] / base_mean
            r["dm_vs_naive"], r["dm_vs_naive_p"] = res["stat"], res["pvalue"]
        elif m == baseline:
            r["skill_vs_naive"] = 0.0
        rows.append(r)
    out = pd.DataFrame(rows)
    simple = out[out["model"].isin(["naive", "rolling", "ols"])]
    if not simple.empty:
        best = simple.loc[simple["crps"].idxmin(), "model"]
        out["best_simple"] = best
        for i, r in out.iterrows():
            if r["model"] != best:
                res = S.diebold_mariano(per[r["model"]].to_numpy(), per[best].to_numpy(), h=2, lags=1)
                out.loc[i, "dm_vs_best_simple"], out.loc[i, "dm_vs_best_simple_p"] = res["stat"], res["pvalue"]
    return out


def evaluate_panels(stage: str, prior_stages: tuple[str, ...] = ()) -> pd.DataFrame:
    tables = []
    for app in ("semis", "roa"):
        p = RESULTS / "runs" / stage / f"panel__{app}.parquet"
        if not p.exists():
            continue
        frames = [load_panel(s, app) for s in prior_stages if (RESULTS / "runs" / s / f"panel__{app}.parquet").exists()]
        cur = load_panel(stage, app)
        allf = frames + [cur]
        conf = [conformal_panel(allf, "gp", "gp+cp")]
        if app == "semis":
            conf.append(conformal_panel(allf, "guidance", "guidance+cp"))
        conf = [c[c["period"].isin(cur["period"].unique())] for c in conf if not c.empty]
        full = pd.concat([cur] + conf, ignore_index=True)
        hist_models = ["naive", "rolling", "ols", "blr", "gp", "gp+cp"]
        t = panel_table(full, hist_models, label=f"{app}:all")
        t.insert(0, "app", app)
        tables.append(t)
        if app == "semis":
            g = full[full["guid_ok"] == True]  # noqa: E712
            t2 = panel_table(g, hist_models + ["guidance", "guidance+cp"], label="semis:guided")
            t2.insert(0, "app", app)
            tables.append(t2)
    out = pd.concat(tables, ignore_index=True)
    out.insert(0, "stage", stage)
    return out
