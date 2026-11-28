r"""Scoring stored walk-forward forecasts: accuracy, calibration, significance, conformal wrappers.

Comparisons are made on the COMMON origins of a task (every compared model has
a forecast and the target is realised), so no model is flattered by a shorter
or easier sample.

Overlap: with weekly origins and an h-day target, consecutive forecast errors
share max(h - 5, 0) days, so Diebold-Mariano statistics use Newey-West with
ceil(h / 5) lags.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as S
from .conformal import conformalize_stream
from .scoring import interval_score, qlike
from .walkforward import RESULTS

LEVELS = (0.5, 0.8, 0.9, 0.95)
QCOLS = {0.5: ("q0.250", "q0.750"), 0.8: ("q0.100", "q0.900"), 0.9: ("q0.050", "q0.950"), 0.95: ("q0.025", "q0.975")}
CONFORMAL = {"gp+cp": ("gp", "normalized"), "gp+aci": ("gp", "aci"), "ar+cp": ("ar", "split")}


def load_runs(stage: str, suite: str = "main") -> dict[str, pd.DataFrame]:
    out = {}
    folder = RESULTS / "runs" / stage
    for p in sorted(folder.glob("*.parquet")):
        name = p.stem
        if name.startswith("panel__"):
            continue
        if suite == "main" and "__" in name:
            continue
        if suite != "main" and not name.startswith(f"{suite}__"):
            continue
        out[name.split("__")[-1]] = pd.read_parquet(p)
    return out


def dm_lags(h: int) -> int:
    return int(math.ceil(h / 5.0))


def add_conformal(frames: list[pd.DataFrame], window: int = 260, min_calib: int = 52, gamma: float = 0.01) -> pd.DataFrame:
    """Conformal wrappers over the concatenated stages (earlier OOS forecasts calibrate later ones)."""
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for cname, (base, method) in CONFORMAL.items():
        b = df[df["model"] == base].sort_values("origin").reset_index(drop=True)
        if b.empty:
            continue
        origin_ns = b["origin"].astype("int64").to_numpy()
        real_ns = b["target_end"].astype("int64").to_numpy()
        real_ns = np.where(b["target_end"].isna(), np.iinfo(np.int64).max, real_ns)
        y = b["y"].to_numpy(float)
        scale = b["std"].to_numpy(float) if method != "split" else None
        res = conformalize_stream(origin_ns, real_ns, y, b["mean"].to_numpy(float), scale, LEVELS, window, min_calib,
                                  method="aci" if method == "aci" else ("normalized" if method == "normalized" else "split"),
                                  gamma=gamma)
        c = b[["task", "series", "kind", "h", "origin", "target_end", "y", "mean"]].copy()
        c["model"] = cname
        c["family"] = "conformal"
        c["dist"] = "empirical"
        for lv in LEVELS:
            lo, hi = QCOLS[lv]
            c[lo] = res[f"lo{lv:.2f}"]
            c[hi] = res[f"hi{lv:.2f}"]
        c["pit"] = res["pit"]
        c["crps"] = res["crps"]
        c["logscore"] = np.nan
        c["std"] = (c["q0.950"] - c["q0.050"]) / (2 * 1.6449)
        c["n_calib"] = res["n_calib"]
        rows.append(c)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def common_origins(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    d = df[df["model"].isin(models) & df["y"].notna() & df["crps"].notna()]
    counts = d.groupby("origin")["model"].nunique()
    keep = counts.index[counts == len(models)]
    return d[d["origin"].isin(keep)]


def model_metrics(d: pd.DataFrame, h: int, kind: str) -> dict:
    out = {"n": int(len(d)), "crps": float(d["crps"].mean()), "logscore": float(d["logscore"].mean()),
           "rmse": float(np.sqrt(np.mean((d["y"] - d["mean"]) ** 2))), "mae": float(np.mean(np.abs(d["y"] - d["mean"]))),
           "mean_std": float(d["std"].mean()), "pit_mean": float(d["pit"].mean())}
    for lv in LEVELS:
        lo, hi = QCOLS[lv]
        inside = (d["y"] >= d[lo]) & (d["y"] <= d[hi])
        out[f"cov{int(lv * 100)}"] = float(inside.mean())
        out[f"width{int(lv * 100)}"] = float((d[hi] - d[lo]).mean())
    out["is90"] = float(interval_score(d["y"], d["q0.050"], d["q0.950"], 0.10).mean())
    miss90 = (~((d["y"] >= d["q0.050"]) & (d["y"] <= d["q0.950"]))).astype(float).to_numpy()
    k = S.kupiec_pof(miss90, 0.10)
    c = S.christoffersen(miss90, 0.10)
    out["kupiec90_p"] = k["pvalue"]
    out["indep90_p"] = c["p_ind"]
    pit = d["pit"].to_numpy(float)
    out["ks_p"] = S.ks_uniform(pit)["pvalue"]
    out["berkowitz_p"] = S.berkowitz(pit)["pvalue"]
    if kind == "rv" and "ev" in d and d["ev"].notna().any():
        rv = np.exp(d["y"].to_numpy(float))
        ev = d["ev"].to_numpy(float)
        ok = np.isfinite(ev) & (ev > 0)
        out["qlike"] = float(np.mean(qlike(rv[ok], ev[ok]))) if ok.any() else float("nan")
    return out


def task_table(df: pd.DataFrame, models: list[str] | None = None, baseline: str = "naive") -> pd.DataFrame:
    """Per-model metrics on common origins, skill vs the baseline and DM tests on CRPS."""
    task = df["task"].iloc[0]
    h = int(df["h"].iloc[0])
    kind = df["kind"].iloc[0]
    models = models or sorted(df["model"].unique())
    d = common_origins(df, models)
    if d.empty:
        return pd.DataFrame()
    piv = d.pivot_table(index="origin", columns="model", values="crps")
    base = piv[baseline] if baseline in piv else None
    rows = []
    for m in models:
        dm_ = d[d["model"] == m].sort_values("origin")
        met = model_metrics(dm_, h, kind)
        met.update({"task": task, "series": df["series"].iloc[0], "kind": kind, "h": h, "model": m,
                    "family": dm_["family"].iloc[0], "start": str(dm_["origin"].min().date()),
                    "end": str(dm_["origin"].max().date())})
        if base is not None and m != baseline:
            res = S.diebold_mariano(piv[m].to_numpy(), base.to_numpy(), h=dm_lags(h) + 1, lags=dm_lags(h))
            met["skill_vs_naive"] = 1.0 - met["crps"] / float(base.mean())
            met["dm_vs_naive"] = res["stat"]
            met["dm_vs_naive_p"] = res["pvalue"]
        elif m == baseline:
            met["skill_vs_naive"] = 0.0
        rows.append(met)
    out = pd.DataFrame(rows)
    # best simple baseline (naive / rolling / ar / garch) on this task: what complex models must beat
    simple = out[out["model"].isin(["naive", "rolling", "ar", "garch", "ewma"])]
    if not simple.empty:
        best = simple.loc[simple["crps"].idxmin(), "model"]
        out["best_simple"] = best
        for i, r in out.iterrows():
            if r["model"] == best:
                continue
            res = S.diebold_mariano(piv[r["model"]].to_numpy(), piv[best].to_numpy(), h=dm_lags(h) + 1, lags=dm_lags(h))
            out.loc[i, "dm_vs_best_simple"] = res["stat"]
            out.loc[i, "dm_vs_best_simple_p"] = res["pvalue"]
    return out


def evaluate_stage(stage: str, with_conformal: bool = True, prior_stages: tuple[str, ...] = ()) -> pd.DataFrame:
    runs = load_runs(stage)
    tables = []
    for task, df in runs.items():
        frames = [df]
        if with_conformal:
            earlier = [load_runs(s).get(task) for s in prior_stages]
            earlier = [e for e in earlier if e is not None]
            conf = add_conformal(earlier + [df])
            if not conf.empty:
                conf = conf[conf["origin"].isin(df["origin"].unique())]
                frames.append(conf)
        full = pd.concat(frames, ignore_index=True)
        t = task_table(full)
        if not t.empty:
            t.insert(0, "stage", stage)
            tables.append(t)
    return pd.concat(tables, ignore_index=True)


def write_metrics(table: pd.DataFrame, name: str) -> Path:
    out = RESULTS / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.csv"
    table.to_csv(p, index=False, float_format="%.6g")
    return p
