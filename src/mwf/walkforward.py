r"""Walk-forward evaluation without look-ahead.

For each weekly origin t (last trading day of a week) and horizon h:

* the target y_t covers days t+1..t+h and is only scored, never used, until t+h;
* training pairs are (x_s, y_s) with s = t - h, t - h - stride, t - h - 2 stride, ...
  so every training target was realised by the origin; stride = 5 days for
  h <= 5 and stride = h otherwise (non-overlapping targets, so the pairs are
  close to independent, which the Gaussian likelihoods assume);
* daily models (AR, GARCH, EWMA) receive r[:t+1] only;
* features are standardised with training-window statistics only.

Stages: 'dev' (validation; model and kernel choices are made here) and 'test'
(held out; run once with the frozen, pre-registered configuration).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import MODEL_VERSION
from .distributions import EmpiricalPred, NormalPred, StudentTPred
from .features import LEVEL_SERIES, SERIES, har_features, load_series, target_logrv, target_sum, weekly_origins
from .forecasters import Context, Forecaster

RESULTS = Path(__file__).resolve().parents[2] / "results"

STAGES = {
    "dev": ("2000-01-01", "2014-12-31"),     # validation: every model / kernel choice is made here
    "test": ("2015-01-01", None),            # holdout, run once with the frozen configuration
    "hist": ("1936-01-01", "1999-12-31"),    # second holdout, equity tasks only (data from 1926)
}
HORIZONS = {"chg": (1, 5, 21), "rv": (5, 21, 63)}
# The data vintage of the registered holdout (docs/PREREGISTRATION.md, section 1): the last date of each table when
# the test stage was registered and run. The test stage stops there, so a later download (a fresh clone, or the
# live ledger's refresh) cannot add holdout origins or realise targets the published run left unscored.
REGISTERED_DATA_END = {"EQ": "2026-09-30", "UST2Y": "2026-11-20", "UST10Y": "2026-11-20", "BAA10Y": "2026-11-19",
                       "BRENT": "2026-11-17", "HH": "2026-11-17", "SPX": "2025-08-29"}


def stage_data_end(series: str, stage: str) -> str | None:
    """Last data date a stage may use: the registered vintage for the test stage, everything otherwise (the
    development stage ends in 2014 and the history stage in 1999, long before any vintage boundary)."""
    return REGISTERED_DATA_END.get(series) if stage == "test" else None


@dataclass
class Task:
    series: str
    kind: str
    h: int
    use_iv: bool
    dates: pd.DatetimeIndex
    r: np.ndarray
    z: np.ndarray | None
    X: np.ndarray
    feat_names: list[str]
    y: np.ndarray
    extra: dict = field(default_factory=dict)
    level_scale: float = 1.0
    first_valid: int = 0

    @property
    def name(self) -> str:
        return f"{self.series}-{self.kind}-h{self.h}" + ("-iv" if self.use_iv else "")

    @property
    def stride(self) -> int:
        return 5 if self.h <= 5 else self.h


def make_task(ds, kind: str, h: int, use_iv: bool = False, level_scale: float = 1.0) -> Task:
    """Task from an in-memory DailySeries (real or synthetic)."""
    X, names = har_features(ds, kind, use_iv)
    y = target_sum(ds.r, h) if kind == "chg" else target_logrv(ds.r, h)
    ok = np.all(np.isfinite(X), axis=1)
    first_valid = int(np.argmax(ok))
    return Task(ds.sid, kind, h, use_iv, ds.dates, ds.r, ds.z, X, names, y, ds.extra, level_scale, first_valid)


def build_task(series: str, kind: str, h: int, use_iv: bool = False, data_end: str | None = None) -> Task:
    ds = load_series(series, end=data_end)
    scale = 100.0 if SERIES[series][2] == "bp" else 1.0
    return make_task(ds, kind, h, use_iv, scale)


def pair_indices(task: Task, t: int, max_pairs: int) -> np.ndarray:
    s = np.arange(t - task.h, task.first_valid - 1, -task.stride)[:max_pairs][::-1]
    if s.size == 0:
        return s
    ok = np.isfinite(task.y[s]) & np.all(np.isfinite(task.X[s]), axis=1)
    return s[ok]


def _expected_exp(pred) -> float:
    """E[exp(y)] for a log-variance forecast (used for QLIKE on the variance scale)."""
    if isinstance(pred, EmpiricalPred):
        return float(np.mean(np.exp(pred.samples[0])))
    s = float(pred.std[0])
    if not math.isfinite(s):
        return float("nan")
    return float(math.exp(float(pred.mean[0]) + 0.5 * s * s))


def run_task(task: Task, models: list[Forecaster], origins: np.ndarray, seed: int = 0, min_pairs: int = 60,
             verbose: bool = False, levels: tuple[float, ...] | None = None) -> tuple[pd.DataFrame, dict]:
    """Walk-forward forecasts at `origins`. `levels`: quantile levels to store (default QUANTILE_LEVELS)."""
    from .distributions import QUANTILE_LEVELS
    levels = levels or QUANTILE_LEVELS
    rows: list[dict] = []
    errors: dict[str, int] = {}
    timing: dict[str, float] = {m.name: 0.0 for m in models}
    for k, t in enumerate(origins):
        t = int(t)
        if t - task.h < task.first_valid:
            continue
        r_hist = task.r[:t + 1]
        z_hist = None if task.z is None else task.z[:t + 1]
        y_known = task.y[:t - task.h + 1]
        extra = {key: v[:t + 1] for key, v in task.extra.items()}
        yt = task.y[t]
        end_idx = t + task.h
        target_end = task.dates[end_idx] if end_idx < len(task.dates) else pd.NaT
        for m in models:
            if task.kind not in m.kinds:
                continue
            idx = pair_indices(task, t, m.max_pairs)
            if idx.size < min_pairs:
                continue
            ctx = Context(t, task.h, task.kind, r_hist, z_hist, y_known, task.X[idx], task.y[idx], task.X[t],
                          task.level_scale, extra, seed)
            t0 = time.perf_counter()
            try:
                pred, diag = m.predict(ctx)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
                errors[m.name] = errors.get(m.name, 0) + 1
                if verbose:
                    print(task.name, m.name, task.dates[t].date(), repr(e)[:120])
                continue
            finally:
                timing[m.name] += time.perf_counter() - t0
            summ = pred.summary(yt if np.isfinite(yt) else None, levels=levels)
            row = {"task": task.name, "series": task.series, "kind": task.kind, "h": task.h, "model": m.name,
                   "family": m.family, "dist": pred.kind, "origin": task.dates[t], "target_end": target_end,
                   "n_train": int(idx.size)}
            for key, v in summ.items():
                row[key] = float(v[0]) if np.size(v) else float("nan")
            if not np.isfinite(yt):
                row.update({"y": np.nan, "pit": np.nan, "crps": np.nan, "logscore": np.nan})
            if task.kind == "rv":
                row["ev"] = _expected_exp(pred)
            for key, v in diag.items():
                row[f"d_{key}"] = float(v) if np.isscalar(v) else np.nan
            rows.append(row)
        if verbose and k % 100 == 0:
            print(f"{task.name} {task.dates[t].date()} ({k + 1}/{len(origins)})", flush=True)
    meta = {"task": task.name, "errors": errors, "timing_s": {k: round(v, 2) for k, v in timing.items()},
            "features": task.feat_names, "stride": task.stride, "first_valid": str(task.dates[task.first_valid].date()),
            "model_version": MODEL_VERSION}
    gp_hist = {m.name: m.history for m in models if hasattr(m, "history") and m.history}
    if gp_hist:
        meta["gp_hyperparameters"] = gp_hist
    return pd.DataFrame(rows), meta


def stage_origins(task: Task, stage: str) -> np.ndarray:
    start, end = STAGES[stage]
    return weekly_origins(task.dates, start, end)


def save_run(df: pd.DataFrame, meta: dict, stage: str, label: str | None = None) -> Path:
    out = RESULTS / "runs" / stage
    out.mkdir(parents=True, exist_ok=True)
    name = label or meta["task"]
    p = out / f"{name}.parquet"
    df.to_parquet(p, index=False)
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return p


def all_tasks(include_spx: bool = True) -> list[tuple[str, str, int, bool]]:
    """(series, kind, h, use_iv) for every application task."""
    tasks = []
    for s in ("EQ", "UST2Y", "UST10Y", "BAA10Y", "BRENT", "HH"):
        for h in HORIZONS["chg"]:
            tasks.append((s, "chg", h, False))
    for h in HORIZONS["rv"]:
        tasks.append(("EQ", "rv", h, False))
    if include_spx:
        tasks.append(("SPX", "rv", 21, False))
        tasks.append(("SPX", "chg", 21, False))
    return tasks


def is_level(series: str) -> bool:
    return series in LEVEL_SERIES
