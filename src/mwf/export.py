"""Standardised exports (results/exports/), the quant-platform manifest files and the terminal's data (web/data/).

Publication rule (docs/DATA.md): row-level series only from open sources (US Treasury, EIA,
SEC filings) and derived aggregates of the academic Fama/French file; licensed series (Moody's,
OptionMetrics, Cboe, Compustat) appear only as derived statistics (scores, coverage, PIT histograms,
hit sequences), never as levels, realised values or forecasts that would reveal them.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import MODEL_VERSION
from .data.build import load_manifest
from .data.sources import SOURCES
from .features import LONG_NAMES, SERIES
from .walkforward import RESULTS

REPO = RESULTS.parent
WEB = REPO / "web" / "data"
EXPORTS = RESULTS / "exports"
OPEN_SERIES = {"UST2Y", "UST10Y", "BRENT", "HH", "EQ"}           # EQ: derived weekly aggregates only
VENDOR_SERIES = {"BAA10Y", "SPX"}
MODEL_INFO = {
    "naive": ("naive", "Random walk: no change (or last realised variance); spread from its own past errors"),
    "rolling": ("rolling", "One-year trailing mean and standard deviation of the target"),
    "ar": ("ar", "AR(p) on daily changes (BIC order) or HAR regression for log variance"),
    "ols": ("ols", "Linear regression on HAR-style features, t prediction intervals"),
    "blr": ("blr", "Conjugate Bayesian regression (Normal-Inverse-Gamma ridge prior), Student-t predictive"),
    "garch": ("garch", "GARCH(1,1)-t, distribution by filtered historical simulation"),
    "ewma": ("ewma", "RiskMetrics variance recentred with its own historical errors"),
    "gp": ("gp", "Gaussian process regression on the features (rational quadratic kernel)"),
    "hetgp": ("gp", "Heteroscedastic GP: second GP for the log noise variance"),
    "gp_time": ("gp", "GP on the level series with time as input (Matern 1/2), extrapolated"),
    "iv_raw": ("iv", "30-day implied volatility as the variance / return-scale forecast"),
    "iv_cal": ("iv", "Implied volatility recentred and spread by its own historical errors"),
    "rnd": ("options", "Risk-neutral density from the 30-day surface (Breeden-Litzenberger)"),
    "gp+cp": ("conformal", "Normalised split conformal intervals around the GP"),
    "gp+aci": ("conformal", "Adaptive conformal inference around the GP (gamma 0.01)"),
    "ar+cp": ("conformal", "Split conformal intervals around the AR/HAR forecast"),
    "guidance": ("external", "Company revenue guidance midpoint (semiconductors)"),
    "guidance+cp": ("conformal", "Conformal intervals around company guidance"),
}


def _git() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, float):
        return None if not math.isfinite(o) else round(o, 7)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not math.isfinite(v) else round(v, 7)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (pd.Timestamp, dt.date)):
        return str(o)[:10]
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_clean(v) for v in o]
    return o


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), separators=(",", ":"), allow_nan=False), encoding="utf-8")


def provenance() -> list[dict]:
    man = load_manifest()["tables"]
    out = []
    for table, info in man.items():
        out.append({"table": table, "rows": info["rows"], "start": info["start"], "end": info["end"], "sha256": info["sha256"],
                    "built_at": info["built_at"], "sources": [{k: s[k] for k in ("id", "licence", "demo", "provider", "citation")}
                                                             for s in info["sources"]]})
    return out


def header(kind: str) -> dict:
    return {"schema": f"mwf.{kind}/1", "project": "market-weather-forecast", "model_version": MODEL_VERSION,
            "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": _git(),
            "preregistration_commit": "6852f407e2f3b0915c5837a9079cd664d754d0ba"}


def is_open_task(task: str) -> bool:
    return task.split("-")[0] in OPEN_SERIES


# ---------------------------------------------------------------------------------
def export_metrics() -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    for name in ("dev_main", "test_main", "hist_main", "dev_panels", "test_panels", "dev_kernels"):
        p = RESULTS / "metrics" / f"{name}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        stage = name.split("_")[0]
        if "task" in df:
            df.insert(0, "experiment_id", [f"mwf:{stage}:{t}:{m}" for t, m in zip(df["task"], df.get("model", df.get("kernel")))])
        df.to_csv(EXPORTS / f"{name}.csv", index=False, float_format="%.6g")
        _dump(EXPORTS / f"{name}.json", {**header("metrics"), "stage": stage, "table": name,
                                          "data_provenance": provenance(), "rows": df.to_dict(orient="records")})


def export_open_forecasts(stage: str = "test") -> list[str]:
    """Row-level forecasts for open-data tasks (CSV + JSON) - never for licensed series."""
    out_dir = EXPORTS / "forecasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for p in sorted((RESULTS / "runs" / stage).glob("*.parquet")):
        task = p.stem
        if "__" in task or not is_open_task(task):
            continue
        df = pd.read_parquet(p)
        cols = ["task", "model", "origin", "target_end", "mean", "std", "q0.025", "q0.050", "q0.250", "q0.500", "q0.750",
                "q0.950", "q0.975", "y", "pit", "crps"]
        df = df[[c for c in cols if c in df]].copy()
        df.insert(0, "experiment_id", f"mwf:{stage}:{task}")
        df.to_csv(out_dir / f"{task}_{stage}.csv", index=False, float_format="%.7g")
        done.append(task)
    return done


# ---------------------------------------------------------------------------------
# Terminal data (web/data)
# ---------------------------------------------------------------------------------
TASK_UNITS = {"bp": "basis points", "logret": "log return", "price": "log return"}
KEY_MODELS = ["naive", "rolling", "ar", "garch", "blr", "gp", "hetgp", "gp_time", "gp+cp", "gp+aci", "ewma", "ols"]


def _task_meta(task: str) -> dict:
    s, kind, h = task.split("-")[0], task.split("-")[1], int(task.split("-")[2][1:])
    units = "log realised variance" if kind == "rv" else TASK_UNITS[SERIES[s][2]]
    return {"task": task, "series": s, "kind": kind, "h": h, "name": LONG_NAMES[s], "units": units,
            "open": s in OPEN_SERIES, "licence": "vendor" if s in VENDOR_SERIES else ("academic" if s == "EQ" else "open")}


def web_series() -> dict:
    from .data.build import load
    out = {}
    r = load("rates")
    for col, sid in (("ust2y", "UST2Y"), ("ust10y", "UST10Y")):
        d = r[["date", col]].dropna()
        out[sid] = {"label": LONG_NAMES[sid], "units": "percent", "source": "US Treasury",
                    "dates": d["date"].dt.strftime("%Y-%m-%d").tolist(), "values": d[col].round(3).tolist()}
    from .features import load_series
    for sid in ("BRENT", "HH"):
        ds = load_series(sid)
        out[sid] = {"label": LONG_NAMES[sid], "units": "log price ($)", "source": "EIA",
                    "dates": ds.dates.strftime("%Y-%m-%d").tolist(), "values": np.round(ds.z, 5).tolist()}
    eq = load("equity_market").set_index("date")["ex_log"]
    vol = np.sqrt((eq ** 2).rolling(21).sum() * 252 / 21)
    wk = vol.resample("W-FRI").last().dropna()
    out["EQ_VOL"] = {"label": "US equity market, 21-day realised volatility (annualised, derived from Fama/French)",
                     "units": "percent", "source": "Fama/French data library (derived)",
                     "dates": wk.index.strftime("%Y-%m-%d").tolist(), "values": (100 * wk).round(3).tolist()}
    return out


def web_forecasts(stage: str = "test") -> dict[str, dict]:
    files = {}
    for p in sorted((RESULTS / "runs" / stage).glob("*.parquet")):
        task = p.stem
        if "__" in task or not is_open_task(task):
            continue
        df = pd.read_parquet(p)
        from .evaluate import add_conformal, load_runs
        prior = load_runs("dev").get(task) if stage == "test" else None
        conf = add_conformal([x for x in (prior, df) if x is not None])
        if not conf.empty:
            df = pd.concat([df, conf[conf["origin"].isin(df["origin"].unique())]], ignore_index=True)
        df = df[df["model"].isin(KEY_MODELS)]
        origins = sorted(df["origin"].unique())
        base = df.drop_duplicates("origin").set_index("origin").reindex(origins)
        obj = {**_task_meta(task), "stage": stage, "origins": [str(o)[:10] for o in origins],
               "target_end": [str(x)[:10] if pd.notna(x) else None for x in base["target_end"]],
               "y": base["y"].round(6).tolist(), "models": {}}
        for m, g in df.groupby("model"):
            g = g.set_index("origin").reindex(origins)
            obj["models"][m] = {k: g[c].round(6).tolist() for k, c in
                                (("mean", "mean"), ("q05", "q0.050"), ("q25", "q0.250"), ("q75", "q0.750"),
                                 ("q95", "q0.950"), ("pit", "pit"), ("crps", "crps"))}
        files[task] = obj
    return files


def web_calibration() -> dict:
    """PIT histograms, reliability curves and rolling 90% coverage for every task (derived statistics only)."""
    from .evaluate import QCOLS, add_conformal, load_runs
    out = {}
    for stage in ("dev", "test", "hist"):
        runs = load_runs(stage)
        for task, df in runs.items():
            prior = load_runs("dev").get(task) if stage == "test" else None
            conf = add_conformal([x for x in (prior, df) if x is not None])
            if not conf.empty:
                df = pd.concat([df, conf[conf["origin"].isin(df["origin"].unique())]], ignore_index=True)
            rp = RESULTS / "runs" / stage / f"rnd__{task}.parquet"
            if rp.exists():
                df = pd.concat([df, pd.read_parquet(rp)], ignore_index=True)
            entry = {}
            for m, g in df[df["y"].notna()].groupby("model"):
                g = g.sort_values("origin")
                pit = g["pit"].to_numpy(float)
                pit = pit[np.isfinite(pit)]
                if pit.size < 20:
                    continue
                hist, _ = np.histogram(pit, bins=10, range=(0, 1))
                lv = np.linspace(0.05, 0.95, 19)
                inside = ((g["y"] >= g["q0.050"]) & (g["y"] <= g["q0.950"])).astype(float)
                roll = inside.rolling(52, min_periods=26).mean()
                step = max(1, len(g) // 300)
                entry[m] = {"n": int(pit.size), "pit_hist": hist.tolist(),
                            "reliability": [float(np.mean(pit <= x)) for x in lv],
                            "coverage": {str(int(k * 100)): float(((g["y"] >= g[a]) & (g["y"] <= g[b])).mean())
                                         for k, (a, b) in QCOLS.items()},
                            "roll90_dates": [str(d)[:10] for d in g["origin"].iloc[::step]],
                            "roll90": roll.iloc[::step].round(4).tolist()}
            out.setdefault(stage, {})[task] = entry
    return out


def export_web(hyp: dict | None = None) -> list[str]:
    WEB.mkdir(parents=True, exist_ok=True)
    written = []
    tasks = sorted({p.stem for p in (RESULTS / "runs" / "test").glob("*.parquet") if "__" not in p.stem})
    cfg = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    meta = {**header("web"), "stages": {"dev": "2000-2014 (validation)", "test": "2015-2026 (holdout)",
                                        "hist": "1936-1999 (holdout, US equity only)"},
            "tasks": [_task_meta(t) for t in tasks],
            "models": [{"name": k, "family": v[0], "description": v[1]} for k, v in MODEL_INFO.items()],
            "config": {k: cfg[k] for k in ("gp_kernel", "gp_time_kernel", "rule")},
            "kernel_summary": {"gp": cfg["gp_summary"], "gp_time": cfg["gp_time_summary"]},
            "data_sources": [{"id": d.id, "title": d.title, "provider": d.provider, "licence": d.licence,
                              "demo": d.demo, "citation": d.citation, "url": d.url} for d in SOURCES.values()],
            "data_provenance": provenance()}
    _dump(WEB / "meta.json", meta)
    written.append("meta.json")
    _dump(WEB / "series.json", web_series())
    written.append("series.json")
    metrics = {}
    for name in ("dev_main", "test_main", "hist_main", "dev_panels", "test_panels", "dev_kernels"):
        p = RESULTS / "metrics" / f"{name}.csv"
        if p.exists():
            metrics[name] = pd.read_csv(p).to_dict(orient="records")
    _dump(WEB / "metrics.json", metrics)
    written.append("metrics.json")
    for task, obj in web_forecasts("test").items():
        _dump(WEB / "forecasts" / f"{task}.json", obj)
        written.append(f"forecasts/{task}.json")
    _dump(WEB / "calibration.json", web_calibration())
    written.append("calibration.json")
    if hyp is not None:
        _dump(WEB / "hypotheses.json", hyp)
        written.append("hypotheses.json")
    return written


def write_rts_files(hyp: dict) -> None:
    """Manifest and experiment list for the RTS quant terminal (sdk/rts_sdk.py conventions)."""
    lines = ["# RTS quant terminal manifest (optional). See quant-terminal/sdk/rts_sdk.py.",
             'name: "Market Weather Forecast"', 'category: "research_tools"',
             'summary: "Probabilistic forecasting lab: GPs, Bayesian regression, GARCH and conformal prediction judged on '
             'calibrated uncertainty with pre-registered holdouts on rates, credit, commodities, equities, revenue and earnings."',
             'data_sources: ["US Treasury", "EIA", "Fama/French", "Moody\'s via FRED", "OptionMetrics", "Cboe", "Compustat", "SEC EDGAR"]',
             'outputs: ["results/exports/test_main.csv", "results/hypotheses/holdout_results.json", "web/data/metrics.json"]']
    (REPO / "rts.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    exps = []
    for r in hyp.get("H1_test", []):
        exps.append({"name": f"H1 GP vs {r['b']}: {r['task']}", "metrics": {"crps_gp": r["crps_a"], "crps_benchmark": r["crps_b"],
                     "skill": r["skill"], "p_value": r["p_a_better"], "p_holm": r["p_holm"]},
                     "oos": True, "costs": "not applicable", "result_kind": "out_of_sample_forecast", "period": "2015-2026",
                     "hypothesis": "H1", "verdict": "supported" if r["win"] else "not supported", "dataset": r["task"]})
    for key, v in hyp.get("H5", {}).items():
        if not isinstance(v, dict) or "tests" not in v:      # skipped without the history-stage runs
            continue
        for tname, t in v["tests"].items():
            exps.append({"name": f"{tname} {t['a']} vs {t['b']} ({key})", "metrics": {"sharpe_diff": t["diff"], "p_value": t["p"],
                         "p_holm": t["p_holm"]}, "oos": True, "costs": "stated" if "cost" in key else None,
                         "result_kind": "historical_backtest", "period": "1936-1999" if key.startswith("hist") else "2015-2026",
                         "hypothesis": tname, "verdict": "supported" if t["p_holm"] < 0.05 and t["diff"] > 0 else "not supported",
                         "dataset": "US equity market (Fama/French)"})
    for e in exps:
        e["logged"] = dt.datetime.now().isoformat(timespec="seconds")
    _dump(RESULTS / "rts_experiments.json", exps)
