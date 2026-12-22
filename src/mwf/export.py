"""Standardised exports (results/exports/), the terminal manifest files and the terminal's data (web/data/).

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


DOWNLOADS = {   # web/data/downloads: file -> (stage, description); manifest.json is written from this
    "test_main.csv": ("test", "Holdout, origins 2015-2026: one row per task and model. CRPS, skill vs naive, Diebold-Mariano "
                      "statistics and p-values vs naive and vs the pre-registered best simple model, coverage and width of the "
                      "50/80/90/95% intervals, interval score, Kupiec, Christoffersen, KS and Berkowitz p-values, PIT mean, "
                      "log score, QLIKE (variance tasks)."),
    "hist_main.csv": ("hist", "Holdout, US equity tasks, origins 1936-1999: same columns as test_main."),
    "dev_main.csv": ("dev", "Development stage, origins 2000-2014 (model building, never a test): same columns as test_main."),
    "test_panels.csv": ("test", "Panels in the holdout: semiconductor revenue growth (all and guided quarters) and S&P 500 ROA "
                        "(licensed, derived only); per panel and model CRPS, skill, DM tests on period-averaged CRPS, coverage, PIT."),
    "dev_panels.csv": ("dev", "Panels in the development stage: same columns as test_panels."),
    "dev_kernels.csv": ("dev", "Kernel study behind the frozen configuration: CRPS, within-task rank and skill vs naive of each "
                        "kernel for the feature GP (family gp) and the time GP (family gpt)."),
    "holdout_results.json": ("test + hist", "Every pre-registered holdout result: H1 (test and history, Holm), H1b, H3 summary "
                             "and table, H4 event studies and early-warning AUCs, H5 sizing tables and tests at 2 and 10 bp, "
                             "options tests O1-O3 and panel tests P1-P2, with the pre-registration commit."),
    "live_forecasts.csv": ("live", "Live ledger (mwf.live): forecasts of the frozen models for Treasury yields, Brent and Henry "
                           "Hub, written before the outcome existed - mean, sd, 99 percentiles, creation time, strictly-live "
                           "flag, forecast hash - and, once matured, the outcome, PIT, quantile CRPS and interval hits."),
}


def write_downloads_manifest() -> dict:
    """web/data/downloads/manifest.json with the real sizes and row counts of the files present.

    Sizes are counted with LF line endings, as the repository stores and serves the files (.gitattributes
    eol=lf); pandas writes CRLF on Windows, which would otherwise inflate them by one byte per line."""
    dl = WEB / "downloads"
    files = []
    for name, (stage, desc) in DOWNLOADS.items():
        p = dl / name
        if not p.exists():
            continue
        data = p.read_bytes().replace(b"\r\n", b"\n")
        rows = data.count(b"\n") - 1 if p.suffix == ".csv" else None
        files.append({"name": name, "bytes": len(data), "rows": rows, "stage": stage, "description": desc})
    man = {"schema": "mwf.downloads/1", "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "note": "Written for the web terminal's Downloads tab. Licensed series appear only as derived statistics.",
           "files": files}
    _dump(dl / "manifest.json", man)
    return man


TERMINAL_OUTPUTS = ["results/exports/test_main.csv", "results/hypotheses/holdout_results.json", "web/data/metrics.json",
               "results/live/forecasts.csv", "web/data/live.json"]
TERMINAL_MAX_ENTRIES = 60          # the terminal reads the first 60 entries of a results file


def _metric_dict(**kv) -> dict:
    """Drop missing values: the terminal reads numbers only."""
    out = {}
    for k, v in kv.items():
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            continue
        out[k] = round(float(v), 6) if isinstance(v, float) else v
    return out


def terminal_experiments(hyp: dict) -> list[dict]:
    """Every pre-registered result as one entry in the quant terminal's vocabulary (docs/SDK.md there):
    metric names from its list (p_value, n_obs, auc, sharpe, max_drawdown in percent, turnover, hit_rate in
    percent); other keys are kept for readers and ignored by the terminal. Result kinds: forecast_evaluation
    (scored out-of-sample forecasts), historical_backtest (sizing rules after costs)."""
    exps: list[dict] = []

    def add(name, metrics, kind, period, hypothesis, verdict, dataset, costs="not applicable"):
        exps.append({"name": name, "metrics": metrics, "oos": True, "costs": costs, "result_kind": kind, "period": period,
                     "hypothesis": hypothesis, "verdict": verdict, "dataset": dataset})

    panel_period = {"panel:semis": "2021-2026", "panel:roa": "fiscal years 2005-2023"}   # panel.PANEL_STAGES['test']
    for key, stage_period in (("H1_test", "2015-2026"), ("H1_hist", "1936-1999")):
        for r in hyp.get(key, []):
            period = panel_period.get(r["task"], stage_period)
            add(f"H1 GP vs {r['b']}, {r['task']}, {period}: CRPS skill {r['skill']:+.1%}",
                _metric_dict(p_value=r["p_holm"], n_obs=r.get("n") if r.get("n") is not None else r.get("n_rows"),
                             p_unadjusted=r["p_a_better"], crps_gp=r["crps_a"], crps_benchmark=r["crps_b"], crps_skill=r["skill"]),
                "forecast_evaluation", period, "H1", "supported" if r["win"] else "not supported", r["task"])
    h3 = (hyp.get("H3") or {}).get("summary")
    if h3:
        n = h3["tasks"]
        add(f"H3a GP+ACI 90% intervals within 2.5 pp of nominal coverage on {h3['aci_within_2.5pp']}/{n} tasks "
            "(hit_rate = share of tasks)", _metric_dict(hit_rate=100.0 * h3["aci_share_within"], n_obs=n),
            "forecast_evaluation", "2015-2026", "H3a", "supported" if h3["H3a_supported"] else "not supported",
            f"{n} time-series tasks")
        ok = n - h3["kupiec_rejections_aci"]
        add(f"H3b GP+ACI 90% intervals pass Kupiec's test on {ok}/{n} tasks, raw GP on {n - h3['kupiec_rejections_gp']}/{n} "
            "(hit_rate = share of tasks)", _metric_dict(hit_rate=100.0 * ok / n, n_obs=n),
            "forecast_evaluation", "2015-2026", "H3b", "supported" if h3["H3b_supported"] else "not supported",
            f"{n} time-series tasks")
    labels = {"garch": "GARCH sd", "hetgp": "heteroscedastic GP sd", "gp": "GP total sd", "gp_epistemic": "GP epistemic sd"}
    for rule, rname in (("vol", "volatility"), ("dd", "drawdown")):
        h4 = (hyp.get("H4") or {}).get(rule)
        if not isinstance(h4, dict) or "event_study" not in h4:
            continue
        auc = {e["signal"]: e for e in h4["early_warning"]}
        rv = next((e["auc"] for s, e in auc.items() if s.startswith("realized_vol")), None)
        for ev in h4["event_study"]:
            if ev["measure"] not in labels or ev["measure"] not in auc:
                continue
            a = auc[ev["measure"]]
            adds = rv is not None and a["ci_low"] > rv
            add(f"H4 {rname}-rule onsets: {labels[ev['measure']]} 8-week change {ev['mean_change']:+.3f} (placebo "
                f"{ev['placebo_mean']:+.3f}); early-warning AUC {a['auc']:.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}] vs "
                f"realized vol {rv:.3f} ({'adds' if adds else 'adds no'} early warning)",
                _metric_dict(p_value=ev["p_holm"], auc=a["auc"], n_obs=ev["n_events"]),
                "statistical_study", "1936-1999 + 2015-2026", "H4", "supported" if ev["p_holm"] < 0.05 else "not supported",
                "US equity market (Fama/French), EQ-chg-h21 uncertainty")
    for key, period in (("hist_cost2", "1936-1999"), ("test_cost2", "2015-2026")):   # registered cost: 2 bp per unit turnover
        v = (hyp.get("H5") or {}).get(key)
        if not isinstance(v, dict) or "tests" not in v:      # skipped without the history-stage runs
            continue
        table = {r["rule"]: r for r in v["table"]}
        for tname, t in v["tests"].items():
            ra, rb = table.get(t["a"], {}), table.get(t["b"], {})
            add(f"{tname} {t['a']} vs {t['b']}, {period}, 2 bp costs: net Sharpe {ra.get('sharpe', float('nan')):.3f} vs "
                f"{rb.get('sharpe', float('nan')):.3f}",
                _metric_dict(sharpe=ra.get("sharpe"), max_drawdown=100.0 * ra["max_dd"] if "max_dd" in ra else None,
                             turnover=ra.get("turnover_pa"), p_value=t["p_holm"], n_obs=t["n"], sharpe_diff=t["diff"],
                             p_unadjusted=t["p"]),
                "historical_backtest", period, tname, "supported" if t["p_holm"] < 0.05 and t["diff"] > 0 else "not supported",
                "US equity market (Fama/French), weekly", costs="2 bp per unit turnover")
    o, p = hyp.get("O") or {}, hyp.get("P") or {}
    if "O1_iv_cal_vs_blr" in o:
        r = o["O1_iv_cal_vs_blr"]
        add(f"O1 calibrated implied vol vs Bayesian regression, S&P 500 21-day realized variance: CRPS skill {r['skill']:+.1%}",
            _metric_dict(p_value=r["p_a_better"], n_obs=r["n"], crps_skill=r["skill"]), "forecast_evaluation", "2015-2026",
            "O1", "supported" if r["p_a_better"] < 0.05 else "not supported", "S&P 500 (OptionMetrics, derived)")
    if "O2_rnd_calibration" in o:
        r = o["O2_rnd_calibration"]
        add(f"O2 risk-neutral density as a forecast: 90% interval covered {r['cov90']:.1%} (Kupiec p {r['kupiec90_p']:.2f}), "
            f"50% interval {r['cov50']:.1%}, PIT mean {r['pit_mean']:.2f} (p_value = KS test of PIT uniformity)",
            _metric_dict(p_value=r["ks_p"], n_obs=r["n"], berkowitz_p=r["berkowitz_p"], kupiec90_p=r["kupiec90_p"]),
            "forecast_evaluation", "2015-2026", "O2", "miscalibrated (PIT not uniform)" if r["ks_p"] < 0.05 else "calibrated",
            "S&P 500 (OptionMetrics, derived)")
    if "O3_rnd_vs_garch" in o:
        r = o["O3_rnd_vs_garch"]
        add(f"O3 risk-neutral density vs GARCH, S&P 500 21-day returns: CRPS skill {r['skill']:+.1%}",
            _metric_dict(p_value=r["p_two"], n_obs=r["n"], crps_skill=r["skill"]), "forecast_evaluation", "2015-2026", "O3",
            ("density better" if r["skill"] > 0 else "GARCH better") if r["p_two"] < 0.05 else "no difference",
            "S&P 500 (OptionMetrics, derived)")
    for k, hyp_id, desc, pkey in (("P1_guidance_cp_vs_gp", "P1", "guidance + conformal vs GP, semiconductor revenue growth", "p_a_better"),
                                  ("P2_semis_gp_vs_blr", "P2", "GP vs Bayesian regression, semiconductor revenue growth", "p_two"),
                                  ("P2_roa_gp_vs_blr", "P2", "GP vs Bayesian regression, S&P 500 next-year ROA", "p_two")):
        if k in p:
            r = p[k]
            sig = r[pkey] < 0.05
            verdict = ("supported" if sig and r["skill"] > 0 else "not supported") if pkey == "p_a_better" else \
                      (("GP better" if r["skill"] > 0 else "BLR better") if sig else "no difference")
            add(f"{hyp_id} {desc}: CRPS skill {r['skill']:+.1%}",
                _metric_dict(p_value=r[pkey], n_obs=r.get("n_rows"), crps_skill=r["skill"], periods=r.get("n_periods")),
                "forecast_evaluation", panel_period["panel:roa" if "roa" in k else "panel:semis"], hyp_id, verdict,
                "S&P 500 Compustat (derived)" if "roa" in k else "semiconductor panel (SEC filings)")
    logged = dt.datetime.now().isoformat(timespec="seconds")
    for e in exps:
        e["logged"] = logged
    if len(exps) > TERMINAL_MAX_ENTRIES:
        raise ValueError(f"{len(exps)} experiments: the terminal reads only the first {TERMINAL_MAX_ENTRIES}")
    return exps


def write_terminal_files(hyp: dict) -> None:
    """Manifest and experiment list for the quant terminal (sdk/terminal_sdk.py conventions). `experiments: sdk_only`
    makes this log the project's experiment list, so results are never inferred (and mislabelled) from the prose."""
    lines = ["# Quant terminal manifest (optional). See quant-terminal/sdk/terminal_sdk.py.",
             'name: "Market Weather Forecast"', 'category: "research_tools"',
             'summary: "Probabilistic forecasting lab: GPs, Bayesian regression, GARCH and conformal prediction judged on '
             'calibrated uncertainty with pre-registered holdouts on rates, credit, commodities, equities, revenue and earnings."',
             'experiments: "sdk_only"',
             'data_sources: ["US Treasury", "EIA", "Fama/French", "Moody\'s via FRED", "OptionMetrics", "Cboe", "Compustat", "SEC EDGAR"]',
             "outputs: [" + ", ".join(json.dumps(o) for o in TERMINAL_OUTPUTS) + "]"]
    (REPO / "quant-terminal.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _dump(RESULTS / "terminal_experiments.json", terminal_experiments(hyp))
