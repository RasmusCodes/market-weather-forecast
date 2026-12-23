r"""Live forecasts: the frozen models run on the newest open data, written to an append-only ledger before the
outcome exists, and scored when it matures.

Everything else in this repository is a walk-forward on the past (historical out-of-sample: the holdout period
lies in the past even though no model saw it). The ledger is the only place where a forecast is on record before
its outcome happened. It is reported on its own and none of the published conclusions rests on it.

Rules, fixed in code rather than chosen per run:

* Series: the open and quickly updated ones - 2- and 10-year Treasury yields (US Treasury, daily) and Brent and
  Henry Hub spot prices (EIA, published weekly with a lag). Fama/French equity returns arrive a month or more
  late and the licensed series cannot be published, so they are not in the ledger.
* Origin: the last trading day of the last complete week in the data, as in the walk-forward (weekly origins).
  A week is complete when the live calendar (LiveCalendar: US federal holidays plus Good Friday) has no more
  trading days in it. A series whose newest observation is more than MAX_STALENESS_DAYS old is skipped.
* Data: every run downloads the Treasury and EIA files again. A failed download does not stop the run: that
  series keeps the table built before (its data status says 'stale: ...'), so nothing new is forecast from it
  until fresh data arrive, and the staleness rule above skips it once its newest observation is too old.
* Models: the frozen main suite (results/config.json kernels, the holdout's seed), the code of the holdout.
* Record: mean, sd and the 99 percentiles q0.01..q0.99, written once and never edited. A row is identified by
  experiment_id = mwf:live:<task>:<model>:<origin>, so running twice in a week adds nothing, and carries a hash
  of its forecast fields (`verify` recomputes them).
* Strictly live: the row was created before the first day of its target window (creation date in New York
  earlier than origin + 1 business day of the live calendar). Rows made from lagged data (EIA, usually) are kept
  and flagged; a task whose outcome is already in the data is not logged at all.
* Reproducible: run through `mwf live`, which loads numpy with single-threaded BLAS like the walk-forward scripts,
  so the same code, data and creation time give the same rows hash for hash.
* Scoring at maturity: y from the data with the walk-forward's target definition; PIT by interpolating the
  percentiles (0.005 / 0.995 beyond them); CRPS approximated by the quantile score,
  CRPS ~= 2 * sum_tau QS_tau(q_tau, y) * 0.01 (exact as the grid gets finer; ignores the tails beyond 1% and
  99%, so it is slightly low); 50/90/98% interval hits.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from . import MODEL_VERSION
from .features import SERIES, weekly_origins
from .walkforward import RESULTS, build_task, is_level, run_task

LIVE_DIR = RESULTS / "live"
LEDGER = LIVE_DIR / "forecasts.csv"
LIVE_SERIES = ("UST2Y", "UST10Y", "BRENT", "HH")
LIVE_TASKS = [(s, "chg", h, False) for s in LIVE_SERIES for h in (1, 5, 21)]
LEVELS = tuple(round(0.01 * i, 2) for i in range(1, 100))
QCOLS = [f"q{q:.3f}" for q in LEVELS]            # the keys Predictive.summary writes
SEED = 20261127                                  # the walk-forward's seed (scripts/run_walkforward.py)
MAX_STALENESS_DAYS = 14


class LiveCalendar(AbstractHolidayCalendar):
    """Days with no Treasury yields: the US federal holidays and Good Friday, which is not a federal holiday but shuts
    the bond market. With the federal calendar alone a Good Friday week waited for a Friday that never came, and the
    next weekend moved on, so that week's forecasts were never written. The calendar only says whether more days of a
    week are due and when a target window starts; origins and outcomes come from the data, so a holiday that does
    have data (Good Friday on a jobs-report day, 31 December when 1 January is a Saturday) still works."""
    rules = USFederalHolidayCalendar.rules + [GoodFriday]


BDAY = CustomBusinessDay(calendar=LiveCalendar())
NY = "America/New_York"
ID_COLS = ["experiment_id", "task", "series", "kind", "h", "units", "model", "family", "dist", "origin", "data_through",
           "created_at", "strictly_live", "window_start_est", "target_end_est", "n_train", "mean", "std"]
META_COLS = ["model_version", "git_commit", "gp_kernel", "gp_time_kernel", "data_sha256", "forecast_hash"]
SCORE_COLS = ["y", "target_end", "scored_at", "pit", "crps_q", "hit50", "hit90", "hit98"]
COLUMNS = ID_COLS + QCOLS + META_COLS + SCORE_COLS


def _git() -> str | None:
    """HEAD, with '+dirty' when the package source has uncommitted changes (the row's code is then not in HEAD)."""
    try:
        run = lambda *a: subprocess.check_output(["git", *a], cwd=RESULTS.parent, text=True,  # noqa: E731
                                                 stderr=subprocess.DEVNULL).strip()
        head = run("rev-parse", "HEAD")
        return head + ("+dirty" if run("status", "--porcelain", "--", "src") else "")
    except Exception:
        return None


def forecast_hash(row) -> str:
    """Hash of the fields that must never change once written (formatted as the CSV stores them)."""
    vals = [row["mean"], row["std"]] + [row[c] for c in QCOLS]
    s = "|".join([str(row["experiment_id"]), str(row["created_at"])] + [f"{float(v):.10g}" for v in vals])
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def last_complete_origin(dates: pd.DatetimeIndex) -> int | None:
    """Index of the last trading day of the last week that is complete in the data."""
    idx = weekly_origins(dates, str(dates[0].date()))
    if idx.size == 0:
        return None
    d = dates[idx[-1]]
    nxt = d + BDAY
    if tuple(nxt.isocalendar())[:2] == tuple(d.isocalendar())[:2]:     # more trading days of that week are due
        return int(idx[-2]) if idx.size > 1 else None
    return int(idx[-1])


def crps_from_quantiles(q: np.ndarray, levels, y: float) -> float:
    """2 * integral of the quantile (pinball) score over tau, midpoint rule on the percentile grid."""
    q, tau = np.asarray(q, float), np.asarray(levels, float)
    qs = ((y <= q).astype(float) - tau) * (q - y)
    return float(2.0 * qs.sum() * (tau[1] - tau[0]))


def pit_from_quantiles(q: np.ndarray, levels, y: float) -> float:
    return float(np.interp(y, np.asarray(q, float), np.asarray(levels, float), left=0.005, right=0.995))


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


def forecast_task(spec, cfg: dict, created: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """Forecasts of every main-suite model at the task's latest complete weekly origin."""
    from .data.build import load_manifest
    from .forecasters import default_models

    created = created or _now()
    task = build_task(*spec)
    t = last_complete_origin(task.dates)
    info = {"task": task.name, "data_through": str(task.dates[-1].date())}
    today_ny = created.tz_convert(NY).tz_localize(None).normalize()
    stale = (today_ny - task.dates[-1]).days
    if t is None or stale > MAX_STALENESS_DAYS:
        return pd.DataFrame(columns=COLUMNS), {**info, "skipped": f"newest observation {stale} days old"}
    if np.isfinite(task.y[t]):          # lagged source: the outcome is already in the file; nothing a backtest lacks
        return pd.DataFrame(columns=COLUMNS), {**info, "origin": str(task.dates[t].date()),
                                               "skipped": "outcome already in the data (source lags)"}
    models = default_models(task.kind, is_level(task.series), gp_kernel=cfg["gp_kernel"], gp_time_kernel=cfg["gp_time_kernel"])
    df, meta = run_task(task, models, np.array([t]), seed=SEED, levels=LEVELS)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS), {**info, "skipped": "no model produced a forecast", "errors": meta["errors"]}
    origin = task.dates[t]
    window_start = origin + BDAY
    df["experiment_id"] = [f"mwf:live:{task.name}:{m}:{origin.date()}" for m in df["model"]]
    df["units"] = SERIES[task.series][3]
    df["origin"] = str(origin.date())
    df["data_through"] = info["data_through"]
    df["created_at"] = created.isoformat()
    df["strictly_live"] = bool(today_ny < window_start)
    df["window_start_est"] = str(window_start.date())
    df["target_end_est"] = str((origin + task.h * BDAY).date())
    man = load_manifest()["tables"].get(SERIES[task.series][0], {})
    df["model_version"], df["git_commit"] = MODEL_VERSION, _git()
    df["gp_kernel"], df["gp_time_kernel"], df["data_sha256"] = cfg["gp_kernel"], cfg["gp_time_kernel"], man.get("sha256")
    for c in SCORE_COLS:
        df[c] = None if c in ("target_end", "scored_at") else np.nan
    df = df[COLUMNS[:COLUMNS.index("forecast_hash")] + SCORE_COLS].copy()
    df.insert(COLUMNS.index("forecast_hash"), "forecast_hash", [forecast_hash(r) for _, r in df.iterrows()])
    return df[COLUMNS], {**info, "origin": str(origin.date()), "rows": len(df), "errors": meta["errors"]}


def load_ledger(path: Path = LEDGER) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype={"experiment_id": str, "git_commit": str, "data_sha256": str, "forecast_hash": str})
    df["strictly_live"] = df["strictly_live"].astype(str).str.lower().eq("true")
    return _text_cols(df[COLUMNS])


def _text_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Score columns that hold dates start empty (read back as floats); keep them as text."""
    for c in ("target_end", "scored_at"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df


def save_ledger(df: pd.DataFrame, path: Path = LEDGER) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["origin", "task", "model"], kind="stable")
    tmp = path.with_suffix(".csv.part")
    df.to_csv(tmp, index=False, float_format="%.10g", lineterminator="\n")     # LF on every OS, as git stores it
    tmp.replace(path)


def append(ledger: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Add rows whose experiment_id is not on record; existing rows are never touched."""
    fresh = new[~new["experiment_id"].isin(ledger["experiment_id"])]
    if fresh.empty:
        return ledger, 0
    out = fresh.copy() if ledger.empty else pd.concat([ledger, fresh], ignore_index=True)
    return out, len(fresh)


def score(ledger: pd.DataFrame, created: pd.Timestamp | None = None) -> tuple[pd.DataFrame, int]:
    """Fill the score columns of rows whose target window has ended in the data."""
    created = created or _now()
    led = _text_cols(ledger.copy())
    todo = led["y"].isna()
    n = 0
    for (series, h), grp in led[todo].groupby(["series", "h"]):
        task = build_task(str(series), "chg", int(h))
        pos = {d: i for i, d in enumerate(task.dates)}
        for i, row in grp.iterrows():
            t = pos.get(pd.Timestamp(row["origin"]))
            if t is None or t + int(h) >= len(task.dates) or not np.isfinite(task.y[t]):
                continue
            y = float(task.y[t])
            q = row[QCOLS].to_numpy(float)
            led.loc[i, "y"] = y
            led.loc[i, "target_end"] = str(task.dates[t + int(h)].date())
            led.loc[i, "scored_at"] = created.isoformat()
            led.loc[i, "pit"] = pit_from_quantiles(q, LEVELS, y)
            led.loc[i, "crps_q"] = crps_from_quantiles(q, LEVELS, y)
            for lv, (a, b) in ((50, ("q0.250", "q0.750")), (90, ("q0.050", "q0.950")), (98, ("q0.010", "q0.990"))):
                led.loc[i, f"hit{lv}"] = float(row[a] <= y <= row[b])
            n += 1
    return led, n


def verify(ledger: pd.DataFrame) -> list[str]:
    """experiment_ids whose forecast fields no longer match the hash written with them (should be empty)."""
    bad = [r["experiment_id"] for _, r in ledger.iterrows() if forecast_hash(r) != r["forecast_hash"]]
    dup = ledger["experiment_id"][ledger["experiment_id"].duplicated()].tolist()
    return bad + [f"duplicate {d}" for d in dup]


def update(tasks=None, cfg: dict | None = None, created: pd.Timestamp | None = None, path: Path = LEDGER,
           verbose: bool = True) -> dict:
    """Forecast the latest week for every live task, score matured rows, save the ledger."""
    cfg = cfg or json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    created = created or _now()
    ledger = load_ledger(path)
    problems = verify(ledger)
    if problems:
        raise RuntimeError(f"ledger rows were edited after they were written: {problems[:5]}")
    report = {"created_at": created.isoformat(), "tasks": []}
    added = 0
    for spec in tasks or LIVE_TASKS:
        rows, info = forecast_task(spec, cfg, created)
        ledger, k = append(ledger, rows)
        added += k
        info["added"] = k
        report["tasks"].append(info)
        if verbose:
            print(info, flush=True)
    ledger, scored = score(ledger, created)
    save_ledger(ledger, path)
    report.update({"added": added, "scored": scored, "rows": len(ledger), "matured": int(ledger["y"].notna().sum())})
    return report


def run(refresh: bool = True, export: bool = True, verbose: bool = True) -> dict:
    """The weekly job: download the open series again, forecast, score, write the ledger and the terminal's file.
    A failed download leaves that series on the table built before (see the module's rules)."""
    status = {}
    if refresh:
        from .data.build import build_all
        status = build_all(["rates", "commodities"], refresh=True, keep_stale=True)
        if verbose:
            print("data:", status, flush=True)
            for name, s in status.items():
                if s.startswith("stale:"):
                    print(f"WARNING {name} not refreshed: {s}", flush=True)
    rep = update(verbose=verbose)
    rep["data"] = status
    if export:
        rep["exported"] = export_live()
    return rep


def export_live() -> list[str]:
    """web/data/live.json and a copy of the ledger in web/data/downloads."""
    import shutil

    from .export import WEB, _dump, write_downloads_manifest
    led = load_ledger()
    _dump(WEB / "live.json", web_live(led))
    written = ["live.json"]
    if LEDGER.exists():
        (WEB / "downloads").mkdir(parents=True, exist_ok=True)
        shutil.copy2(LEDGER, WEB / "downloads" / "live_forecasts.csv")
        write_downloads_manifest()
        written += ["downloads/live_forecasts.csv", "downloads/manifest.json"]
    return written


# ---------------------------------------------------------------------------------------------------- summaries
def _scores(m: pd.DataFrame) -> dict:
    out = {}
    naive = m[m["model"] == "naive"].set_index(["task", "origin"])["crps_q"]
    for model, g in m.groupby("model"):
        key = g.set_index(["task", "origin"])["crps_q"]
        common = key.index.intersection(naive.index)
        skill = 1.0 - key.loc[common].mean() / naive.loc[common].mean() if len(common) and naive.loc[common].mean() > 0 else None
        hist, _ = np.histogram(g["pit"].to_numpy(float), bins=10, range=(0.0, 1.0))
        out[model] = {"n": int(len(g)), "coverage50": float(g["hit50"].mean()), "coverage90": float(g["hit90"].mean()),
                      "coverage98": float(g["hit98"].mean()), "crps_q": float(g["crps_q"].mean()),
                      "skill_vs_naive": None if skill is None else float(skill), "pit_hist": hist.tolist()}
    return out


def summary(ledger: pd.DataFrame) -> dict:
    """Running scores of the matured rows per model (coverage, PIT histogram, quantile CRPS and its skill against
    the random walk on the same rows): `models` = strictly live rows, the evidence; `models_lagged` = rows written
    after their target window had begun (lagging sources), kept apart. A handful of rows says little."""
    live = ledger["strictly_live"].astype(bool)
    m = ledger["y"].notna()
    return {"rows": int(len(ledger)), "strictly_live_rows": int(live.sum()), "matured": int(m.sum()),
            "matured_strictly_live": int((m & live).sum()),
            "first_origin": None if ledger.empty else str(ledger["origin"].min()),
            "models": _scores(ledger[m & live]), "models_lagged": _scores(ledger[m & ~live])}


def last_updated(ledger: pd.DataFrame) -> str | None:
    """When the ledger last changed: the newest forecast written or outcome scored (ISO time, UTC)."""
    stamps = pd.concat([ledger[c] for c in ("created_at", "scored_at") if c in ledger])
    stamps = pd.to_datetime(stamps, utc=True, errors="coerce").dropna()
    return None if stamps.empty else stamps.max().isoformat()


def web_live(ledger: pd.DataFrame, history_weeks: int = 78) -> dict:
    """The terminal's Live tab: recent history of each series in levels, the latest forecasts as level fans,
    the matured rows and the running summary. Open data only (US Treasury, EIA)."""
    from .export import header
    from .features import load_series

    prereg = RESULTS / "preregistration.json"
    bench = json.loads(prereg.read_text(encoding="utf-8")).get("benchmarks_best_simple", {}) if prereg.exists() else {}
    out = {**header("live"), "rules": {"series": list(LIVE_SERIES), "horizons": [1, 5, 21], "levels": "q0.01..q0.99",
                                       "max_staleness_days": MAX_STALENESS_DAYS, "seed": SEED},
           "benchmarks": {t: m for t, m in bench.items() if t.split("-")[0] in LIVE_SERIES},
           "updated": last_updated(ledger), "series": {}, "latest": {}, "rows": [],
           "summary": summary(ledger)}
    for sid in LIVE_SERIES:
        ds = load_series(sid)
        lvl = pd.Series(ds.z, index=ds.dates)
        wk = lvl.resample("W-FRI").last().dropna().iloc[-history_weeks:]
        to_level = (lambda v: v) if SERIES[sid][2] == "bp" else np.exp
        out["series"][sid] = {"units": "percent" if SERIES[sid][2] == "bp" else "US dollars",
                              "change_units": SERIES[sid][3], "dates": [str(d.date()) for d in wk.index],
                              "values": np.round(to_level(wk.to_numpy()), 4).tolist(), "data_through": str(ds.dates[-1].date())}
        g = ledger[ledger["series"] == sid]
        if g.empty:
            continue
        last = g[g["origin"] == g["origin"].max()]
        o = pd.Timestamp(last["origin"].iloc[0])
        z0 = float(lvl.loc[:o].iloc[-1])
        fan = {}
        for (model, h), r in last.groupby(["model", "h"]):
            q = r.iloc[0]
            shift = (lambda v: z0 + v / 100.0) if SERIES[sid][2] == "bp" else (lambda v: float(np.exp(z0 + v)))
            fan.setdefault(model, []).append({"h": int(h), "target_end_est": q["target_end_est"],
                                              **{k: round(float(shift(q[c])), 5) for k, c in
                                                 (("q05", "q0.050"), ("q25", "q0.250"), ("q50", "q0.500"),
                                                  ("q75", "q0.750"), ("q95", "q0.950"))}})
        out["latest"][sid] = {"origin": str(o.date()), "level_at_origin": round(float(z0 if SERIES[sid][2] == "bp" else np.exp(z0)), 5),
                              "created_at": str(last["created_at"].iloc[0]), "strictly_live": bool(last["strictly_live"].iloc[0]),
                              "fan": {k: sorted(v, key=lambda x: x["h"]) for k, v in fan.items()}}
    keep = ["experiment_id", "task", "model", "origin", "created_at", "strictly_live", "target_end_est", "mean", "q0.050",
            "q0.500", "q0.950", "y", "target_end", "pit", "crps_q", "hit90"]
    out["rows"] = ledger.sort_values(["origin", "task", "model"], ascending=[False, True, True])[keep].to_dict(orient="records")
    return out
