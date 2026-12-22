"""Write every export: results/exports (CSV/JSON with provenance), quant-terminal.yaml + results/terminal_experiments.json,
and the research terminal's data (web/data). Run after evaluate_stage.py and run_hypotheses.py.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from mwf.evaluate import load_runs
from mwf.export import (EXPORTS, WEB, _dump, export_metrics, export_open_forecasts, export_web, header,
                        write_downloads_manifest, write_terminal_files)
from mwf.features import load_series, weekly_origins
from mwf.panel_eval import conformal_panel, load_panel
from mwf.research.sizing import run_sizing
from mwf.research.stress import onsets, weekly_market_state
from mwf.walkforward import REGISTERED_DATA_END, RESULTS


def stress_json(hyp: dict) -> dict:
    ds = load_series("EQ", end=REGISTERED_DATA_END["EQ"])       # the registered vintage, like run_hypotheses.h4
    allo = ds.dates[weekly_origins(ds.dates, "1927-01-01")]
    st = weekly_market_state(allo)
    out = {**header("stress"), "vol_weekly": {"dates": [str(d)[:10] for d in st.index],
                                              "values": (100 * st["vol"]).round(3).tolist()},
           "onsets_all": {k: [str(d)[:10] for d in onsets(st, k)] for k in ("vol", "dd")}, "holdout": {}}
    for kind in ("vol", "dd"):
        h = hyp.get("H4", {}).get(kind)
        if h:                                   # absent when the history/test equity runs were skipped
            out["holdout"][kind] = {"events": h["events"], "event_study": h["event_study"], "early_warning": h["early_warning"]}
    return out


def sizing_json() -> dict:
    out = {**header("sizing"), "stages": {}}
    keep = ["constant", "vt:garch", "vt:gp", "vt:hetgp", "vt:rolling", "vt:naive", "kelly:gp", "kelly:blr"]
    for stage in ("hist", "test"):
        fc = load_runs(stage).get("EQ-chg-h5")
        if fc is None:
            continue
        tab, bts = run_sizing(fc, ["naive", "rolling", "garch", "blr", "gp", "hetgp"], 2.0)
        step = 2 if stage == "hist" else 1
        curves = {}
        for k in keep:
            if k in bts:
                w = (1 + bts[k]["net"].fillna(0)).cumprod()
                curves[k] = {"wealth": w.iloc[::step].round(5).tolist(), "w": bts[k]["w"].iloc[::step].round(3).tolist()}
        idx = bts["constant"].index[::step]
        out["stages"][stage] = {"dates": [str(d)[:10] for d in idx], "curves": curves, "table": tab.to_dict(orient="records")}
    return out


def panels_json() -> dict:
    out = {**header("panels")}
    for app in ("semis", "roa"):
        if not all((RESULTS / "runs" / s / f"panel__{app}.parquet").exists() for s in ("dev", "test")):
            continue                            # ROA needs licensed Compustat data
        frames = [load_panel(s, app) for s in ("dev", "test")]
        allf = pd.concat(frames, ignore_index=True)
        conf = conformal_panel(frames, "gp", "gp+cp")
        extra = [conf]
        if app == "semis":
            extra.append(conformal_panel(frames, "guidance", "guidance+cp"))
        df = pd.concat([allf] + [e for e in extra if not e.empty], ignore_index=True)
        per = df[df["crps"].notna()].groupby(["period", "model"])["crps"].mean().unstack()
        order = sorted(per.index, key=lambda p: (str(p)))
        per = per.loc[order]
        entry = {"periods": [str(p) for p in per.index], "crps": {m: per[m].round(6).tolist() for m in per.columns}}
        if app == "semis":
            g = frames[1]
            g = g[(g["model"] == "guidance") & g["y"].notna()]
            entry["guidance_beat_rate_test"] = float((g["y"] > g["mean"]).mean())
        out[app] = entry
    return out


def main() -> None:
    hyp = json.loads((RESULTS / "hypotheses" / "holdout_results.json").read_text(encoding="utf-8"))
    export_metrics()
    tasks = export_open_forecasts("test")
    write_terminal_files(hyp)
    written = export_web(hyp)
    _dump(WEB / "stress.json", stress_json(hyp))
    _dump(WEB / "sizing.json", sizing_json())
    _dump(WEB / "panels.json", panels_json())
    dl = WEB / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    for p in EXPORTS.glob("*.csv"):
        shutil.copy2(p, dl / p.name)
    _dump(dl / "holdout_results.json", hyp)          # cleaned (NaN -> null), strict JSON
    for p in dl.glob("*_test.csv"):        # per-forecast CSVs are built in the browser from forecasts/*.json
        p.unlink()
    write_downloads_manifest()
    sizes = {p.relative_to(WEB).as_posix(): p.stat().st_size for p in WEB.rglob("*") if p.is_file()}
    print(f"open-data forecast exports: {len(tasks)} tasks; web files: {len(sizes)}, total {sum(sizes.values()) / 1e6:.1f} MB")
    for k in sorted(sizes, key=lambda k: -sizes[k])[:12]:
        print(f"  {k:45s} {sizes[k] / 1e3:8.1f} kB")


if __name__ == "__main__":
    main()
