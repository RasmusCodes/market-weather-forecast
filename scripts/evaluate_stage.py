"""Score a stage: python scripts/evaluate_stage.py --stage dev|test|hist

Writes results/metrics/<stage>_main.csv (time-series tasks, incl. conformal wrappers and, for SPX,
the risk-neutral density) and results/metrics/<stage>_panels.csv.
"""
from __future__ import annotations

import argparse

import pandas as pd

from mwf.evaluate import add_conformal, load_runs, task_table, write_metrics
from mwf.options import rnd_forecasts
from mwf.panel_eval import evaluate_panels

PRIOR = {"dev": (), "test": ("dev",), "hist": ()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test", "hist"], required=True)
    args = ap.parse_args()
    runs = load_runs(args.stage)
    tables = []
    for task, df in sorted(runs.items()):
        frames = [df]
        earlier = [load_runs(s).get(task) for s in PRIOR[args.stage]]
        earlier = [e for e in earlier if e is not None]
        conf = add_conformal(earlier + [df])
        if not conf.empty:
            frames.append(conf[conf["origin"].isin(df["origin"].unique())])
        if task == "SPX-chg-h21":
            rnd = rnd_forecasts(pd.DatetimeIndex(sorted(df["origin"].unique())))
            rnd.to_parquet(df.attrs.get("path", None) or f"results/runs/{args.stage}/rnd__SPX-chg-h21.parquet", index=False)
            frames.append(rnd)
        t = task_table(pd.concat(frames, ignore_index=True))
        if not t.empty:
            t.insert(0, "stage", args.stage)
            tables.append(t)
        print("scored", task, flush=True)
    main_t = pd.concat(tables, ignore_index=True)
    print(write_metrics(main_t, f"{args.stage}_main"))
    if args.stage != "hist":
        pt = evaluate_panels(args.stage, PRIOR[args.stage])
        print(write_metrics(pt, f"{args.stage}_panels"))


if __name__ == "__main__":
    main()
