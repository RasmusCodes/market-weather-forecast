"""Command line: `mwf info | data | demo | live | serve`.

The research pipeline itself (walk-forward runs, scoring, pre-registered tests, exports) lives in
`scripts/` of a repository checkout; see the README "Reproduce" section.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Single-threaded BLAS before numpy loads, as in scripts/run_walkforward.py. Threaded BLAS changes the last bits of
# sums from run to run, and the optimisers of GARCH and the GPs amplify that to ~0.1% of a quantile: the live ledger
# could then not be recomputed hash for hash.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def _info(_args) -> None:
    from . import MODEL_VERSION
    from .data.build import load_manifest
    from .data.sources import SOURCES, find_local
    print(f"market-weather-forecast {MODEL_VERSION}")
    man = load_manifest()["tables"]
    print(f"processed tables: {len(man)}")
    for t, v in man.items():
        print(f"  {t:16s} {v['rows']:>8} rows  {v['start']} .. {v['end']}")
    print("sources:")
    for s in SOURCES.values():
        print(f"  {s.id:13s} {s.licence:8s} demo={s.demo:7s} local={'yes' if find_local(s) else 'no'}  {s.title}")


def _data(args) -> None:
    from .data.build import DownloadError, build_all
    try:
        print(json.dumps(build_all(args.only, refresh=args.refresh), indent=1))
    except DownloadError as e:                  # the other tables were built; say what failed and exit non-zero
        print(json.dumps(getattr(e, "status", {}), indent=1))
        sys.exit(f"download failed: {e}")


def _demo(args) -> None:
    """Synthetic walk-forward: GARCH returns and an OU level series with known parameters (no data needed)."""
    from .data.synthetic import garch_returns, ou_level
    from .evaluate import task_table
    from .features import weekly_origins
    from .forecasters import BLR, GARCH, GP, ARDaily, GPTime, Naive, Rolling
    from .walkforward import make_task, run_task

    n = args.days
    rows = []
    for ds, kind, models in [
        (garch_returns(n, seed=1)[0], "rv", lambda: [Naive(), Rolling(), GARCH(n_paths=400), BLR(), GP("rq", max_pairs=200)]),
        (ou_level(n, seed=2), "chg", lambda: [Naive(), Rolling(), ARDaily(), GARCH(n_paths=400), BLR(), GP("rq", max_pairs=200),
                                               GPTime("matern12", window=150)]),
    ]:
        task = make_task(ds, kind, 5, level_scale=100.0 if kind == "chg" else 1.0)
        origins = weekly_origins(ds.dates, str(ds.dates[int(n * 0.6)].date()))
        df, meta = run_task(task, models(), origins, seed=7, min_pairs=40)
        t = task_table(df)
        rows.append(t)
        print(f"\n{task.name}: {len(origins)} weekly origins, errors {meta['errors']}")
        print(t[["model", "n", "crps", "skill_vs_naive", "cov50", "cov90", "ks_p"]].round(4).to_string(index=False))


def _live(args) -> None:
    """Live ledger: refresh the open series, forecast the latest complete week, score matured rows (see mwf.live)."""
    from .live import run, summary, load_ledger
    rep = run(refresh=not args.no_refresh, export=not args.no_export)
    print(json.dumps({k: rep[k] for k in ("created_at", "added", "scored", "rows", "matured")}, indent=1))
    s = summary(load_ledger())
    print(f"strictly live and matured: {s['matured_strictly_live']} of {s['matured']} matured rows")
    for m, v in s["models"].items():
        print(f"  {m:8s} n={v['n']:4d}  90% coverage {v['coverage90']:.2f}  CRPS skill vs naive "
              f"{'n/a' if v['skill_vs_naive'] is None else format(v['skill_vs_naive'], '+.3f')}")


def _serve(args) -> None:
    try:
        import uvicorn
    except ImportError:
        sys.exit('install the API extra first: pip install -e ".[api]"')
    uvicorn.run("mwf.api:app", host="127.0.0.1", port=args.port)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mwf", description="Market Weather Forecast")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="data sources and processed tables").set_defaults(fn=_info)
    p = sub.add_parser("data", help="build data/processed from local inputs, downloading open data when missing")
    p.add_argument("--only", nargs="*")
    p.add_argument("--refresh", action="store_true", help="download the open data again")
    p.set_defaults(fn=_data)
    p = sub.add_parser("demo", help="synthetic walk-forward demo (no data needed)")
    p.add_argument("--days", type=int, default=3000)
    p.set_defaults(fn=_demo)
    p = sub.add_parser("live", help="live ledger: refresh open data, forecast the latest week, score matured forecasts")
    p.add_argument("--no-refresh", action="store_true", help="use the data already built")
    p.add_argument("--no-export", action="store_true", help="do not write web/data/live.json")
    p.set_defaults(fn=_live)
    p = sub.add_parser("serve", help="local HTTP API (FastAPI)")
    p.add_argument("--port", type=int, default=8852)
    p.set_defaults(fn=_serve)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
