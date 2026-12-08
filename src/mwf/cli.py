"""Command line: `mwf info | data | demo | serve`.

The research pipeline itself (walk-forward runs, scoring, pre-registered tests, exports) lives in
`scripts/` of a repository checkout; see the README "Reproduce" section.
"""
from __future__ import annotations

import argparse
import json
import sys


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
    from .data.build import build_all
    print(json.dumps(build_all(args.only, refresh=args.refresh), indent=1))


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
    p = sub.add_parser("serve", help="local HTTP API (FastAPI)")
    p.add_argument("--port", type=int, default=8852)
    p.set_defaults(fn=_serve)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
