"""Run walk-forward experiments (resumable; one result file per task).

  python scripts/run_walkforward.py --stage dev --suite main --workers 4
  python scripts/run_walkforward.py --stage dev --suite kernels --workers 4
  python scripts/run_walkforward.py --stage test --suite main --workers 4     (after the pre-registration commit)

Suites:
  main     the model zoo of mwf.forecasters.default_models
  kernels  GP-NARX with six kernels and time-input GPs with five kernels (dev only: kernel choice, RQ2)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO = Path(__file__).resolve().parents[1]
SEED = 20261127
GP_KERNELS = ["rbf", "matern12", "matern32", "matern52", "rq", "rbf+linear"]
GPT_KERNELS = ["matern12", "matern32", "matern52", "rbf", "rq"]
CONFIG = REPO / "results" / "config.json"
# Kernels used by the published development-stage main suite, which ran BEFORE the kernel selection.
DEFAULT_CONFIG = {"gp_kernel": "matern52", "gp_time_kernel": "matern32", "source": "default before kernel selection"}


def frozen_config() -> dict:
    if CONFIG.exists():
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    return dict(DEFAULT_CONFIG)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def run_one(spec, stage: str, suite: str, force: bool, kernels: str = "frozen") -> str:
    from mwf.data.build import load_manifest
    from mwf.features import SERIES
    from mwf.forecasters import GP, GPTime, default_models
    from mwf.walkforward import RESULTS, build_task, is_level, run_task, save_run, stage_data_end, stage_origins

    task = build_task(*spec, data_end=stage_data_end(spec[0], stage))
    label = task.name if suite == "main" else f"{suite}__{task.name}"
    out = RESULTS / "runs" / stage / f"{label}.parquet"
    if out.exists() and not force:
        return f"skip {label}"
    cfg = dict(DEFAULT_CONFIG) if kernels == "default" else frozen_config()
    if suite == "main":
        models = default_models(task.kind, is_level(task.series), spx=task.series == "SPX",
                                gp_kernel=cfg["gp_kernel"], gp_time_kernel=cfg["gp_time_kernel"])
    elif suite == "kernels":
        models = [GP(k, name=f"gp_{k}") for k in GP_KERNELS]
        if task.kind == "chg" and is_level(task.series):
            models += [GPTime(k, name=f"gpt_{k}") for k in GPT_KERNELS]
    else:
        raise ValueError(suite)
    t0 = time.time()
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    df, meta = run_task(task, models, stage_origins(task, stage), seed=SEED)
    man = load_manifest()["tables"].get(SERIES[task.series][0], {})
    meta.update({"stage": stage, "suite": suite, "seed": SEED, "started": started,
                 "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                 "seconds": round(time.time() - t0, 1), "git_commit": git_commit(), "config": cfg,
                 "data_table": SERIES[task.series][0], "data_sha256": man.get("sha256"),
                 "experiment_id": f"mwf:{stage}:{label}"})
    save_run(df, meta, stage, label)
    return f"done {label} rows={len(df)} {meta['seconds']}s errors={meta['errors']}"


def main() -> None:
    from mwf.walkforward import all_tasks

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test", "hist"], required=True)
    ap.add_argument("--suite", choices=["main", "kernels"], default="main")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", nargs="*", help="filter: substrings of task names, e.g. EQ-rv UST10Y")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--exploratory", action="store_true", help="allow the kernel suite on a holdout (labelled exploratory)")
    ap.add_argument("--kernels", choices=["frozen", "default"], default="frozen",
                    help="GP kernels of the main suite: 'frozen' = results/config.json (holdouts), 'default' = Matern-5/2 "
                         "and Matern-3/2, as in the published development run that preceded the kernel selection")
    args = ap.parse_args()
    if args.stage != "dev" and args.suite != "main" and not args.exploratory:
        sys.exit("holdout stages run only the frozen main suite (use --exploratory for labelled extra analyses)")
    if args.stage != "dev" and args.kernels != "frozen":
        sys.exit("holdout stages use the frozen kernels")
    if args.stage != "dev" and not CONFIG.exists():
        sys.exit("results/config.json (frozen kernel choice) missing: run the dev stage and select_config.py first")
    from mwf.data.build import available
    from mwf.features import SERIES

    specs = all_tasks()
    if args.stage == "hist":
        specs = [s for s in specs if s[0] == "EQ"]
    if args.tasks:
        specs = [s for s in specs if any(f in f"{s[0]}-{s[1]}-h{s[2]}" for f in args.tasks)]
    missing = [s for s in specs if not available(SERIES[s[0]][0])]
    if missing:
        print("skipped, data table not built (licensed data needs local copies, see docs/DATA.md):",
              sorted({f"{s[0]} ({SERIES[s[0]][0]})" for s in missing}), flush=True)
        specs = [s for s in specs if s not in missing]
    # longest tasks first (equity has the most history)
    specs.sort(key=lambda s: (s[0] != "EQ", s[2]))
    print(f"{len(specs)} tasks, stage={args.stage}, suite={args.suite}, workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, s, args.stage, args.suite, args.force, args.kernels): s for s in specs}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # keep going; the failed task can be rerun alone
                print(f"FAILED {futs[f]}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
