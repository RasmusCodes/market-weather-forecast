"""Recompute one model inside existing walk-forward results (used for the post-registration GARCH fix).

  python scripts/rerun_model.py --model garch --stages dev test hist --series EQ SPX BRENT HH UST2Y UST10Y BAA10Y

The old rows of that model are archived to results/runs_archive/<label>/<stage>/<task>.parquet before
being replaced; every other model's rows are untouched (models are independent in run_task).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

SEED = 20261127


def one(task_name: str, stage: str, model: str, label: str) -> str:
    import pandas as pd

    from mwf.forecasters import GARCH
    from mwf.walkforward import RESULTS, build_task, run_task, stage_data_end, stage_origins

    series, kind, h = task_name.split("-")[0], task_name.split("-")[1], int(task_name.split("-")[2][1:])
    p = RESULTS / "runs" / stage / f"{task_name}.parquet"
    if not p.exists():
        return f"missing {stage}/{task_name}"
    old = pd.read_parquet(p)
    arch = RESULTS / "runs_archive" / label / stage
    arch.mkdir(parents=True, exist_ok=True)
    if not (arch / f"{task_name}.parquet").exists():          # never overwrite the original archive
        old[old["model"] == model].to_parquet(arch / f"{task_name}.parquet", index=False)
    task = build_task(series, kind, h, data_end=stage_data_end(series, stage))
    models = {"garch": GARCH}[model]
    new, meta = run_task(task, [models()], stage_origins(task, stage), seed=SEED)
    out = pd.concat([old[old["model"] != model], new], ignore_index=True)
    out.to_parquet(p, index=False)
    mp = p.with_suffix(".json")
    m = json.loads(mp.read_text(encoding="utf-8"))
    m.setdefault("reruns", []).append({"model": model, "label": label, "errors": meta["errors"], "timing_s": meta["timing_s"]})
    mp.write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
    return f"{stage}/{task_name}: {len(new)} new {model} rows, errors {meta['errors']}"


def main() -> None:
    from mwf.walkforward import RESULTS

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="garch")
    ap.add_argument("--stages", nargs="+", default=["dev", "test", "hist"])
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--label", default="garch_v1_unscaled_optimizer")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = []
    for stage in args.stages:
        for p in sorted((RESULTS / "runs" / stage).glob("*.parquet")):
            if "__" in p.stem:
                continue
            if p.stem.split("-")[0] in args.series:
                jobs.append((p.stem, stage))
    print(len(jobs), "task-stage pairs", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, t, s, args.model, args.label) for t, s in jobs]
        for f in as_completed(futs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
