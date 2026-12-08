"""Walk-forward panel applications: python scripts/run_panels.py --stage dev [--apps semis roa]"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

from mwf import MODEL_VERSION  # noqa: E402
from mwf.panel import run_panel  # noqa: E402
from mwf.walkforward import RESULTS  # noqa: E402

SEED = 20261127


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--apps", nargs="*", default=["semis", "roa"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--kernels", choices=["frozen", "default"], default="frozen",
                    help="'default' = Matern-5/2, as in the published development run before the kernel selection")
    args = ap.parse_args()
    cfg_path = RESULTS / "config.json"
    if args.stage == "test" and not cfg_path.exists():
        raise SystemExit("frozen config missing; select it on the dev stage first")
    if args.stage == "test" and args.kernels != "frozen":
        raise SystemExit("the test stage uses the frozen kernel")
    if args.kernels == "default" or not cfg_path.exists():
        cfg = {"gp_kernel": "matern52", "source": "default before kernel selection"}
    else:
        cfg = json.loads(cfg_path.read_text())
    from mwf.data.build import available

    out_dir = RESULTS / "runs" / args.stage
    out_dir.mkdir(parents=True, exist_ok=True)
    for app in args.apps:
        table = {"semis": "semis", "roa": "compustat_roa"}[app]
        if not available(table):
            print(f"skip {app}: table {table} not built (licensed data needs local copies, see docs/DATA.md)")
            continue
        out = out_dir / f"panel__{app}.parquet"
        if out.exists() and not args.force:
            print("skip", app)
            continue
        t0 = time.time()
        res = run_panel(app, args.stage, gp_kernel=cfg["gp_kernel"], seed=SEED)
        res.to_parquet(out, index=False)
        meta = {"task": f"panel__{app}", "stage": args.stage, "seed": SEED, "config": cfg, "rows": len(res),
                "seconds": round(time.time() - t0, 1), "model_version": MODEL_VERSION,
                "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "experiment_id": f"mwf:{args.stage}:panel__{app}"}
        (out_dir / f"panel__{app}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(app, len(res), "rows", meta["seconds"], "s")
        print(res.groupby("model")[["crps", "logscore", "pit"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
