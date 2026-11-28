"""Choose the GP kernels on the development period and freeze them in results/config.json.

Rule (fixed before the kernel results were inspected):
  * for every dev task, compute each kernel's mean CRPS on the origins where all kernels forecast;
  * rank kernels within each task (1 = lowest CRPS);
  * pick the kernel with the lowest average rank across tasks; ties -> higher mean CRPS skill vs the
    task's naive forecast (from the main suite).
GP-NARX kernels are ranked over all tasks, time-input GP kernels over the level-change tasks.
Writes results/metrics/dev_kernels.csv (RQ2 table) and results/config.json.
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from mwf.evaluate import common_origins, load_runs, write_metrics
from mwf.walkforward import RESULTS


def rank_family(runs: dict[str, pd.DataFrame], prefix: str, main: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for task, df in runs.items():
        d = df[df["model"].str.startswith(prefix)]
        if d.empty:
            continue
        models = sorted(d["model"].unique())
        c = common_origins(d, models)
        if c.empty:
            continue
        crps = c.groupby("model")["crps"].mean()
        naive = main.get(task)
        base = None
        if naive is not None:
            nv = naive[(naive["model"] == "naive") & naive["origin"].isin(c["origin"].unique())]
            base = float(nv["crps"].mean()) if not nv.empty else None
        rk = crps.rank(method="average")
        for m in models:
            rows.append({"task": task, "family": prefix.rstrip("_"), "kernel": m[len(prefix):], "crps": float(crps[m]),
                         "rank": float(rk[m]), "skill_vs_naive": (1 - float(crps[m]) / base) if base else None,
                         "n_origins": int(c["origin"].nunique())})
    return pd.DataFrame(rows)


def choose(table: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    s = table.groupby("kernel").agg(avg_rank=("rank", "mean"), mean_skill=("skill_vs_naive", "mean"),
                                    wins=("rank", lambda r: int((r == 1).sum())), n_tasks=("task", "nunique"))
    s = s.sort_values(["avg_rank", "mean_skill"], ascending=[True, False])
    return s.index[0], s


def main() -> None:
    kern = load_runs("dev", suite="kernels")
    main_runs = load_runs("dev")
    gp = rank_family(kern, "gp_", main_runs)
    gpt = rank_family(kern, "gpt_", main_runs)
    table = pd.concat([gp, gpt], ignore_index=True)
    write_metrics(table, "dev_kernels")
    k1, s1 = choose(gp)
    k2, s2 = choose(gpt)
    print("GP-NARX kernels (dev):\n", s1.round(4).to_string())
    print("\nTime-input GP kernels (dev):\n", s2.round(4).to_string())
    cfg = {"gp_kernel": k1, "gp_time_kernel": k2,
           "rule": "lowest average CRPS rank across dev tasks; ties by mean skill vs naive",
           "selected_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "gp_summary": s1.reset_index().to_dict(orient="records"),
           "gp_time_summary": s2.reset_index().to_dict(orient="records")}
    (RESULTS / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"\nselected gp_kernel={k1} gp_time_kernel={k2}")


if __name__ == "__main__":
    main()
