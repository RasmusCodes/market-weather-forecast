"""Write results/preregistration.json from the development metrics and the frozen config."""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from mwf import MODEL_VERSION
from mwf.walkforward import RESULTS, STAGES


def main() -> None:
    dev = pd.read_csv(RESULTS / "metrics" / "dev_main.csv")
    panels = pd.read_csv(RESULTS / "metrics" / "dev_panels.csv")
    bench = dev.groupby("task")["best_simple"].first().to_dict()
    for t in ("HH-chg-h21",):
        bench.setdefault(t, "garch")
    for table in ("semis:all", "roa:all"):
        bench[table.split(":")[0]] = panels.loc[panels["table"] == table, "best_simple"].iloc[0]
    cfg = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    pre = {
        "schema": "mwf.preregistration/1", "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model_version": MODEL_VERSION, "stages": STAGES, "config": {k: cfg[k] for k in ("gp_kernel", "gp_time_kernel", "rule")},
        "benchmarks_best_simple": bench,
        "hypotheses": {
            "H1": "gp CRPS < pre-registered best simple model, one-sided DM, Holm across tasks (test family; history family separately)",
            "H1b": "gp vs blr, two-sided DM, Holm",
            "H2": "exploratory: kernel-rank stability dev vs test",
            "H3": "gp+aci |cov90-0.90|<=0.025 on >=80% of time-series tasks; fewer Kupiec rejections than gp",
            "H4": "vol-rule onsets, history+test: 8-week pre-onset rise in log sd (garch, gp, hetgp, blr, naive, gp epistemic), one-sided, Holm; AUC vs realized-vol benchmark",
            "H5": "history stage primary, test confirms sign: vt:garch>constant (one-sided), vt:gp vs vt:garch, kelly:gp vs vt:gp (two-sided), Holm",
            "O1": "SPX-rv-h21: iv_cal < blr (one-sided DM)", "O2": "RND coverage/PIT tests", "O3": "RND vs garch two-sided DM",
            "P1": "semis guided: guidance+cp < gp (one-sided)", "P2": "panels: gp vs blr (two-sided)",
        },
    }
    (RESULTS / "preregistration.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    print(json.dumps(bench, indent=1))


if __name__ == "__main__":
    main()
