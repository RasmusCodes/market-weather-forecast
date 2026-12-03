"""Sensitivity of H1 to the post-registration GARCH fix.

With the corrected GARCH, the development-stage best simple model of the four variance tasks becomes
garch instead of ar (HAR). The registered H1 keeps the registered benchmarks; this script reports the
same one-sided DM test of gp against the corrected garch on those tasks (Holm within each stage).
Writes results/hypotheses/sensitivity_garch_benchmark.json.
"""
from __future__ import annotations

import json

import pandas as pd

from mwf import stats as S
from mwf.walkforward import RESULTS

import run_hypotheses as rh   # same helpers as the registered analysis


def main() -> None:
    out = {}
    for stage, tasks in (("test", ["EQ-rv-h5", "EQ-rv-h21", "EQ-rv-h63", "SPX-rv-h21"]),
                         ("hist", ["EQ-rv-h5", "EQ-rv-h21", "EQ-rv-h63"])):
        rows = []
        for t in tasks:
            r = rh.pair_test(rh.task_frame(stage, t), "gp", "garch")
            r["task"] = t
            rows.append(r)
        df = pd.DataFrame(rows)
        df["p_holm"] = S.holm(df["p_a_better"].to_numpy())
        out[stage] = df.to_dict(orient="records")
        print(stage)
        print(df[["task", "crps_a", "crps_b", "skill", "dm", "p_a_better", "p_holm"]].round(4).to_string(index=False))
    from mwf.export import _clean
    (RESULTS / "hypotheses" / "sensitivity_garch_benchmark.json").write_text(json.dumps(_clean(out), indent=1, allow_nan=False),
                                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
