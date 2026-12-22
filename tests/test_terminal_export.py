"""The quant-terminal export speaks the terminal's vocabulary (quant-terminal docs/SDK.md): metric names and
result kinds it recognises, at most the 60 entries it reads, and `experiments: sdk_only` in the manifest."""
from __future__ import annotations

import json

import pytest

from mwf.export import REPO, RESULTS, TERMINAL_MAX_ENTRIES, terminal_experiments

METRICS = {"sharpe", "sortino", "calmar", "alpha", "t_stat", "p_value", "ic", "ir", "hit_rate", "cagr", "ann_return",
           "total_return", "max_drawdown", "volatility", "turnover", "beta", "r2", "mae", "rmse", "mape", "brier",
           "log_loss", "auc", "accuracy", "pnl", "corr", "n_obs"}
WEAK = {"n_obs", "corr", "beta", "volatility"}
KINDS = {"historical_backtest", "simulation", "statistical_study", "forecast_evaluation", "live", "paper", "synthetic_demo"}
HYP = RESULTS / "hypotheses" / "holdout_results.json"


@pytest.mark.skipif(not HYP.exists(), reason="holdout results not present")
def test_every_entry_is_readable_by_the_terminal():
    exps = terminal_experiments(json.loads(HYP.read_text(encoding="utf-8")))
    assert 0 < len(exps) <= TERMINAL_MAX_ENTRIES
    assert {e["hypothesis"][:2] for e in exps} >= {"H1", "H3", "H4", "H5", "O1", "O2", "O3", "P1", "P2"}
    for e in exps:
        assert e["result_kind"] in KINDS, e["name"]
        assert [k for k in e["metrics"] if k in METRICS and k not in WEAK], e["name"]
        assert all(isinstance(v, (int, float)) for v in e["metrics"].values()), e["name"]
        assert 0.0 <= e["metrics"].get("p_value", 0.5) <= 1.0
        assert e["oos"] is True and e["period"] and e["verdict"]
    assert len({e["name"] for e in exps}) == len(exps)          # the terminal keys entries by name


def test_manifest_makes_the_log_the_experiment_list():
    text = (REPO / "quant-terminal.yaml").read_text(encoding="utf-8")
    assert 'experiments: "sdk_only"' in text and 'category: "research_tools"' in text


def test_published_schemas_match_the_outputs():
    """schemas/*.json parse, and their required fields are what the code writes."""
    from mwf.live import COLUMNS

    sch = {p.stem.replace(".schema", ""): json.loads(p.read_text(encoding="utf-8")) for p in (REPO / "schemas").glob("*.json")}
    assert {"metrics_row", "forecast_row", "live_forecast_row", "terminal_experiment", "holdout_results"} <= set(sch)
    assert set(sch["live_forecast_row"]["required"]) <= set(COLUMNS)
    if HYP.exists():
        hyp = json.loads(HYP.read_text(encoding="utf-8"))
        assert set(sch["holdout_results"]["required"]) <= set(hyp)
        h1 = sch["holdout_results"]["$defs"]["h1_row"]["required"] + sch["holdout_results"]["$defs"]["dm"]["required"]
        assert all(set(h1) <= set(r) for r in hyp["H1_test"])
        assert all(set(sch["terminal_experiment"]["required"]) <= set(e) for e in terminal_experiments(hyp))
