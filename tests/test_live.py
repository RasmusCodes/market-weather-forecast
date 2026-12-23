"""Live ledger (mwf.live): quantile scoring, weekly origins, and the forecast -> append -> score cycle on a synthetic
series, offline. Rows are written once: re-running adds nothing, scoring never edits a forecast, edits are caught."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mwf import live as L
from mwf.data.synthetic import ou_level
from mwf.distributions import NormalPred
from mwf.features import DailySeries
from mwf.walkforward import make_task


def test_quantile_crps_and_pit_match_the_closed_forms():
    pred = NormalPred(0.4, 1.3)
    q = pred.quantiles(L.LEVELS)[0]
    for y in (-3.0, -0.5, 0.4, 1.1, 4.0):
        exact = float(pred.crps(np.array([y]))[0])
        approx = L.crps_from_quantiles(q, L.LEVELS, y)
        assert approx <= exact * 1.001 and approx == pytest.approx(exact, rel=0.03)     # slightly low: no tails
        pit = L.pit_from_quantiles(q, L.LEVELS, y)
        assert pit == pytest.approx(min(max(float(pred.cdf(np.array([y]))[0]), 0.005), 0.995), abs=0.006)


def test_last_complete_origin_skips_an_unfinished_week():
    to_fri = pd.bdate_range("2026-11-02", "2026-12-11")         # ends on Friday 11 December
    assert to_fri[L.last_complete_origin(to_fri)] == pd.Timestamp("2026-12-11")
    to_wed = pd.bdate_range("2026-11-02", "2026-12-09")         # Wednesday: that week is not over
    assert to_wed[L.last_complete_origin(to_wed)] == pd.Timestamp("2026-12-04")
    # Good Friday is no federal holiday, but the bond market shuts: the week of 2027-03-26 ends on Thursday, and a
    # weekend run is before Monday's window (the federal calendar alone waited for Friday and lost the week)
    to_thu = pd.bdate_range("2027-03-01", "2027-03-25")
    assert to_thu[L.last_complete_origin(to_thu)] == pd.Timestamp("2027-03-25")
    assert pd.Timestamp("2027-03-25") + L.BDAY == pd.Timestamp("2027-03-29")
    # a calendar holiday that has data still ends its week: Good Friday 2034, 31 December 2027 (1 January is a Saturday)
    for first, last in (("2034-03-01", "2034-04-07"), ("2027-12-01", "2027-12-31")):
        days = pd.bdate_range(first, last)
        assert days[L.last_complete_origin(days)] == pd.Timestamp(last)


@pytest.fixture()
def synthetic_world(monkeypatch, tmp_path):
    """A yield-like series ending on Friday 2026-12-11; `extend()` appends 30 more business days."""
    from mwf import forecasters

    n, extra = 2600, 30
    full = ou_level(n + extra, seed=11)
    dates = pd.bdate_range(end="2027-01-22", periods=n + extra)
    assert dates[n - 1] == pd.Timestamp("2026-12-11")
    state = {"n": n}

    def series():
        k = state["n"]
        return DailySeries("UST10Y", dates[:k], full.r[:k], full.z[:k], {})

    monkeypatch.setattr(L, "build_task", lambda s, kind, h, use_iv=False, data_end=None:
                        make_task(series(), kind, h, level_scale=100.0))
    monkeypatch.setattr(forecasters, "default_models", lambda kind, level, **kw:
                        [forecasters.Naive(), forecasters.Rolling(), forecasters.BLR()])
    monkeypatch.setattr("mwf.data.build.load_manifest", lambda: {"tables": {}})
    state["extend"] = lambda: state.update(n=n + extra)
    return state, tmp_path / "forecasts.csv"


def test_forecast_append_score_cycle(synthetic_world):
    state, path = synthetic_world
    cfg = {"gp_kernel": "rq", "gp_time_kernel": "matern12"}
    tasks = [("UST10Y", "chg", h, False) for h in (1, 5, 21)]
    created = pd.Timestamp("2026-12-12 15:00", tz="UTC")             # Saturday: before Monday's window opens
    rep = L.update(tasks, cfg, created, path, verbose=False)
    led = L.load_ledger(path)
    assert rep["added"] == 9 and len(led) == 9 and rep["scored"] == 0
    assert set(led["origin"]) == {"2026-12-11"} and led["strictly_live"].all()
    assert (led[L.QCOLS].diff(axis=1).iloc[:, 1:] >= -1e-12).all().all()          # percentiles are ordered
    assert L.update(tasks, cfg, created, path, verbose=False)["added"] == 0     # same week: nothing new
    before = L.load_ledger(path)
    state["extend"]()
    rep = L.update(tasks, cfg, pd.Timestamp("2027-01-23 15:00", tz="UTC"), path, verbose=False)
    led = L.load_ledger(path)
    assert rep["scored"] == 9 and led["y"].notna().sum() == 9                   # the Dec-11 rows matured
    assert rep["added"] == 9 and set(led["origin"]) == {"2026-12-11", "2027-01-22"}
    old = led[led["origin"] == "2026-12-11"].set_index("experiment_id")
    pd.testing.assert_frame_equal(old[L.QCOLS + ["mean", "std"]].sort_index(),
                                  before.set_index("experiment_id")[L.QCOLS + ["mean", "std"]].sort_index())
    assert L.verify(led) == []
    assert old["target_end"].notna().all() and old["hit90"].isin([0.0, 1.0]).all()
    assert L.last_updated(before) == "2026-12-12T15:00:00+00:00"
    assert L.last_updated(old) == "2027-01-23T15:00:00+00:00"                 # scoring alone counts as an update
    s = L.summary(led)
    assert s["matured"] == s["matured_strictly_live"] == 9 and set(s["models"]) == {"naive", "rolling", "blr"}
    assert s["models"]["naive"]["skill_vs_naive"] == pytest.approx(0.0) and s["models_lagged"] == {}


def test_a_lagging_source_never_logs_a_known_outcome(synthetic_world):
    """Data ending on a Wednesday: the last complete week is the previous one, whose 1-day outcome is already in
    the file (skipped); the 5-day window has begun (written, flagged as not strictly live)."""
    state, path = synthetic_world
    state["n"] -= 2                                                   # data now end on Wednesday 2026-12-09
    cfg = {"gp_kernel": "rq", "gp_time_kernel": "matern12"}
    created = pd.Timestamp("2026-12-12 15:00", tz="UTC")
    rows1, info1 = L.forecast_task(("UST10Y", "chg", 1, False), cfg, created)
    assert rows1.empty and "already in the data" in info1["skipped"] and info1["origin"] == "2026-12-04"
    rows5, info5 = L.forecast_task(("UST10Y", "chg", 5, False), cfg, created)
    assert len(rows5) == 3 and not rows5["strictly_live"].any() and set(rows5["origin"]) == {"2026-12-04"}


def test_an_edited_forecast_is_detected(synthetic_world):
    _, path = synthetic_world
    L.update([("UST10Y", "chg", 5, False)], {"gp_kernel": "rq", "gp_time_kernel": "matern12"},
             pd.Timestamp("2026-12-12 15:00", tz="UTC"), path, verbose=False)
    led = L.load_ledger(path)
    led.loc[0, "q0.950"] += 1.0
    assert led.loc[0, "experiment_id"] in L.verify(led)
    L.save_ledger(led, path)
    with pytest.raises(RuntimeError):
        L.update([("UST10Y", "chg", 5, False)], {"gp_kernel": "rq", "gp_time_kernel": "matern12"},
                 pd.Timestamp("2026-12-19 15:00", tz="UTC"), path, verbose=False)


def test_stale_data_is_skipped(synthetic_world):
    _, path = synthetic_world
    rows, info = L.forecast_task(("UST10Y", "chg", 5, False), {"gp_kernel": "rq", "gp_time_kernel": "matern12"},
                                 pd.Timestamp("2027-01-15 15:00", tz="UTC"))
    assert rows.empty and "days old" in info["skipped"]


def test_the_live_run_goes_on_when_a_download_fails(monkeypatch):
    """eia.gov refused the EIA download on 2026-12-19/20 and the whole run stopped, so the strictly live Treasury
    forecasts of that weekend were not written. The run must keep a failed series on its last table instead."""
    import mwf.data.build as B

    seen = {}

    def fake_build_all(only=None, refresh=False, keep_stale=False):
        seen.update(only=only, refresh=refresh, keep_stale=keep_stale)
        return {"rates": "ok (9248 rows)", "commodities": "stale: download failed, HTTP 403 (Forbidden) for ..."}

    monkeypatch.setattr(B, "build_all", fake_build_all)
    monkeypatch.setattr(L, "update", lambda verbose=True: {"added": 0})
    rep = L.run(refresh=True, export=False, verbose=False)
    assert seen == {"only": ["rates", "commodities"], "refresh": True, "keep_stale": True}
    assert rep["data"]["commodities"].startswith("stale:")


def test_the_weekly_job_names_the_tables_its_run_did_not_rebuild(tmp_path, monkeypatch):
    import datetime as dt
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "weekly_live", Path(__file__).resolve().parents[1] / "scripts" / "weekly_live.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"tables": {"rates": {"built_at": "2026-12-20T21:00:05+00:00", "end": "2026-12-18"},
                                          "commodities": {"built_at": "2026-12-17T10:56:01+00:00", "end": "2026-12-15"}}}))
    monkeypatch.setattr(W, "MANIFEST", man)
    stale = W.stale_tables(dt.datetime(2026, 12, 20, 21, 0, 0, 500000, tzinfo=dt.timezone.utc))
    assert stale == {"commodities": "data through 2026-12-15, table built 2026-12-17T10:56:01+00:00"}
    monkeypatch.setattr(W, "MANIFEST", tmp_path / "missing.json")
    assert set(W.stale_tables(dt.datetime(2026, 12, 20, tzinfo=dt.timezone.utc))) == {"rates", "commodities"}


def test_the_cli_pins_blas_to_one_thread():
    """Threaded BLAS moved GARCH and GP forecasts by up to 0.1% of a quantile between runs; `mwf` must load numpy
    single-threaded (as the walk-forward scripts do) so that ledger rows can be recomputed exactly."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    code = "import os, mwf.cli, numpy; print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'])"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["1", "1"]
