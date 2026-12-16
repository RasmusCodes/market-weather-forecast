"""Walk-forward engine: no look-ahead for any model, correct targets and training-pair spacing."""
from __future__ import annotations

import numpy as np
import pytest

from mwf.data.synthetic import garch_returns, ou_level
from mwf.features import DailySeries, target_logrv, target_sum, weekly_origins
from mwf.forecasters import ARDaily, BLR, GARCH, GP, GPTime, HAR, Naive, OLSFeatures, Rolling
from mwf.walkforward import make_task, pair_indices, run_task


def test_targets_are_strictly_future():
    r = np.arange(10, dtype=float)
    y = target_sum(r, 3)
    assert y[0] == 1 + 2 + 3 and np.isnan(y[-3:]).all()
    v = target_logrv(np.ones(10), 4)
    assert np.allclose(v[:6], np.log(4.0))


def test_training_pairs_end_before_origin():
    ds, _ = garch_returns(3000, seed=3)
    task = make_task(ds, "chg", 21)
    t = 2500
    idx = pair_indices(task, t, 520)
    assert idx.max() == t - 21 and np.all(np.diff(idx) == 21)
    assert np.all(idx + task.h <= t)


def _perturbed(ds: DailySeries, at: int) -> DailySeries:
    r = ds.r.copy()
    r[at:] = r[at:] * 5.0 + 0.01
    z = None if ds.z is None else ds.z.copy()
    if z is not None:
        z[at:] = z[at:] + 3.0
    return DailySeries(ds.sid, ds.dates, r, z, ds.extra)


@pytest.mark.parametrize("kind", ["chg", "rv"])
def test_no_model_sees_the_future(kind):
    ds = ou_level(2600, seed=5) if kind == "chg" else garch_returns(2600, seed=6)[0]
    h = 5
    task = make_task(ds, kind, h, level_scale=100.0 if kind == "chg" else 1.0)
    origins = weekly_origins(ds.dates, str(ds.dates[1500].date()))[:40]
    cut = int(origins[25])                      # change the data after this day
    task2 = make_task(_perturbed(ds, cut + 1), kind, h, level_scale=task.level_scale)

    def models():
        ms = [Naive(), Rolling(), OLSFeatures(), BLR(), GP("rq", max_pairs=150), GARCH(min_obs=500, n_paths=200)]
        ms.append(ARDaily() if kind == "chg" else HAR())
        if kind == "chg":
            ms.append(GPTime("matern12", window=120))
        return ms

    a, _ = run_task(task, models(), origins, seed=1, min_pairs=30)
    b, _ = run_task(task2, models(), origins, seed=1, min_pairs=30)
    cut_date = ds.dates[cut]
    for m in a["model"].unique():
        aa = a[(a.model == m) & (a.origin <= cut_date)].reset_index(drop=True)
        bb = b[(b.model == m) & (b.origin <= cut_date)].reset_index(drop=True)
        assert len(aa) > 5, m
        np.testing.assert_allclose(aa["mean"], bb["mean"], rtol=1e-10, atol=1e-12, err_msg=m)
        np.testing.assert_allclose(aa["std"], bb["std"], rtol=1e-10, atol=1e-12, err_msg=m)
        # and the perturbation is visible afterwards (the test would be vacuous otherwise)
    later = a[a.origin > cut_date + np.timedelta64(30, "D")]
    later2 = b[b.origin > cut_date + np.timedelta64(30, "D")]
    assert not np.allclose(later["mean"].to_numpy(), later2["mean"].to_numpy())


def test_garch_recovers_the_true_conditional_variance():
    """Known answer: on simulated GARCH data the fitted filter must track the true variance path."""
    from mwf.timeseries import GARCH11
    ds, s2 = garch_returns(6000, seed=8)
    m = GARCH11(dist="t").fit(ds.r)
    assert np.corrcoef(m.sigma2_[500:], s2[500:])[0, 1] > 0.97
    assert abs(np.mean(m.sigma2_[500:]) / np.mean(s2[500:]) - 1) < 0.10
    assert abs(m.alpha_ + m.beta_ - 0.98) < 0.02


def test_variance_forecasts_correlate_with_realised():
    ds, _ = garch_returns(4000, seed=8)
    task = make_task(ds, "rv", 21)
    origins = weekly_origins(ds.dates, str(ds.dates[2600].date()))[:60]
    df, _ = run_task(task, [GARCH(n_paths=400), Naive()], origins, seed=2, min_pairs=30)
    g = df[df.model == "garch"]
    assert np.corrcoef(g["mean"], g["y"])[0, 1] > 0.5


def test_holdout_uses_the_registered_data_vintage(monkeypatch):
    """A newer download must not add test-stage origins: build_task(data_end=...) cuts the data at the vintage,
    so targets past it stay unrealised (NaN) and earlier values are unchanged."""
    import pandas as pd

    import mwf.features as F
    from mwf.walkforward import REGISTERED_DATA_END, build_task, stage_data_end

    dates = pd.bdate_range("2019-01-01", periods=400)
    lvl = 2.0 + np.cumsum(np.random.default_rng(0).normal(0.0, 0.05, 400))
    monkeypatch.setattr(F, "load", lambda table: pd.DataFrame({"date": dates, "ust10y": lvl}))
    end = str(dates[299].date())
    full, cut = F.load_series("UST10Y"), F.load_series("UST10Y", end=end)
    assert cut.dates[-1] == dates[299] and cut.r.size == 299
    np.testing.assert_array_equal(cut.r, full.r[:299])
    t = build_task("UST10Y", "chg", 5, data_end=end)
    assert np.isnan(t.y[-5:]).all() and np.isfinite(t.y[-6])
    assert stage_data_end("UST10Y", "test") == REGISTERED_DATA_END["UST10Y"]
    assert stage_data_end("UST10Y", "dev") is None and stage_data_end("EQ", "hist") is None
