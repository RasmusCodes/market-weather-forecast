"""Scoring rules against numerical integration; tests against statsmodels and known cases."""
from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as sst
from statsmodels.stats.multitest import multipletests

from mwf import stats as S
from mwf.distributions import EmpiricalPred, NormalPred, StudentTPred
from mwf.scoring import crps_numeric, interval_score


@pytest.mark.parametrize("y", [-2.5, 0.1, 1.7])
def test_crps_normal_and_t_closed_forms(y):
    n = NormalPred(0.3, 1.2)
    ref = crps_numeric(lambda x: sst.norm.cdf(x, 0.3, 1.2), y, -40, 40)
    assert abs(n.crps(y)[0] - ref) < 1e-8
    t = StudentTPred(0.3, 0.9, 4.5)
    ref = crps_numeric(lambda x: sst.t.cdf((x - 0.3) / 0.9, 4.5), y, -np.inf, np.inf)
    assert abs(t.crps(y)[0] - ref) < 1e-7


def test_crps_empirical_identity_and_convergence():
    rng = np.random.default_rng(0)
    s = rng.normal(size=400)
    e = EmpiricalPred(s)
    y = 0.4
    brute = np.mean(np.abs(s - y)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :]))
    assert abs(e.crps(y)[0] - brute) < 1e-12
    big = EmpiricalPred(rng.normal(size=200_000))
    assert abs(big.crps(y)[0] - NormalPred(0, 1).crps(y)[0]) < 5e-3


def test_pit_and_intervals():
    n = NormalPred([0.0, 1.0], [1.0, 2.0])
    lo, hi = n.interval(0.95)
    np.testing.assert_allclose(lo, [-1.959964, 1 - 2 * 1.959964], atol=1e-6)
    assert np.allclose(n.cdf([0.0, 1.0]), 0.5)
    e = EmpiricalPred(np.arange(1, 101, dtype=float))
    assert abs(e.cdf(50.5)[0] - 0.5) < 1e-12
    assert interval_score(0.0, -1.0, 1.0, 0.1) == 2.0
    assert interval_score(2.0, -1.0, 1.0, 0.1) == 2.0 + 20.0


def test_dm_equals_hac_regression_on_constant():
    rng = np.random.default_rng(3)
    e = rng.standard_normal(300)
    d = np.empty(300)
    d[0] = e[0]
    for t in range(1, 300):
        d[t] = 0.1 + 0.5 * d[t - 1] + e[t]
    l1, l2 = d, np.zeros(300)
    dm = S.diebold_mariano(l1, l2, h=5, hln=False)
    ref = sm.OLS(d, np.ones((300, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    assert abs(dm["stat"] - ref.tvalues[0]) < 1e-10


def test_holm_matches_statsmodels():
    p = np.array([0.01, 0.04, 0.03, 0.2, 0.005])
    np.testing.assert_allclose(S.holm(p), multipletests(p, method="holm")[1], atol=1e-12)


def test_coverage_tests_behave():
    rng = np.random.default_rng(1)
    good = (rng.random(2000) < 0.05).astype(float)
    assert S.kupiec_pof(good, 0.05)["pvalue"] > 0.01
    bad = (rng.random(2000) < 0.10).astype(float)
    assert S.kupiec_pof(bad, 0.05)["pvalue"] < 1e-6
    clustered = np.zeros(2000)
    for start in range(0, 2000, 200):
        clustered[start:start + 10] = 1.0
    assert S.christoffersen(clustered, 0.05)["p_ind"] < 1e-6
    u = rng.random(1000)
    assert S.berkowitz(u)["pvalue"] > 0.01
    too_narrow = sst.norm.cdf(rng.normal(scale=1.5, size=1000))
    assert S.berkowitz(too_narrow)["pvalue"] < 1e-6


def test_stationary_bootstrap_block_structure():
    rng = np.random.default_rng(0)
    I = S.stationary_bootstrap_indices(1000, 10.0, rng, size=200)
    assert I.shape == (200, 1000) and I.min() >= 0 and I.max() < 1000
    steps = (np.diff(I, axis=1) % 1000) == 1          # consecutive indices inside a block
    # a new block starts with probability 1/10 (plus the rare case a fresh start lands on idx+1)
    assert abs(1 - steps.mean() - 0.1) < 0.01


def test_bootstrap_sharpe_diff():
    rng = np.random.default_rng(2)
    r = rng.normal(0.001, 0.02, 600)
    res = S.bootstrap_sharpe_diff(r, r, n_boot=200)
    assert res["diff"] == 0.0 and res["ci_low"] == 0.0
    res = S.bootstrap_sharpe_diff(r + 0.004, r, n_boot=300)
    assert res["diff"] > 0 and res["pvalue"] < 0.05
