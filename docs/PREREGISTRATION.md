# Pre-registration

**Status.** Written on 2026-11-28 after the development-stage runs (origins 2000-01-01 to
2014-12-31) and the kernel selection, and **before any forecast for the two holdout stages
existed**: the test stage (origins from 2015-01-01) and the history stage (US equity tasks,
origins 1936-01-01 to 1999-12-31). The commit that adds this file is the registration; its hash
and timestamp are the record. Everything below is binding for the holdout analyses. Anything not
listed here and computed later is labelled *exploratory* in the reports.

## 1. Data and stages

| Task family | Series (source) | Daily data | Dev origins | Test origins | History origins |
|---|---|---|---|---|---|
| Returns, h = 1, 5, 21 trading days | US equity market excess return (Fama/French Mkt-RF) | 1926-07 to 2026-09 | 2000-2014 | 2015-2026 | 1936-1999 |
| Realized variance, h = 5, 21, 63 | same | same | same | same | same |
| Interest-rate changes, h = 1, 5, 21 | 2y and 10y Treasury par yields (US Treasury) | 1990-01 to 2026-11 | 2000-2014 | 2015-2026 | - |
| Credit-spread changes, h = 1, 5, 21 | Moody's Baa minus 10y Treasury (FRED/Moody's, Treasury) | 1990-01 to 2026-11 | 2000-2014 | 2015-2026 | - |
| Commodity log returns, h = 1, 5, 21 | Brent, Henry Hub spot (EIA) | 2007-01 / 2008-01 to 2026-11 (thin earlier years cut) | 2010-2014 in practice | 2015-2026 | - |
| Options comparison, h = 21 | S&P 500 (OptionMetrics prices, 30-day surface; Cboe VIX) | 1996-01 to 2025-08 | 2000-2014 | 2015-2025-08 | - |
| Revenue growth, next quarter | 49 US semiconductor companies (SEC filings) | 2009-2026 | 2013-2020 | 2021-2026 | - |
| Earnings (ROA next year) | S&P 500 members (Compustat, point-in-time membership) | 1962-2024 | fiscal years 1980-2004 | 2005-2023 | - |

Weekly origins (last trading day of each week). Training pairs end at t - h with spacing
max(5, h) days (non-overlapping targets). No feature, scaler or hyperparameter uses data after the
origin; tests in `tests/` check this.

## 2. Frozen configuration

* Model zoo (`mwf.forecasters.default_models`): naive, rolling, ar (AR(p) by BIC on daily changes; HAR
  regression for variance), ols, garch (GARCH(1,1)-t, filtered historical simulation), ewma (variance
  only), blr (conjugate Normal-Inverse-Gamma ridge prior), gp, hetgp, gp_time (level series),
  iv_raw / iv_cal (S&P 500 only). Conformal wrappers on stored forecasts: gp+cp (normalised split
  conformal), gp+aci (normalised adaptive conformal inference, gamma = 0.01), ar+cp (split), window
  260 forecasts, minimum 52; the test stage may calibrate on development-stage forecasts (they are
  out-of-sample and earlier).
* Kernels chosen on the development stage by the rule in `scripts/select_config.py` (lowest average
  CRPS rank across tasks): **GP regression kernel = rational quadratic (isotropic)**; **time-input GP
  kernel = Matern 1/2**. hetgp uses the same mean kernel and an ARD RBF kernel for log noise.
* Refits: gp every 52 origins (posterior every origin), hetgp every 26, AR / GARCH every 13. Seed 20261127.
* Panels: features and models as in `mwf.panel` (gp = rational quadratic, most recent 600 / 800 rows).

## 3. Metrics

Primary score: mean CRPS on the common origins of a task (every compared model has a forecast).
Calibration: coverage of central 50/80/90/95% intervals, Kupiec (unconditional) and Christoffersen
(independence) tests at 90%, PIT uniformity (Kolmogorov-Smirnov, Berkowitz). Variance targets also
report QLIKE. Diebold-Mariano tests on CRPS with Newey-West lags ceil(h/5) (time series) or on
period-averaged CRPS (panels). One-sided p = half the two-sided p in the predicted direction.

## 4. Hypotheses, tests and decision rules

**H1 - When do GPs beat simple models?** For each test-stage task (22 time-series tasks with a
development benchmark, HH-chg-h21, SPX-rv-h21, SPX-chg-h21 and the two panels): one-sided DM test
that gp has lower CRPS than the task's *pre-registered best simple model*: the lowest-CRPS model among
{naive, rolling, ar, garch, ewma} on the development stage (panels: {naive, rolling, ols}); tasks
without a development benchmark use garch (Appendix A lists them). Holm correction across all
tasks at 5%. The history stage (6 equity tasks) is a separate family with the same rule.
*Expectation from development data, not a hypothesis that can be "rescued":* wins on variance targets
at short horizons, losses on most change/return targets.

**H1b - Does non-linearity help?** Two-sided DM, gp versus blr (same features, same training rows),
Holm across the same tasks.

**H2 - Kernel choice.** The choice is already made (development). Exploratory only: a test-stage
rerun of the kernel suite and the Spearman correlation of kernel ranks between stages.

**H3 - Are the intervals calibrated?** For the time-series tasks in the test stage: (a) gp+aci has
|coverage90 - 0.90| <= 0.025 on at least 80% of tasks; (b) gp+aci has fewer Kupiec rejections
(p < 0.05) than raw gp. Christoffersen independence results are reported for every model (expected:
marginal coverage can be repaired, conditional coverage cannot by a constant-width correction).

**H4 - Does uncertainty rise before market stress?** Onsets by the volatility rule in
`mwf.research.stress` (primary) and the drawdown rule (secondary), equity market, holdout sample =
history stage plus test stage. Uncertainty measures from EQ-chg-h21: log predictive sd of garch, gp,
hetgp, blr, naive, and gp's epistemic sd. Event study of the 8-week change before onset versus
placebo weeks; one-sided p (rise), Holm across the six measures. Early warning: AUC of the 8-week
change for an onset within 4 weeks, with a bootstrap CI, compared with the same statistic from
trailing realized volatility. Decision: a measure "rises before stress" if its Holm-adjusted p < 0.05;
it "adds early warning" only if its AUC CI lies above the realized-volatility AUC.

**H5 - Can uncertainty improve position sizing?** Rules in `mwf.research.sizing` on EQ-chg-h5,
2 bp per unit turnover (10 bp reported). Primary sample = history stage (1936-1999); confirmation =
same sign in the test stage. H5a: vt:garch net Sharpe > constant (one-sided stationary-bootstrap p);
H5b: vt:gp vs vt:garch (two-sided); H5c: kelly:gp vs vt:gp (two-sided). Holm over {H5a, H5b, H5c}.

**O - Options comparison (S&P 500, test stage).** O1: iv_cal has lower CRPS than the best non-implied
model of the development stage on SPX-rv-h21 (blr), one-sided DM. O2: the risk-neutral density's 90%
interval coverage and PIT uniformity (Kupiec, KS, Berkowitz); expected over-coverage because the
density contains risk premia. O3: risk-neutral density vs garch, two-sided DM on SPX-chg-h21 CRPS.
The GP is never treated as a risk-neutral distribution.

**P - Panels (test stage).** P1: on guided semiconductor quarters, guidance+cp beats gp (one-sided DM);
P2: gp vs blr on both panels (two-sided).

## 5. Reporting commitments

All pre-registered results are reported whatever their sign, with effect sizes and uncertainty;
failed experiments and bugs found during development are documented in `docs/EXPERIMENT_LOG.md`.
No investment edge is claimed unless a pre-registered holdout test supports it after costs.

## Appendix A - development benchmarks (best simple model by development CRPS)

| Task | Benchmark | | Task | Benchmark |
|---|---|---|---|---|
| BAA10Y-chg-h1/h5/h21 | garch | | UST10Y-chg-h1/h5/h21 | garch |
| BRENT-chg-h1/h5/h21 | rolling | | UST2Y-chg-h1 | garch |
| EQ-chg-h1/h5/h21 | garch | | UST2Y-chg-h5/h21 | rolling |
| EQ-rv-h5/h21/h63 | ar (HAR) | | HH-chg-h1/h5 | garch |
| SPX-chg-h21 | garch | | HH-chg-h21 | garch (no development benchmark) |
| SPX-rv-h21 | ar (HAR) | | semis, roa | ols |

Machine-readable copy: `results/preregistration.json`.
