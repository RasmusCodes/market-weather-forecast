# Experiment log: bugs, failed attempts and decisions

Kept so the results can be judged with their history. Development-stage items happened before the
pre-registration (commit 6852f40); holdout items after it.

## Before the pre-registration (development stage)

| # | What happened | Consequence |
|---|---|---|
| 1 | General-nu Matérn gradient first computed by central differences; scikit-learn uses a forward difference | replaced by the exact Bessel derivative; test tolerance vs scikit-learn 5e-5 for this kernel only |
| 2 | Rational-quadratic hyperparameters ordered (length_scale, alpha); scikit-learn orders alphabetically | order changed to (alpha, length_scale) |
| 3 | Matérn with very large nu returned NaN (Bessel overflow at tiny distances) | limit value 1 used where K_nu overflows |
| 4 | The CRPS reference integral (grid across the jump at y) was the inaccurate side of a failing test | reference now integrates F^2 and (1-F)^2 separately with adaptive quadrature |
| 5 | MAPIE comparison of ACI disagreed | MAPIE's time-series default is an asymmetric signed-residual score; compared with its symmetric score; MAPIE cannot return infinite intervals, so the comparison stops where alpha_t < 1/(n+1) |
| 6 | ACI coverage test used a tolerance stricter than the theorem | now asserts the Gibbs-Candès bound itself |
| 7 | GP fits took ~0.7 s per origin | gradient via the contraction identity (no n x n x p array), LAPACK potri inverse, no duplicate likelihood after fitting: ~2x faster fits, 3x faster conditioning |
| 8 | Semiconductor OLS forecasts blew up (sd ~ 300,000) | exact collinearity g_yoy1 = 4 x g_mean4 (both log growth over four quarters); g_mean4 dropped; OLS now refuses rank-deficient designs |
| 9 | EIA files are thin: Henry Hub 58-194 prices a year before 2008, Brent 127-230 in 1994-2006 | first gap rule (> 5 days) cut Brent to 2006 because of one holiday; replaced by a coverage rule (< 230 prices a year) |
| 10 | Risk-neutral densities had "negative probability" of 10-2,790% of total mass | (a) +-50-delta put/call quotes 0.0002 apart with different vols made the spline explode -> merged; (b) round-off in deep in-the-money calls -> closed-form density; (c) put/call vol mismatch at the money -> calls aligned to puts (assumption); (d) clamped spline overshoot and flat-wing kinks -> natural spline with linear wings; negative mass now ~0 (one date 6.9%) |
| 11 | First stress-onset rule (10-year 95th percentile) found one onset in 2000-2014 | replaced by a relative rule (1.75 x one-year median after calm), giving 54 onsets 1927-2026 |
| 12 | Stationary bootstrap generated indices in a Python loop (minutes per test) | vectorised (same scheme: running maximum of block starts) |

## After the pre-registration (holdout)

| # | What happened | Consequence |
|---|---|---|
| 13 | **GARCH optimiser stuck at its starting values on decimal returns.** A synthetic known-answer test showed a +0.56 log-variance bias; comparison with `arch` on real data showed alpha = 0.030, beta = 0.950, nu = 8 (the start) instead of e.g. 0.079 / 0.914 / 8.14 for US equities | `GARCH11.fit` now fits standardised returns (omega ~ 1 instead of 1e-6) and maps back exactly; regression test at scales 0.01 / 1 / 100; GARCH re-run for all 52 task-stage pairs with `scripts/rerun_model.py`; old forecasts in `results/runs_archive/garch_v1_unscaled_optimizer/` (local) and old metrics/holdout results in `results/archive_garch_v1/` |
| 13a | Effect of the fix | GARCH CRPS: median change -0.2% (dev), -0.1% (test), -2.2% (history); largest improvements -18%, -15%, -13% (decimal-return series). Rate and credit series (basis points) were already well scaled. H1-H5 verdicts unchanged; O3 p 0.026 -> 0.016 |
| 13b | Registered benchmarks under the corrected GARCH | on the four variance tasks GARCH would have been the development-stage winner instead of HAR; the registered analysis keeps HAR, and a sensitivity analysis against corrected GARCH is reported (only the 5-day variance win survives Holm) |
| 14 | Henry Hub GARCH differs from `arch` | ours has the higher likelihood (5235.7 vs 5229.9): `arch` stopped at its default start on this jumpy series |
| 15 | Synthetic GARCH bias test averaged over one 14-month calm window | replaced by a check against the known true conditional variance (correlation > 0.97) |
| 16 | Readiness check (2026-12-07): docs promised that a fresh clone downloads the EIA data, but the builder pointed to a non-existent script; the semiconductor panel was not downloaded either; `mwf serve` lacked uvicorn; the GARCH sensitivity script needed PYTHONPATH and was not in the README | downloads added for EIA and the panel (Treasury and French ones exercised for the first time); a copy of the repository with no local data rebuilt all four open tables, identical to the published inputs on every shared date; licensed tasks now skip cleanly; uvicorn in the `api` extra (`mwf serve` checked live); the sensitivity script runs directly and reproduced its published output exactly |
| 17 | Same check: re-running a development task from the fresh copy matched the published forecasts exactly for every non-GP model, but not for the GPs | the published development run predates the kernel selection (Matérn-5/2 / Matérn-3/2), while a clone already contains `results/config.json` (rational quadratic / Matérn-1/2); `--kernels default` added to `run_walkforward.py` and `run_panels.py` and used in the README's development steps |
| 18 | Readiness check (2026-12-14): the holdout had no fixed end. The test stage ran "to the data end", so a run after a data refresh, or from a fresh clone (which downloads newer data), would have added holdout weeks and changed published numbers; the same held for the H4 stress study and the semiconductor panel | the holdout is pinned to the data end dates of the registration (`REGISTERED_DATA_END` in `walkforward.py`; the panel's last registered origin, 2026-11-10; the equity end date for H4); on data refreshed to 2026-12-11, re-running the 21-day Henry Hub and 10-year Treasury tasks reproduced 5,589 of 5,589 forecasts each, with zero difference (unpinned, each would have gained three weeks); regression test `test_holdout_uses_the_registered_data_vintage` |
| 19 | `--refresh` still used local copies found next to the repository, and the Treasury fetcher re-downloaded only the current year, so a January run could miss the last days of December | a refresh now always downloads; the current and previous Treasury years are always fetched again; tests for both |
| 20 | The quant-terminal export used metric names and result kinds outside the terminal's vocabulary, so most experiments showed no metrics there; the download manifest of the terminal was written by hand and listed wrong file sizes (e.g. 126,398 bytes for a 72,636-byte file) | the export now writes the terminal's names (53 experiments: `p_value`, `n_obs`, `sharpe`, ...; kinds `forecast_evaluation`, `statistical_study`, `historical_backtest`) and `experiments: sdk_only`, checked against the terminal's own parser; the manifest is generated from the files (bytes, CSV rows) |
| 21 | Live ledger, first run (2026-12-14 01:16 UTC, Sunday evening in New York). The Treasury forecasts for the 2026-12-11 origin were made before Monday's target window: strictly live. The EIA files ended on 2026-12-08, so the newest complete origin was 2026-12-04 and the outcomes of the 1-day Brent and Henry Hub forecasts (2026-12-07) were already in the data: those 18 rows were logged and scored at once. The run used the ledger code before it was committed, and its rows record `git_commit` 9a8e4a5 without a `+dirty` marker (added afterwards) | ledger rows are never edited or removed, so all 108 rows stay; the 54 EIA rows are flagged not strictly live and kept out of the live scores. A forecast whose outcome is already in the data is no longer logged (regression test), and `git_commit` now carries `+dirty` when `src/` has uncommitted changes. Recomputing the first run with the committed code, the same data and the same creation time reproduced all 90 rows the current rules would log, hash for hash (the other 18 are the skipped 1-day EIA rows). A first attempt did not: with multithreaded BLAS, GARCH and the three GPs moved by up to 0.09% of a quantile (threads change the last bits of sums and the optimisers amplify them), while the closed-form models matched to the 10 stored digits. The walk-forward scripts already pinned BLAS to one thread; `mwf` now does too (regression test) |

To reproduce the pre-fix GARCH numbers in `results/archive_garch_v1/`, use `src/mwf/timeseries.py` from
commit 6852f40 (the estimator before the scaling fix); a fresh pipeline run uses the corrected estimator.

## Negative or null results (all reported)

* GP beat the registered simple benchmark on 3 of 25 holdout tasks; against corrected GARCH on 1.
* GP never beat Bayesian linear regression significantly; ARD kernels lost to one isotropic length scale.
* Time-input GPs were among the worst forecasters of every level series.
* GP total predictive sd does not rise before stress; no uncertainty measure adds meaningful early warning.
* Volatility targeting did not raise the Sharpe ratio; sizing on GP means made it significantly worse (test).
* Raw GP intervals were miscalibrated (13 of 23 Kupiec rejections); conformal wrappers repaired marginal
  but not conditional coverage.
