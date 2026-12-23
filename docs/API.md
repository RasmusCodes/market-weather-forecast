# Interfaces and output schemas

## Python API (selected)

```python
from mwf.kernels import RBF, Matern, RationalQuadratic, ConstantKernel as C, make_kernel
from mwf.gp import GaussianProcessRegressor
from mwf.hetgp import HeteroscedasticGP
from mwf.bayes import ConjugateBayesianRegression, BayesianRidge, GaussianLinearModel
from mwf.linear import OLS
from mwf.timeseries import AR, GARCH11, ewma_variance
from mwf.conformal import SplitConformal, ACI, conformalize_stream
from mwf.distributions import NormalPred, StudentTPred, EmpiricalPred   # .cdf .ppf .crps .logpdf .interval
from mwf.options import smile_points, rnd_from_smile, rnd_summary
from mwf.walkforward import build_task, make_task, run_task, stage_origins
from mwf.evaluate import task_table, add_conformal
from mwf import stats   # diebold_mariano, holm, kupiec_pof, christoffersen, berkowitz, bootstrap_sharpe_diff

gp = GaussianProcessRegressor(C(1.0) * Matern(1.0, nu=1.5), noise_variance=0.1).fit(X, y)
mean, sd_y = gp.predict(X_new, return_std=True, include_noise=True)
```

## Command line

| Command | What it does |
|---|---|
| `mwf info` | sources, licence classes, processed tables |
| `mwf data [--only ...]` | build `data/processed` (local inputs or public fetchers) |
| `mwf demo [--days N]` | synthetic walk-forward demo, no data needed |
| `mwf live [--no-refresh] [--no-export]` | refresh Treasury and EIA data, append new live forecasts, score matured ones, write `web/data/live.json` |
| `mwf serve [--port 8852]` | local HTTP API at http://127.0.0.1:8852 (needs `pip install -e ".[api]"`, which includes uvicorn) |
| `python scripts/run_walkforward.py --stage dev|test|hist --suite main|kernels` | walk-forward runs (resumable) |
| `python scripts/run_panels.py --stage dev|test` | revenue-growth and ROA panels |
| `python scripts/select_config.py` | kernel choice on the development stage -> `results/config.json` |
| `python scripts/evaluate_stage.py --stage ...` | scores -> `results/metrics/<stage>_main.csv`, `_panels.csv` |
| `python scripts/run_hypotheses.py` | pre-registered tests -> `results/hypotheses/` |
| `python scripts/export_all.py` | exports, terminal manifest files, terminal data |

## HTTP API (`mwf serve`, FastAPI, OpenAPI docs at `/docs`)

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/health` | | `{status, model_version}` |
| GET | `/api/meta` | | project metadata (tasks, models, stages, provenance) |
| GET | `/api/metrics` | `stage=dev|test|hist` | scored rows (schema below) |
| GET | `/api/hypotheses` | | pre-registered holdout results |
| POST | `/api/gp/fit` | `{x[], y[], x_new[], kernel, length_scale, noise_variance, optimize}` | `{mean[], std_f[], std_y[], model}` |
| POST | `/api/conformal/interval` | `{residuals[], yhat, alpha, scale?}` | `{lower, upper, quantile, n_calibration}` |

## Files for the quant terminal

| File | Schema |
|---|---|
| `quant-terminal.yaml` | terminal manifest: name, category, summary, data_sources, outputs; `experiments: sdk_only` makes `results/terminal_experiments.json` the experiment list |
| `results/terminal_experiments.json` | list of `{name, metrics{...}, oos, costs, result_kind, period, hypothesis, verdict, dataset, logged}` ([schema](../schemas/terminal_experiment.schema.json)) |
| `results/exports/<stage>_main.csv|json` | metrics with `experiment_id`; JSON adds a header (below) and `data_provenance` |
| `results/hypotheses/holdout_results.json` | every pre-registered test (H1, H3, H4, H5, O, P) with effect sizes and p-values ([schema](../schemas/holdout_results.schema.json)) |
| `results/exports/forecasts/<task>_test.csv` | (local, open-data tasks) row-level forecasts |
| `results/live/forecasts.csv` | the live ledger, one row per task, model and origin ([schema](../schemas/live_forecast_row.schema.json), below) |

**Experiments for the quant terminal.** 53 entries, one per pre-registered test: 31 H1 comparisons
(test and history stages), H3a/H3b, eight H4 early-warning tests, six H5 sizing rules at 2 bp, O1-O3,
P1 and two P2 panels. Metric names come from the terminal's vocabulary (`p_value`, `n_obs`, `sharpe`,
`max_drawdown`, `turnover`, `hit_rate`, `auc`, ...); `p_value` is Holm-adjusted where the registration
says so. `result_kind` is `forecast_evaluation` (scored out-of-sample forecasts), `statistical_study`
(H4) or `historical_backtest` (H5). The terminal reads at most 60 entries, so the export refuses to
write more.

JSON header (all exports): `schema` (e.g. `mwf.metrics/1`), `project`, `model_version`, `generated`
(UTC ISO time), `git_commit`, `preregistration_commit`. Experiment ids: `mwf:<stage>:<task>[:<model>]`.

### Metrics row (`results/metrics/<stage>_main.csv`)

| column | meaning |
|---|---|
| `stage`, `task`, `series`, `kind`, `h` | stage (dev/test/hist), task id `SERIES-kind-hH`, target kind (chg = change/return, rv = log realised variance), horizon in trading days |
| `model`, `family` | forecaster (see README) |
| `n`, `start`, `end` | common origins used for every model of the task |
| `crps`, `logscore`, `rmse`, `mae` | mean scores (CRPS primary; lower is better) |
| `skill_vs_naive` | 1 - CRPS / CRPS(naive) |
| `dm_vs_naive`, `dm_vs_naive_p` | Diebold-Mariano statistic and two-sided p (Newey-West, ceil(h/5) lags) |
| `best_simple`, `dm_vs_best_simple`, `dm_vs_best_simple_p` | best of naive/rolling/ar/garch/ewma in this sample and the test against it |
| `cov50 ... cov95`, `width50 ... width95` | central-interval coverage and mean width |
| `is90` | interval score of the 90% interval |
| `kupiec90_p`, `indep90_p` | Kupiec and Christoffersen-independence p-values at 90% |
| `ks_p`, `berkowitz_p`, `pit_mean` | PIT uniformity tests and mean PIT |
| `mean_std`, `qlike` | mean predictive sd; QLIKE (variance tasks) |

### Forecast row (row-level files)

`experiment_id, task, model, origin, target_end, mean, std, q0.025, q0.050, q0.250, q0.500, q0.750,
q0.950, q0.975, y, pit, crps` — the predictive distribution summarised by its mean, sd and quantiles,
the realised target `y`, its PIT value and CRPS.

### Live ledger row (`results/live/forecasts.csv`)

| column | meaning |
|---|---|
| `experiment_id`, `task`, `series`, `kind`, `h`, `model`, `family`, `dist`, `origin` | `mwf:live:<task>:<model>:<origin>`; the origin is the last complete weekly close in the data |
| `units`, `data_through`, `created_at`, `n_train` | target units, last observation in the data, UTC time the forecast was made, training rows |
| `strictly_live` | true only if made before the first day of the target window (New York dates, live calendar) |
| `window_start_est`, `target_end_est` | first and last business day of the target window (live calendar: US federal holidays plus Good Friday) |
| `model_version`, `git_commit`, `gp_kernel`, `gp_time_kernel`, `data_sha256` | code version (`+dirty` if `src/` had uncommitted changes), the frozen kernels, hash of the input table |
| `mean`, `std`, `q0.010` ... `q0.990` | predictive mean, sd and the 1st to 99th percentiles |
| `forecast_hash` | first 16 hex digits of SHA-256 over the id, creation time, mean, sd and percentiles |
| `y`, `target_end`, `scored_at`, `pit`, `crps_q`, `hit50`, `hit90`, `hit98` | filled once the outcome is published: realised value, PIT, CRPS from the 99 percentiles, central-interval hits |

Rules: rows are only appended, never edited (`mwf live` refuses to run if a stored hash no longer
matches or an id repeats); a task whose newest observation is more than 14 days old is skipped; a task
whose outcome is already in the data is never logged; a series whose download fails keeps the table built
before (reported as stale), so it adds no rows until fresh data arrive.

JSON Schema files: [`schemas/`](../schemas/) — `metrics_row`, `forecast_row`, `live_forecast_row`,
`terminal_experiment` and `holdout_results`; `tests/test_terminal_export.py` checks that they parse and that their
required fields are the ones the code writes.
