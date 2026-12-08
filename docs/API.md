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
| `mwf serve [--port 8852]` | local HTTP API at http://127.0.0.1:8852 (needs `pip install -e ".[api]"`, which includes uvicorn) |
| `python scripts/run_walkforward.py --stage dev|test|hist --suite main|kernels` | walk-forward runs (resumable) |
| `python scripts/run_panels.py --stage dev|test` | revenue-growth and ROA panels |
| `python scripts/select_config.py` | kernel choice on the development stage -> `results/config.json` |
| `python scripts/evaluate_stage.py --stage ...` | scores -> `results/metrics/<stage>_main.csv`, `_panels.csv` |
| `python scripts/run_hypotheses.py` | pre-registered tests -> `results/hypotheses/` |
| `python scripts/export_all.py` | exports, quant-platform files, terminal data |

## HTTP API (`mwf serve`, FastAPI, OpenAPI docs at `/docs`)

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/health` | | `{status, model_version}` |
| GET | `/api/meta` | | project metadata (tasks, models, stages, provenance) |
| GET | `/api/metrics` | `stage=dev|test|hist` | scored rows (schema below) |
| GET | `/api/hypotheses` | | pre-registered holdout results |
| POST | `/api/gp/fit` | `{x[], y[], x_new[], kernel, length_scale, noise_variance, optimize}` | `{mean[], std_f[], std_y[], model}` |
| POST | `/api/conformal/interval` | `{residuals[], yhat, alpha, scale?}` | `{lower, upper, quantile, n_calibration}` |

## Files for the Rasmus Quant platform

| File | Schema |
|---|---|
| `rts.yaml` | terminal manifest: name, category, summary, data_sources, outputs |
| `results/rts_experiments.json` | list of `{name, metrics{...}, oos, costs, result_kind, period, hypothesis, verdict, dataset, logged}` |
| `results/exports/<stage>_main.csv|json` | metrics with `experiment_id`; JSON adds a header (below) and `data_provenance` |
| `results/hypotheses/holdout_results.json` | every pre-registered test (H1, H3, H4, H5, O, P) with effect sizes and p-values |
| `results/exports/forecasts/<task>_test.csv` | (local, open-data tasks) row-level forecasts |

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

JSON Schema files: [`schemas/`](../schemas/).
