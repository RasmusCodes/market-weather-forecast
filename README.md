# Market Weather Forecast

**A probabilistic forecasting laboratory.** A weather forecast says "70% chance of rain", not "it will
rain". This lab asks the same of market forecasts: every model returns a full predictive distribution,
and models are judged on how good and how honest their uncertainty is.

* **From scratch, then checked:** linear and Bayesian regression, kernels (RBF, Matérn, rational
  quadratic, periodic, linear, sums and products), Gaussian-process regression with marginal-likelihood
  optimisation and a heteroscedastic variant, AR, GARCH, EWMA, split and adaptive conformal prediction,
  proper scoring rules and forecast tests — NumPy/SciPy implementations verified against scikit-learn,
  statsmodels, arch and MAPIE (156 tests, no data needed).
* **Real data, walk-forward, pre-registered:** US equity returns and realized volatility (1926-2026),
  2- and 10-year Treasury yields, the Baa credit spread, Brent and Henry Hub, S&P 500 implied volatility
  and option-implied (risk-neutral) distributions, semiconductor revenue growth vs company guidance,
  and S&P 500 earnings. Kernels and benchmarks were chosen on 2000-2014; hypotheses were
  [registered](docs/PREREGISTRATION.md) in commit [6852f40](https://github.com/RasmusCodes/market-weather-forecast/commit/6852f407e2f3b0915c5837a9079cd664d754d0ba)
  before the 2015-2026 and 1936-1999 holdouts were run.
* **A research terminal in the browser** with a live GP explorer on real yields and prices, kernel and
  GP-mechanics visualisations, conformal and Breeden-Litzenberger demos, the live forecast ledger and
  every result — [rasmuscodes.github.io/projects/market-weather/](https://rasmuscodes.github.io/projects/market-weather/),
  or locally with `python -m http.server -d web`.
* **Forecasts logged before the outcome exists:** `mwf live` adds weekly forecasts for yields, oil and gas
  to an append-only, hash-checked ledger and scores them as outcomes arrive.

## Four kinds of result, kept apart

| Kind | What it is | Where |
|---|---|---|
| **Synthetic** | simulated data with a known answer; shows the code is right, says nothing about markets | `docs/math/` figures, `mwf demo`, the tests, terminal demos marked *synthetic* |
| **Historical walk-forward** | real data, a forecast at every weekly origin from data up to that origin only; development 2000-2014, holdouts 2015-2026 and 1936-1999 | [reports/RESULTS.md](reports/RESULTS.md) sections 1-4, 6, 7 |
| **Backtest** | position sizing on the holdout forecasts, net of 2 bp per unit of turnover; still a simulation of trading | RESULTS section 5 |
| **Live** | forecasts made before their target window starts, scored when the outcome is published | `results/live/forecasts.csv`, the terminal's *Live* tab; started 2026-12-14, far too few matured forecasts to evaluate yet |

## What the holdout says

Full write-up: [reports/RESULTS.md](reports/RESULTS.md).

1. **GPs rarely beat simple models.** Against each task's registered best simple model, the GP won on 3
   of 25 holdout tasks, all variance forecasts (equity 5-day realized variance +8.8% CRPS); against the
   corrected GARCH only the 5-day variance win survives. On every change/return task — rates, credit,
   oil, gas, equities — GARCH's volatility dynamics beat the GP's flexible mean.
2. **GP posterior variance is not risk.** It is epistemic: it grows where inputs are unfamiliar, not when
   markets get noisy. Raw GP 90% intervals failed Kupiec's test on 13 of 23 tasks.
3. **Conformal prediction fixes average coverage, not conditional coverage.** Adaptive conformal intervals
   around the GP were within 2.5 points of 90% on 21 of 23 tasks, but misses still clustered in volatile weeks.
4. **Uncertainty rises before stress — mostly in volatility models.** GARCH and heteroscedastic-GP
   uncertainty rose in the 8 weeks before 42 stress onsets; the GP's epistemic part rose slightly; none
   added meaningful early warning beyond trailing realized volatility.
5. **No sizing edge.** Volatility targeting cut drawdowns but not the Sharpe ratio; sizing on GP means hurt.
6. **Markets and managers know things histories don't.** Calibrated implied volatility beat every
   statistical variance model (9.4% CRPS); the risk-neutral density beat GARCH for 21-day S&P returns
   (3.2%) while being miscalibrated as a probability statement; company revenue guidance with conformal
   intervals beat the GP by 66%.

## Repository

```
src/mwf/            from-scratch engine and research code
  linalg.py kernels.py gp.py hetgp.py linear.py bayes.py timeseries.py conformal.py
  distributions.py scoring.py stats.py              predictive distributions, proper scores, tests
  data/ features.py walkforward.py forecasters.py   data registry + provenance, point-in-time features, engine, model zoo
  panel.py panel_eval.py options.py evaluate.py     panels, risk-neutral densities, scoring
  research/stress.py research/sizing.py             RQ4 and RQ5
  live.py                                            live forecast ledger (`mwf live`)
  export.py api.py cli.py                            exports, optional HTTP API, `mwf` command
scripts/            pipeline steps (below)
tests/              156 tests: library comparisons, synthetic known answers, look-ahead checks
docs/math/          nine chapters of derivations with figures   docs/PREREGISTRATION.md  docs/DATA.md
docs/API.md         interfaces and output schemas               docs/EXPERIMENT_LOG.md   bugs and deviations
reports/RESULTS.md  findings                                     results/  metrics, hypotheses, exports (derived only)
web/                research terminal (vanilla ES modules + vendored Plotly 4.1.1, no build step)
schemas/            JSON Schemas of the exported rows          quant-terminal.yaml  terminal manifest
```

## Learn the mathematics

Start with [docs/math/README.md](docs/math/README.md): linear regression and HAC standard errors,
Bayesian regression (conjugate, evidence, weight vs function space), kernels (spectral view, composition,
gradients), Gaussian processes (conditioning, Cholesky, OU = AR(1)), the marginal likelihood and its
gradient, conformal prediction (rank proof, ACI guarantee), GARCH and AR forecast variances, proper
scoring rules and Diebold-Mariano, and option-implied densities. Each chapter derives the equations,
points to the implementation, states what it was checked against and to what tolerance, and lists the
assumptions that break in markets.

## Reproduce

Python 3.12 or newer (CI runs 3.12 and 3.13).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .
pytest                                                 # no data needed
mwf demo                                               # synthetic walk-forward with known parameters

python scripts/build_data.py                           # downloads the open data when no local copy exists
python scripts/run_walkforward.py --stage dev --suite main --workers 4 --kernels default
python scripts/run_walkforward.py --stage dev --suite kernels --workers 4
python scripts/run_panels.py --stage dev --kernels default
python scripts/select_config.py                        # frozen kernels -> results/config.json
python scripts/run_walkforward.py --stage test --suite main --workers 4
python scripts/run_walkforward.py --stage hist --suite main --workers 3
python scripts/run_panels.py --stage test
python scripts/evaluate_stage.py --stage dev           # and --stage test, --stage hist
python scripts/run_hypotheses.py                       # pre-registered tests
python scripts/sensitivity_garch_benchmark.py          # H1 against the corrected GARCH (see Results, section 8)
python scripts/export_all.py && python scripts/make_figures.py
mwf live                                               # refresh Treasury/EIA data, log and score live forecasts
```

On Windows (PowerShell) the first steps are:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt; pip install --no-deps -e .
python -m pytest
```

The full pipeline takes about 1.5 hours on 4 cores. `build_data.py` downloads the open data (Fama/French,
US Treasury, EIA, the semiconductor panel) when there is no local copy; licensed inputs (OptionMetrics, Cboe,
Compustat via WRDS; Moody's via FRED) must be supplied locally, are never committed, and without them the
tasks that need them are skipped ([docs/DATA.md](docs/DATA.md)). Since 2026-12-19 eia.gov has refused
downloads from scripts (HTTP 403), so until the EIA source is settled a fresh clone gets no Brent or Henry Hub
prices: `build_data.py` builds every other table, then exits with an error naming the failed download.
`--kernels default` reproduces the
development run as published: it ran before the kernel selection, with Matérn-5/2 and Matérn-3/2 GPs
(the repository already contains the frozen choice, which every holdout run uses). A fresh run already uses the corrected
GARCH; `scripts/rerun_model.py` is how the GARCH forecasts inside existing results were recomputed after the
fix, and the pre-fix estimator is `src/mwf/timeseries.py` at commit 6852f40. The holdout ends at the
data end dates of the registration (`REGISTERED_DATA_END` in `src/mwf/walkforward.py`), so a run with
newer data reproduces the published holdout; newer observations only feed the live ledger.
`scripts/weekly_live.py` keeps the ledger going every weekend. It runs `mwf live`, checks that no row on record
changed, then commits and pushes, so the push time on GitHub shows that each forecast existed before its outcome.
A series whose download fails stays on its last table, and the run's log, status file and commit message say so.
Treasury rows count as strictly live only when they are written between the week's last data (Friday's, or Thursday's
on Good Friday) and the next business day, usually Monday. Research terminal:
`python -m http.server -d web` and open the printed address. Local API: `pip install -e ".[api]"`, then `mwf serve`.

## Data and publication rule

Open sources (US Treasury, EIA, SEC filings) may appear row by row; the Fama/French file only as derived
aggregates; licensed series only as derived statistics (scores, coverage, PIT histograms). Every processed
table carries provenance (source, licence, input hashes, build time). See [docs/DATA.md](docs/DATA.md).

## Outputs and integration

`results/metrics/<stage>_main.csv` and `_panels.csv`, `results/hypotheses/holdout_results.json`,
`results/exports/*.csv|json` (experiment ids `mwf:<stage>:<task>:<model>`, timestamps, model version,
git commit, data provenance), the live ledger `results/live/forecasts.csv` (ids `mwf:live:<task>:<model>:<origin>`),
`quant-terminal.yaml` and `results/terminal_experiments.json` for the
[quant terminal](https://github.com/RasmusCodes/quant-terminal) (53 experiments, each with its result kind),
and an optional FastAPI service (`mwf serve`: metrics, hypotheses, GP fits on posted data). Column
definitions: [docs/API.md](docs/API.md); JSON Schemas for the metrics, forecast, live-ledger, experiment and
holdout files: [schemas/](schemas/).

## Limitations

Exact GPs cost O(n^3): training sets are capped (520 pairs, 300 for the heteroscedastic GP) and
hyperparameters are re-optimised yearly. Commodity data are clean only from 2007/2008. Realized variance
uses daily squared returns, not intraday data. Option densities depend on tail extrapolation beyond the
10-delta quotes. The holdout is a single historical path; results are statistical evidence, not a trading
recommendation.

MIT licence © 2026 RasmusCodes.
