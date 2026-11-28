# Market Weather Forecast

A probabilistic forecasting laboratory: a forecast should say not only what might happen but how
uncertain that is. Linear and Bayesian regression, Gaussian processes (kernels, composition,
hyperparameter optimisation, heteroscedastic noise), GARCH, AR models and conformal prediction are
implemented from scratch in NumPy/SciPy, checked against scikit-learn, statsmodels, arch and MAPIE,
and evaluated walk-forward on real data: equity returns and realized volatility, Treasury yields,
credit spreads, commodities, semiconductor revenue growth and S&P 500 earnings, with implied
volatility and option-implied distributions as market benchmarks.

**Status of this commit: pre-registration.** The development stage (2000-2014) is complete and the
hypotheses, benchmarks and frozen configuration for the holdout stages are in
[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md). Holdout results, the full documentation and the
research terminal follow in later commits.

```
python -m venv .venv && .venv/Scripts/pip install -e ".[dev]"
pytest
```

MIT licence. Licensed data (WRDS, Moody's) are never part of the repository.
