# The mathematics, chapter by chapter

Each chapter follows the same pattern: intuition, step-by-step derivation, the from-scratch
implementation in `src/mwf/`, the library it is checked against (and to what tolerance), assumptions,
limitations and numerical stability, synthetic examples with known answers, and the figures of
intermediate calculations in [`../figures/`](../figures/). The research terminal makes most of them interactive.

| # | Chapter | Code | Reference library |
|---|---|---|---|
| 1 | [Linear regression with honest uncertainty](01_linear_regression.md) | `linear.py` | statsmodels OLS, HAC |
| 2 | [Bayesian linear regression](02_bayesian_regression.md) | `bayes.py` | scikit-learn BayesianRidge; statsmodels (reference prior) |
| 3 | [Kernels](03_kernels.md) | `kernels.py` | scikit-learn kernels |
| 4 | [Gaussian process regression](04_gaussian_processes.md) | `gp.py`, `hetgp.py` | scikit-learn GaussianProcessRegressor |
| 5 | [Hyperparameters and the marginal likelihood](05_hyperparameters.md) | `gp.py` | scikit-learn (value, gradient, optimum) |
| 6 | [Conformal prediction](06_conformal.md) | `conformal.py` | MAPIE split and ACI |
| 7 | [AR models, GARCH and EWMA](07_time_series.md) | `timeseries.py` | statsmodels AutoReg, arch |
| 8 | [Scoring rules and tests](08_scoring_and_tests.md) | `scoring.py`, `distributions.py`, `stats.py` | quadrature; statsmodels HAC and multipletests |
| 9 | [Implied volatility and market-implied distributions](09_options.md) | `options.py` | closed-form lognormal limit, Black-76 finite differences |

Figures: `kernels_prior_samples.png`, `gp_conditioning.png`, `gp_mechanics.png`, `lml_landscape.png`,
`blr_sequential.png`, `conformal_aci.png`, `rnd_steps.png` (from `python scripts/make_figures.py --only math`).
