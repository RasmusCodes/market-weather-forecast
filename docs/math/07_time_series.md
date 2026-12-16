# 7. AR models, GARCH and EWMA

Code: [`src/mwf/timeseries.py`](../../src/mwf/timeseries.py) · checked against statsmodels `AutoReg`
(parameters, forecasts, intervals to 1e-8) and `arch` (GARCH parameters, log-likelihood, conditional
variances, multi-step forecasts) in [`tests/test_timeseries.py`](../../tests/test_timeseries.py).

## AR(p)

$y_t = c + \sum_{i=1}^p\phi_iy_{t-i} + e_t$, $e_t\sim\mathcal N(0,\sigma^2)$, fitted by OLS on lagged values
(conditional least squares; $\sigma^2$ = SSR/nobs as in statsmodels). Order by BIC on a common sample.

**Forecast uncertainty from the MA($\infty$) form.** Write $y_{t+k} - \hat y_{t+k\mid t} = \sum_{j=0}^{k-1}\psi_je_{t+k-j}$
with $\psi_0 = 1$, $\psi_j = \sum_{i=1}^{\min(j,p)}\phi_i\psi_{j-i}$. Then $\operatorname{Var}_k = \sigma^2\sum_{j<k}\psi_j^2$.
For an $h$-period **sum** (an $h$-day change built from daily changes) the error is
$\sum_{m=1}^h\Psi_{h-m}e_{t+m}$ with $\Psi_k = \sum_{j\le k}\psi_j$, so $\operatorname{Var} = \sigma^2\sum_{k=0}^{h-1}\Psi_k^2$
(checked against 40,000 simulated paths to 2%).

## GARCH(1,1)

$r_t = \mu + e_t$, $e_t = \sigma_tz_t$, $\sigma_t^2 = \omega + \alpha e_{t-1}^2 + \beta\sigma_{t-1}^2$ with
$\omega>0$, $\alpha,\beta\ge0$, $\alpha+\beta<1$ (covariance stationarity; $\alpha+\beta$ is the persistence,
the unconditional variance $\omega/(1-\alpha-\beta)$).

**Likelihood.** Given the variance recursion, $\log L = \sum_t\log f(e_t/\sigma_t) - \log\sigma_t$; for
standardised Student-t innovations with $\nu>2$,
$\log f = \log\Gamma(\tfrac{\nu+1}2)-\log\Gamma(\tfrac\nu2)-\tfrac12\log(\pi(\nu-2))-\tfrac{\nu+1}2\log(1+\tfrac{z^2}{\nu-2})$.
The recursion starts from the same exponentially weighted back-cast as `arch`.

**Scaling matters (a bug found after the pre-registration).** Fitting decimal daily returns directly
puts $\omega\approx10^{-6}$ next to $\alpha,\beta\approx0.1$-$0.9$; SLSQP then stopped at its starting values
on the equity, S&P 500 and commodity series. The estimator now fits $r/s$ with $s = \operatorname{sd}(r)$ and
maps back ($\mu = s\mu_s$, $\omega = s^2\omega_s$, $\alpha,\beta,\nu$ unchanged, $\log L = \log L_s - n\log s$),
which matches `arch` on real data; a regression test checks scale equivariance at scales 0.01, 1 and 100.
All GARCH forecasts were recomputed; the original ones are archived and reported
(see `docs/EXPERIMENT_LOG.md`). On Henry Hub our estimate has a *higher* likelihood than `arch`'s
(5235.7 vs 5229.9; `arch` stopped at its default start α = 0.10, β = 0.88 on this jumpy series).

**Multi-step variance.** $E[\sigma^2_{T+1}] = \omega+\alpha e_T^2+\beta\sigma_T^2$ and
$E[\sigma^2_{T+k}] = \omega + (\alpha+\beta)E[\sigma^2_{T+k-1}]$: geometric reversion to the unconditional level.

**Distributions by filtered historical simulation.** The $h$-day return and the $h$-day realised
variance are not Gaussian under GARCH. FHS resamples the model's own standardised residuals through
the recursion (1,000 paths per origin) — no normality assumption, fat tails and volatility feedback included.

![GARCH(1,1)-t fitted to simulated data with known parameters](../figures/garch_fhs.png)

*4,000 simulated days from a GARCH(1,1) with Student-t shocks (ω = 0.02, α = 0.08, β = 0.90, ν = 6,
returns in %); the model is fitted on the 2,521 days up to a volatile forecast origin. Left: the filtered
σ tracks the true σ closely, and α, β, ν are close to the truth. Middle: the persistence α + β is
0.989 against a true 0.980, so the fitted forecast reverts with a half-life of 66 days instead of 34
— small errors in persistence matter a lot at long horizons. Right: left-tail quantiles in standard
deviations from 200,000 simulated paths. At p = 0.1% the true model gives −4.24 (1 day) and −4.05
(21 days) against −3.09 for a normal; FHS gives −3.56 and −3.75. FHS is much closer than the normal,
but at the 1-day horizon it cannot go beyond the worst residual in its sample (the flat steps), so it
understates the most extreme tail.*

## EWMA (RiskMetrics)

$\sigma^2_{t+1} = \lambda\sigma_t^2 + (1-\lambda)r_t^2$, $\lambda = 0.94$: an IGARCH(1,1) without intercept. As a
variance forecast for the next $h$ days it is flat ($h\sigma^2_{t+1}$); its distribution here comes from its
own past log errors (recentred), i.e. "historical forecast errors".

## HAR for realised variance

Without intraday data, realised variance is the sum of squared daily returns. The HAR regression
(Corsi 2009) regresses next-period log realised variance on weekly, monthly and quarterly averages —
a parsimonious long-memory AR — and is the pre-registered "AR" benchmark for variance targets.
