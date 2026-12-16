# 6. Conformal prediction

Code: [`src/mwf/conformal.py`](../../src/mwf/conformal.py) · checked against MAPIE 1.6
(`SplitConformalRegressor`, `TimeSeriesRegressor(method="aci")`) in
[`tests/test_conformal.py`](../../tests/test_conformal.py) · interactive: terminal tab *Conformal*.

## Intuition

A model's own intervals are only as good as its assumptions. Conformal prediction wraps *any*
point forecast with intervals whose coverage holds with almost no assumptions — not by modelling the
errors, but by ranking them.

## Split conformal and its guarantee

Take $n$ calibration points not used for fitting and their scores $s_i = \lvert y_i - \hat y_i\rvert$.
Suppose $s_1,\dots,s_n,s_{n+1}$ (the last one for the new point) are **exchangeable**: their joint
distribution does not change if you permute them. Then the rank of $s_{n+1}$ among the $n+1$ scores is
uniform on $\{1,\dots,n+1\}$ (ties aside). Let

$$ \hat q = \text{the } \lceil (n+1)(1-a)\rceil\text{-th smallest of } s_1,\dots,s_n. $$

$s_{n+1}\le\hat q$ happens exactly when $s_{n+1}$'s rank is at most $\lceil(n+1)(1-a)\rceil$, so

$$ 1-a \;\le\; P\big(y_{n+1}\in[\hat y_{n+1}-\hat q,\;\hat y_{n+1}+\hat q]\big) \;<\; 1-a+\tfrac{1}{n+1}. $$

No distributional assumption, no model assumption — but exchangeability, which time series violate
(volatility clusters, regimes change). If $\lceil(n+1)(1-a)\rceil > n$ the honest interval is infinite.

**Normalised scores** $s_i = \lvert y_i-\hat y_i\rvert/\hat\sigma_i$ give intervals $\hat y\pm\hat q\hat\sigma$
that follow a model's own uncertainty (here the GP's predictive sd): same guarantee, adaptive width.

Synthetic check: with 49 calibration points and Student-t errors, coverage over 4,000 trials is within
Monte Carlo error of the band $[0.90, 0.92)$ (`test_split_conformal_marginal_coverage_exchangeable`).
Our intervals equal MAPIE's to 1e-10.

## Adaptive conformal inference (ACI)

Gibbs & Candès (2021) give up exchangeability. Keep a working miss level $a_t$ and update it after
each outcome:

$$ a_{t+1} = a_t + \gamma\,(a - \mathrm{err}_t),\qquad \mathrm{err}_t = \mathbb 1[y_t\notin \text{interval}_t]. $$

A miss lowers $a_t$ (wider intervals next time); a hit raises it slowly. Summing the update over
$t = 1..T$: $a_{T+1} - a_1 = \gamma\sum_t(a-\mathrm{err}_t)$. Since $a_t$ stays in
$[-\gamma, 1+\gamma]$ (below 0 the interval is infinite and cannot miss; above 1 it is empty and always misses),

$$ \Big\lvert \frac1T\sum_{t=1}^T \mathrm{err}_t - a\Big\rvert \le \frac{\max(a_1,1-a_1)+\gamma}{\gamma T} $$

**for any sequence of data**, adversarial included. The price: long-run (marginal) coverage, not
coverage conditional on the current regime, and intervals that jump. Synthetic check: after a 4x
volatility break, static split conformal misses more than half the time while ACI's miss rate stays
inside the bound above (`test_aci_long_run_coverage_under_shift`). The $\alpha_t$ path and intervals equal
MAPIE's `TimeSeriesRegressor` with its symmetric absolute score (MAPIE's default for time series is an
asymmetric signed-residual variant).

![Split conformal and ACI after a volatility break](../figures/conformal_aci.png)

*Simulated data: volatility triples at t = 750; both methods use the same 200 calm calibration
scores. Split conformal covers 92% before the break and 43% after. ACI covers 90% before and 86% after,
but 60% of its intervals after the break are infinite (drawn at ±15): no finite quantile of calm
scores is wide enough, so ACI meets its long-run target by alternating between too narrow and
infinite. Long-run coverage, not useful intervals — the price stated above.*

## Multi-step forecasts without look-ahead

An $h$-step forecast made at origin $t$ is scored at $t+h$. `conformalize_stream` therefore calibrates
every forecast only on residuals realised by its origin (the most recent 260), and applies each ACI
update only when the outcome is known; a test perturbs future data and checks earlier intervals do not move.

## Conformal predictive distributions

The calibration residuals define a whole distribution, $\hat F(y) = \frac1n\#\{i: \hat y+\hat\sigma s_i\le y\}$
(signed scores). This gives CRPS and PIT values for conformal methods, so they can be compared with
the parametric models on the same proper score.

## Results in this lab (test stage, details in reports/RESULTS.md)

ACI-wrapped GP intervals were within 2.5 percentage points of 90% coverage on 21 of 23 time-series
tasks and Kupiec rejections fell from 13 (raw GP) to 2 — but Christoffersen's independence test still
rejected on 21 tasks: misses cluster in volatile weeks. Constant-width corrections repair marginal
coverage, not conditional coverage.
