# 8. Scoring probabilistic forecasts and testing differences

Code: [`src/mwf/scoring.py`](../../src/mwf/scoring.py), [`src/mwf/distributions.py`](../../src/mwf/distributions.py),
[`src/mwf/stats.py`](../../src/mwf/stats.py) · closed forms checked against adaptive quadrature;
Diebold-Mariano against a statsmodels HAC regression; Holm against statsmodels `multipletests`.

## Proper scoring rules

A score $S(F,y)$ (lower = better) is **proper** if the expected score under the true distribution $G$ is
minimised by reporting $F = G$: honest forecasts are optimal, hedging cannot help.

**CRPS.** $\mathrm{CRPS}(F,y) = \int(F(x)-\mathbb 1[x\ge y])^2dx = E\lvert X-y\rvert - \tfrac12E\lvert X-X'\rvert$
($X, X'$ independent draws from $F$). In the units of $y$; for a point forecast it reduces to absolute
error, so probabilistic and point forecasts share one scale. Closed forms (derivations in Gneiting &
Raftery 2007; Jordan, Krüger & Lerch 2019), with $z = (y-\mu)/\sigma$:

* Normal: $\sigma\big[z(2\Phi(z)-1) + 2\varphi(z) - 1/\sqrt\pi\big]$.
* Student-t ($\nu>1$): $\sigma\Big[z(2F_\nu(z)-1) + 2f_\nu(z)\tfrac{\nu+z^2}{\nu-1} - \tfrac{2\sqrt\nu}{\nu-1}\tfrac{B(\frac12,\nu-\frac12)}{B(\frac12,\frac\nu2)^2}\Big]$.
* Ensemble of $m$ sorted draws: $\tfrac1m\sum\lvert x_{(k)}-y\rvert - \tfrac1{m^2}\sum_k(2k-m-1)x_{(k)}$
  (the double sum $\sum_{i,j}\lvert x_i-x_j\rvert$ collapses to a single sorted sum).

The reference CRPS integrates $F^2$ on $(-\infty,y]$ and $(1-F)^2$ on $[y,\infty)$ separately, avoiding
the jump at $y$ (an early version integrated across it on a grid and was itself the inaccurate side).

![CRPS as an area, and its propriety](../figures/scoring_crps.png)

*A known case: forecast N(0, 1), outcome y = 0.8. The area under the squared gap between the forecast
CDF and the outcome's step, integrated in two pieces split at y, is 0.4762, equal to the closed form.
Right: when the truth is N(0, 1), the expected CRPS of a forecast N(μ, s²) is smallest at s = 1
(propriety); a forecast with a biased mean (μ = 0.5) scores worse at every s, and its best s is a
little above 1 (widening partly makes up for the bias). Dots: averages over 20,000 simulated outcomes.*

**Log score** $-\log f(y)$: punishes confident misses without bound; reported for parametric
distributions (kernel-smoothed for ensembles, and then not comparable).

**Interval (Winkler) score** for a central $1-a$ interval: $(u-l) + \tfrac2a(l-y)^+ + \tfrac2a(y-u)^+$.

**QLIKE** for variance forecasts: $\mathrm{RV}/f - \log(\mathrm{RV}/f) - 1$, robust to noise in the realised-variance proxy (Patton 2011).

## Calibration

* **PIT** $u = F(y)$ is Uniform(0,1) for a calibrated forecaster. Histogram shapes diagnose the
  failure: U-shape = too narrow, hump = too wide, slope = biased.
* **Coverage** of central intervals; **Kupiec**: likelihood-ratio test that the miss rate equals the
  nominal rate ($\chi^2_1$); **Christoffersen**: misses must not cluster (first-order Markov
  alternative, $\chi^2_1$; conditional coverage combines both, $\chi^2_2$).
* **Berkowitz**: $z = \Phi^{-1}(u)$ should be iid $\mathcal N(0,1)$; LR test against a Gaussian AR(1), $\chi^2_3$.

![PIT histograms of a calibrated, a too-wide, a too-narrow and a biased forecast](../figures/scoring_pit.png)

*20,000 outcomes from N(0, 1) scored by four forecasts. The calibrated forecast has a flat PIT
histogram, 90% coverage and the lowest CRPS (0.561). Too wide: hump, 99% coverage. Too narrow:
U-shape, 68% coverage. Biased: slope, 86% coverage. Coverage alone would rate the too-wide forecast
"safe"; the CRPS (0.590) does not.*

## Comparing forecasters

**Diebold-Mariano.** Loss differential $d_t = L^{(1)}_t - L^{(2)}_t$; under equal accuracy $E[d_t] = 0$.
$\mathrm{DM} = \bar d/\sqrt{\widehat{\mathrm{LRV}}(d)/n}$ with a Newey-West long-run variance; with weekly origins
and $h$-day targets consecutive errors overlap, so $\lceil h/5\rceil$ lags. The Harvey-Leybourne-Newbold
factor $\sqrt{(n+1-2h+h(h-1)/n)/n}$ and a $t_{n-1}$ reference improve small-sample size. Equivalent to
regressing $d_t$ on a constant with HAC errors (tested to 1e-10). Panels: DM on period-averaged CRPS.

**Multiple testing.** Holm's step-down: sort p-values, compare the $k$-th smallest with $a/(m-k+1)$,
adjusted $p_{(k)} = \max_{j\le k}\min(1,(m-j+1)p_{(j)})$; controls the family-wise error rate under any dependence.

**Sharpe-ratio differences.** Stationary bootstrap (Politis & Romano 1994): blocks with geometric
lengths (mean 8 weeks) resampled with wrap-around, paired across strategies; p-value from the
re-centred bootstrap distribution. The index generation is vectorised: for each step find the last
block start $s\le t$ (a running maximum) and take $(\text{start}_s + t - s)\bmod n$.
