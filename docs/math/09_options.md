# 9. Implied volatility and market-implied distributions

Code: [`src/mwf/options.py`](../../src/mwf/options.py) · checked in
[`tests/test_options.py`](../../tests/test_options.py): a flat smile must give back the lognormal
density (to 1e-6) and agree with finite differences of Black-76 prices; near-duplicate at-the-money
quotes must not break the density · interactive: terminal tab *Options*.

## From prices to a density (Breeden & Litzenberger 1978)

Undiscounted call prices under the forward measure: $C(K) = E_Q[(S_T-K)^+] = \int_K^\infty(s-K)q(s)\,ds$.
Differentiate under the integral (Leibniz): $C'(K) = -\int_K^\infty q(s)ds = -Q(S_T>K)$, and again:

$$ C''(K) = q(K). $$

The option market therefore prices a whole distribution, not just a variance. But it is a **Q**
distribution: it embeds risk premia (insurance against crashes is expensive), so it is not a
real-world (P) forecast. The lab scores it against realised returns precisely to measure the gap.

## In closed form from a smile

Finite differences of $C$ lose digits (deep in-the-money calls are $\approx F-K$ plus a tiny time
value). With total variance $w(k) = \sigma(k)^2T$ in log-moneyness $k = \log(K/F)$, differentiating
Black-76 twice through the smile gives the density of $k$:

$$ p(k) = \frac{g(k)}{\sqrt{2\pi w}}\exp\!\Big(-\frac{d_-^2}{2}\Big),\qquad d_- = -\frac{k}{\sqrt w}-\frac{\sqrt w}{2},$$
$$ g(k) = \Big(1-\frac{kw'}{2w}\Big)^2 - \frac{w'^2}{4}\Big(\frac1w+\frac14\Big) + \frac{w''}{2}. $$

For a flat smile $g = 1$ and $p$ is the lognormal density $\mathcal N(-w/2, w)$ of $\log(S_T/F)$. $g<0$
anywhere is butterfly arbitrage (negative probability).

![From an implied-volatility smile to a risk-neutral density](../figures/rnd_steps.png)

*A synthetic 30-day index smile with a downward skew (17 quotes, red dots). The steps: the smile in
log-moneyness, the Black-76 call prices it implies, Durrleman's g(k), and the density of log(S_T/F).
g(k) is positive over the plotted range, so the density is valid there; it turns slightly negative
only far out in the extrapolated left wing (k < −1.2, a fall of more than 70%), where a density would
need a smile model with arbitrage-free wings. Compared with a flat smile at the at-the-money level
(the lognormal), the skew moves probability into the left tail.*

## The real surface and three lessons

OptionMetrics' 30-day S&P 500 surface gives implied vols at deltas ±10…±50. Converting to $k$ and
interpolating:

1. **Merge the at-the-money quotes.** The −50-delta put and +50-delta call sit 0.0002 apart in $k$ but
   quote vols up to 0.7 points apart (each side uses its own dividend/rate estimate); a spline through
   both oscillated and produced negative "probability" of 10-2,790% of total mass on some dates. Calls are
   aligned to the put side at the money (a stated assumption) and points closer than 0.002 are averaged.
2. **No kinks.** Flat-vol wings create a kink in $\sigma(k)$, i.e. a spike in $p$; a clamped spline
   overshoots where the skew is steep. A natural cubic spline inside the quoted range with *linear*
   continuation outside (floored far out) is $C^2$; the remaining negative mass is ~0 (one date 6.9%, reported).
3. **The tails are an assumption.** Beyond the 10-delta points the density is extrapolation; the linear
   wing makes the left tail fat (median skewness of the 30-day log return about -2.6).

$E_Q[S_T]$ matches the forward to 0.01% on average, a consistency check on the whole chain.

## What was compared (test stage 2015 to 2025-08)

* **Implied vs statistical variance forecasts** (SPX-rv-h21): `iv_raw` uses $\log(\sigma_{IV}^2h/252)$
  directly; `iv_cal` recentres it by its own historical log errors (the variance risk premium is a
  persistent bias). `iv_cal` beat the best statistical model (Bayesian regression on HAR features) by
  9.4% CRPS (one-sided DM p = 0.0015); raw implied vol by 5.1% (p = 0.043).
* **Risk-neutral density vs GARCH** for the 21-day return: the density had 3.2% lower CRPS (two-sided
  p = 0.016; 3.3% and p = 0.026 against the GARCH forecasts produced before the scaling fix). Its 90% interval covered 92% (Kupiec p = 0.11), but its 50% interval only 43% and the PIT
  mean was 0.57 with uniformity rejected (KS p < 1e-7): a peaked, fat-tailed, downward-shifted Q
  distribution, as risk premia predict — useful as a forecast, wrong as a probability statement.
* The GP is never treated as risk-neutral: its predictive distribution is a statistical (P) object.
