# Results

All numbers come from `results/metrics/*.csv` and `results/hypotheses/*.json`, produced by the scripts
listed in the README. **Holdout = test stage (weekly origins 2015-01 to the data end: 2026-09 for
equities, 2026-11 for rates, credit and commodities, 2025-08 for S&P 500 options) and history stage
(US equity, 1936-1999).** Hypotheses, benchmarks and the configuration were registered in commit
[6852f40](https://github.com/RasmusCodes/market-weather-forecast/commit/6852f407e2f3b0915c5837a9079cd664d754d0ba)
before any holdout forecast existed. One deviation followed (a GARCH estimation bug, section 7); every
result below uses the corrected GARCH, and the as-registered numbers are archived.

Primary score: CRPS (lower is better); "skill" = 1 - CRPS(model) / CRPS(benchmark). One-sided
Diebold-Mariano tests unless stated otherwise, Holm-adjusted within each family.

## 1. When do Gaussian processes beat simple models? (H1)

**Rarely, and only where the target is persistent.** Against each task's registered best simple model
(chosen on 2000-2014 data), the GP won significantly on 3 of 25 holdout tasks, all variance forecasts:

| Task (test stage) | Benchmark | GP skill | Holm p |
|---|---|---:|---:|
| US equity log realized variance, 5 days | HAR | +8.8% | < 0.001 |
| US equity log realized variance, 21 days | HAR | +5.0% | < 0.001 |
| S&P 500 log realized variance, 21 days | HAR | +4.1% | 0.004 |
| US equity log realized variance, 63 days | HAR | +0.9% | 0.56 |
| 19 change/return tasks (rates, credit, oil, gas, equity, S&P 500) | GARCH or rolling | 18 negative (-2.0% to -14.4%); Henry Hub 21-day +1.5% | 1.00 (none better) |
| Semiconductor revenue growth / S&P 500 ROA | OLS | +2.5% / +0.8% | 1.00 / 1.00 |

History stage (1936-1999): GP wins on equity variance at 5 days (+3.8%) and 21 days (+2.3%), loses on
returns (-3.9% to -5.5% vs GARCH). **Sensitivity to the GARCH fix:** with the corrected GARCH as the
variance benchmark (it would have been the development-stage winner there), only the 5-day variance
win survives Holm (test +5.8%, p 0.0003; history +3.1%, p < 0.0001); 21-day (+5.1%, Holm p 0.08) and S&P
(+3.9%, 0.17) are no longer significant ([sensitivity file](../results/hypotheses/sensitivity_garch_benchmark.json)).

Why: for changes in yields, spreads, prices and returns the mean is nearly unpredictable and the CRPS is
decided by the *spread*, which moves with volatility. GARCH models that directly; a homoscedastic GP
estimates one noise variance per 52-week refit. For log realized variance the mean itself is predictable
(15-21% skill over the random walk for every regression-type model) and the GP's flexible mean helps a
little at short horizons.

**Non-linearity (H1b).** The GP never beat Bayesian linear regression on the same features significantly;
it was significantly worse on Brent 5-day (-8.0%) and 2-year Treasury 1-day changes (-7.4%).

## 2. How do kernel choices affect forecasts? (H2)

Development stage (pre-registered rule, lowest average CRPS rank): **rational quadratic** for
feature-space GPs (average rank 2.2 of 6, best on 12 of 23 tasks; ARD RBF/Matérn ranked last: eight
length scales overfit noisy targets) and **Matérn-1/2** for time-input GPs (best on 14 of 15).
Time-input GPs with smooth kernels extrapolate local trends: RBF lost 80% CRPS skill to the random walk.
Even Matérn-1/2 (an AR(1)) was the worst model on most level tasks in the test stage (e.g. 2-year
Treasury 21-day changes -14% vs naive).

Exploratory test-stage rerun: time-GP kernel ranks were identical (median Spearman 1.0), feature-GP
kernel ranks were not (median 0.14); rational quadratic was still the most frequent winner (8 of 23).

## 3. Are the uncertainty intervals calibrated? (H3) - supported, with a caveat

| Model (23 test tasks) | median 90% coverage | within 2.5 pp of 90% | Kupiec rejections (p < 0.05) | independence rejections |
|---|---:|---:|---:|---:|
| GP (raw) | 0.876 | 11 | 13 | 21 |
| GP + split conformal | - | 14 | - | 23 |
| GP + adaptive conformal (ACI) | 0.899 | 21 | 2 | 21 |
| GARCH | 0.893 | 16 | - | 11 |

ACI put the GP's 90% intervals within 2.5 points of nominal on 21 of 23 tasks (H3a) and cut Kupiec
rejections from 13 to 2 (H3b). But misses still cluster (Christoffersen independence rejected on 21):
a constant-width correction repairs **marginal** coverage, not **conditional** coverage. GARCH, whose
width moves with volatility, had the fewest clustered misses.

## 4. Does uncertainty increase before market stress? (H4)

42 volatility-stress onsets (21-day volatility > 1.75x its one-year median after 13 calm weeks) in
the holdout periods. Change in log predictive sd over the 8 weeks before onset vs placebo weeks:

| Measure | mean change | placebo | Holm p |
|---|---:|---:|---:|
| GARCH sd | +0.26 | -0.03 | < 0.001 |
| heteroscedastic GP sd | +0.19 | -0.03 | < 0.001 |
| GP epistemic sd | +0.030 | -0.007 | 0.010 |
| GP total sd | -0.004 | -0.002 | 1.00 |
| Bayesian regression sd, naive | ~0 | ~0 | >= 0.60 |

Volatility models' uncertainty rises before stress (volatility clusters and builds), and so does the GP's
*epistemic* uncertainty - inputs drift into sparsely observed regions - but its total band does not move.
As an **early warning** none adds meaningfully to trailing realized volatility: GARCH's AUC for "onset
within 4 weeks" was 0.721 [0.683, 0.759] vs 0.682 for realized volatility (the registered rule is met by
0.001); with the drawdown rule (15 onsets) 0.732 vs 0.761; GP signals 0.57-0.63.

## 5. Can uncertainty estimates improve position sizing? (H5) - not supported

Weekly US equity market exposure, 2 bp per unit turnover:

| | History 1936-1999 | | Test 2015-2026 | |
|---|---|---|---|---|
| Rule | Sharpe | max drawdown | Sharpe | max drawdown |
| constant | 0.559 | -56.2% | 0.755 | -32.4% |
| volatility target, GARCH | 0.565 | -49.7% | 0.756 | -18.7% |
| volatility target, GP | 0.587 | -55.4% | 0.701 | -36.1% |
| Kelly with GP mean | 0.503 | -62.7% | 0.346 | -59.1% |

H5a (vt:garch > constant): +0.005, one-sided p 0.45 (history), +0.002 (test). Volatility targeting cut
volatility and drawdowns but not the Sharpe ratio; at 10 bp it falls below constant exposure. Sizing on
the GP's *mean* forecast was significantly worse than its volatility target in the test stage
(-0.355 Sharpe, Holm p 0.023).

## 6. Options and market-implied uncertainty

* **Implied volatility is the best 21-day variance forecast (O1).** Implied vol recentred by its own past
  errors beat the best statistical model (Bayesian regression on HAR features) by 9.4% CRPS (p 0.0015);
  raw implied vol by 5.1% (p 0.043). The variance risk premium is a stable bias, easily removed.
* **The risk-neutral density is a good forecast but a wrong probability statement (O2, O3).** It beat
  GARCH by 3.2% CRPS for 21-day S&P 500 returns (two-sided p 0.016). Its 90% interval covered 92%
  (Kupiec p 0.11), but its 50% interval only 43% and PIT values were far from uniform (mean 0.57,
  KS p < 1e-7): peaked centre, fat tails, shifted down - what risk premia predict.

## 7. Panels: revenue growth and earnings

* **Company guidance dominates (P1).** On guided semiconductor quarters (2021-2026), guidance with
  conformal intervals had 66% lower CRPS than the GP (p < 1e-10); raw guidance 54%. Actual revenue beat the
  guidance midpoint in 90% of quarters, which the conformal wrapper learns (PIT mean 0.51 vs 0.64 raw).
* **GP vs linear (P2).** Revenue growth +2.5% (p 0.22), next-year ROA +0.8% (p 0.84): no evidence that
  non-linearity helps; conformalising the GP improved ROA CRPS by a further 3.5%.

## 8. Deviations from the registration

**GARCH optimiser scaling (found after registration).** Fitting decimal returns directly
(omega ~ 1e-6) left SLSQP at its starting values for the equity, S&P 500 and commodity series. Fixed by
fitting standardised returns (scale-equivariant mapping, regression test at three scales, matches `arch`);
all GARCH forecasts in every stage were recomputed; the old ones are archived
(`results/archive_garch_v1/`). Effect: GARCH CRPS changed by a median -0.1% (test) and up to -15%;
H1-H5 verdicts unchanged; O3 p moved from 0.026 to 0.016. Four development benchmarks would have
changed (HAR -> GARCH on variance tasks): see the sensitivity in section 1. Details:
[docs/EXPERIMENT_LOG.md](../docs/EXPERIMENT_LOG.md).

## 9. What this does and does not show

No investment edge is claimed: the only trading test (H5) found none after costs. The robust,
reusable findings are about **uncertainty**: GARCH-type variance dynamics matter more than a flexible
mean; GP posterior variance is epistemic and does not track risk; conformal wrappers fix average
coverage cheaply but not conditional coverage; market-implied quantities (implied vol, risk-neutral
densities, company guidance) carry information that history-only models do not.
