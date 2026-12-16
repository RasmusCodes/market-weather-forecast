# 1. Linear regression with honest uncertainty

Code: [`src/mwf/linear.py`](../../src/mwf/linear.py) · checked against statsmodels (coefficients,
standard errors, HAC covariance and prediction intervals to 1e-9) in
[`tests/test_linear_bayes.py`](../../tests/test_linear_bayes.py).

## Model and estimator

$y = X\beta + e$, $E[e] = 0$, $\operatorname{Var}(e) = \sigma^2 I$. Least squares minimises $\lVert y - X\beta\rVert^2$;
setting the gradient $-2X^\top(y-X\beta)$ to zero gives the normal equations $X^\top X\hat\beta = X^\top y$.

**Never solve the normal equations directly.** Their condition number is the square of $X$'s.
With the thin QR decomposition $X = QR$ ($Q^\top Q = I$, $R$ upper triangular),
$X^\top X = R^\top R$ and $X^\top y = R^\top Q^\top y$, so $\hat\beta = R^{-1}Q^\top y$: one orthogonal
projection and one triangular solve. `OLS.fit` refuses a design whose $R$ has a near-zero diagonal
(rank deficiency) instead of returning huge, unstable coefficients — this caught a real bug: in the
semiconductor panel `g_yoy1` equals exactly `4 * g_mean4` (both are log growth over the same four quarters).

## Uncertainty

$\hat\beta - \beta = (X^\top X)^{-1}X^\top e$, so $\operatorname{Var}(\hat\beta) = \sigma^2(X^\top X)^{-1} = \sigma^2R^{-1}R^{-\top}$,
estimated with $s^2 = \lVert y-X\hat\beta\rVert^2/(n-p)$ (unbiased: the residuals live in an $(n-p)$-dimensional space).
At a new row $x_0$:

* the **mean** $x_0^\top\beta$ has standard error $s\sqrt{x_0^\top(X^\top X)^{-1}x_0}$ (parameter uncertainty only);
* a **new observation** adds the noise: $s\sqrt{1 + x_0^\top(X^\top X)^{-1}x_0}$.

With Gaussian errors, $(y_0 - x_0^\top\hat\beta)/\text{se}$ is Student-t with $n-p$ degrees of freedom,
giving exact prediction intervals. The leverage term $x_0^\top(X^\top X)^{-1}x_0$ grows away from the
data: even OLS knows it is extrapolating.

## Serial correlation: Newey-West

With overlapping multi-day targets or volatility clustering, $\operatorname{Var}(e)$ is not $\sigma^2 I$ and
the classical standard errors are wrong (usually too small). The sandwich estimator

$$ \widehat{\operatorname{Var}}(\hat\beta) = (X^\top X)^{-1}\Big[\sum_{l=-L}^{L}w_l\sum_t x_te_te_{t-l}x_{t-l}^\top\Big](X^\top X)^{-1},
\qquad w_l = 1-\frac{\lvert l\rvert}{L+1}, $$

is consistent under heteroscedasticity and autocorrelation up to lag $L$. Bartlett weights keep the
middle matrix positive semi-definite. The same long-run variance underlies the Diebold-Mariano test
(chapter 8).

![OLS intervals and HAC standard errors on simulated data](../figures/ols_intervals.png)

*Simulated data with a known answer. Left: 95% intervals for the mean and for a new observation;
both widen outside the data (shaded). Middle and right: 1,000 samples of n = 200 with an AR(1)
regressor and AR(1) errors (same ρ) and a true slope of 0.5. A nominal 5% test rejects the true slope
in 5.0%, 7.3%, 16.4% and 52.6% of samples at ρ = 0, 0.3, 0.6, 0.9 with classical standard errors, and
in 5.7%, 7.4%, 8.4% and 28.1% with Newey-West (4 lags). HAC is much better, but not exact when
persistence is high.*

## Role in the lab

`ols` (linear regression on HAR-style features with t prediction intervals) is a baseline in every
task, and the HAR regression for log realised variance (Corsi 2009) is the "AR model" of the variance
tasks. Its interval assumes homoscedastic errors, which the calibration results reject for most
change targets — the reason GARCH and heteroscedastic GPs exist.
