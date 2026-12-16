# 4. Gaussian process regression

Code: [`src/mwf/gp.py`](../../src/mwf/gp.py) · checked against scikit-learn in
[`tests/test_gp.py`](../../tests/test_gp.py) · figures below · interactive: terminal tabs
*Forecast explorer* and *GP mechanics*.

## Intuition

Linear regression puts a prior on a handful of weights. A Gaussian process (GP) puts a prior directly on
the *function*: any finite set of function values $f(x_1),\dots,f(x_n)$ is jointly Gaussian with a
covariance given by a kernel, $\operatorname{Cov}(f(x_i), f(x_j)) = k(x_i, x_j)$. The kernel encodes what
we believe before seeing data: smooth or rough, short or long memory, periodic or not. Observing data
then *conditions* this joint Gaussian, and conditioning a Gaussian is pure linear algebra, so the
posterior is available in closed form, uncertainty included.

The posterior variance is the GP's selling point: it is small near observed inputs and grows away
from them. Note what it measures: uncertainty about the function where data are missing (epistemic).
It says nothing about how noisy the world is at a given input unless the noise model says so (section 6).

## Model

$$ y_i = f(x_i) + \varepsilon_i,\qquad f \sim \mathcal{GP}(0, k_\theta),\qquad \varepsilon_i \sim \mathcal N(0, \sigma_n^2). $$

Stack training inputs $X$ (n rows) and test inputs $X_*$ (m rows). The joint prior of the observed
$y$ and the latent test values $f_*$ is

$$ \begin{pmatrix} y \\ f_* \end{pmatrix} \sim \mathcal N\!\left(0,\;
\begin{pmatrix} K + \sigma_n^2 I & K_*^\top \\ K_* & K_{**} \end{pmatrix}\right),\qquad
K = k(X,X),\; K_* = k(X_*,X),\; K_{**} = k(X_*,X_*). $$

## Derivation of the posterior (conditioning a Gaussian)

For any jointly Gaussian $(a, b)$ with mean zero and blocks $\Sigma_{aa}, \Sigma_{ab}, \Sigma_{bb}$, write
$b = \Sigma_{ba}\Sigma_{aa}^{-1} a + r$. Then $\operatorname{Cov}(r, a) = \Sigma_{ba} - \Sigma_{ba}\Sigma_{aa}^{-1}\Sigma_{aa} = 0$,
so $r$ is independent of $a$ (uncorrelated Gaussians are independent) with covariance
$\Sigma_{bb} - \Sigma_{ba}\Sigma_{aa}^{-1}\Sigma_{ab}$ (the Schur complement). Hence

$$ b \mid a \sim \mathcal N\!\left(\Sigma_{ba}\Sigma_{aa}^{-1} a,\; \Sigma_{bb} - \Sigma_{ba}\Sigma_{aa}^{-1}\Sigma_{ab}\right). $$

With $a = y$, $b = f_*$:

$$ \boxed{\;\bar f_* = K_*(K+\sigma_n^2 I)^{-1} y,\qquad
\operatorname{cov}(f_*) = K_{**} - K_*(K+\sigma_n^2 I)^{-1}K_*^\top\;} $$

and a new observation $y_*$ adds the noise: $\operatorname{var}(y_*) = \operatorname{var}(f_*) + \sigma_n^2$.

Two readings of the mean: (i) a weighted sum of kernels centred on the data,
$\bar f(x_*) = \sum_i \alpha_i k(x_*, x_i)$ with $\alpha = (K+\sigma_n^2 I)^{-1}y$ — the GP is a kernel
smoother whose weights are solved for, not chosen; (ii) a linear combination of the observed $y$ with
weights $K_*(K+\sigma_n^2I)^{-1}$ (the "equivalent kernel").

![Conditioning a GP on 0, 2, 6 and 30 observations](../figures/gp_conditioning.png)

*Simulated data from a known function (dotted). With no data the band is the prior; each observation
pulls the mean towards it and collapses the band nearby, while away from the data (right of x = 10 in
the last panel) the mean falls back towards the prior mean of zero and the band widens again.*

## Computation (and why never to invert)

Factor $K_y = K + \sigma_n^2 I = LL^\top$ (Cholesky, $n^3/3$ flops). Then

| quantity | computation | cost |
|---|---|---|
| $\alpha = K_y^{-1}y$ | solve $Lz = y$, then $L^\top\alpha = z$ | $O(n^2)$ |
| mean | $K_*\alpha$ | $O(mn)$ |
| variance | $v = L^{-1}K_*^\top$, $\operatorname{var} = \operatorname{diag}K_{**} - \sum_i v_{i\cdot}^2$ | $O(mn^2)$ |
| $\log\lvert K_y\rvert$ | $2\sum_i \log L_{ii}$ | $O(n)$ |

Forming $K_y^{-1}$ explicitly squares rounding errors and is slower. Kernel matrices of close inputs
are nearly singular, so `stable_cholesky` adds the smallest diagonal jitter that makes the
factorisation succeed (starting at $10^{-10}$ times the mean diagonal) and reports it.

![The intermediate matrices of a GP fit](../figures/gp_mechanics.png)

*The steps of the table above on 12 simulated points: the kernel matrix, its Cholesky factor, the
weights α, and the posterior mean rebuilt as the sum of α_i k(x, x_i) (thin lines: the individual
terms).*

## Temporal GPs and the AR(1) connection

With time as the only input and the Matérn-½ kernel $k(t,t') = s^2 e^{-|t-t'|/\ell}$, the GP is the
Ornstein-Uhlenbeck process $df = -\tfrac1\ell f\,dt + \sqrt{2s^2/\ell}\,dW$. Sampled at spacing $\Delta$
it is exactly an AR(1) with coefficient $\phi = e^{-\Delta/\ell}$ and innovation variance
$s^2(1-\phi^2)$. Its forecast reverts to the prior mean at rate $1/\ell$ — the GP generalisation of
mean reversion. Smoother kernels (Matérn-5/2, RBF) instead extrapolate the local slope: in the
development stage that "momentum" cost the RBF time-GP 80% of CRPS skill against a random walk,
while Matérn-½ won 14 of 15 tasks ([`results/metrics/dev_kernels.csv`](../../results/metrics/dev_kernels.csv)).

## Feature-space GPs (GP-NARX)

The forecasting experiments mostly use inputs $x_t$ = HAR-style features (recent average changes and
log realised variances) and target $y_t$ = the change or log variance over the next $h$ days. With a
linear kernel this is Bayesian linear regression (chapter 2); a stationary kernel lets the relation
bend. The development stage chose the rational-quadratic kernel by a pre-registered rule.

## Heteroscedastic noise (section 6)

`mwf.hetgp.HeteroscedasticGP` models $\log\sigma_n^2(x)$ with a second GP (Kersting et al. 2007): fit
a GP, estimate the log squared residuals (corrected by $E[\log\chi^2_1] = -1.2704$), smooth them with
a second GP, refit with per-point noise and iterate. Its predictive variance splits into epistemic
(latent $f$) and aleatoric (noise) parts — the terminal plots both.

## Synthetic checks with known answers

* $f(x) = \sin x + 0.3x$, $\sigma = 0.3$, 200 points: posterior-mean RMSE vs the true $f$ < 0.12,
  learned noise sd within 0.06 of 0.3, 95% bands cover 90-99% of new observations (`test_recovers_known_function_with_calibrated_bands`).
* Noise-free interpolation: every posterior sample passes through the data (`test_prior_and_posterior_sampling_...`).
* Linear kernel = Bayesian linear regression to 1e-9 in mean, sd and evidence (`tests/test_linear_bayes.py`).

## Checked against scikit-learn

Means, standard deviations, full covariances, log marginal likelihoods (to 1e-8), gradients and the
optimised hyperparameters match `sklearn.gaussian_process.GaussianProcessRegressor` (kernel + WhiteKernel,
`normalize_y=True`, `alpha=1e-10`) for RBF, Matérn ½/5/2 and RQ kernels.

## Assumptions and limitations

* Gaussian, independent noise with one variance (unless heteroscedastic). Financial returns violate
  both: the plain GP's bands barely move with the volatility regime (see the calibration results).
* Exact inference costs $O(n^3)$: the experiments cap training sets at 520 pairs (300 for hetgp) and
  re-condition every week, re-optimising hyperparameters every 52 weeks.
* Overlapping multi-day targets make residuals autocorrelated; training pairs are therefore spaced
  $\max(5,h)$ days apart.
* Stationary kernels revert to the prior mean away from data; extrapolation in time is a modelling
  choice, not something the data can decide.
