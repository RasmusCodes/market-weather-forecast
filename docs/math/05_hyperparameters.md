# 5. Hyperparameters: the marginal likelihood and its gradient

Code: `GaussianProcessRegressor.log_marginal_likelihood` and `_optimize` in [`src/mwf/gp.py`](../../src/mwf/gp.py) ·
checked against scikit-learn (value to 1e-8, gradient to 1e-7, optimum to 2e-3 in log space) ·
interactive: terminal tab *GP mechanics* (likelihood surface with the optimiser path).

## Why the marginal likelihood

Kernel length scales, amplitudes and the noise level are not fitted like weights; they define the
prior. Type-II maximum likelihood chooses them by maximising the probability of the data with the
function integrated out:

$$ p(y\mid X,\theta) = \int p(y\mid f)\,p(f\mid X,\theta)\,df = \mathcal N(y\mid 0, K_y),\qquad K_y = K_\theta + \sigma_n^2 I, $$

because $y = f + \varepsilon$ is a sum of independent Gaussians. Taking logs,

$$ \log p(y\mid X,\theta) = \underbrace{-\tfrac12 y^\top K_y^{-1}y}_{\text{data fit}}\;
\underbrace{-\tfrac12\log\lvert K_y\rvert}_{\text{complexity penalty}}\;\underbrace{-\tfrac n2\log 2\pi}_{\text{constant}}. $$

**Occam's razor built in.** A very short length scale makes $K_y$ close to diagonal: any $y$ is
"explained" (good data fit) but the prior spreads its mass over a huge space of functions, so
$\lvert K_y\rvert$ is large and the penalty bites. A very long length scale makes functions nearly
constant: small penalty, poor fit. The optimum balances the two; the terminal plots both terms.

## The gradient (matrix calculus)

Two identities: $\partial(K^{-1}) = -K^{-1}(\partial K)K^{-1}$ and $\partial\log\lvert K\rvert = \operatorname{tr}(K^{-1}\partial K)$.
With $\alpha = K_y^{-1}y$:

$$ \frac{\partial}{\partial\theta_j}\log p = \tfrac12 y^\top K_y^{-1}\frac{\partial K_y}{\partial\theta_j}K_y^{-1}y - \tfrac12\operatorname{tr}\!\Big(K_y^{-1}\frac{\partial K_y}{\partial\theta_j}\Big)
= \tfrac12\operatorname{tr}\!\Big((\alpha\alpha^\top - K_y^{-1})\frac{\partial K_y}{\partial\theta_j}\Big). $$

For the noise, $\partial K_y/\partial\log\sigma_n^2 = \sigma_n^2 I$, so the gradient is $\tfrac12\sigma_n^2\operatorname{tr}(W)$
with $W = \alpha\alpha^\top - K_y^{-1}$. The inverse comes from the Cholesky factor (LAPACK `potri`);
the contraction with $\partial K/\partial\theta$ uses the identity in chapter 3.

## Optimisation

* Parameters on the log scale with box bounds (e.g. length scales in $[10^{-2}, 10^3]$ for
  standardised inputs, noise in $[10^{-3}, 5]$ on the normalised scale) — bounds keep the optimiser away
  from degenerate solutions such as zero noise.
* L-BFGS-B (`scipy.optimize.minimize`) with the analytic gradient; optional restarts drawn
  log-uniformly inside the bounds (the surface is often multimodal: a "noise explains everything"
  optimum and a "short length scale" optimum).
* Walk-forward use: the first fit uses one restart; later refits (every 52 weeks) warm-start from the
  previous optimum without restarts, which keeps hyperparameters stable through time.

![Data fit, complexity and the marginal likelihood over length scale and noise](../figures/lml_landscape.png)

*40 simulated points, RBF kernel. The data-fit term is poor only for stiff, overconfident models
(long length scale and little noise, bottom right); the complexity term penalises flexible or noisy
ones (short length scale or large noise); their sum peaks in between. White arrows: L-BFGS-B runs from
four starting points, all ending at the same optimum (red star).*

## Synthetic check

`test_optimizer_reaches_same_optimum_as_sklearn`: from the same starting point, our optimum matches
scikit-learn's to 2e-3 in log space and the likelihood to 1e-5. `test_recovers_known_function...`:
the learned noise standard deviation is within 0.06 of the true 0.3.

## Assumptions and limitations

* The marginal likelihood assumes the model is right. With fat-tailed, heteroscedastic returns it
  over-weights calm periods; the heteroscedastic GP and conformal wrappers are the lab's responses.
* With few, noisy points the likelihood can be flat in some directions (e.g. a length scale far
  beyond the data range): the reported value is then arbitrary within the flat region.
* ARD with 8 inputs fits 10 hyperparameters per refit; in the development stage this flexibility lost
  to a single rational-quadratic length scale — the marginal likelihood penalises complexity in
  function space, not the variance of the hyperparameter estimates themselves.
