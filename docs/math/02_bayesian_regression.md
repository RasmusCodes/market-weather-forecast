# 2. Bayesian linear regression

Code: [`src/mwf/bayes.py`](../../src/mwf/bayes.py) · checked against scikit-learn `BayesianRidge`
(coefficients, precisions, posterior covariance, predictive sd to 1e-8) and statsmodels (reference-prior
interval = OLS interval to 1e-10) · interactive: terminal tab *Bayesian regression*.

## Known noise (weight-space view)

Prior $w\sim\mathcal N(m_0, S_0)$, likelihood $y\mid w\sim\mathcal N(\Phi w, \sigma^2 I)$. The log posterior is
quadratic in $w$:

$$ -\tfrac12(w-m_0)^\top S_0^{-1}(w-m_0) - \tfrac{1}{2\sigma^2}\lVert y-\Phi w\rVert^2 + \text{const}, $$

so completing the square gives a Gaussian posterior with

$$ S_N^{-1} = S_0^{-1} + \tfrac{1}{\sigma^2}\Phi^\top\Phi,\qquad m_N = S_N\big(S_0^{-1}m_0 + \tfrac{1}{\sigma^2}\Phi^\top y\big). $$

Precisions add: prior precision plus data precision. The predictive distribution at $\phi_*$ is

$$ y_*\mid y \sim \mathcal N\big(\phi_*^\top m_N,\;\underbrace{\sigma^2}_{\text{noise}} + \underbrace{\phi_*^\top S_N\phi_*}_{\text{parameter uncertainty}}\big). $$

**Sequential = batch.** Processing one point at a time (yesterday's posterior is today's prior) gives
exactly the batch posterior (rank-one Kalman-style update; tested to 1e-10). The terminal animates
the posterior over $(w_0, w_1)$ contracting as points arrive.

**Same model, function space.** $f(x) = \phi(x)^\top w$ with $w\sim\mathcal N(0,S_0)$ is a GP with kernel
$k(x,x') = \phi(x)^\top S_0\phi(x')$. A GP with kernel $c(\sigma_0^2 + x x')$ reproduces the posterior
mean, sd and evidence of this model to 1e-9 (`test_sequential_updates_equal_batch_and_gp_linear_kernel`).

![Bayesian linear regression updated one observation at a time](../figures/blr_sequential.png)

*Simulated data with known weights (red cross, $w_0 = -0.3$, $w_1 = 0.5$). Top: the posterior over the
weights after 0, 1, 3 and 20 observations. Bottom: the 90% predictive band, which narrows towards the
noise level as the parameter uncertainty shrinks.*

## Choosing the prior by the evidence (Bayesian ridge)

With $S_0 = \lambda^{-1}I$ and noise precision $\alpha$, MacKay's evidence maximisation iterates

$$ \gamma = \sum_i\frac{\alpha e_i}{\lambda+\alpha e_i},\qquad \lambda \leftarrow \frac{\gamma}{\lVert m_N\rVert^2},\qquad \alpha\leftarrow\frac{n-\gamma}{\lVert y-\Phi m_N\rVert^2}, $$

where $e_i$ are the eigenvalues of $\Phi^\top\Phi$ and $\gamma$ is the *effective number of parameters*
(each direction counts by how much the data dominate the prior in it). scikit-learn adds vague Gamma
hyperpriors (the $10^{-6}$ terms); `BayesianRidge` here reproduces its iterations exactly.

## Unknown noise: the conjugate Normal-Inverse-Gamma model

Prior $\beta\mid\sigma^2\sim\mathcal N(m_0,\sigma^2V_0)$, $\sigma^2\sim\mathrm{IG}(a_0,b_0)$. Conjugacy keeps the form:

$$ V_n = (V_0^{-1}+X^\top X)^{-1},\quad m_n = V_n(V_0^{-1}m_0+X^\top y),\quad a_n = a_0+\tfrac n2,\quad
b_n = b_0+\tfrac12\big(y^\top y + m_0^\top V_0^{-1}m_0 - m_n^\top V_n^{-1}m_n\big). $$

Integrating $\sigma^2$ out of $\mathcal N(x_*^\top\beta,\sigma^2(1+x_*^\top V_nx_*))$ against $\mathrm{IG}(a_n,b_n)$
gives a **Student-t** predictive with $2a_n$ degrees of freedom, location $x_*^\top m_n$ and squared scale
$\tfrac{b_n}{a_n}(1+x_*^\top V_nx_*)$. Not knowing the noise level fattens the tails; with more data
$a_n$ grows and the t approaches the normal.

**The reference prior recovers OLS.** With $p(\beta,\sigma^2)\propto 1/\sigma^2$ (the limit $V_0^{-1}\to 0$,
$a_0 = -p/2$, $b_0 = 0$): $m_n = \hat\beta_{OLS}$, $2a_n = n-p$, $b_n/a_n = s^2$, so the Bayesian predictive
interval is *identical* to the frequentist OLS prediction interval — tested against statsmodels to 1e-10.
Bayesian and frequentist answers coincide exactly when the prior says nothing.

The walk-forward model `blr` uses a ridge-type prior ($V_0 = I$ on standardised features, nearly flat on
the intercept, $a_0 = b_0 = 0.01$). Synthetic check: the predictive mean and sd agree with 200,000 Monte
Carlo draws from the posterior to within 1%.

## What the results say

On the same features and training rows, the GP beat this Bayesian regression significantly on none of
the 25 holdout tasks and lost significantly on two (Holm 5%): the extra flexibility of a kernel rarely
paid for itself on these targets.
