# 3. Kernels (covariance functions)

Code: [`src/mwf/kernels.py`](../../src/mwf/kernels.py) · checked against `sklearn.gaussian_process.kernels`
in [`tests/test_kernels.py`](../../tests/test_kernels.py) (values to 1e-10, gradients to 1e-9) ·
interactive: terminal tab *Kernel lab*.

## What a kernel is

A kernel $k(x, x')$ is the covariance between $f(x)$ and $f(x')$. It is valid iff every Gram matrix
$K_{ij} = k(x_i, x_j)$ is symmetric positive semi-definite (PSD): $c^\top K c \ge 0$ for all $c$,
i.e. every linear combination of function values has non-negative variance.
**Stationary** kernels depend only on $x - x'$; by Bochner's theorem a continuous stationary
kernel is valid iff it is the Fourier transform of a non-negative spectral density, $k(\tau) = \int
e^{2\pi i s\cdot\tau} S(s)\,ds$. The spectral density tells you which frequencies the prior's sample
paths contain — the cleanest way to see *smoothness*.

## The kernels in this lab

Scaled distance $D_i = (x_i - x'_i)/\ell_i$, $d^2 = \sum_i D_i^2$ (one $\ell$ per input = ARD,
"automatic relevance determination"; or one shared $\ell$ = isotropic). Unit variance; an amplitude
$s^2$ is a separate `ConstantKernel` factor.

| kernel | $k$ | sample paths | spectral density |
|---|---|---|---|
| RBF (squared exponential) | $e^{-d^2/2}$ | infinitely differentiable | Gaussian: no high frequencies |
| Matérn $\nu=\tfrac12$ (exponential, OU) | $e^{-d}$ | continuous, nowhere differentiable | Cauchy-like, $\propto(1+\omega^2\ell^2)^{-1}$ |
| Matérn $\nu=\tfrac32$ | $(1+\sqrt3 d)e^{-\sqrt3 d}$ | once differentiable | $\propto(3/\ell^2+\omega^2)^{-2}$ |
| Matérn $\nu=\tfrac52$ | $(1+\sqrt5 d+\tfrac53 d^2)e^{-\sqrt5 d}$ | twice differentiable | $\propto(5/\ell^2+\omega^2)^{-3}$ |
| Matérn general | $\frac{2^{1-\nu}}{\Gamma(\nu)}(\sqrt{2\nu}d)^\nu K_\nu(\sqrt{2\nu}d)$ | $\lceil\nu\rceil-1$ times | $\propto(2\nu/\ell^2+\omega^2)^{-(\nu+p/2)}$ |
| rational quadratic | $(1+\tfrac{d^2}{2\alpha})^{-\alpha}$ | smooth, many length scales | mixture of RBFs |
| periodic | $e^{-2\sin^2(\pi r/p)/\ell^2}$ | exactly periodic | spikes at multiples of $1/p$ |
| linear (dot product) | $\sigma_0^2 + x\cdot x'$ | straight lines (non-stationary) | — |
| white | $s\,\mathbb 1[x=x']$ | independent noise | flat |

**Rational quadratic as a scale mixture.** Put a Gamma prior with shape $\alpha$ and rate $\alpha\ell^2$
on the inverse squared length scale $\tau = 1/\lambda^2$ of an RBF and integrate it out:
$\int e^{-\tau r^2/2}\,\mathrm{Gamma}(\tau;\alpha,\alpha\ell^2)\,d\tau = (1+\tfrac{r^2}{2\alpha\ell^2})^{-\alpha}$. Small
$\alpha$ mixes many length scales; $\alpha\to\infty$ recovers the RBF. In the development stage this
kernel won the pre-registered selection for feature-space GPs (best on 12 of 23 tasks): one length
scale with heavy tails was more robust on noisy financial targets than eight ARD length scales.

**Matérn $\nu$ as an interpolation.** $\nu=\tfrac12$ gives the Ornstein-Uhlenbeck process (an AR(1) in
continuous time); $\nu\to\infty$ gives the RBF. The general formula uses the modified Bessel function
$K_\nu$ (`scipy.special.kv`); near $d=0$ the product $t^\nu K_\nu(t)$ is evaluated as its limit
$2^{\nu-1}\Gamma(\nu)$, and where $K_\nu$ overflows (large $\nu$, tiny $t$) the kernel is set to its limit 1.

![Kernels and functions drawn from the GP prior](../figures/kernels_prior_samples.png)

*Top: each kernel's covariance with the point x = 0. Bottom: three functions drawn from the GP prior
with that kernel (a Cholesky factor of the kernel matrix times standard normal draws). Matérn ½ is
rough, the RBF very smooth, the periodic kernel repeats, and the product of periodic and RBF repeats
with a slowly changing shape.*

## Building new kernels

Sums and (elementwise) products of valid kernels are valid:
* $k_1 + k_2$ is the covariance of $f_1 + f_2$ for independent GPs (e.g. a slow trend plus fast noise);
* $k_1 k_2$: by the Schur product theorem the elementwise product of PSD matrices is PSD (e.g.
  periodic × RBF = a seasonal pattern that slowly changes shape);
* $c\,k$ for $c>0$, and $k(g(x), g(x'))$ for any input warping $g$.

## Gradients (needed for hyperparameter optimisation)

Hyperparameters are optimised on the log scale, $\theta = \log\ell$ etc., which makes them unconstrained
and scale-free. With $\partial D_i/\partial\log\ell_i = -D_i$ and $\partial d/\partial\log\ell_i = -D_i^2/d$:

* RBF: $\dfrac{\partial k}{\partial\log\ell_i} = k\,D_i^2$.
* Matérn-½: $k\,D_i^2/d$ (0 at $d=0$).
* Matérn-3/2: from $\tfrac{dk}{dd} = -3d\,e^{-\sqrt3 d}$: $\;3D_i^2 e^{-\sqrt3 d}$.
* Matérn-5/2: $\tfrac{dk}{dd} = -\tfrac53 d(1+\sqrt5 d)e^{-\sqrt5 d}$, so $\tfrac53 D_i^2(1+\sqrt5 d)e^{-\sqrt5 d}$.
* Matérn general: the Bessel identity $\tfrac{d}{dt}[t^\nu K_\nu(t)] = -t^\nu K_{\nu-1}(t)$ gives
  $c\sqrt{2\nu}\,t^\nu K_{\nu-1}(t)\,D_i^2/d$ — exact, where scikit-learn uses a forward finite difference
  (that is why the test tolerance against scikit-learn is 5e-5 for this one kernel and 1e-9 elsewhere).
* Rational quadratic, with $B = 1 + d^2/(2\alpha)$: $\tfrac{\partial k}{\partial\log\ell} = d^2 k/B$,
  $\tfrac{\partial k}{\partial\log\alpha} = k\left(-\alpha\log B + \tfrac{d^2}{2B}\right)$.
* Periodic: $\tfrac{\partial k}{\partial\log\ell} = \tfrac{4}{\ell^2}\sin^2(\cdot)\,k$,
  $\tfrac{\partial k}{\partial\log p} = \tfrac{4}{\ell^2}\tfrac{\pi r}{p}\cos(\cdot)\sin(\cdot)\,k$.
* Products: $\partial(k_1k_2) = (\partial k_1)k_2 + k_1(\partial k_2)$; sums: concatenate.

Every gradient is checked against central finite differences and against scikit-learn.

## A speed trick worth knowing

The likelihood gradient only needs the contraction $\sum_{ij}W_{ij}\,\partial K_{ij}/\partial\theta_k$
(chapter 5). For an ARD radial kernel, $\partial K_{ij}/\partial\log\ell_k = R(d_{ij})(x_{ik}-x_{jk})^2/\ell_k^2$,
and with $M = W\circ R$ (symmetric):

$$ \sum_{ij}M_{ij}(x_{ik}-x_{jk})^2 = 2\Big[(x_k^2)^\top M\mathbf 1 - x_k^\top M x_k\Big]. $$

So the gradient costs two matrix products instead of materialising an $n\times n\times p$ array
(`Kernel.grad_contract`; the identity is tested against the full einsum). With $n = 520$, $p = 8$
this halved the cost of a likelihood evaluation in the walk-forward study.

## Limitations

Stationary kernels assume the same smoothness everywhere; financial series change regime. ARD
length scales add flexibility but also variance: with noisy targets they overfit (development stage).
The periodic kernel is in the lab for teaching; none of the forecasting targets has a stable period.
