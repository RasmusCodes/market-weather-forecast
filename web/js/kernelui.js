// Kernel choices shared by the explorer, the kernel lab and the GP mechanics tab: construction from slider values,
// reading values back from an optimised kernel, and one-line explanations.
import { ConstantKernel, RBF, Matern, RationalQuadratic, ExpSineSquared, DotProduct, Product, Sum } from './gp.js';

export const KERNELS = [
  { id: 'rbf', label: 'RBF (squared exponential)', params: ['ls'] },
  { id: 'matern12', label: 'Matérn 1/2 (Ornstein-Uhlenbeck)', params: ['ls'] },
  { id: 'matern32', label: 'Matérn 3/2', params: ['ls'] },
  { id: 'matern52', label: 'Matérn 5/2', params: ['ls'] },
  { id: 'rq', label: 'Rational quadratic', params: ['ls', 'alpha'] },
  { id: 'periodic', label: 'Periodic (exp-sine-squared)', params: ['pls', 'period'] },
  { id: 'linear', label: 'Linear (dot product)', params: ['sigma0'] },
];
export const KERNEL_LABEL = Object.fromEntries(KERNELS.map((k) => [k.id, k.label]));
export const SHORT = { rbf: 'RBF', matern12: 'Matérn ½', matern32: 'Matérn 3/2', matern52: 'Matérn 5/2', rq: 'RQ', periodic: 'Periodic', linear: 'Linear', 'rbf+linear': 'RBF + linear' };

/** Optimisation bounds used by the browser tools (amplitude bounds are on the variance amp^2). */
export const UI_BOUNDS = { amp2: [1e-4, 1e3], ls: [1e-3, 1e3], alpha: [1e-2, 1e3], pls: [1e-2, 1e2], period: [1e-2, 1e2], sigma0: [1e-3, 1e3] };

/** Unit-variance kernel of a family. */
export function unitKernel(id, p, B = UI_BOUNDS) {
  switch (id) {
    case 'rbf': return new RBF(p.ls, B.ls);
    case 'matern12': return new Matern(p.ls, B.ls, 0.5);
    case 'matern32': return new Matern(p.ls, B.ls, 1.5);
    case 'matern52': return new Matern(p.ls, B.ls, 2.5);
    case 'rq': return new RationalQuadratic(p.ls, p.alpha, B.ls, B.alpha);
    case 'periodic': return new ExpSineSquared(p.pls, p.period, B.pls, B.period);
    case 'linear': return new DotProduct(p.sigma0, B.sigma0);
    default: throw new Error(`unknown kernel ${id}`);
  }
}

/** amp^2 * k, the form every Python make_kernel family uses. Pass fixedAmp to freeze the amplitude. */
export function scaledKernel(id, p, { B = UI_BOUNDS, fixedAmp = false } = {}) {
  return new Product(new ConstantKernel(p.amp * p.amp, fixedAmp ? 'fixed' : B.amp2), unitKernel(id, p, B));
}

export function sumKernel(idA, pA, idB, pB, opts) { return new Sum(scaledKernel(idA, pA, opts), scaledKernel(idB, pB, opts)); }

/** Slider values back from a Product(Constant, k) dict. */
export function readScaled(d) {
  const out = { amp: Math.sqrt(d.k1.constant_value) };
  const k = d.k2;
  if (k.type === 'RationalQuadratic') { out.ls = k.length_scale; out.alpha = k.alpha; }
  else if (k.type === 'ExpSineSquared') { out.pls = k.length_scale; out.period = k.periodicity; }
  else if (k.type === 'DotProduct') out.sigma0 = k.sigma_0;
  else out.ls = k.length_scale;
  return out;
}

export const KERNEL_INFO = {
  rbf: {
    formula: 'k(r) = exp(−r² / 2ℓ²)',
    smooth: 'Infinitely mean-square differentiable: very smooth paths.',
    extrap: 'Reverts to the prior mean within a few ℓ; inside the data it extrapolates the local slope (momentum).',
  },
  matern12: {
    formula: 'k(r) = exp(−r / ℓ)',
    smooth: 'Continuous but nowhere differentiable (Ornstein-Uhlenbeck); equals an AR(1) on a regular grid.',
    extrap: 'Mean reversion at rate 1/ℓ from the last observation; no momentum. Chosen for the time-input GP.',
  },
  matern32: {
    formula: 'k(r) = (1 + √3 r/ℓ) exp(−√3 r/ℓ)',
    smooth: 'Once mean-square differentiable.',
    extrap: 'Carries a little of the final slope forward before reverting to the mean.',
  },
  matern52: {
    formula: 'k(r) = (1 + √5 r/ℓ + 5r²/3ℓ²) exp(−√5 r/ℓ)',
    smooth: 'Twice mean-square differentiable; a common default between OU and RBF.',
    extrap: 'Extrapolates curvature for roughly ℓ, then reverts.',
  },
  rq: {
    formula: 'k(r) = (1 + r² / 2αℓ²)^(−α)',
    smooth: 'Infinitely differentiable; a scale mixture of RBFs with Gamma-distributed inverse squared length scales.',
    extrap: 'Heavier correlation tails than RBF (several length scales at once); α → ∞ recovers the RBF. Chosen for the feature GP.',
  },
  periodic: {
    formula: 'k(r) = exp(−2 sin²(π r / p) / ℓ²)',
    smooth: 'Infinitely differentiable and exactly periodic with period p; ℓ (unitless) sets the wiggliness within a period.',
    extrap: 'Repeats the pattern forever: confident far-out extrapolation (only right if the cycle is real).',
  },
  linear: {
    formula: 'k(x, x′) = σ₀² + x·x′',
    smooth: 'Non-stationary: variance grows with |x|. A GP with this kernel is Bayesian linear regression.',
    extrap: 'Extrapolates a straight line with uncertainty that widens linearly.',
  },
  sum: {
    formula: 'k = k₁ + k₂',
    smooth: 'Sum of independent processes: as rough as the rougher part.',
    extrap: 'Both structures at once (e.g. a slow trend plus fast wiggles).',
  },
  product: {
    formula: 'k = k₁ · k₂',
    smooth: 'As rough as the rougher factor.',
    extrap: 'Modulation: e.g. periodic × RBF = a cycle whose shape drifts slowly; linear × linear = quadratic.',
  },
};
