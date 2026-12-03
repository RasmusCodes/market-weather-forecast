// Gaussian process engine for the browser (no DOM). A line-by-line counterpart of src/mwf/kernels.py and
// src/mwf/gp.py, checked against the Python outputs in data/gp_golden.json by web/test/gp_parity.mjs.
//
// Conventions (same as the Python package, which follows scikit-learn):
//  * stationary kernels have unit variance; an amplitude is a ConstantKernel multiplied in;
//  * theta = log of every free hyperparameter, in declaration order (RationalQuadratic: alpha, then length_scale;
//    composites: k1's then k2's); kernel.bounds are log bounds;
//  * GP: separate noise variance (optimised on the log scale after theta), normalize_y = mean and population std,
//    a jitter of 1e-10 always added to the diagonal;
//  * log p(y) = -1/2 y^T alpha - sum log L_ii - n/2 log 2pi;  d/dtheta = 1/2 sum_ij W_ij dK_ij/dtheta,
//    W = alpha alpha^T - K^{-1};  d/dlog(noise) = 1/2 tr(W) * noise.
import { cholesky, stableCholesky, cholSolve, solveLowerMat, cholInverse, logdetChol, conditionEstimate, transpose } from './linalg.js';

export const LOG2PI = Math.log(2 * Math.PI);
const SQRT3 = Math.sqrt(3), SQRT5 = Math.sqrt(5);
const DEFAULT_B = [1e-5, 1e5];

/** Inputs as an array of row arrays; a flat array becomes one column. */
export function as2d(X) {
  const out = new Array(X.length);
  for (let i = 0; i < X.length; i++) { const r = X[i]; out[i] = typeof r === 'number' ? [r] : Array.from(r); }
  return out;
}

function boundsArray(bounds, n) {
  if (typeof bounds === 'string') {
    if (bounds !== 'fixed') throw new Error("bounds must be a (low, high) pair or 'fixed'");
    return { b: Array.from({ length: n }, () => [1e-5, 1e5]), fixed: true };
  }
  if (bounds == null) bounds = DEFAULT_B;
  if (typeof bounds[0] === 'number') return { b: Array.from({ length: n }, () => [bounds[0], bounds[1]]), fixed: false };
  if (bounds.length !== n) throw new Error(`bounds shape does not match ${n} values`);
  return { b: bounds.map((p) => [p[0], p[1]]), fixed: false };
}

const g3 = (x) => { const s = Number(x).toPrecision(3); return s.includes('.') ? s.replace(/\.?0+(?=e|$)/, '') : s; };

// =====================================================================================================
// Kernel base
// =====================================================================================================
export class Kernel {
  hyper() { return []; }
  get theta() {
    const t = [];
    for (const hp of this.hyper()) if (!hp.fixed) for (const v of hp.value) t.push(Math.log(v));
    return t;
  }
  set theta(t) {
    const rest = this._consume(Array.from(t));
    if (rest.length) throw new Error('theta has more entries than free hyperparameters');
  }
  _consume(t) {
    let i = 0;
    for (const hp of this.hyper()) {
      if (hp.fixed) continue;
      const k = hp.value.length;
      if (t.length < i + k) throw new Error('theta has fewer entries than free hyperparameters');
      this._assign(hp.name, t.slice(i, i + k).map(Math.exp));
      i += k;
    }
    return t.slice(i);
  }
  get bounds() {
    const b = [];
    for (const hp of this.hyper()) if (!hp.fixed) for (const p of hp.bounds) b.push([Math.log(p[0]), Math.log(p[1])]);
    return b;
  }
  get nDims() { return this.theta.length; }
  get thetaNames() { return []; }
  clone() { return fromDict(this.toDict()); }
  cloneWithTheta(t) { const k = this.clone(); k.theta = t; return k; }
  plus(o) { return new Sum(this, o); }
  times(o) { return new Product(this, o); }
  /** sum_ij W_ij dK_ij/dtheta_k for every free hyperparameter (default: from the full gradient). */
  gradContract(X, W) {
    const { G } = this.grad(X);
    return G.map((g) => { let s = 0; for (let i = 0; i < g.length; i++) s += W[i] * g[i]; return s; });
  }
  get isStationary() { return true; }
  containsWhite() { return false; }
}

class Leaf extends Kernel {
  constructor() { super(); this.v = {}; this.b = {}; this.f = {}; }
  _register(name, value, bounds) {
    const v = typeof value === 'number' ? [value] : Array.from(value);
    if (v.some((x) => !(x > 0))) throw new Error(`${name} must be positive`);
    const { b, fixed } = boundsArray(bounds, v.length);
    this.v[name] = v; this.b[name] = b; this.f[name] = fixed;
  }
  hyper() { return this.constructor.NAMES.map((n) => ({ name: n, value: this.v[n], bounds: this.b[n], fixed: this.f[n] })); }
  _assign(name, value) { this.v[name] = Array.from(value); }
  free(name) { return !this.f[name]; }
  val(name) { return this.v[name][0]; }
  get thetaNames() {
    const out = [];
    for (const hp of this.hyper()) {
      if (hp.fixed) continue;
      if (hp.value.length === 1) out.push(hp.name);
      else hp.value.forEach((_, j) => out.push(`${hp.name}[${j}]`));
    }
    return out;
  }
  toDict() {
    const d = { type: this.constructor.TYPE };
    for (const n of this.constructor.NAMES) {
      const v = this.v[n];
      d[n] = v.length > 1 ? v.slice() : v[0];
      d[n + '_bounds'] = this.f[n] ? 'fixed' : this.b[n][0].slice();
    }
    return d;
  }
  fmt(n) { const v = this.v[n]; return v.length > 1 ? `[${v.map(g3).join(', ')}]` : g3(v[0]); }
}

function fill(n, m, c) { const K = new Float64Array(n * m); K.fill(c); return K; }

// =====================================================================================================
// Leaf kernels
// =====================================================================================================
export class ConstantKernel extends Leaf {
  static TYPE = 'ConstantKernel';
  static NAMES = ['constant_value'];
  constructor(constant_value = 1, constant_value_bounds = DEFAULT_B) { super(); this._register('constant_value', constant_value, constant_value_bounds); }
  K(X, Y = null) { return fill(X.length, (Y || X).length, this.val('constant_value')); }
  grad(X) {
    const K = this.K(X);
    return { K, G: this.free('constant_value') ? [Float64Array.from(K)] : [] };
  }
  gradContract(X, W) {
    if (!this.free('constant_value')) return [];
    const c = this.val('constant_value');
    let s = 0; for (let i = 0; i < W.length; i++) s += W[i];
    return [s * c];
  }
  diag(X) { return fill(X.length, 1, this.val('constant_value')); }
  describe() { return `${g3(Math.sqrt(this.val('constant_value')))}**2`; }
}

export class WhiteKernel extends Leaf {
  static TYPE = 'WhiteKernel';
  static NAMES = ['noise_level'];
  constructor(noise_level = 1, noise_level_bounds = DEFAULT_B) { super(); this._register('noise_level', noise_level, noise_level_bounds); }
  K(X, Y = null) {
    const n = X.length;
    if (Y) return new Float64Array(n * Y.length);
    const K = new Float64Array(n * n);
    const s = this.val('noise_level');
    for (let i = 0; i < n; i++) K[i * n + i] = s;
    return K;
  }
  grad(X) { const K = this.K(X); return { K, G: this.free('noise_level') ? [Float64Array.from(K)] : [] }; }
  diag(X) { return fill(X.length, 1, this.val('noise_level')); }
  containsWhite() { return true; }
  describe() { return `WhiteKernel(noise_level=${this.fmt('noise_level')})`; }
}

class Stationary extends Leaf {
  get anisotropic() { return this.v.length_scale.length > 1; }
  ls(d) {
    const l = this.v.length_scale;
    if (l.length !== 1 && l.length !== d) throw new Error(`length_scale has ${l.length} entries for ${d} input dimensions`);
    return l.length > 1 ? l : new Array(d).fill(l[0]);
  }
  /** squared scaled distances d^2 = sum_i ((x_i - x'_i)/l_i)^2 (inputs divided by l first, as in Python). */
  sqdist(X, Y) {
    const d = X[0] ? X[0].length : 1;
    const l = this.ls(d);
    const sx = X.map((r) => r.map((v, k) => v / l[k]));
    const n = X.length;
    if (!Y) {
      const D = new Float64Array(n * n);
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        let s = 0;
        for (let k = 0; k < d; k++) { const t = sx[i][k] - sx[j][k]; s += t * t; }
        D[i * n + j] = s; D[j * n + i] = s;
      }
      return D;
    }
    const sy = Y.map((r) => r.map((v, k) => v / l[k]));
    const m = Y.length;
    const D = new Float64Array(n * m);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) { const t = sx[i][k] - sy[j][k]; s += t * t; }
      D[i * m + j] = s;
    }
    return D;
  }
  /** D_k^2 = (x_ik - x_jk)^2 / l_k^2 for every pair and dimension (ARD gradients). */
  perDimSq(X) {
    const n = X.length, d = X[0].length, l = this.ls(d);
    const out = [];
    for (let k = 0; k < d; k++) {
      const D = new Float64Array(n * n);
      const l2 = l[k] * l[k];
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const t = X[i][k] - X[j][k]; D[i * n + j] = t * t / l2; }
      out.push(D);
    }
    return out;
  }
  /** contract dK/dlog(l) = R(d) D_k^2 with W, given M = W * R(d). */
  contractRadial(X, M, d2) {
    if (!this.anisotropic) { let s = 0; for (let i = 0; i < M.length; i++) s += M[i] * d2[i]; return [s]; }
    return this.perDimSq(X).map((D) => { let s = 0; for (let i = 0; i < M.length; i++) s += M[i] * D[i]; return s; });
  }
  diag(X) { return fill(X.length, 1, 1); }
}

export class RBF extends Stationary {
  static TYPE = 'RBF';
  static NAMES = ['length_scale'];
  constructor(length_scale = 1, length_scale_bounds = DEFAULT_B) { super(); this._register('length_scale', length_scale, length_scale_bounds); }
  K(X, Y = null) { const D = this.sqdist(X, Y); for (let i = 0; i < D.length; i++) D[i] = Math.exp(-0.5 * D[i]); return D; }
  grad(X) {
    const d2 = this.sqdist(X, null);
    const K = d2.map((v) => Math.exp(-0.5 * v));
    if (!this.free('length_scale')) return { K, G: [] };
    if (!this.anisotropic) return { K, G: [K.map((v, i) => v * d2[i])] };
    return { K, G: this.perDimSq(X).map((D) => D.map((v, i) => v * K[i])) };
  }
  gradContract(X, W) {
    if (!this.free('length_scale')) return [];
    const d2 = this.sqdist(X, null);
    const M = new Float64Array(d2.length);
    for (let i = 0; i < d2.length; i++) M[i] = W[i] * Math.exp(-0.5 * d2[i]);
    return this.contractRadial(X, M, d2);
  }
  describe() { return `RBF(length_scale=${this.fmt('length_scale')})`; }
}

export class Matern extends Stationary {
  static TYPE = 'Matern';
  static NAMES = ['length_scale'];
  constructor(length_scale = 1, length_scale_bounds = DEFAULT_B, nu = 1.5) {
    super();
    this._register('length_scale', length_scale, length_scale_bounds);
    this.nu = Number(nu);
    if (![0.5, 1.5, 2.5, Infinity].includes(this.nu)) throw new Error('Matern: the browser engine implements nu = 0.5, 1.5, 2.5 and Infinity');
  }
  kOfD(d) {
    switch (this.nu) {
      case 0.5: return Math.exp(-d);
      case 1.5: { const t = SQRT3 * d; return (1 + t) * Math.exp(-t); }
      case 2.5: { const t = SQRT5 * d; return (1 + t + t * t / 3) * Math.exp(-t); }
      default: return Math.exp(-0.5 * d * d);
    }
  }
  /** R(d) such that dk/dlog(l_i) = R(d) * D_i^2. */
  radial(d) {
    switch (this.nu) {
      case 0.5: { if (d === 0) return 0; const r = Math.exp(-d) / d; return Number.isFinite(r) ? r : 0; }
      case 1.5: return 3 * Math.exp(-SQRT3 * d);
      case 2.5: { const t = SQRT5 * d; return (5 / 3) * (1 + t) * Math.exp(-t); }
      default: return Math.exp(-0.5 * d * d);
    }
  }
  K(X, Y = null) {
    const D = this.sqdist(X, Y);
    for (let i = 0; i < D.length; i++) D[i] = this.kOfD(Math.sqrt(Math.max(D[i], 0)));
    return D;
  }
  grad(X) {
    const d2 = this.sqdist(X, null);
    const n2 = d2.length;
    const K = new Float64Array(n2), R = new Float64Array(n2);
    for (let i = 0; i < n2; i++) { const d = Math.sqrt(Math.max(d2[i], 0)); K[i] = this.kOfD(d); R[i] = this.radial(d); }
    if (!this.free('length_scale')) return { K, G: [] };
    if (!this.anisotropic) return { K, G: [R.map((r, i) => r * d2[i])] };
    return { K, G: this.perDimSq(X).map((D) => D.map((v, i) => v * R[i])) };
  }
  gradContract(X, W) {
    if (!this.free('length_scale')) return [];
    const d2 = this.sqdist(X, null);
    const M = new Float64Array(d2.length);
    for (let i = 0; i < d2.length; i++) M[i] = W[i] * this.radial(Math.sqrt(Math.max(d2[i], 0)));
    return this.contractRadial(X, M, d2);
  }
  toDict() { const d = super.toDict(); d.nu = this.nu; return d; }
  describe() { return `Matern(length_scale=${this.fmt('length_scale')}, nu=${this.nu})`; }
}

export class RationalQuadratic extends Stationary {
  static TYPE = 'RationalQuadratic';
  static NAMES = ['alpha', 'length_scale'];
  constructor(length_scale = 1, alpha = 1, length_scale_bounds = DEFAULT_B, alpha_bounds = DEFAULT_B) {
    super();
    if (typeof length_scale !== 'number' && length_scale.length !== 1) throw new Error('RationalQuadratic supports an isotropic length scale only');
    this._register('alpha', alpha, alpha_bounds);
    this._register('length_scale', length_scale, length_scale_bounds);
  }
  K(X, Y = null) {
    const D = this.sqdist(X, Y), a = this.val('alpha');
    for (let i = 0; i < D.length; i++) D[i] = Math.pow(1 + D[i] / (2 * a), -a);
    return D;
  }
  grad(X) {
    const d2 = this.sqdist(X, null), a = this.val('alpha');
    const n2 = d2.length;
    const K = new Float64Array(n2), base = new Float64Array(n2);
    for (let i = 0; i < n2; i++) { base[i] = 1 + d2[i] / (2 * a); K[i] = Math.pow(base[i], -a); }
    const G = [];
    if (this.free('alpha')) G.push(K.map((k, i) => k * (-a * Math.log(base[i]) + d2[i] / (2 * base[i]))));
    if (this.free('length_scale')) G.push(K.map((k, i) => d2[i] * k / base[i]));
    return { K, G };
  }
  describe() { return `RationalQuadratic(length_scale=${this.fmt('length_scale')}, alpha=${this.fmt('alpha')})`; }
}

export class ExpSineSquared extends Stationary {
  static TYPE = 'ExpSineSquared';
  static NAMES = ['length_scale', 'periodicity'];
  constructor(length_scale = 1, periodicity = 1, length_scale_bounds = DEFAULT_B, periodicity_bounds = DEFAULT_B) {
    super();
    this._register('length_scale', length_scale, length_scale_bounds);
    this._register('periodicity', periodicity, periodicity_bounds);
  }
  get anisotropic() { return false; }
  dist(X, Y) {
    const n = X.length, d = X[0].length;
    const Z = Y || X, m = Z.length;
    const D = new Float64Array(n * m);
    for (let i = 0; i < n; i++) for (let j = (Y ? 0 : i + 1); j < m; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) { const t = X[i][k] - Z[j][k]; s += t * t; }
      const r = Math.sqrt(s);
      D[i * m + j] = r;
      if (!Y) D[j * m + i] = r;
    }
    return D;
  }
  K(X, Y = null) {
    const R = this.dist(X, Y), l = this.val('length_scale'), p = this.val('periodicity');
    for (let i = 0; i < R.length; i++) { const s = Math.sin(Math.PI * R[i] / p) / l; R[i] = Math.exp(-2 * s * s); }
    return R;
  }
  grad(X) {
    const R = this.dist(X, null), l = this.val('length_scale'), p = this.val('periodicity');
    const n2 = R.length;
    const K = new Float64Array(n2), S = new Float64Array(n2), A = new Float64Array(n2);
    for (let i = 0; i < n2; i++) { A[i] = Math.PI * R[i] / p; S[i] = Math.sin(A[i]); K[i] = Math.exp(-2 * (S[i] / l) ** 2); }
    const G = [];
    if (this.free('length_scale')) G.push(K.map((k, i) => 4 / (l * l) * S[i] * S[i] * k));
    if (this.free('periodicity')) G.push(K.map((k, i) => 4 * A[i] / (l * l) * Math.cos(A[i]) * S[i] * k));
    return { K, G };
  }
  describe() { return `ExpSineSquared(length_scale=${this.fmt('length_scale')}, periodicity=${this.fmt('periodicity')})`; }
}

export class DotProduct extends Leaf {
  static TYPE = 'DotProduct';
  static NAMES = ['sigma_0'];
  constructor(sigma_0 = 1, sigma_0_bounds = DEFAULT_B) { super(); this._register('sigma_0', sigma_0, sigma_0_bounds); }
  get isStationary() { return false; }
  K(X, Y = null) {
    const Z = Y || X, n = X.length, m = Z.length, d = X[0].length;
    const s2 = this.val('sigma_0') ** 2;
    const K = new Float64Array(n * m);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) s += X[i][k] * Z[j][k];
      K[i * m + j] = s + s2;
    }
    return K;
  }
  grad(X) {
    const K = this.K(X), s2 = this.val('sigma_0') ** 2;
    return { K, G: this.free('sigma_0') ? [fill(X.length, X.length, 2 * s2)] : [] };
  }
  diag(X) {
    const s2 = this.val('sigma_0') ** 2;
    return Float64Array.from(X, (r) => r.reduce((a, v) => a + v * v, 0) + s2);
  }
  describe() { return `DotProduct(sigma_0=${this.fmt('sigma_0')})`; }
}

// =====================================================================================================
// Composite kernels
// =====================================================================================================
class Binary extends Kernel {
  constructor(k1, k2) { super(); this.k1 = k1; this.k2 = k2; }
  hyper() { return [...this.k1.hyper(), ...this.k2.hyper()]; }
  _consume(t) { return this.k2._consume(this.k1._consume(t)); }
  get thetaNames() { return [...this.k1.thetaNames.map((n) => `k1.${n}`), ...this.k2.thetaNames.map((n) => `k2.${n}`)]; }
  get isStationary() { return this.k1.isStationary && this.k2.isStationary; }
  containsWhite() { return this.k1.containsWhite() || this.k2.containsWhite(); }
  toDict() { return { type: this.constructor.TYPE, k1: this.k1.toDict(), k2: this.k2.toDict() }; }
}

export class Sum extends Binary {
  static TYPE = 'Sum';
  K(X, Y = null) { const A = this.k1.K(X, Y), B = this.k2.K(X, Y); for (let i = 0; i < A.length; i++) A[i] += B[i]; return A; }
  grad(X) {
    const a = this.k1.grad(X), b = this.k2.grad(X);
    const K = Float64Array.from(a.K); for (let i = 0; i < K.length; i++) K[i] += b.K[i];
    return { K, G: [...a.G, ...b.G] };
  }
  gradContract(X, W) { return [...this.k1.gradContract(X, W), ...this.k2.gradContract(X, W)]; }
  diag(X) { const a = this.k1.diag(X), b = this.k2.diag(X); for (let i = 0; i < a.length; i++) a[i] += b[i]; return a; }
  describe() { return `${this.k1.describe()} + ${this.k2.describe()}`; }
}

export class Product extends Binary {
  static TYPE = 'Product';
  K(X, Y = null) { const A = this.k1.K(X, Y), B = this.k2.K(X, Y); for (let i = 0; i < A.length; i++) A[i] *= B[i]; return A; }
  grad(X) {
    const a = this.k1.grad(X), b = this.k2.grad(X);
    const K = a.K.map((v, i) => v * b.K[i]);
    return { K, G: [...a.G.map((g) => g.map((v, i) => v * b.K[i])), ...b.G.map((g) => g.map((v, i) => v * a.K[i]))] };
  }
  gradContract(X, W) {
    const K1 = this.k1.K(X), K2 = this.k2.K(X);
    return [...this.k1.gradContract(X, W.map((w, i) => w * K2[i])), ...this.k2.gradContract(X, W.map((w, i) => w * K1[i]))];
  }
  diag(X) { const a = this.k1.diag(X), b = this.k2.diag(X); for (let i = 0; i < a.length; i++) a[i] *= b[i]; return a; }
  describe() {
    const a = this.k1 instanceof Sum ? `(${this.k1.describe()})` : this.k1.describe();
    const b = this.k2 instanceof Sum ? `(${this.k2.describe()})` : this.k2.describe();
    return `${a} * ${b}`;
  }
}

/** Inverse of Kernel.toDict() / mwf.kernels.Kernel.to_dict(). */
export function fromDict(d) {
  const B = (k) => (d[k] === undefined ? DEFAULT_B : d[k]);
  switch (d.type) {
    case 'Sum': return new Sum(fromDict(d.k1), fromDict(d.k2));
    case 'Product': return new Product(fromDict(d.k1), fromDict(d.k2));
    case 'ConstantKernel': return new ConstantKernel(d.constant_value, B('constant_value_bounds'));
    case 'WhiteKernel': return new WhiteKernel(d.noise_level, B('noise_level_bounds'));
    case 'RBF': return new RBF(d.length_scale, B('length_scale_bounds'));
    case 'Matern': return new Matern(d.length_scale, B('length_scale_bounds'), d.nu === undefined ? 1.5 : d.nu);
    case 'RationalQuadratic': return new RationalQuadratic(d.length_scale, d.alpha, B('length_scale_bounds'), B('alpha_bounds'));
    case 'ExpSineSquared': return new ExpSineSquared(d.length_scale, d.periodicity, B('length_scale_bounds'), B('periodicity_bounds'));
    case 'DotProduct': return new DotProduct(d.sigma_0, B('sigma_0_bounds'));
    default: throw new Error(`unknown kernel type ${d.type}`);
  }
}

// =====================================================================================================
// Bounded quasi-Newton optimiser (projected L-BFGS with Armijo backtracking along the projected path)
// =====================================================================================================
const vdot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/**
 * Minimise f within box bounds. fg(x) -> {f, g}. Generator: yields one state per iteration
 * {iter, x, f, g, pgNorm, nEval, done, message}. Stopping rules as SciPy's L-BFGS-B defaults:
 * projected-gradient inf-norm <= pgtol, or relative reduction <= ftol (factr 1e7 * eps).
 */
export function* minimizeBoxSteps(fg, x0, bounds, { maxIter = 200, m = 10, pgtol = 1e-5, ftol = 1e7 * 2.220446049250313e-16, maxLs = 40 } = {}) {
  const n = x0.length;
  const lo = bounds.map((b) => b[0]), hi = bounds.map((b) => b[1]);
  const proj = (x) => x.map((v, i) => Math.min(Math.max(v, lo[i]), hi[i]));
  const pgNormOf = (x, g) => {
    let mx = 0;
    for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(Math.min(Math.max(x[i] - g[i], lo[i]), hi[i]) - x[i]));
    return mx;
  };
  let x = proj(Array.from(x0));
  let { f, g } = fg(x);
  let nEval = 1;
  let pg = pgNormOf(x, g);
  const S = [], Y = [];
  if (pg <= pgtol) { yield { iter: 0, x: x.slice(), f, g: g.slice(), pgNorm: pg, nEval, done: true, message: 'converged: projected gradient <= pgtol at the start' }; return; }
  yield { iter: 0, x: x.slice(), f, g: g.slice(), pgNorm: pg, nEval, done: false, message: 'start' };
  let iter = 0, resets = 0;
  while (iter < maxIter) {
    const free = x.map((v, i) => !((v <= lo[i] && g[i] > 0) || (v >= hi[i] && g[i] < 0)));
    const gf = g.map((v, i) => (free[i] ? v : 0));
    // two-loop recursion on the free variables
    const q = gf.slice(), al = new Array(S.length);
    for (let k = S.length - 1; k >= 0; k--) {
      const a = vdot(S[k], q) / vdot(Y[k], S[k]);
      al[k] = a;
      for (let i = 0; i < n; i++) q[i] -= a * Y[k][i];
    }
    const gam = S.length ? vdot(S[S.length - 1], Y[Y.length - 1]) / vdot(Y[Y.length - 1], Y[Y.length - 1]) : 1;
    const r = q.map((v) => v * gam);
    for (let k = 0; k < S.length; k++) {
      const b = vdot(Y[k], r) / vdot(Y[k], S[k]);
      for (let i = 0; i < n; i++) r[i] += S[k][i] * (al[k] - b);
    }
    let d = r.map((v, i) => (free[i] ? -v : 0));
    let gd = vdot(g, d);
    if (!(gd < 0)) { S.length = 0; Y.length = 0; d = gf.map((v) => -v); gd = vdot(g, d); }
    if (!(gd < 0)) { yield { iter, x: x.slice(), f, g: g.slice(), pgNorm: pg, nEval, done: true, message: 'stopped: no descent direction' }; return; }
    let t = S.length ? 1 : Math.min(1, 1 / Math.max(Math.sqrt(vdot(d, d)), 1e-12));
    let xn = null, fn = Infinity, gn = null, ok = false;
    for (let ls = 0; ls < maxLs; ls++) {
      xn = proj(x.map((v, i) => v + t * d[i]));
      const res = fg(xn); nEval++;
      fn = res.f; gn = res.g;
      let dec = 0; for (let i = 0; i < n; i++) dec += g[i] * (xn[i] - x[i]);
      if (Number.isFinite(fn) && fn <= f + 1e-4 * dec) { ok = true; break; }
      t *= 0.5;
    }
    if (!ok) {
      if (S.length && resets < 5) { S.length = 0; Y.length = 0; resets++; continue; }
      yield { iter, x: x.slice(), f, g: g.slice(), pgNorm: pg, nEval, done: true, message: 'stopped: line search failed' };
      return;
    }
    iter++;
    const s = xn.map((v, i) => v - x[i]), yv = gn.map((v, i) => v - g[i]);
    const sy = vdot(s, yv);
    if (sy > 1e-10 * Math.sqrt(vdot(s, s) * vdot(yv, yv))) { S.push(s); Y.push(yv); if (S.length > m) { S.shift(); Y.shift(); } }
    const fOld = f;
    x = xn; f = fn; g = gn;
    pg = pgNormOf(x, g);
    const rel = (fOld - f) / Math.max(Math.abs(fOld), Math.abs(f), 1);
    let done = false, message = '';
    if (pg <= pgtol) { done = true; message = `converged: projected gradient <= ${pgtol}`; }
    else if (rel <= ftol) { done = true; message = 'converged: relative reduction of -LML <= factr*eps'; }
    else if (iter >= maxIter) { done = true; message = 'stopped: maximum iterations'; }
    yield { iter, x: x.slice(), f, g: g.slice(), pgNorm: pg, nEval, done, message };
    if (done) return;
  }
}

export function minimizeBox(fg, x0, bounds, opts) {
  let last = null;
  for (const st of minimizeBoxSteps(fg, x0, bounds, opts)) last = st;
  return last;
}

// =====================================================================================================
// Gaussian process regression
// =====================================================================================================
export class GaussianProcess {
  constructor(kernel, { noiseVariance = 1e-2, noiseBounds = [1e-6, 10], learnNoise = true, normalizeY = true, jitter = 1e-10 } = {}) {
    this.kernel = kernel.clone();
    this.noiseVariance = Number(noiseVariance);
    this.noiseBounds = [Number(noiseBounds[0]), Number(noiseBounds[1])];
    this.learnNoise = !!learnNoise;
    this.normalizeY = !!normalizeY;
    this.jitter = Number(jitter);
    this.fitted = false;
  }

  // ---- parameter vector phi = [kernel.theta, log noise_variance (if learned)]
  get phi() { const t = this.kernel.theta; if (this.learnNoise) t.push(Math.log(this.noiseVariance)); return t; }
  get phiBounds() { const b = this.kernel.bounds; if (this.learnNoise) b.push([Math.log(this.noiseBounds[0]), Math.log(this.noiseBounds[1])]); return b; }
  get phiNames() { return [...this.kernel.thetaNames, ...(this.learnNoise ? ['noise_variance'] : [])]; }
  setPhi(phi) {
    const k = this.kernel.nDims;
    this.kernel.theta = Array.from(phi).slice(0, k);
    if (this.learnNoise) this.noiseVariance = Math.exp(phi[k]);
    this.fitted = false;
  }

  setData(X, y) {
    const X2 = as2d(X), yy = Float64Array.from(y);
    if (X2.length !== yy.length) throw new Error('X and y have different numbers of rows');
    if (!X2.every((r) => r.every(Number.isFinite)) || !yy.every(Number.isFinite)) throw new Error('X and y must be finite');
    this.X = X2; this.y = yy; this.n = yy.length;
    if (this.normalizeY) {
      let m = 0; for (const v of yy) m += v; m /= yy.length;
      let s = 0; for (const v of yy) s += (v - m) * (v - m);
      s = Math.sqrt(s / yy.length);
      this.yMean = m; this.yStd = s > 0 ? s : 1;
    } else { this.yMean = 0; this.yStd = 1; }
    this.yNorm = yy.map((v) => (v - this.yMean) / this.yStd);
    this.fitted = false;
    return this;
  }

  /** K(X, X) + diag(noise + jitter). */
  Ky() {
    const K = this.kernel.K(this.X), n = this.n, add = this.noiseVariance + this.jitter;
    for (let i = 0; i < n; i++) K[i * n + i] += add;
    return K;
  }

  /**
   * Log marginal likelihood of the normalised targets at phi (default: current).
   * Returns a number; {lml, grad} with grad=true; {data_fit, complexity, constant, lml} with parts=true.
   */
  lml(phi = null, { grad = false, parts = false } = {}) {
    if (!this.X) throw new Error('set data (fit with optimize=false is fine) before evaluating the likelihood');
    let saved = null;
    if (phi) { saved = { kernel: this.kernel, noise: this.noiseVariance, fitted: this.fitted }; this.kernel = this.kernel.clone(); this.setPhi(phi); }
    try {
      const n = this.n, y = this.yNorm;
      const K = this.Ky();
      const L = cholesky(K, n, 0); // max_tries=0: no jitter escalation inside the likelihood
      if (!L) {
        if (grad) return { lml: -Infinity, grad: new Array(this.phi.length).fill(0) };
        return parts ? { data_fit: NaN, complexity: NaN, constant: -0.5 * n * LOG2PI, lml: -Infinity } : -Infinity;
      }
      const alpha = cholSolve(L, n, y);
      let yTa = 0; for (let i = 0; i < n; i++) yTa += y[i] * alpha[i];
      const dataFit = -0.5 * yTa, complexity = -0.5 * logdetChol(L, n), constant = -0.5 * n * LOG2PI;
      const lml = dataFit + complexity + constant;
      if (parts) return { data_fit: dataFit, complexity, constant, lml };
      if (!grad) return lml;
      const Kinv = cholInverse(L, n);
      const W = new Float64Array(n * n);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) W[i * n + j] = alpha[i] * alpha[j] - Kinv[i * n + j];
      const g = this.kernel.gradContract(this.X, W).map((v) => 0.5 * v);
      if (this.learnNoise) { let tr = 0; for (let i = 0; i < n; i++) tr += W[i * n + i]; g.push(0.5 * tr * this.noiseVariance); }
      return { lml, grad: g };
    } finally {
      if (saved) { this.kernel = saved.kernel; this.noiseVariance = saved.noise; this.fitted = saved.fitted; }
    }
  }

  fit(X, y, { optimize = true, maxIter = 200 } = {}) {
    this.setData(X, y);
    this.trace = null;
    if (optimize && this.phi.length) this.trace = this.optimize({ maxIter });
    return this.finalize();
  }

  /** Iterate the optimiser (maximises the LML in log space within bounds); sets phi when finished. */
  *optimizeSteps({ maxIter = 200, pgtol = 1e-5 } = {}) {
    const bounds = this.phiBounds;
    const fg = (p) => {
      const r = this.lml(p, { grad: true });
      if (!Number.isFinite(r.lml)) return { f: 1e25, g: new Array(p.length).fill(0) };
      return { f: -r.lml, g: r.grad.map((v) => -v) };
    };
    let last = null;
    for (const st of minimizeBoxSteps(fg, this.phi, bounds, { maxIter, pgtol })) {
      last = st;
      yield { iter: st.iter, phi: st.x.slice(), lml: -st.f, grad: st.g.map((v) => -v), pgNorm: st.pgNorm, nEval: st.nEval, done: st.done, message: st.message };
    }
    if (last) this.setPhi(last.x);
    return last;
  }

  optimize(opts = {}) {
    const path = [];
    let last = null;
    for (const st of this.optimizeSteps(opts)) { path.push(st); last = st; }
    return { path, last };
  }

  finalize() {
    const n = this.n;
    const K = this.Ky();
    const { L, jitter } = stableCholesky(K, n);
    this.KyMat = K; this.L = L; this.jitterUsed = jitter;
    this.alpha = cholSolve(L, n, this.yNorm);
    let yTa = 0; for (let i = 0; i < n; i++) yTa += this.yNorm[i] * this.alpha[i];
    this.lmlValue = -0.5 * yTa - 0.5 * logdetChol(L, n) - 0.5 * n * LOG2PI;
    this.fitted = true;
    return this;
  }

  /** LML of the raw y: the normalised value minus n log std(y). */
  lmlOriginal() { return this.lmlValue - this.n * Math.log(this.yStd); }
  get noiseVarianceOriginal() { return this.noiseVariance * this.yStd ** 2; }

  /**
   * Posterior predictive at Xs. Python-compatible: {mean} | {mean, std} | {mean, cov};
   * includeNoise adds the observation noise (a new y*) instead of the latent f*.
   */
  predict(Xs, { returnStd = false, returnCov = false, includeNoise = false } = {}) {
    const X = as2d(Xs), m = X.length;
    if (!this.fitted) {
      const mean = new Float64Array(m);
      if (returnCov) return { mean, cov: this.kernel.K(X) };
      if (returnStd) return { mean, std: this.kernel.diag(X).map((v) => Math.sqrt(Math.max(v, 0))) };
      return { mean };
    }
    const r = this._posterior(X, { cov: returnCov });
    const s2 = this.yStd ** 2, noise = includeNoise ? this.noiseVariance : 0;
    if (returnCov) {
      const C = r.covN;
      for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) C[i * m + j] = (C[i * m + j] + (i === j ? noise : 0)) * s2;
      return { mean: r.mean, cov: C };
    }
    if (returnStd) return { mean: r.mean, std: r.varN.map((v) => Math.sqrt((v + noise) * s2)) };
    return { mean: r.mean };
  }

  /** Everything needed by the explorer in one pass: mean, latent sd, observation sd (optionally latent cov). */
  predictFull(Xs, { cov = false } = {}) {
    const X = as2d(Xs);
    const r = this._posterior(X, { cov });
    const s2 = this.yStd ** 2, nv = this.noiseVariance;
    const out = {
      mean: r.mean,
      stdF: r.varN.map((v) => Math.sqrt(v * s2)),
      stdY: r.varN.map((v) => Math.sqrt((v + nv) * s2)),
      Ks: r.Ks,
    };
    if (cov) out.cov = r.covN.map((v) => v * s2);
    return out;
  }

  _posterior(X, { cov = false } = {}) {
    const m = X.length, n = this.n;
    const Ks = this.kernel.K(X, this.X); // m x n
    const mean = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      let s = 0; const ri = i * n;
      for (let j = 0; j < n; j++) s += Ks[ri + j] * this.alpha[j];
      mean[i] = s * this.yStd + this.yMean;
    }
    const V = solveLowerMat(this.L, n, transpose(Ks, m, n), m); // n x m, v = L^{-1} Ks^T
    const Vt = transpose(V, n, m); // m x n
    const dg = this.kernel.diag(X);
    const varN = new Float64Array(m);
    for (let j = 0; j < m; j++) {
      let s = 0; const rj = j * n;
      for (let k = 0; k < n; k++) { const v = Vt[rj + k]; s += v * v; }
      varN[j] = Math.max(dg[j] - s, 0);
    }
    const out = { mean, varN, Ks, Vt };
    if (cov) {
      const C = this.kernel.K(X);
      for (let i = 0; i < m; i++) {
        const ri = i * n;
        for (let j = i; j < m; j++) {
          const rj = j * n;
          let s = 0;
          for (let k = 0; k < n; k++) s += Vt[ri + k] * Vt[rj + k];
          const c = C[i * m + j] - s;
          C[i * m + j] = c; C[j * m + i] = c;
        }
      }
      out.covN = C;
    }
    return out;
  }

  /**
   * Draw functions from the prior (unfitted) or posterior (fitted). rand() must return N(0,1) draws.
   * Returns an array of nSamples Float64Arrays of length m (Python returns the transpose).
   */
  sampleY(Xs, nSamples, rand, { includeNoise = false } = {}) {
    const { mean, cov } = this.predict(Xs, { returnCov: true, includeNoise });
    const m = mean.length;
    const S = new Float64Array(m * m);
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) S[i * m + j] = 0.5 * (cov[i * m + j] + cov[j * m + i]);
    const { L, jitter } = stableCholesky(S, m, { base: 1e-10 });
    const out = [];
    for (let s = 0; s < nSamples; s++) {
      const z = new Float64Array(m);
      for (let i = 0; i < m; i++) z[i] = rand();
      const f = new Float64Array(m);
      for (let i = 0; i < m; i++) { let acc = 0; const ri = i * m; for (let k = 0; k <= i; k++) acc += L[ri + k] * z[k]; f[i] = mean[i] + acc; }
      out.push(f);
    }
    out.jitter = jitter;
    return out;
  }

  /** Condition number estimate of the factorised matrix K + (noise + jitter + jitterUsed) I. */
  condition() { return conditionEstimate(this.KyMat, this.L, this.n, this.jitterUsed); }

  /** Intermediate quantities of a prediction (for the GP mechanics tab). */
  explain(Xs) {
    const X = as2d(Xs);
    const r = this._posterior(X);
    const s2 = this.yStd ** 2;
    return {
      K_signal: this.kernel.K(this.X), L: this.L, alpha: this.alpha, K_star: r.Ks, mean: r.mean,
      std_f: r.varN.map((v) => Math.sqrt(v * s2)), std_y: r.varN.map((v) => Math.sqrt((v + this.noiseVariance) * s2)),
      lml_parts: this.lml(null, { parts: true }), y_mean: this.yMean, y_std: this.yStd,
      noise_variance: this.noiseVariance, jitter_used: this.jitterUsed,
    };
  }
}
