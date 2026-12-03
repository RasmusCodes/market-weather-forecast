// Dense linear algebra for Gaussian models (no DOM). Mirrors src/mwf/linalg.py.
// Matrices are row-major Float64Array of length n*n (or n*m); vectors are Float64Array.
//
// Everything a GP needs reduces to: factorise K = L L^T (Cholesky), solve with two triangular
// solves, and log|K| = 2 sum log L_ii. `stableCholesky` adds the smallest diagonal jitter that
// works (starting at base * mean(diag K), multiplied by 10 per retry) and reports it.

export class NotPositiveDefinite extends Error {
  constructor(msg) { super(msg); this.name = 'NotPositiveDefinite'; }
}

/** Lower Cholesky factor of A + add*I (reads the lower triangle). Returns null if not positive definite. */
export function cholesky(A, n, add = 0) {
  const L = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    const rj = j * n;
    let s = A[rj + j] + add;
    for (let k = 0; k < j; k++) { const v = L[rj + k]; s -= v * v; }
    if (!(s > 0)) return null; // also catches NaN, like LAPACK dpotrf
    const d = Math.sqrt(s);
    L[rj + j] = d;
    for (let i = j + 1; i < n; i++) {
      const ri = i * n;
      let t = A[ri + j];
      for (let k = 0; k < j; k++) t -= L[ri + k] * L[rj + k];
      L[ri + j] = t / d;
    }
  }
  return L;
}

/** Cholesky with automatic jitter (same rule as mwf.linalg.stable_cholesky). Returns {L, jitter}. */
export function stableCholesky(A, n, { jitter = 0, maxTries = 8, base = 1e-10 } = {}) {
  let scale = 0;
  for (let i = 0; i < n; i++) scale += A[i * n + i];
  scale = n ? scale / n : 1;
  if (!Number.isFinite(scale) || scale <= 0) scale = 1;
  let add = jitter;
  for (let attempt = 0; attempt <= maxTries; attempt++) {
    const L = cholesky(A, n, add);
    if (L) return { L, jitter: add };
    add = add === 0 ? base * scale : add * 10;
  }
  throw new NotPositiveDefinite(`matrix not positive definite even with jitter ${add.toExponential(3)}`);
}

/** Solve L z = b (forward substitution). */
export function solveLower(L, n, b) {
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[ri + k] * z[k];
    z[i] = s / L[ri + i];
  }
  return z;
}

/** Solve L^T x = z (back substitution with the lower factor). */
export function solveLowerT(L, n, z) {
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = z[i];
    for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
    x[i] = s / L[i * n + i];
  }
  return x;
}

/** Solve (L L^T) x = b. */
export function cholSolve(L, n, b) { return solveLowerT(L, n, solveLower(L, n, b)); }

/** Solve L V = B for an n x m right-hand side (row-major); returns V (n x m). */
export function solveLowerMat(L, n, B, m) {
  const V = Float64Array.from(B);
  for (let i = 0; i < n; i++) {
    const ri = i * n, vi = i * m;
    for (let k = 0; k < i; k++) {
      const lik = L[ri + k];
      if (lik === 0) continue;
      const vk = k * m;
      for (let j = 0; j < m; j++) V[vi + j] -= lik * V[vk + j];
    }
    const d = L[ri + i];
    for (let j = 0; j < m; j++) V[vi + j] /= d;
  }
  return V;
}

/** log|L L^T| = 2 sum log L_ii. */
export function logdetChol(L, n) {
  let s = 0;
  for (let i = 0; i < n; i++) s += Math.log(L[i * n + i]);
  return 2 * s;
}

/** Inverse of a lower-triangular matrix (row-oriented, contiguous inner loops). */
export function invLower(L, n) {
  const M = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    for (let k = 0; k < i; k++) {
      const lik = L[ri + k];
      if (lik === 0) continue;
      const rk = k * n;
      for (let j = 0; j <= k; j++) M[ri + j] -= lik * M[rk + j];
    }
    M[ri + i] = 1;
    const d = L[ri + i];
    for (let j = 0; j <= i; j++) M[ri + j] /= d;
  }
  return M;
}

/** (L L^T)^{-1} = L^{-T} L^{-1}; only for likelihood gradients. */
export function cholInverse(L, n) {
  const M = invLower(L, n);
  const S = new Float64Array(n * n);
  for (let k = 0; k < n; k++) {
    const rk = k * n;
    for (let i = 0; i <= k; i++) {
      const mki = M[rk + i];
      if (mki === 0) continue;
      const ri = i * n;
      for (let j = 0; j <= i; j++) S[ri + j] += mki * M[rk + j];
    }
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) S[j * n + i] = S[i * n + j];
  return S;
}

export function transpose(A, n, m) {
  const T = new Float64Array(n * m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) T[j * n + i] = A[i * m + j];
  return T;
}

export function matVec(A, n, v, add = 0) {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const ri = i * n;
    let s = add * v[i];
    for (let j = 0; j < n; j++) s += A[ri + j] * v[j];
    w[i] = s;
  }
  return w;
}

export function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
export function norm2(a) { return Math.sqrt(dot(a, a)); }

/**
 * 2-norm condition number estimate of the matrix that was factorised (A + add*I = L L^T):
 * largest eigenvalue by power iteration, smallest by inverse iteration with the Cholesky factor.
 */
export function conditionEstimate(A, L, n, add = 0, iters = 60) {
  if (!n) return { lmax: NaN, lmin: NaN, cond: NaN };
  let v = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = 1 + 0.1 * Math.sin(i + 1);
  let nv = norm2(v); for (let i = 0; i < n; i++) v[i] /= nv;
  let lmax = 0;
  for (let t = 0; t < iters; t++) {
    const w = matVec(A, n, v, add);
    lmax = dot(v, w);
    const nw = norm2(w);
    if (!(nw > 0)) break;
    for (let i = 0; i < n; i++) v[i] = w[i] / nw;
  }
  for (let i = 0; i < n; i++) v[i] = Math.cos(1.7 * i + 0.3);
  nv = norm2(v); for (let i = 0; i < n; i++) v[i] /= nv;
  let mu = 0;
  for (let t = 0; t < iters; t++) {
    const w = cholSolve(L, n, v);
    mu = dot(v, w);
    const nw = norm2(w);
    if (!(nw > 0)) break;
    for (let i = 0; i < n; i++) v[i] = w[i] / nw;
  }
  const lmin = mu > 0 ? 1 / mu : NaN;
  return { lmax, lmin, cond: lmax / lmin };
}
