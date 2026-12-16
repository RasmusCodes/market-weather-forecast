// 03 Kernel lab: k(0, x) curves, a covariance heatmap and prior samples for k1, k2, k1 + k2 and k1 x k2.
import { h, card, controls, field, selectEl, slider, segmented, button, note, grid, plotDiv, simpleTable, g4, sci, clear, synthBadge } from '../ui.js';
import { chart, baseLayout, seqScale, alpha } from '../plots.js';
import { KERNELS, KERNEL_INFO, unitKernel, SHORT } from '../kernelui.js';
import { Sum, Product, as2d } from '../gp.js';
import { makeRng } from '../stats.js';

const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));

/** Cholesky of a PSD matrix that skips numerically dependent directions (pivot <= 1e-9 * mean diagonal). */
function psdFactor(A, n) {
  let scale = 0;
  for (let i = 0; i < n; i++) scale += A[i * n + i];
  const tol = 1e-9 * (scale / n || 1);
  const L = new Float64Array(n * n);
  let rank = 0;
  for (let j = 0; j < n; j++) {
    const rj = j * n;
    let s = A[rj + j];
    for (let k = 0; k < j; k++) s -= L[rj + k] * L[rj + k];
    if (!(s > tol)) continue;
    const d = Math.sqrt(s);
    L[rj + j] = d;
    rank++;
    for (let i = j + 1; i < n; i++) {
      const ri = i * n;
      let t = A[ri + j];
      for (let k = 0; k < j; k++) t -= L[ri + k] * L[rj + k];
      L[ri + j] = t / d;
    }
  }
  return { L, rank };
}

export async function mount(el) {
  const S = {
    k1: 'rbf', k2: 'periodic', heat: 'prod', seed: 3,
    p1: { ls: 1, alpha: 1, pls: 1, period: 2, sigma0: 0.5 },
    p2: { ls: 4, alpha: 1, pls: 1, period: 1.5, sigma0: 0.5 },
  };
  const K = {
    k1: () => unitKernel(S.k1, S.p1),
    k2: () => unitKernel(S.k2, S.p2),
    sum: () => new Sum(unitKernel(S.k1, S.p1), unitKernel(S.k2, S.p2)),
    prod: () => new Product(unitKernel(S.k1, S.p1), unitKernel(S.k2, S.p2)),
  };
  const NAMES = { k1: 'k₁', k2: 'k₂', sum: 'k₁ + k₂', prod: 'k₁ × k₂' };
  const SLOT = { k1: 0, k2: 1, sum: 2, prod: 3 };

  // ------------------------------------------------------------------ controls
  const kOpts = KERNELS.map((k) => ({ value: k.id, label: k.label }));
  const sel1 = selectEl({ label: 'k₁', value: S.k1, options: kOpts, onchange: (v) => { S.k1 = v; showSliders(); redraw(); } });
  const sel2 = selectEl({ label: 'k₂', value: S.k2, options: kOpts, onchange: (v) => { S.k2 = v; showSliders(); redraw(); } });
  const sl = {};
  for (const [tag, p] of [['1', S.p1], ['2', S.p2]]) {
    const k = `k${tag === '1' ? '₁' : '₂'}`;
    const mk = (key, label, min, max) => slider({ label: `${k} ${label}`, min, max, log: true, value: p[key], fmt: g4, oninput: (v) => { p[key] = v; redraw(); } });
    sl[tag] = { ls: mk('ls', 'length scale ℓ', 0.05, 20), alpha: mk('alpha', 'RQ α', 0.05, 100), pls: mk('pls', 'periodic ℓ', 0.05, 10), period: mk('period', 'period p', 0.1, 20), sigma0: mk('sigma0', 'offset σ₀', 0.01, 10) };
  }
  function showSliders() {
    for (const [tag, id] of [['1', S.k1], ['2', S.k2]]) {
      const params = KERNELS.find((k) => k.id === id).params;
      for (const [key, s] of Object.entries(sl[tag])) s.show(params.includes(key));
    }
  }
  const heatSeg = segmented({ label: 'Heatmap of', value: S.heat, options: Object.entries(NAMES).map(([v, l]) => ({ value: v, label: l })), onchange: (v) => { S.heat = v; heat.update(); } });
  const resample = button('Resample', () => { S.seed++; for (const c of sampleCharts) c.update(); }, { ghost: true });

  // ------------------------------------------------------------------ charts
  const xs = linspace(-5, 5, 301);
  const kPlot = plotDiv('sm');
  const kfun = chart(kPlot, (t) => ({
    data: Object.keys(NAMES).map((key) => {
      const k = K[key]();
      const v = k.K([[0]], as2d(xs));
      const st = { color: t.c[SLOT[key]], width: 2, dash: key === 'sum' ? 'dash' : key === 'prod' ? 'dot' : 'solid' };
      return { x: xs, y: Array.from(v), type: 'scatter', mode: 'lines', line: st, name: `${NAMES[key]}`, hovertemplate: `${NAMES[key]}: %{y:.3f}<extra></extra>` };
    }),
    layout: baseLayout(t, { margin: { t: 26 }, xaxis: { title: { text: 'x (k evaluated at (0, x))' } }, yaxis: { title: { text: 'k(0, x)' } }, hovermode: 'x unified' }),
  }));

  const hx = linspace(0, 6, 60);
  const hPlot = plotDiv('sm');
  const heat = chart(hPlot, (t) => {
    const k = K[S.heat]();
    const M = k.K(as2d(hx));
    const z = hx.map((_, i) => Array.from(M.subarray(i * hx.length, (i + 1) * hx.length)));
    return {
      data: [{ type: 'heatmap', x: hx, y: hx, z, colorscale: seqScale(t), colorbar: { thickness: 8, outlinewidth: 0, tickfont: { family: t.mono, size: 9, color: t.muted } }, hovertemplate: 'k(%{y:.2f}, %{x:.2f}) = %{z:.3f}<extra></extra>' }],
      layout: baseLayout(t, { margin: { l: 40, r: 8, t: 8, b: 30 }, xaxis: { title: { text: 'x′' }, showgrid: false }, yaxis: { title: { text: 'x' }, autorange: 'reversed', showgrid: false }, showlegend: false }),
    };
  });

  const sx = linspace(0, 10, 200);
  const jitterInfo = h('p', { class: 'mwf-note' });
  const jit = {};
  const sampleCharts = [];
  const samplePlots = Object.keys(NAMES).map((key) => {
    const div = plotDiv('xs');
    sampleCharts.push(chart(div, (t) => {
      const k = K[key]();
      const M = k.K(as2d(sx));
      const m = sx.length;
      const { L, rank } = psdFactor(M, m);
      jit[key] = rank;
      updateJitter();
      const rng = makeRng(S.seed * 101 + SLOT[key]);
      const data = [];
      for (let s = 0; s < 4; s++) {
        const z = Array.from({ length: m }, () => rng.normal());
        const f = new Array(m);
        for (let i = 0; i < m; i++) { let acc = 0; for (let j = 0; j <= i; j++) acc += L[i * m + j] * z[j]; f[i] = acc; }
        data.push({ x: sx, y: f, type: 'scatter', mode: 'lines', line: { color: alpha(t.c[SLOT[key]], [1, 0.75, 0.55, 0.4][s]), width: s ? 1 : 1.6 }, showlegend: false, hoverinfo: 'skip' });
      }
      return {
        data,
        layout: baseLayout(t, { margin: { l: 36, r: 8, t: 22, b: 26 }, showlegend: false,
          title: { text: `prior samples · ${NAMES[key]}`, font: { size: 11, color: t.muted, family: t.sans }, x: 0.01, xanchor: 'left', y: 0.98 } }),
      };
    }));
    return div;
  });
  function updateJitter() {
    jitterInfo.textContent = 'Numerical rank of each 200-point prior covariance: ' +
      Object.keys(NAMES).filter((k) => jit[k] != null).map((k) => `${NAMES[k]} ${jit[k]}`).join(', ') +
      '. Smooth kernels are numerically low-rank; the sampler drops dependent directions (pivots below 1e−9 of the mean variance) instead of adding diagonal jitter, which would add white noise and make smooth samples look rough.';
  }
  function redraw() { kfun.update(); heat.update(); for (const c of sampleCharts) c.update(); }

  // ------------------------------------------------------------------ explanations
  const rows = [...KERNELS.map((k) => [k.label, KERNEL_INFO[k.id].formula, KERNEL_INFO[k.id].smooth, KERNEL_INFO[k.id].extrap]),
    ['Sum k₁ + k₂', KERNEL_INFO.sum.formula, KERNEL_INFO.sum.smooth, KERNEL_INFO.sum.extrap],
    ['Product k₁ × k₂', KERNEL_INFO.product.formula, KERNEL_INFO.product.smooth, KERNEL_INFO.product.extrap]];
  const table = simpleTable(['Kernel', 'Unit-variance form', 'Smoothness', 'Extrapolation'], rows, { left: [1, 2, 3], cls: 'wrap' });

  el.append(
    card(null,
      controls(field('Kernel k₁', sel1), field('Kernel k₂', sel2), resample),
      controls(...Object.values(sl['1']).map((s) => s.el), ...Object.values(sl['2']).map((s) => s.el)),
      h('p', { class: 'mwf-note' }, synthBadge('no data · GP priors only')),
      note('r = |x − x′|. Stationary kernels have unit variance here (an amplitude would multiply in). Sums and products of valid kernels are valid kernels: the sum adds independent processes, the product modulates one by the other.')),
    grid('mwf-g2',
      card(['Covariance as a function of distance', 'k(0, x)'], kPlot, note('Linear kernel: k(0, x) = σ₀² is flat; it is non-stationary, so k(x, x′) depends on where you are, not only on x − x′.')),
      card(['Covariance matrix', 'K(xᵢ, xⱼ) on [0, 6]'], h('div', { class: 'mwf-controls' }, heatSeg.el), hPlot)),
    card(['Prior samples', 'four draws from each GP prior, x ∈ [0, 10]'], h('div', { class: 'mwf-grid mwf-g4' }, ...samplePlots), jitterInfo),
    card(['What each kernel assumes', 'smoothness and extrapolation'], table));
  showSliders();
  return {};
}
