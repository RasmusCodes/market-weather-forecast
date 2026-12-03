// 04 GP mechanics: one small fit opened up. K, its Cholesky factor L and the weights alpha; the posterior mean as a
// sum of kernels alpha_i k(x, x_i); variance reduction; the LML surface over (log l, log noise) with the optimiser path.
import { h, card, controls, field, selectEl, slider, button, note, grid, plotDiv, g4, num, sci, clear, rafThrottle } from '../ui.js';
import { chart, baseLayout, seqScale, divScale, alpha as alphaC } from '../plots.js';
import { GaussianProcess, ConstantKernel, Product, as2d } from '../gp.js';
import { KERNELS, KERNEL_INFO, unitKernel, scaledKernel, readScaled, UI_BOUNDS } from '../kernelui.js';
import { makeRng, Z } from '../stats.js';
import { RationalQuadratic } from '../gp.js';

const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
const YEAR_MS = 365.25 * 864e5;
const FAMS = ['rbf', 'matern12', 'matern32', 'matern52', 'rq'];

export async function mount(el, ctx) {
  const series = await ctx.getJSON('series.json');
  const S = { src: 'synthetic', n: 14, kernel: 'rbf', amp: 1, ls: 0.6, noise: 0.25, seed: 5 };
  let D = null, R = null, surf = null, path = [];

  // ------------------------------------------------------------------ data
  function prep() {
    if (S.src === 'synthetic') {
      const rng = makeRng(1000 + S.seed);
      const x = Array.from({ length: S.n }, () => 5 * rng.uniform()).sort((a, b) => a - b);
      const y = x.map((v) => Math.sin(1.6 * v) + 0.25 * v + 1 + 0.15 * rng.normal());
      D = { x, y, xlabel: 'x', units: 'y' };
    } else {
      const s = series[S.src];
      const step = S.src === 'EQ_VOL' ? 1 : 5;
      const idx = [];
      for (let i = s.dates.length - 1; i >= 0 && idx.length < S.n; i -= step) if (Number.isFinite(s.values[i])) idx.push(i);
      idx.reverse();
      const tEnd = Date.parse(s.dates[s.dates.length - 1]);
      D = { x: idx.map((i) => (Date.parse(s.dates[i]) - tEnd) / YEAR_MS), y: idx.map((i) => s.values[i]), xlabel: 'years before the last observation', units: s.units };
    }
    const r = D.x[D.x.length - 1] - D.x[0] || 1;
    D.range = r;
    D.grid = linspace(D.x[0] - 0.15 * r, D.x[D.x.length - 1] + 0.15 * r, 200);
    surf = null;
  }
  const params = () => ({ amp: S.amp, ls: S.ls, alpha: 1, pls: 1, period: 1, sigma0: 1 });

  function compute() {
    const gp = new GaussianProcess(scaledKernel(S.kernel, params()), { noiseVariance: S.noise * S.noise, normalizeY: true });
    gp.setData(D.x, D.y);
    gp.finalize();
    const ex = gp.explain(D.grid);
    const n = gp.n;
    const Ks = ex.K_star; // m x n (normalised units)
    const m = D.grid.length;
    const comps = [];
    for (let i = 0; i < n; i++) comps.push(D.grid.map((_, j) => gp.alpha[i] * Ks[j * n + i] * gp.yStd));
    const order = [...Array(n).keys()].sort((a, b) => Math.abs(gp.alpha[b]) - Math.abs(gp.alpha[a]));
    const prior = gp.kernel.diag(as2d(D.grid)).map((v) => Math.sqrt(v) * gp.yStd);
    R = { gp, ex, comps, order, prior, cond: gp.condition(), m };
  }

  // likelihood surface over (log10 l, log10 noise variance), amplitude (and RQ alpha) held fixed
  function surfaceGP() {
    const k = S.kernel === 'rq'
      ? new Product(new ConstantKernel(S.amp * S.amp, 'fixed'), new RationalQuadratic(S.ls, 1, UI_BOUNDS.ls, 'fixed'))
      : new Product(new ConstantKernel(S.amp * S.amp, 'fixed'), unitKernel(S.kernel, params()));
    const gp = new GaussianProcess(k, { noiseVariance: S.noise * S.noise, noiseBounds: [1e-6, 10], normalizeY: true });
    gp.setData(D.x, D.y);
    return gp;
  }
  function computeSurface() {
    const gp = surfaceGP();
    const lx = linspace(Math.log10(D.range / 150), Math.log10(D.range * 10), 40);
    const ly = linspace(-4, 1, 36);
    const z = ly.map((b) => lx.map((a) => {
      const v = gp.lml([a * Math.LN10, b * Math.LN10]);
      return Number.isFinite(v) ? v : null;
    }));
    const flat = z.flat().filter((v) => v != null);
    surf = { lx, ly, z, zmax: Math.max(...flat) };
  }
  function computePath() {
    const gp = surfaceGP();
    path = [];
    for (const st of gp.optimizeSteps({ maxIter: 100 })) path.push({ x: st.phi[0] / Math.LN10, y: st.phi[1] / Math.LN10, lml: st.lml, msg: st.message, iter: st.iter });
  }

  // ------------------------------------------------------------------ controls
  const srcSel = selectEl({ label: 'Data', value: S.src, options: [{ value: 'synthetic', label: 'synthetic: sin(1.6x) + 0.25x + noise' }, ...['UST10Y', 'UST2Y', 'BRENT', 'HH', 'EQ_VOL'].filter((k) => series[k]).map((k) => ({ value: k, label: `${k}: last n weekly values` }))], onchange: (v) => { S.src = v; prep(); full(); } });
  const kSel = selectEl({ label: 'Kernel', value: S.kernel, options: FAMS.map((id) => ({ value: id, label: KERNELS.find((k) => k.id === id).label })), onchange: (v) => { S.kernel = v; surf = null; full(); } });
  const nSl = slider({ label: 'n points', min: 4, max: 40, step: 1, value: S.n, fmt: (v) => String(v), oninput: (v) => { S.n = v; prep(); fullT(); } });
  const ampSl = slider({ label: 'amplitude σ_f (std units)', min: 0.05, max: 10, log: true, value: S.amp, fmt: g4, oninput: (v) => { S.amp = v; surf = null; fullT(); } });
  const lsSl = slider({ label: 'length scale ℓ', min: 0.005, max: 50, log: true, value: S.ls, fmt: g4, oninput: (v) => { S.ls = v; quickT(); } });
  const nzSl = slider({ label: 'noise sd σ_n (std units)', min: 0.01, max: 3, log: true, value: S.noise, fmt: g4, oninput: (v) => { S.noise = v; quickT(); } });
  const reseed = button('New sample', () => { S.seed++; prep(); full(); }, { ghost: true });
  const fitBtn = button('Fit (maximise LML)', () => {
    const gp = new GaussianProcess(scaledKernel(S.kernel, params()), { noiseVariance: S.noise * S.noise, normalizeY: true });
    gp.fit(D.x, D.y, { optimize: true });
    const d = readScaled(gp.kernel.toDict());
    S.amp = d.amp; S.ls = d.ls; S.noise = Math.sqrt(gp.noiseVariance);
    ampSl.set(S.amp); lsSl.set(S.ls); nzSl.set(S.noise);
    surf = null;
    full();
  }, { title: 'Optimise amplitude, length scale and noise jointly' });
  const readout = h('div');

  // ------------------------------------------------------------------ charts
  const meanPlot = plotDiv('');
  const meanCh = chart(meanPlot, (t) => {
    const { ex } = R;
    const lo = ex.mean.map((m, i) => m - Z[90] * ex.std_f[i]), hi = ex.mean.map((m, i) => m + Z[90] * ex.std_f[i]);
    return {
      data: [
        { x: D.grid, y: hi, type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
        { x: D.grid, y: lo, type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: alphaC(t.c[0], 0.18), name: '90% band of f', hoverinfo: 'skip' },
        { x: D.grid, y: Array.from(ex.mean), type: 'scatter', mode: 'lines', line: { color: t.c[0], width: 2 }, name: 'posterior mean' },
        { x: D.x, y: D.y, type: 'scatter', mode: 'markers', marker: { color: t.ink2, size: 6 }, name: 'data' },
      ],
      layout: baseLayout(t, { margin: { t: 24 }, xaxis: { title: { text: D.xlabel } }, yaxis: { title: { text: D.units } } }),
    };
  });

  const compPlot = plotDiv('');
  const compCh = chart(compPlot, (t) => {
    const top = R.order.slice(0, 5);
    const sum = D.grid.map((_, j) => R.comps.reduce((a, c) => a + c[j], 0));
    return {
      data: [
        ...R.order.slice(5).map((i, k) => ({ x: D.grid, y: R.comps[i], type: 'scatter', mode: 'lines', line: { color: alphaC(t.neutral, 0.35), width: 0.8 }, name: 'other components', legendgroup: 'o', showlegend: k === 0, hoverinfo: 'skip' })),
        ...top.map((i, k) => ({ x: D.grid, y: R.comps[i], type: 'scatter', mode: 'lines', line: { color: t.c[k + 1], width: 1.3 }, name: `α${sub(i + 1)} k(x, x${sub(i + 1)})`, hovertemplate: `α=${g4(R.gp.alpha[i])}: %{y:.3g}<extra></extra>` })),
        { x: D.grid, y: sum, type: 'scatter', mode: 'lines', line: { color: t.c[0], width: 2, dash: 'dash' }, name: 'sum = mean − ȳ' },
      ],
      layout: baseLayout(t, { margin: { t: 24 }, xaxis: { title: { text: D.xlabel } }, yaxis: { title: { text: 'contribution' } }, legend: { font: { size: 10 } } }),
    };
  });

  const heat = (getZ, scale, title, mid) => {
    const div = plotDiv('sm');
    const c = chart(div, (t) => {
      const z = getZ();
      return {
        data: [{ type: 'heatmap', z, colorscale: scale(t), zmid: mid, colorbar: { thickness: 7, outlinewidth: 0, tickfont: { family: t.mono, size: 9, color: t.muted } }, hovertemplate: `${title}[%{y},%{x}] = %{z:.4g}<extra></extra>`, xgap: 0, ygap: 0 }],
        layout: baseLayout(t, { margin: { l: 30, r: 6, t: 8, b: 24 }, xaxis: { showgrid: false, ticks: '' }, yaxis: { autorange: 'reversed', showgrid: false, ticks: '' }, showlegend: false }),
      };
    });
    return { div, c };
  };
  const toRows = (M, n, lowerOnly) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (lowerOnly && j > i ? null : M[i * n + j])));
  const hK = heat(() => toRows(R.gp.KyMat, R.gp.n, false), seqScale, 'K+σ²I', undefined);
  const hL = heat(() => toRows(R.gp.L, R.gp.n, true), divScale, 'L', 0);
  const aPlot = plotDiv('sm');
  const aCh = chart(aPlot, (t) => ({
    data: [{ type: 'bar', x: Array.from({ length: R.gp.n }, (_, i) => i), y: Array.from(R.gp.alpha), marker: { color: Array.from(R.gp.alpha).map((v) => (v >= 0 ? t.divPos : t.divNeg)) }, hovertemplate: 'α[%{x}] = %{y:.4g}<extra></extra>', showlegend: false }],
    layout: baseLayout(t, { margin: { l: 40, r: 6, t: 8, b: 30 }, xaxis: { title: { text: 'i' } }, yaxis: { title: { text: 'αᵢ' } }, showlegend: false, bargap: 0.2 }),
  }));

  const varPlot = plotDiv('sm');
  const varCh = chart(varPlot, (t) => ({
    data: [
      { x: D.grid, y: R.prior, type: 'scatter', mode: 'lines', line: { color: t.neutral, width: 1.5, dash: 'dash' }, name: 'prior sd √k(x,x)' },
      { x: D.grid, y: Array.from(R.ex.std_f), type: 'scatter', mode: 'lines', line: { color: t.c[0], width: 2 }, fill: 'tonexty', fillcolor: alphaC(t.c[0], 0.12), name: 'posterior sd of f' },
      { x: D.x, y: D.x.map(() => 0), type: 'scatter', mode: 'markers', marker: { symbol: 'line-ns-open', size: 10, color: t.ink2 }, name: 'data x', hoverinfo: 'skip' },
    ],
    layout: baseLayout(t, { margin: { t: 24 }, xaxis: { title: { text: D.xlabel } }, yaxis: { title: { text: `sd (${D.units})` }, rangemode: 'tozero' } }),
  }));

  const sPlot = plotDiv('');
  const sCh = chart(sPlot, (t) => {
    if (!surf) computeSurface();
    const floor = surf.zmax - 40;
    return {
      data: [
        { type: 'contour', x: surf.lx, y: surf.ly, z: surf.z.map((r) => r.map((v) => (v == null ? null : Math.max(v, floor)))), colorscale: seqScale(t), ncontours: 22, contours: { coloring: 'heatmap', showlines: true }, line: { width: 0.5, color: alphaC(t.surface, 0.5) },
          colorbar: { thickness: 7, outlinewidth: 0, tickfont: { family: t.mono, size: 9, color: t.muted }, title: { text: 'LML', font: { size: 10, color: t.muted } } },
          hovertemplate: 'log₁₀ℓ %{x:.2f}, log₁₀σ²ₙ %{y:.2f}<br>LML %{z:.2f}<extra></extra>', showlegend: false },
        { type: 'scatter', mode: 'lines+markers', x: path.map((p) => p.x), y: path.map((p) => p.y), line: { color: t.ink, width: 1.5 }, marker: { size: 5, color: t.ink }, name: 'optimiser path', hovertemplate: 'iter %{text}<extra></extra>', text: path.map((p) => String(p.iter)) },
        path.length ? { type: 'scatter', mode: 'markers', x: [path[0].x], y: [path[0].y], marker: { size: 10, color: t.surface, line: { color: t.ink, width: 2 }, symbol: 'circle' }, name: 'start (sliders)', hoverinfo: 'skip' } : null,
        path.length ? { type: 'scatter', mode: 'markers', x: [path[path.length - 1].x], y: [path[path.length - 1].y], marker: { size: 13, color: t.c[1], line: { color: t.ink, width: 1 }, symbol: 'star' }, name: 'maximum', hoverinfo: 'skip' } : null,
      ].filter(Boolean),
      layout: baseLayout(t, { margin: { t: 26, r: 10 }, xaxis: { title: { text: 'log₁₀ length scale ℓ' }, showgrid: false }, yaxis: { title: { text: 'log₁₀ noise variance σ²ₙ' }, showgrid: false } }),
    };
  }, { onFirstDraw: (div) => div.on && div.on('plotly_click', (ev) => {
    const p = ev && ev.points && ev.points[0];
    if (!p || p.x == null || p.y == null) return;
    S.ls = Math.pow(10, p.x); S.noise = Math.sqrt(Math.pow(10, p.y));
    lsSl.set(S.ls); nzSl.set(S.noise);
    quick();
  }) });

  function renderReadout() {
    const gp = R.gp, p = R.ex.lml_parts;
    const last = path[path.length - 1];
    clear(readout).append(h('dl', { class: 'mwf-dl' },
      h('dt', null, 'n'), h('dd', null, String(gp.n)),
      h('dt', null, 'LML'), h('dd', null, num(gp.lmlValue, 3)),
      h('dt', null, '  data fit −½ yᵀα'), h('dd', null, num(p.data_fit, 3)),
      h('dt', null, '  complexity −Σ log Lᵢᵢ'), h('dd', null, num(p.complexity, 3)),
      h('dt', null, '  constant −n/2 log 2π'), h('dd', null, num(p.constant, 3)),
      h('dt', null, 'cond(K + σ²I) ≈'), h('dd', null, sci(R.cond.cond, 2)),
      h('dt', null, 'jitter used'), h('dd', null, gp.jitterUsed ? sci(gp.jitterUsed, 1) : '1e−10 only'),
      h('dt', null, 'optimum on the surface'), h('dd', null, last ? `ℓ ${g4(10 ** last.x)}, σ²ₙ ${g4(10 ** last.y)}` : '–'),
      h('dt', null, 'LML at optimum'), h('dd', null, last ? num(last.lml, 3) : '–')));
  }

  function quick() { compute(); computePath(); meanCh.update(); compCh.update(); hK.c.update(); hL.c.update(); aCh.update(); varCh.update(); sCh.update(); renderReadout(); }
  function full() { compute(); if (!surf) computeSurface(); computePath(); meanCh.update(); compCh.update(); hK.c.update(); hL.c.update(); aCh.update(); varCh.update(); sCh.update(); renderReadout(); }
  const quickT = rafThrottle(quick), fullT = rafThrottle(full);

  el.append(
    card(null,
      controls(field('Data', srcSel), field('Kernel', kSel), nSl.el, ampSl.el, lsSl.el, nzSl.el),
      controls(fitBtn, reseed),
      note('A GP posterior mean is a weighted sum of kernels centred on the data, f̄(x) = Σᵢ αᵢ k(x, xᵢ) with α = (K + σ²I)⁻¹y solved through the Cholesky factor L, never an explicit inverse. Values are on the standardised scale (normalize_y) except where marked.')),
    grid('mwf-g2',
      card(['Posterior', 'mean and 90% band of f'], meanPlot),
      card(['The mean as a sum of kernels', 'αᵢ k(x, xᵢ) × sd(y), five largest |αᵢ|'], compPlot)),
    grid('mwf-g3',
      card(['K + σ²I', 'training covariance'], hK.div),
      card(['L', 'lower Cholesky factor'], hL.div),
      card(['α = (K + σ²I)⁻¹ y', 'weights'], aPlot)),
    grid('mwf-gside',
      card(['Log marginal likelihood surface', 'σ_f fixed; click to restart the optimiser'], sPlot,
        note('Contours of log p(y | ℓ, σ²ₙ) with the amplitude held at its slider value (RQ: α = 1). The path is the projected L-BFGS iterates from the slider values. Ridges along the diagonal are the classic trade-off: a short ℓ with little noise explains the data as signal, a long ℓ with more noise as noise.')),
      h('div', { class: 'mwf-stack' },
        card(['Variance reduction', 'prior vs posterior sd'], varPlot, note('Uncertainty collapses near observed inputs and returns to the prior sd away from them; with noise it never reaches zero.')),
        card(['Readout', KERNEL_INFO[S.kernel] ? 'this fit' : ''], readout))));

  prep();
  full();
  return {};
}

function sub(n) { return String(n).split('').map((d) => '₀₁₂₃₄₅₆₇₈₉'[Number(d)]).join(''); }
