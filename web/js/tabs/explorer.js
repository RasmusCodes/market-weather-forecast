// 02 Forecast explorer: a GP with time as input, fitted live to an open series (series.json), with sliders, an
// L-BFGS hyperparameter optimiser (analytic gradients, log space, bounds) and the LML decomposition.
import { h, card, controls, field, selectEl, slider, segmented, checkbox, button, note, num, g4, sci, grid, plotDiv, rafThrottle, sleep, clear } from '../ui.js';
import { chart, baseLayout, alpha, vband } from '../plots.js';
import { GaussianProcess, Sum, LOG2PI } from '../gp.js';
import { KERNELS, KERNEL_INFO, scaledKernel, readScaled } from '../kernelui.js';
import { makeRng, Z } from '../stats.js';

const YEAR_MS = 365.25 * 864e5;
const ORDER = ['UST10Y', 'UST2Y', 'BRENT', 'HH', 'EQ_VOL'];
const DEF = () => ({ amp: 1, ls: 0.25, alpha: 1, pls: 1, period: 1, sigma0: 1 });

export async function mount(el, ctx) {
  const series = await ctx.getJSON('series.json');
  const keys = ORDER.filter((k) => series[k]);
  const S = { series: keys[0], years: 2, maxPts: 250, kA: 'matern12', kB: 'none', pA: DEF(), pB: { ...DEF(), amp: 0.5, ls: 3 }, noise: 0.1, horizon: 63, bands: 'both', samples: true, seed: 11 };
  let data = null, res = null, optimising = false, ver = 0; // ver: bumped on data/kernel changes (aborts a running optimiser)

  // ------------------------------------------------------------------ data
  function prep() {
    ver++;
    const s = series[S.series];
    const n = s.dates.length;
    const tEnd = Date.parse(s.dates[n - 1]);
    const tStart = tEnd - S.years * YEAR_MS;
    let i0 = n - 1;
    while (i0 > 0 && Date.parse(s.dates[i0 - 1]) >= tStart) i0--;
    const cnt = n - i0, stride = Math.max(1, Math.ceil(cnt / S.maxPts));
    const idx = [];
    for (let i = n - 1; i >= i0; i -= stride) if (s.values[i] != null && Number.isFinite(s.values[i])) idx.push(i);
    idx.reverse();
    data = {
      s, tEnd, stride, nAll: cnt,
      x: idx.map((i) => (Date.parse(s.dates[i]) - tEnd) / YEAR_MS),
      y: idx.map((i) => s.values[i]),
      dates: idx.map((i) => s.dates[i]),
    };
  }
  const toDate = (x) => new Date(data.tEnd + x * YEAR_MS).toISOString().slice(0, 16).replace('T', ' ');

  function buildKernel() {
    const k1 = scaledKernel(S.kA, S.pA);
    return S.kB === 'none' ? k1 : new Sum(k1, scaledKernel(S.kB, S.pB));
  }
  function makeGP() {
    const gp = new GaussianProcess(buildKernel(), { noiseVariance: S.noise * S.noise, noiseBounds: [1e-6, 10], normalizeY: true });
    gp.setData(data.x, data.y);
    return gp;
  }

  function compute() {
    const t0 = performance.now();
    const gp = makeGP();
    try { gp.finalize(); } catch (e) { return { error: e.message }; }
    const n = gp.n;
    let yTa = 0; for (let i = 0; i < n; i++) yTa += gp.yNorm[i] * gp.alpha[i];
    let ld = 0; for (let i = 0; i < n; i++) ld += Math.log(gp.L[i * n + i]);
    const parts = { data_fit: -0.5 * yTa, complexity: -ld, constant: -0.5 * n * LOG2PI };
    const m = 220, x0 = data.x[0], xh = Math.max(S.horizon, 1) / 252;
    const gx = Array.from({ length: m }, (_, i) => x0 + (xh - x0) * i / (m - 1));
    const pf = gp.predictFull(gx);
    let samples = [];
    if (S.samples) { try { samples = gp.sampleY(gx, 3, makeRng(S.seed).normal); } catch (e) { samples = []; } }
    const cond = gp.condition();
    return { gp, parts, gx, pf, samples, cond, ms: performance.now() - t0 };
  }

  // ------------------------------------------------------------------ controls
  const seriesSel = selectEl({ label: 'Series', value: S.series, options: keys.map((k) => ({ value: k, label: `${k} · ${series[k].label}` })), onchange: (v) => { S.series = v; prep(); update(); } });
  const win = segmented({ label: 'Window', value: String(S.years), options: [1, 2, 5, 10].map((y) => ({ value: String(y), label: `${y}y` })), onchange: (v) => { S.years = Number(v); prep(); update(); } });
  const ptsSel = selectEl({ label: 'Max points', value: String(S.maxPts), options: [100, 200, 250, 300, 400].map((v) => ({ value: String(v), label: `≤ ${v} pts` })), onchange: (v) => { S.maxPts = Number(v); prep(); update(); } });
  const kOpts = KERNELS.map((k) => ({ value: k.id, label: k.label }));
  const kASel = selectEl({ label: 'Kernel k₁', value: S.kA, options: kOpts, onchange: (v) => { S.kA = v; ver++; showSliders(); update(); } });
  const kBSel = selectEl({ label: 'plus k₂', value: S.kB, options: [{ value: 'none', label: 'none (single kernel)' }, ...kOpts], onchange: (v) => { S.kB = v; ver++; showSliders(); update(); } });
  const p3 = (v) => (Math.abs(v) >= 1e4 ? sci(v, 1) : String(Number(v.toPrecision(3))));
  const yrs = (v) => `${p3(v)} y (${p3(v * 365.25)} d)`;
  const mk = (p, key, label, min, max, fmt = p3) => slider({ label, min, max, log: true, value: p[key], fmt, oninput: (v) => { p[key] = v; update(); } });
  const sl = {};
  for (const [tag, p] of [['A', S.pA], ['B', S.pB]]) {
    const k = tag === 'A' ? 'k₁' : 'k₂';
    sl[tag] = {
      amp: mk(p, 'amp', `${k} amplitude σ_f`, 0.01, 31.6),
      ls: mk(p, 'ls', `${k} length scale ℓ`, 0.001, 1000, yrs),
      alpha: mk(p, 'alpha', `${k} RQ α`, 0.01, 1000),
      pls: mk(p, 'pls', `${k} periodic ℓ (unitless)`, 0.01, 100),
      period: mk(p, 'period', `${k} period p (years)`, 0.01, 100),
      sigma0: mk(p, 'sigma0', `${k} offset σ₀`, 0.001, 1000),
    };
  }
  const noiseSl = slider({ label: 'noise sd σ_n', min: 0.001, max: 3.16, log: true, value: S.noise, fmt: p3, oninput: (v) => { S.noise = v; update(); } });
  const horSl = slider({ label: 'horizon (trading days)', min: 0, max: 252, step: 1, value: S.horizon, fmt: (v) => `${v} d`, oninput: (v) => { S.horizon = v; update(); } });
  function showSliders() {
    for (const [tag, id] of [['A', S.kA], ['B', S.kB]]) {
      const params = id === 'none' ? [] : KERNELS.find((k) => k.id === id).params;
      for (const [key, s] of Object.entries(sl[tag])) s.show(id !== 'none' && (key === 'amp' || params.includes(key)));
    }
    clear(kInfo).append(h('b', null, KERNEL_INFO[S.kA].formula), ' · ', KERNEL_INFO[S.kA].extrap,
      S.kB !== 'none' ? h('span', null, ' + ', h('b', null, KERNEL_INFO[S.kB].formula)) : null);
  }
  function syncSliders() {
    for (const [tag, p] of [['A', S.pA], ['B', S.pB]]) for (const [key, s] of Object.entries(sl[tag])) s.set(p[key]);
    noiseSl.set(S.noise);
  }
  const bandSeg = segmented({ label: 'Bands', value: S.bands, options: [{ value: 'both', label: 'f + y' }, { value: 'f', label: 'f (latent)' }, { value: 'y', label: 'y (observed)' }], onchange: (v) => { S.bands = v; update(); } });
  const sampCb = checkbox({ label: '3 posterior samples', checked: S.samples, onchange: (v) => { S.samples = v; update(); } });
  const resample = button('Resample', () => { S.seed++; update(); }, { ghost: true });
  const optBtn = button('Optimise hyperparameters', () => optimise(), { title: 'Maximise the log marginal likelihood with analytic gradients (projected L-BFGS in log space, within bounds)' });
  const resetBtn = button('Reset', () => { Object.assign(S.pA, DEF()); Object.assign(S.pB, { ...DEF(), amp: 0.5, ls: 3 }); S.noise = 0.1; syncSliders(); update(); }, { ghost: true });
  const kInfo = h('p', { class: 'mwf-note' });
  const iterLine = h('div', { class: 'mwf-iter', 'aria-live': 'polite' });
  const logBox = h('div', { class: 'mwf-log' });

  // ------------------------------------------------------------------ chart
  const plot = plotDiv('lg');
  const ch = chart(plot, (t) => {
    if (!res || res.error) return null;
    const c = t.c[0];
    const X = res.gx.map(toDate);
    const { mean, stdF, stdY } = res.pf;
    const bnd = (sd, z) => [mean.map((m, i) => m - z * sd[i]), mean.map((m, i) => m + z * sd[i])];
    const traces = [];
    const fillBands = (sd, tag, a90, a50) => {
      const [l9, u9] = bnd(sd, Z[90]), [l5, u5] = bnd(sd, Z[50]);
      traces.push(...band(X, l9, u9, alpha(c, a90), `90% band, ${tag}`), ...band(X, l5, u5, alpha(c, a50), `50% band, ${tag}`));
    };
    if (S.bands === 'f' || S.bands === 'both') fillBands(stdF, 'f', 0.16, 0.3);
    if (S.bands === 'y') fillBands(stdY, 'y', 0.12, 0.24);
    if (S.bands === 'both') {
      for (const [z, nm, dash] of [[Z[90], '90% band, y', 'dot'], [Z[50], '50% band, y', 'dash']]) {
        const [lo, hi] = bnd(stdY, z);
        traces.push({ x: X, y: hi, type: 'scatter', mode: 'lines', line: { color: alpha(c, 0.75), width: 1, dash }, name: nm, legendgroup: nm, hoverinfo: 'skip' },
          { x: X, y: lo, type: 'scatter', mode: 'lines', line: { color: alpha(c, 0.75), width: 1, dash }, showlegend: false, legendgroup: nm, hoverinfo: 'skip' });
      }
    }
    res.samples.forEach((f, i) => traces.push({ x: X, y: Array.from(f), type: 'scatter', mode: 'lines', line: { color: alpha(t.c[6], 0.8), width: 1 }, name: 'samples of f', legendgroup: 'samples', showlegend: i === 0, hoverinfo: 'skip' }));
    traces.push({ x: X, y: Array.from(mean), type: 'scatter', mode: 'lines', line: { color: c, width: 2 }, name: 'mean', hovertemplate: '%{y:.4g}<extra>mean</extra>' });
    traces.push({ x: data.dates, y: data.y, type: 'scatter', mode: 'markers', marker: { color: t.ink2, size: 4, opacity: 0.75 }, name: 'observed', hovertemplate: '%{y:.4g}<extra>observed</extra>' });
    const last = data.dates[data.dates.length - 1];
    return {
      data: traces,
      layout: baseLayout(t, {
        margin: { l: 52, r: 12, t: 30, b: 34 },
        xaxis: { type: 'date' }, yaxis: { title: { text: data.s.units } },
        hovermode: 'x unified',
        shapes: [vband(last, toDate(Math.max(S.horizon, 1) / 252), t.surface2, 1), { type: 'line', yref: 'paper', y0: 0, y1: 1, x0: last, x1: last, line: { color: t.muted, width: 1, dash: 'dot' } }],
        annotations: [{ x: last, y: 1, yref: 'paper', xanchor: 'left', yanchor: 'top', text: ' forecast →', showarrow: false, font: { size: 10, color: t.muted, family: t.mono } }],
      }),
    };
  });

  // ------------------------------------------------------------------ side panel
  const side = h('div');
  function renderSide() {
    clear(side);
    if (!res || res.error) { side.append(h('p', { class: 'mwf-error' }, `GP failed: ${res && res.error}`)); return; }
    const gp = res.gp, p = res.parts, sd = gp.yStd;
    const lml = p.data_fit + p.complexity + p.constant;
    const rows = [];
    const leafType = {};
    const walk = (k, pre) => { if (k.k1) { walk(k.k1, pre + 'k1.'); walk(k.k2, pre + 'k2.'); } else k.thetaNames.forEach((nm) => { leafType[pre + nm] = k.constructor.TYPE; }); };
    walk(gp.kernel, '');
    const u = data.s.units;
    gp.phiNames.forEach((nm, i) => {
      const v = Math.exp(gp.phi[i]);
      let unit = '';
      if (/constant_value$/.test(nm)) unit = `σ_f ${g4(Math.sqrt(v) * sd)}`;
      else if (/periodicity$/.test(nm)) unit = `${g4(v * 365.25)} d`;
      else if (/length_scale$/.test(nm)) unit = leafType[nm] === 'ExpSineSquared' ? 'unitless' : `${g4(v * 365.25)} d`;
      else if (nm === 'noise_variance') unit = `σ_n ${g4(Math.sqrt(v) * sd)}`;
      rows.push(h('dt', { title: unit ? `${unit} (${u})` : nm }, nm), h('dd', null, g4(v), unit ? h('span', { class: 'mwf-unit' }, ` · ${unit}`) : null));
    });
    side.append(
      h('dl', { class: 'mwf-dl' },
        h('dt', null, 'log marginal likelihood'), h('dd', null, h('b', null, num(lml, 3))),
        h('dt', null, '  = data fit −½ yᵀα'), h('dd', null, num(p.data_fit, 3)),
        h('dt', null, '  + complexity −½ log|K|'), h('dd', null, num(p.complexity, 3)),
        h('dt', null, '  + constant −n/2 log 2π'), h('dd', null, num(p.constant, 3)),
        h('dt', null, 'LML in data units (− n log sd y)'), h('dd', null, num(lml - gp.n * Math.log(sd), 3)),
        h('div', { class: 'sep' }),
        ...rows,
        h('div', { class: 'sep' }),
        h('dt', null, 'n points (stride)'), h('dd', null, `${gp.n} (${data.stride})`),
        h('dt', null, 'y mean / sd'), h('dd', null, `${g4(gp.yMean)} / ${g4(sd)}`),
        h('dt', null, 'jitter used'), h('dd', null, gp.jitterUsed ? sci(gp.jitterUsed, 1) : '1e−10 (base only)'),
        h('dt', null, 'cond(K + σ²I) ≈'), h('dd', null, sci(res.cond.cond, 2)),
        h('dt', null, 'fit + predict + samples'), h('dd', null, `${num(res.ms, 0)} ms`)),
      note('Kernel: ', h('code', null, gp.kernel.describe())),
    );
  }

  // ------------------------------------------------------------------ optimiser
  function applyPhi(gp, phi) {
    const nk = gp.kernel.nDims;
    const d = gp.kernel.cloneWithTheta(phi.slice(0, nk)).toDict();
    if (d.type === 'Sum') { Object.assign(S.pA, readScaled(d.k1)); Object.assign(S.pB, readScaled(d.k2)); }
    else Object.assign(S.pA, readScaled(d));
    S.noise = Math.sqrt(Math.exp(phi[nk]));
  }
  function renderLog(rows, msg) {
    clear(logBox).append(h('table', { class: 'mwf-table' },
      h('thead', null, h('tr', null, ['iter', 'LML', '|∇ₚ|∞', 'evals'].map((x) => h('th', { scope: 'col' }, x)))),
      h('tbody', null, rows.map((r) => h('tr', null, h('th', { scope: 'row' }, String(r.iter)), h('td', null, num(r.lml, 4)), h('td', null, sci(r.pgNorm, 2)), h('td', null, String(r.nEval)))))));
    logBox.scrollTop = logBox.scrollHeight;
    iterLine.textContent = msg || '';
  }
  async function optimise() {
    if (optimising) return;
    optimising = true;
    optBtn.disabled = true;
    const gp = makeGP();
    const it = gp.optimizeSteps({ maxIter: 150 });
    const rows = [];
    let lastDraw = 0, st = null, aborted = false;
    const t0 = performance.now(), myVer = ver;
    try {
      for (;;) {
        if (ver !== myVer) { aborted = true; break; }
        const r = it.next();
        if (r.done) break;
        st = r.value;
        rows.push(st);
        applyPhi(gp, st.phi);
        renderLog(rows, `iteration ${st.iter}: LML ${num(st.lml, 4)} …`);
        if (performance.now() - lastDraw > 150 || st.done) { syncSliders(); update(); lastDraw = performance.now(); }
        await sleep(0);
      }
      if (aborted) renderLog(rows, 'stopped: the data or kernel changed while optimising; press the button again.');
      else if (st) renderLog(rows, `${st.message} after ${st.iter} iterations, ${st.nEval} evaluations, ${num(performance.now() - t0, 0)} ms. Max LML ${num(st.lml, 4)}.`);
    } catch (e) {
      iterLine.textContent = `optimiser failed: ${e.message}`;
    }
    syncSliders();
    update();
    optimising = false;
    optBtn.disabled = false;
  }

  const update = rafThrottle(() => { res = compute(); ch.update(); renderSide(); });

  el.append(
    card(null,
      controls(field('Series', seriesSel), h('div', { class: 'mwf-field' }, h('label', null, 'Window'), win.el), field('Points', ptsSel), field('Kernel k₁', kASel), field('plus k₂', kBSel)),
      controls(...Object.values(sl.A).map((s) => s.el), ...Object.values(sl.B).map((s) => s.el), noiseSl.el, horSl.el),
      controls(optBtn, resetBtn, h('div', { class: 'mwf-field' }, h('label', null, 'Bands'), bandSeg.el), sampCb.el, resample),
      kInfo),
    grid('mwf-gside',
      card(['GP posterior', 'time as input'], plot,
        note('Input x = time in years relative to the last observation; y is standardised before fitting (normalize_y), so σ_f and σ_n are in standard deviations of the window. Filled: latent f (where the function is); dotted/dashed: a new observation y (adds the noise). Shaded: extrapolation to the horizon. Daily series are thinned to the point cap by taking every k-th observation.')),
      h('div', { class: 'mwf-stack' },
        card(['Fit', 'log marginal likelihood'], side),
        card(['Optimiser', 'projected L-BFGS'], iterLine, logBox,
          note('Maximises the LML over [log θ, log σ²_n] with the analytic gradient ½ tr((ααᵀ − K⁻¹) ∂K/∂θ), inside the bounds σ²_f ∈ [1e−4, 1e3], ℓ ∈ [1e−3, 1e3] y, σ²_n ∈ [1e−6, 10]. Same engine as the parity-tested Python code.')))),
    note('The project’s forecasting GP (“gp”) uses HAR-style features as inputs, not time; “gp_time” is this time-input GP with a Matérn ½ kernel, which won 14 of 15 development tasks among time kernels because it reverts to the mean instead of extrapolating momentum.'));

  showSliders();
  prep();
  res = compute();
  renderSide();
  ch.update();
  setTimeout(() => optimise(), 50);
  return { onShow: () => ch.update() };
}

function band(x, lo, hi, color, name) {
  return [
    { x, y: hi, type: 'scatter', mode: 'lines', line: { width: 0, color }, hoverinfo: 'skip', showlegend: false, legendgroup: name },
    { x, y: lo, type: 'scatter', mode: 'lines', line: { width: 0, color }, fill: 'tonexty', fillcolor: color, name, hoverinfo: 'skip', legendgroup: name },
  ];
}
