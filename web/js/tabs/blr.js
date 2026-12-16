// 05 Bayesian regression: a line learned one point at a time. Posterior over (w0, w1), predictive band and posterior
// lines, and the predictive at x*: Normal when the noise variance is known, Student-t when it is unknown (NIG prior).
import { h, card, controls, slider, segmented, button, checkbox, note, grid, plotDiv, num, g4, clear, synthBadge } from '../ui.js';
import { chart, baseLayout, seqScale, alpha } from '../plots.js';
import { makeRng, normPdf, tPdf, tQuantile, Z } from '../stats.js';

const W_TRUE = [-0.3, 0.5];
const NMAX = 60;
const A0 = 2, B0 = 0.05; // inverse-gamma prior for the noise variance (prior mean b0/(a0-1) = 0.05)

function inv2(M) { const d = M[0] * M[3] - M[1] * M[2]; return [M[3] / d, -M[1] / d, -M[2] / d, M[0] / d]; }
const quad = (M, a, b) => a * a * M[0] + a * b * (M[1] + M[2]) + b * b * M[3];

function gammaSample(shape, rng) { // Marsaglia-Tsang, rate 1
  if (shape < 1) return gammaSample(shape + 1, rng) * Math.pow(rng.uniform(), 1 / shape);
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x, v;
    do { x = rng.normal(); v = 1 + c * x; } while (v <= 0);
    v = v * v * v;
    const u = rng.uniform();
    if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

export async function mount(el) {
  const S = { n: 3, sigma: 0.2, priorSd: 1, mode: 'unknown', xstar: 1.5, seed: 4, zoom: false, log: false };
  let pts = [], post = null, timer = null;

  function gen() {
    const r = makeRng(500 + S.seed);
    pts = Array.from({ length: NMAX }, () => { const x = 2 * r.uniform() - 1; return { x, y: W_TRUE[0] + W_TRUE[1] * x + S.sigma * r.normal() }; });
  }

  function compute() {
    const P = pts.slice(0, S.n);
    let s00 = 0, s01 = 0, s11 = 0, t0 = 0, t1 = 0, yy = 0;
    for (const p of P) { s00 += 1; s01 += p.x; s11 += p.x * p.x; t0 += p.y; t1 += p.x * p.y; yy += p.y * p.y; }
    // known noise variance: w ~ N(0, priorSd^2 I)
    const s2 = S.sigma * S.sigma, lam = 1 / (S.priorSd * S.priorSd);
    const Sk = inv2([lam + s00 / s2, s01 / s2, s01 / s2, lam + s11 / s2]);
    const mk = [(Sk[0] * t0 + Sk[1] * t1) / s2, (Sk[2] * t0 + Sk[3] * t1) / s2];
    // unknown noise variance: w | s2 ~ N(0, s2 V0), s2 ~ IG(a0, b0), V0 scaled so the prior sd of w is about priorSd
    const v0 = (S.priorSd * S.priorSd) / (B0 / (A0 - 1));
    const Vinv = [1 / v0 + s00, s01, s01, 1 / v0 + s11];
    const Vn = inv2(Vinv);
    const mn = [Vn[0] * t0 + Vn[1] * t1, Vn[2] * t0 + Vn[3] * t1];
    const an = A0 + S.n / 2;
    const bn = B0 + 0.5 * (yy - quad(Vinv, mn[0], mn[1]));
    const scale2 = bn / an;
    post = { P, Sk, mk, Vn, mn, an, bn, nu: 2 * an, scale2, Sig: Vn.map((v) => v * scale2) };
  }

  const cur = () => (S.mode === 'known'
    ? { m: post.mk, C: post.Sk, pred: (x) => ({ mu: post.mk[0] + post.mk[1] * x, sd: Math.sqrt(S.sigma ** 2 + quad(post.Sk, 1, x)), nu: Infinity }) }
    : { m: post.mn, C: post.Sig, pred: (x) => ({ mu: post.mn[0] + post.mn[1] * x, sd: Math.sqrt(post.scale2 * (1 + quad(post.Vn, 1, x))), nu: post.nu }) });

  // ------------------------------------------------------------------ controls
  const nSl = slider({ label: 'observations n', min: 0, max: NMAX, step: 1, value: S.n, fmt: (v) => String(v), oninput: (v) => { stop(); S.n = v; redraw(); } });
  const setN = (v) => { S.n = Math.max(0, Math.min(NMAX, v)); nSl.set(S.n); redraw(); };
  const add1 = button('Add point', () => { stop(); setN(S.n + 1); });
  const add5 = button('Add 5', () => { stop(); setN(S.n + 5); }, { ghost: true });
  const play = button('Play', () => (timer ? stop() : start()), { ghost: true });
  const reset = button('Reset', () => { stop(); setN(0); }, { ghost: true });
  const newData = button('New data', () => { S.seed++; gen(); redraw(); }, { ghost: true });
  function start() { if (S.n >= NMAX) setN(0); play.textContent = 'Pause'; timer = setInterval(() => { if (!el.isConnected || S.n >= NMAX) { stop(); return; } setN(S.n + 1); }, 380); }
  function stop() { if (timer) clearInterval(timer); timer = null; play.textContent = 'Play'; }
  const modeSeg = segmented({ label: 'Noise variance', value: S.mode, options: [{ value: 'known', label: 'σ² known' }, { value: 'unknown', label: 'σ² unknown (NIG)' }], onchange: (v) => { S.mode = v; redraw(); } });
  const prSl = slider({ label: 'prior sd of w', min: 0.1, max: 5, log: true, value: S.priorSd, fmt: g4, oninput: (v) => { S.priorSd = v; redraw(); } });
  const sgSl = slider({ label: 'true noise sd σ', min: 0.05, max: 1, log: true, value: S.sigma, fmt: g4, oninput: (v) => { S.sigma = v; gen(); redraw(); } });
  const xsSl = slider({ label: 'x* for the predictive', min: -2, max: 2, step: 0.05, value: S.xstar, fmt: (v) => num(v, 2), oninput: (v) => { S.xstar = v; redraw(); } });
  const zoomCb = checkbox({ label: 'zoom to posterior', checked: S.zoom, onchange: (v) => { S.zoom = v; cCh.update(); } });
  const logCb = checkbox({ label: 'log density', checked: S.log, onchange: (v) => { S.log = v; pCh.update(); } });
  const readout = h('div');

  // ------------------------------------------------------------------ charts
  const cPlot = plotDiv('');
  const cCh = chart(cPlot, (t) => {
    const { m, C } = cur();
    const nu = S.mode === 'known' ? Infinity : post.nu;
    let r0 = [-2, 2], r1 = [-2, 2];
    if (S.zoom) {
      const w = 4.5 * Math.sqrt(Math.max(C[0], C[3]));
      r0 = [m[0] - w, m[0] + w]; r1 = [m[1] - w, m[1] + w];
    }
    const N = 101;
    const g0 = Array.from({ length: N }, (_, i) => r0[0] + (r0[1] - r0[0]) * i / (N - 1));
    const g1 = Array.from({ length: N }, (_, i) => r1[0] + (r1[1] - r1[0]) * i / (N - 1));
    const Ci = inv2(C);
    const dens = (a, b, mm, Cinv, v) => { const q = quad(Cinv, a - mm[0], b - mm[1]); return Number.isFinite(v) ? Math.pow(1 + q / v, -(v + 2) / 2) : Math.exp(-0.5 * q); };
    const z = g1.map((b) => g0.map((a) => dens(a, b, m, Ci, nu)));
    // prior (n = 0) for reference
    const pC = [S.priorSd ** 2, 0, 0, S.priorSd ** 2];
    if (S.mode !== 'known') { const v0 = (S.priorSd ** 2) / (B0 / (A0 - 1)); pC[0] = v0 * B0 / A0; pC[3] = v0 * B0 / A0; } // t_{2a0}(0, (b0/a0) V0)
    const pCi = inv2(pC);
    const zp = g1.map((b) => g0.map((a) => dens(a, b, [0, 0], pCi, S.mode === 'known' ? Infinity : 2 * A0)));
    return {
      data: [
        { type: 'contour', x: g0, y: g1, z, zmin: 0, zmax: 1, colorscale: [[0, t.surface], [0.05, t.surface], ...seqScale(t).slice(1).map(([p, c]) => [0.05 + 0.95 * p, c])], showscale: false, contours: { start: 0.05, end: 0.95, size: 0.15, coloring: 'fill' }, line: { width: 0.6, color: alpha(t.surface, 0.6) }, hovertemplate: 'w0 %{x:.3f}, w1 %{y:.3f}<br>relative density %{z:.2f}<extra></extra>', name: 'posterior', showlegend: false },
        { type: 'contour', x: g0, y: g1, z: zp, showscale: false, contours: { start: 0.05, end: 0.95, size: 0.3, coloring: 'none' }, line: { width: 1, color: t.muted, dash: 'dot' }, hoverinfo: 'skip', name: 'prior', showlegend: true },
        { type: 'scatter', mode: 'markers', x: [W_TRUE[0]], y: [W_TRUE[1]], marker: { symbol: 'star', size: 13, color: t.c[1], line: { color: t.ink, width: 1 } }, name: 'true w' },
        { type: 'scatter', mode: 'markers', x: [m[0]], y: [m[1]], marker: { symbol: 'cross-thin-open', size: 12, color: t.ink, line: { width: 2, color: t.ink } }, name: 'posterior mean' },
      ],
      layout: baseLayout(t, { margin: { t: 26, r: 10 }, xaxis: { title: { text: 'intercept w₀' }, range: r0, showgrid: false }, yaxis: { title: { text: 'slope w₁' }, range: r1, showgrid: false } }),
    };
  });

  const dPlot = plotDiv('');
  const dCh = chart(dPlot, (t) => {
    const { pred } = cur();
    const xs = Array.from({ length: 121 }, (_, i) => -2 + 4 * i / 120);
    const pr = xs.map(pred);
    const q = (p) => (Number.isFinite(p.nu) ? tQuantile(0.95, p.nu) : Z[90]);
    const q95 = q(pr[0]);
    // posterior lines
    const rng = makeRng(77 + S.n);
    const lines = [];
    for (let s = 0; s < 6; s++) {
      let w;
      if (S.mode === 'known') {
        const C = post.Sk, l00 = Math.sqrt(C[0]), l10 = C[2] / l00, l11 = Math.sqrt(Math.max(C[3] - l10 * l10, 0));
        const z0 = rng.normal(), z1 = rng.normal();
        w = [post.mk[0] + l00 * z0, post.mk[1] + l10 * z0 + l11 * z1];
      } else {
        const s2 = post.bn / gammaSample(post.an, rng);
        const C = post.Vn.map((v) => v * s2), l00 = Math.sqrt(C[0]), l10 = C[2] / l00, l11 = Math.sqrt(Math.max(C[3] - l10 * l10, 0));
        const z0 = rng.normal(), z1 = rng.normal();
        w = [post.mn[0] + l00 * z0, post.mn[1] + l10 * z0 + l11 * z1];
      }
      lines.push({ x: [-2, 2], y: [w[0] - 2 * w[1], w[0] + 2 * w[1]], type: 'scatter', mode: 'lines', line: { color: alpha(t.c[6], 0.55), width: 1 }, name: 'posterior lines', legendgroup: 'pl', showlegend: s === 0, hoverinfo: 'skip' });
    }
    return {
      data: [
        { x: xs, y: pr.map((p) => p.mu + q95 * p.sd), type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
        { x: xs, y: pr.map((p) => p.mu - q95 * p.sd), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: alpha(t.c[0], 0.16), name: '90% predictive', hoverinfo: 'skip' },
        ...lines,
        { x: [-2, 2], y: [W_TRUE[0] - 2 * W_TRUE[1], W_TRUE[0] + 2 * W_TRUE[1]], type: 'scatter', mode: 'lines', line: { color: t.muted, dash: 'dash', width: 1.2 }, name: 'true line' },
        { x: xs, y: pr.map((p) => p.mu), type: 'scatter', mode: 'lines', line: { color: t.c[0], width: 2 }, name: 'predictive mean' },
        { x: post.P.map((p) => p.x), y: post.P.map((p) => p.y), type: 'scatter', mode: 'markers', marker: { color: t.ink2, size: 6 }, name: `data (n = ${S.n})` },
      ],
      layout: baseLayout(t, {
        margin: { t: 26 }, xaxis: { title: { text: 'x (data on [−1, 1])' }, range: [-2, 2] }, yaxis: { title: { text: 'y' }, range: [-2.2, 1.8] },
        shapes: [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: S.xstar, x1: S.xstar, line: { color: t.muted, width: 1, dash: 'dot' } }],
      }),
    };
  });

  const pPlot = plotDiv('');
  const pCh = chart(pPlot, (t) => {
    const x = S.xstar;
    const tq = { mu: post.mn[0] + post.mn[1] * x, sd: Math.sqrt(post.scale2 * (1 + quad(post.Vn, 1, x))), nu: post.nu };
    const kq = { mu: post.mk[0] + post.mk[1] * x, sd: Math.sqrt(S.sigma ** 2 + quad(post.Sk, 1, x)) };
    const lo = Math.min(tq.mu - 6 * tq.sd, kq.mu - 6 * kq.sd), hi = Math.max(tq.mu + 6 * tq.sd, kq.mu + 6 * kq.sd);
    const ys = Array.from({ length: 301 }, (_, i) => lo + (hi - lo) * i / 300);
    const tp = ys.map((y) => tPdf((y - tq.mu) / tq.sd, tq.nu) / tq.sd);
    const np = ys.map((y) => normPdf((y - tq.mu) / tq.sd) / tq.sd);
    const kp = ys.map((y) => normPdf((y - kq.mu) / kq.sd) / kq.sd);
    const yTrue = W_TRUE[0] + W_TRUE[1] * x;
    return {
      data: [
        { x: ys, y: tp, type: 'scatter', mode: 'lines', line: { color: t.c[0], width: 2 }, name: `Student-t, ν = ${num(tq.nu, 0)} (σ² unknown)` },
        { x: ys, y: np, type: 'scatter', mode: 'lines', line: { color: t.c[1], width: 1.5, dash: 'dash' }, name: 'Normal, same scale (plug-in σ̂²)' },
        { x: ys, y: kp, type: 'scatter', mode: 'lines', line: { color: t.neutral, width: 1.5, dash: 'dot' }, name: 'Normal, σ² known' },
      ],
      layout: baseLayout(t, {
        margin: { t: 40 }, xaxis: { title: { text: `y at x* = ${num(x, 2)}` } },
        yaxis: { title: { text: 'predictive density' }, type: S.log ? 'log' : 'linear' },
        shapes: [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: yTrue, x1: yTrue, line: { color: t.muted, width: 1, dash: 'dot' } }],
        annotations: [{ x: yTrue, y: 1, yref: 'paper', text: 'true mean', showarrow: false, yanchor: 'bottom', font: { size: 10, color: t.muted } }],
      }),
    };
  });

  function renderReadout() {
    const { m, C } = cur();
    const sd0 = Math.sqrt(C[0]), sd1 = Math.sqrt(C[3]);
    clear(readout).append(h('dl', { class: 'mwf-dl' },
      h('dt', null, 'n'), h('dd', null, String(S.n)),
      h('dt', null, 'posterior mean w₀, w₁'), h('dd', null, `${num(m[0], 3)}, ${num(m[1], 3)}`),
      h('dt', null, 'posterior sd w₀, w₁'), h('dd', null, `${num(sd0, 3)}, ${num(sd1, 3)}`),
      h('dt', null, 'correlation'), h('dd', null, num(C[1] / (sd0 * sd1), 3)),
      h('dt', null, 'aₙ, bₙ (noise variance)'), h('dd', null, `${num(post.an, 1)}, ${g4(post.bn)}`),
      h('dt', null, 'E[σ² | data] = bₙ/(aₙ−1)'), h('dd', null, `${g4(post.bn / (post.an - 1))} (true ${g4(S.sigma ** 2)})`),
      h('dt', null, 'predictive dof ν = 2aₙ'), h('dd', null, num(post.nu, 0))));
  }

  function redraw() { compute(); cCh.update(); dCh.update(); pCh.update(); renderReadout(); }

  el.append(
    card(null,
      controls(nSl.el, add1, add5, play, reset, newData),
      controls(h('div', { class: 'mwf-field' }, h('label', null, 'Noise variance'), modeSeg.el), prSl.el, sgSl.el, xsSl.el, zoomCb.el, logCb.el),
      h('p', { class: 'mwf-note' }, synthBadge()),
      note(`Simulated data with a known answer: y = ${W_TRUE[0]} + ${W_TRUE[1]}·x + ε, ε ~ N(0, σ²). Known σ²: Gaussian prior w ~ N(0, s²I), Gaussian posterior and predictive. Unknown σ²: Normal-Inverse-Gamma prior (σ² ~ IG(${A0}, ${B0}), w | σ² ~ N(0, σ²V₀)); integrating σ² out gives a bivariate Student-t posterior for w and a Student-t predictive with 2aₙ = ${2 * A0} + n degrees of freedom: heavier tails while σ² is uncertain, converging to the Normal as n grows.`)),
    grid('mwf-g3',
      card(['Posterior over (w₀, w₁)', 'filled: posterior, dotted: prior'], cPlot),
      card(['Predictive band and posterior lines', '90% interval'], dPlot),
      card(['Predictive density at x*', 't vs Normal'], pPlot)),
    grid('mwf-g2',
      card(['Readout', 'current posterior'], readout),
      card(['Why it matters here', 'the project’s blr model'], note('The project’s blr forecaster is this conjugate model on HAR-style features (ridge prior, Student-t predictive). In the holdout it is the GP’s closest competitor: H1b found GP and blr indistinguishable on most tasks, so the GP’s non-linearity rarely pays for itself.'))));
  gen();
  redraw();
  return {};
}
