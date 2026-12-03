// 10 Options & market-implied: O1-O3 results, a Breeden-Litzenberger demo on a synthetic smile (closed-form density in
// log-moneyness, g < 0 flagged as butterfly arbitrage, checked against finite differences of Black-76 prices), and the
// real-data calibration of the S&P 500 risk-neutral density (derived statistics only).
import { h, card, controls, slider, note, grid, plotDiv, num, pct, spct, g4, pval, kpi, simpleTable, licBadge, verdict, clear } from '../ui.js';
import { chart, baseLayout, modelStyle, alpha, hline } from '../plots.js';
import { normCdf } from '../stats.js';

export async function mount(el, ctx) {
  const hyp = await ctx.getJSON('hypotheses.json');
  const O = hyp.O;
  const S = { atm: 0.2, skew: -0.25, curv: 0.6, days: 30 };
  let R = null;

  function compute() {
    const T = S.days / 365;
    const half = Math.min(1.5, Math.max(0.12, 5 * S.atm * Math.sqrt(T)));
    const N = 601;
    const k = Array.from({ length: N }, (_, i) => -half + 2 * half * i / (N - 1));
    const sigOf = (x) => S.atm + S.skew * x + S.curv * x * x;
    const sig = [], w = [], w1 = [], w2 = [], g = [], p = [], call = [], floored = [];
    for (const x of k) {
      let s = sigOf(x), s1 = S.skew + 2 * S.curv * x, s2 = 2 * S.curv;
      if (s < 0.01) { s = 0.01; s1 = 0; s2 = 0; floored.push(x); }
      const W = s * s * T, W1 = 2 * s * s1 * T, W2 = 2 * (s1 * s1 + s * s2) * T;
      const rw = Math.sqrt(W);
      const dm = -x / rw - rw / 2, dp = dm + rw;
      const G = (1 - x * W1 / (2 * W)) ** 2 - (W1 * W1 / 4) * (1 / W + 0.25) + W2 / 2;
      sig.push(s); w.push(W); w1.push(W1); w2.push(W2); g.push(G);
      p.push(G / Math.sqrt(2 * Math.PI * W) * Math.exp(-dm * dm / 2));
      call.push(normCdf(dp) - Math.exp(x) * normCdf(dm)); // Black-76, F = 1, undiscounted
    }
    // finite-difference check on a uniform strike grid: q(K) = d2C/dK2, density of k = K q(K)
    const K0 = Math.exp(-half), K1 = Math.exp(half), M = 801, dK = (K1 - K0) / (M - 1);
    const Cv = (K) => { const x = Math.log(K); let s = Math.max(sigOf(x), 0.01); const rw = s * Math.sqrt(T); const dm = -x / rw - rw / 2; return normCdf(dm + rw) - K * normCdf(dm); };
    const fk = [], fp = [];
    for (let j = 8; j < M - 1; j += 12) {
      const K = K0 + j * dK;
      const q = (Cv(K + dK) - 2 * Cv(K) + Cv(K - dK)) / (dK * dK);
      fk.push(Math.log(K)); fp.push(K * q);
    }
    // lognormal reference (flat smile at the ATM vol)
    const w0 = S.atm * S.atm * T;
    const pl = k.map((x) => { const dm = -x / Math.sqrt(w0) - Math.sqrt(w0) / 2; return Math.exp(-dm * dm / 2) / Math.sqrt(2 * Math.PI * w0); });
    // integrals (trapezoid)
    let mass = 0, mart = 0;
    for (let i = 1; i < N; i++) { const dk = k[i] - k[i - 1]; mass += 0.5 * dk * (p[i] + p[i - 1]); mart += 0.5 * dk * (Math.exp(k[i]) * p[i] + Math.exp(k[i - 1]) * p[i - 1]); }
    // g < 0 intervals
    const bad = [];
    let st = null;
    g.forEach((v, i) => { if (v < 0 && st == null) st = k[i]; if ((v >= 0 || i === N - 1) && st != null) { bad.push([st, k[i]]); st = null; } });
    R = { k, sig, w, g, p, call, fk, fp, pl, mass, mart, bad, T, floored: floored.length };
  }

  const atmSl = slider({ label: 'ATM vol σ₀', min: 0.05, max: 0.8, step: 0.005, value: S.atm, fmt: (v) => pct(v, 1), oninput: (v) => { S.atm = v; redraw(); } });
  const skSl = slider({ label: 'skew ∂σ/∂k', min: -1.5, max: 0.5, step: 0.01, value: S.skew, fmt: (v) => num(v, 2), oninput: (v) => { S.skew = v; redraw(); } });
  const cvSl = slider({ label: 'curvature ½∂²σ/∂k²', min: -1, max: 6, step: 0.05, value: S.curv, fmt: (v) => num(v, 2), oninput: (v) => { S.curv = v; redraw(); } });
  const tSl = slider({ label: 'maturity', min: 7, max: 365, step: 1, value: S.days, fmt: (v) => `${v} d`, oninput: (v) => { S.days = v; redraw(); } });
  const readout = h('div');

  const badShapes = (t) => R.bad.map(([a, b]) => ({ type: 'rect', yref: 'paper', y0: 0, y1: 1, x0: a, x1: b, fillcolor: alpha(t.crit, 0.14), line: { width: 0 }, layer: 'below' }));
  const xa = { title: { text: 'log-moneyness k = log(K/F)' } };
  const smilePlot = plotDiv('sm');
  const smileCh = chart(smilePlot, (t) => ({
    data: [{ x: R.k, y: R.sig.map((s) => s * 100), type: 'scatter', mode: 'lines', line: { color: t.c[0], width: 2 }, name: 'σ(k)', hovertemplate: 'k %{x:.3f}: %{y:.2f}%<extra></extra>', showlegend: false }],
    layout: baseLayout(t, { margin: { t: 10 }, xaxis: xa, yaxis: { title: { text: 'implied vol, %' } }, shapes: badShapes(t), showlegend: false }),
  }));
  const callPlot = plotDiv('sm');
  const callCh = chart(callPlot, (t) => ({
    data: [{ x: R.k, y: R.call, type: 'scatter', mode: 'lines', line: { color: t.c[1], width: 2 }, name: 'C/F', hovertemplate: 'k %{x:.3f}: C/F %{y:.5f}<extra></extra>', showlegend: false }],
    layout: baseLayout(t, { margin: { t: 10 }, xaxis: xa, yaxis: { title: { text: 'Black-76 call C / F' }, rangemode: 'tozero' }, shapes: badShapes(t), showlegend: false }),
  }));
  const denPlot = plotDiv('sm');
  const denCh = chart(denPlot, (t) => ({
    data: [
      { x: R.k, y: R.pl, type: 'scatter', mode: 'lines', line: { color: t.neutral, width: 1.2, dash: 'dot' }, name: 'lognormal (flat smile)' },
      { x: R.k, y: R.p, type: 'scatter', mode: 'lines', line: { color: t.c[0], width: 2 }, name: 'p(k), closed form', hovertemplate: 'k %{x:.3f}: %{y:.3f}<extra></extra>' },
      { x: R.fk, y: R.fp, type: 'scatter', mode: 'markers', marker: { size: 5, color: t.surface, line: { color: t.ink, width: 1.2 } }, name: 'K·∂²C/∂K² (finite differences)', hovertemplate: 'FD k %{x:.3f}: %{y:.3f}<extra></extra>' },
    ],
    layout: baseLayout(t, { margin: { t: 10 }, xaxis: xa, yaxis: { title: { text: 'risk-neutral density of k' } }, shapes: badShapes(t),
      legend: { orientation: 'v', x: 0.01, xanchor: 'left', y: 0.99, yanchor: 'top', bgcolor: alpha(t.surface, 0.75), font: { size: 10 } } }),
  }));
  const gPlot = plotDiv('sm');
  const gCh = chart(gPlot, (t) => ({
    data: [{ x: R.k, y: R.g, type: 'scatter', mode: 'lines', line: { color: t.c[2], width: 2 }, name: 'g(k)', hovertemplate: 'k %{x:.3f}: g %{y:.3f}<extra></extra>', showlegend: false }],
    layout: baseLayout(t, { margin: { t: 10 }, xaxis: xa, yaxis: { title: { text: 'g(k)' } }, shapes: [...badShapes(t), hline(0, t, { dash: 'solid', color: t.ruleStrong })], showlegend: false }),
  }));
  function renderReadout() {
    clear(readout).append(h('dl', { class: 'mwf-dl' },
      h('dt', null, '∫ p(k) dk'), h('dd', null, num(R.mass, 4)),
      h('dt', null, 'E[e^k] = E[S_T]/F (martingale)'), h('dd', null, num(R.mart, 4)),
      h('dt', null, 'min g(k)'), h('dd', null, num(Math.min(...R.g), 3)),
      h('dt', null, 'g < 0 (butterfly arbitrage)'), h('dd', null, R.bad.length ? R.bad.map(([a, b]) => `[${num(a, 2)}, ${num(b, 2)}]`).join(' ') : 'none'),
      h('dt', null, 'vol floored at 1%'), h('dd', null, R.floored ? `${R.floored} grid pts` : 'no')),
      R.bad.length ? h('p', { class: 'mwf-caveat' }, verdict('no', 'arbitrage'), ' The density is negative where g < 0 (shaded): no probability measure prices these options, so a butterfly spread there costs less than nothing.') : null);
  }
  function redraw() { compute(); smileCh.update(); callCh.update(); denCh.update(); gCh.update(); renderReadout(); }

  // ------------------------------------------------------------------ results
  const tests = [['O1', 'calibrated implied vol vs blr, SPX 21-day realised variance', O.O1_iv_cal_vs_blr, 'one-sided'],
    ['O1 extra', 'raw implied vol vs blr (exploratory)', O.O1_extra_iv_raw_vs_blr, 'one-sided'],
    ['O3', 'risk-neutral density vs GARCH, SPX 21-day return', O.O3_rnd_vs_garch, 'two-sided']];
  const oTable = simpleTable(['test', 'comparison', 'CRPS a', 'CRPS b', 'skill', 'DM', 'p', 'n', 'verdict'],
    tests.map(([id, txt, r, side]) => {
      const p = side === 'one-sided' ? r.p_a_better : r.p_two;
      return [id, `${r.a} vs ${r.b}: ${txt}`, g4(r.crps_a), g4(r.crps_b), spct(r.skill, 1), num(r.dm, 2), `${pval(p)} (${side})`, String(r.n), verdict(p < 0.05 ? 'ok' : 'no', p < 0.05 ? (r.skill > 0 ? `${r.a} better` : `${r.b} better`) : 'no difference')];
    }), { left: [1, 8], cls: 'wrap' });
  const o2 = O.O2_rnd_calibration;
  const covPlot = plotDiv('sm');
  chart(covPlot, (t) => ({
    data: [
      { type: 'bar', x: ['50%', '90%', '95%'], y: [o2.cov50, o2.cov90, o2.cov95], marker: { color: modelStyle('rnd', t).color }, name: 'risk-neutral density', hovertemplate: '%{x}: %{y:.3f}<extra></extra>' },
      { type: 'scatter', mode: 'markers', x: ['50%', '90%', '95%'], y: [0.5, 0.9, 0.95], marker: { symbol: 'line-ew-open', size: 34, line: { width: 2.5, color: t.ink } }, name: 'nominal' },
    ],
    layout: baseLayout(t, { margin: { t: 26 }, yaxis: { title: { text: 'coverage, test stage' }, range: [0, 1.05] }, bargap: 0.45 }),
  }));
  let calTask = null;
  const pitPlot = plotDiv('sm');
  const pitHolder = h('div', null, h('p', { class: 'mwf-note' }, 'Loading the PIT histograms (calibration.json)…'));
  const pitCh = chart(pitPlot, (t) => {
    if (!calTask) return null;
    const ms = ['rnd', 'garch'].filter((m) => calTask[m]);
    return {
      data: ms.map((m, i) => { const c = calTask[m], tot = c.pit_hist.reduce((a, b) => a + b, 0); return { type: 'bar', x: c.pit_hist.map((_, j) => (j + 0.5) / 10), y: c.pit_hist.map((v) => v / tot * 10), name: m, marker: { color: modelStyle(m, t).color, opacity: i ? 0.65 : 1 }, width: 0.045, offset: i ? 0 : -0.045 }; }),
      layout: baseLayout(t, { margin: { t: 26 }, barmode: 'overlay', xaxis: { title: { text: 'PIT' }, range: [0, 1], dtick: 0.1 }, yaxis: { title: { text: 'density (1 = uniform)' } }, shapes: [hline(1, t, { dash: 'dash' })] }),
    };
  });

  el.append(
    card(['Pre-registered options tests', 'S&P 500, test stage 2015 – 2025-08'], oTable,
      h('p', { class: 'mwf-prose', style: { marginTop: '8px' } }, licBadge(), ' OptionMetrics and Cboe data are licensed: only CRPS, coverage and PIT statistics are shown.')),
    grid('mwf-gside',
      card(['Breeden-Litzenberger on a synthetic smile', 'σ(k) = σ₀ + skew·k + curv·k²'],
        controls(atmSl.el, skSl.el, cvSl.el, tSl.el),
        h('div', { class: 'mwf-grid mwf-g2' }, smilePlot, callPlot, denPlot, gPlot),
        note('Smile → total variance w(k) = σ(k)²T → Black-76 call prices → density. Closed form (Gatheral): p(k) = g(k)/√(2πw) · exp(−d₋²/2), g = (1 − k w′/2w)² − (w′²/4)(1/w + 1/4) + w″/2, d₋ = −k/√w − √w/2. Circles: K·∂²C/∂K² by finite differences of the same Black-76 prices (Breeden-Litzenberger). Shaded: g < 0, butterfly arbitrage.')),
      h('div', { class: 'mwf-stack' },
        card(['Density checks', 'should be 1 and 1'], readout),
        card(['A risk-neutral density is not a forecast', 'O2'], h('p', { class: 'mwf-prose' }, 'Option prices give the distribution under the pricing measure: real-world probabilities tilted by risk premia. Investors pay for crash insurance, so left tails are fatter and the centre is shifted left; the S&P 500 density’s PIT mean of ', h('b', null, num(o2.pit_mean, 3)), ' (realised returns land above its median more often than not) and its over-coverage at 95% are that premium, not forecast skill. The terminal never treats the GP as risk-neutral, or the density as a real-world forecast.')))),
    grid('mwf-g3',
      card(['O2: risk-neutral density coverage', `n = ${o2.n}`], covPlot),
      card(['O2: calibration tests', 'risk-neutral density'], h('div', { class: 'mwf-kpis' },
        kpi('90% coverage', pct(o2.cov90, 1), `Kupiec p ${pval(o2.kupiec90_p)}`),
        kpi('95% coverage', pct(o2.cov95, 1), 'nominal 95%'),
        kpi('PIT mean', num(o2.pit_mean, 3), 'uniform = 0.5'),
        kpi('PIT uniformity', `KS p ${pval(o2.ks_p)}`, `Berkowitz p ${pval(o2.berkowitz_p)}`),
        kpi('CRPS', g4(o2.crps), 'log return'))),
      card(['PIT: risk-neutral vs GARCH', 'SPX-chg-h21, test'], pitPlot, pitHolder)));
  redraw();
  ctx.getJSON('calibration.json').then((cal) => { calTask = (cal.test || {})['SPX-chg-h21'] || null; clear(pitHolder).append(note('Derived statistics only (PIT histogram of 10 bins).')); pitCh.update(); })
    .catch((e) => { clear(pitHolder).append(h('p', { class: 'mwf-error' }, `PIT histograms unavailable: ${e.message}`)); });
  return {};
}
