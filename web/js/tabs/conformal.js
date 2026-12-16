// 06 Conformal: a synthetic stream with a volatility break (split vs normalised vs adaptive conformal), then the real
// coverage of gp, gp+cp and gp+aci by task (metrics.json) and the pre-registered H3 results.
import { h, card, controls, field, selectEl, slider, segmented, checkbox, button, note, grid, plotDiv, num, pct, g4, pval, kpi, sortableTable, verdict, clear, licBadge, synthBadge } from '../ui.js';
import { chart, baseLayout, modelStyle, alpha, hline, vline } from '../plots.js';
import { makeRng } from '../stats.js';
import { taskTick } from '../data.js';

const T = 600, TB = 300, WARM = 50, A = 0.1;

function cq(scores, a) { // ceil((n+1)(1-a))-th smallest; +inf if that exceeds n (mwf.conformal.conformal_quantile)
  const s = scores.filter(Number.isFinite).sort((x, y) => x - y);
  const n = s.length;
  if (!n) return Infinity;
  if (a >= 1) return 0;
  if (a <= 0) return Infinity;
  const k = Math.ceil((n + 1) * (1 - a));
  return k > n ? Infinity : s[Math.max(k, 1) - 1];
}

export async function mount(el, ctx) {
  const { meta } = ctx;
  const S = { brk: 3, gamma: 0.02, W: 150, seed: 2, hl: 'aci', aciNorm: false, stage: 'test' };
  let sim = null;

  function simulate() {
    const rng = makeRng(900 + S.seed);
    const y = [], sig = [], r = [];
    let s2hat = 1;
    const M = { split: { lo: [], hi: [] }, norm: { lo: [], hi: [] }, aci: { lo: [], hi: [], a: [] } };
    let at = A;
    for (let t = 0; t < T; t++) {
      const st = t < TB ? 1 : S.brk;
      const yt = st * rng.normal();
      const sh = Math.sqrt(s2hat);
      const from = Math.max(0, t - S.W);
      const res = r.slice(from, t), scl = sig.slice(from, t);
      let L = { split: [NaN, NaN], norm: [NaN, NaN], aci: [NaN, NaN] };
      if (t >= WARM) {
        const q1 = cq(res.map(Math.abs), A);
        const q2 = cq(res.map((v, i) => Math.abs(v) / scl[i]), A);
        const q3 = S.aciNorm ? cq(res.map((v, i) => Math.abs(v) / scl[i]), at) * sh : cq(res.map(Math.abs), at);
        L = { split: [-q1, q1], norm: [-q2 * sh, q2 * sh], aci: [-q3, q3] };
        const err = (yt > L.aci[0] && yt < L.aci[1]) ? 0 : 1;
        M.aci.a.push(at);
        at = Math.min(1, Math.max(0, at + S.gamma * (A - err)));
      } else M.aci.a.push(NaN);
      for (const k of ['split', 'norm', 'aci']) { M[k].lo.push(L[k][0]); M[k].hi.push(L[k][1]); }
      y.push(yt); r.push(yt); sig.push(sh);
      s2hat = 0.94 * s2hat + 0.06 * yt * yt; // EWMA scale for the normalised scores
    }
    const stats = {};
    for (const k of ['split', 'norm', 'aci']) {
      const cov = y.map((v, t) => (t < WARM ? NaN : (v > M[k].lo[t] && v < M[k].hi[t] ? 1 : 0)));
      const width = M[k].hi.map((h2, t) => h2 - M[k].lo[t]);
      const roll = cov.map((_, t) => { if (t < WARM + 49) return null; let s = 0; for (let j = t - 49; j <= t; j++) s += cov[j]; return s / 50; });
      const mean = (arr, a, b) => { let s = 0, n = 0; for (let t = a; t < b; t++) if (Number.isFinite(arr[t])) { s += arr[t]; n++; } return n ? s / n : NaN; };
      stats[k] = { cov, width, roll, before: mean(cov, WARM, TB), after100: mean(cov, TB, TB + 100), after: mean(cov, TB, T), all: mean(cov, WARM, T), wB: mean(width, WARM, TB), wA: mean(width, TB, T) };
    }
    sim = { y, M, stats };
  }

  const NAMES = { split: 'split conformal', norm: 'normalised split', aci: 'ACI (adaptive)' };
  const STY = { split: 'ar+cp', norm: 'gp+cp', aci: 'gp+aci' };
  const tt = Array.from({ length: T }, (_, i) => i);

  // ------------------------------------------------------------------ controls
  const brkSl = slider({ label: 'volatility after the break (×)', min: 1, max: 5, step: 0.25, value: S.brk, fmt: (v) => `${num(v, 2)}×`, oninput: (v) => { S.brk = v; redraw(); } });
  const gSl = slider({ label: 'ACI step γ', min: 0.001, max: 0.2, log: true, value: S.gamma, fmt: g4, oninput: (v) => { S.gamma = v; redraw(); } });
  const wSl = slider({ label: 'calibration window', min: 50, max: 300, step: 10, value: S.W, fmt: (v) => `${v} pts`, oninput: (v) => { S.W = v; redraw(); } });
  const hlSel = selectEl({ label: 'Highlight misses of', value: S.hl, options: Object.entries(NAMES).map(([v, l]) => ({ value: v, label: l })), onchange: (v) => { S.hl = v; sCh.update(); } });
  const normCb = checkbox({ label: 'ACI on normalised scores (as gp+aci)', checked: S.aciNorm, onchange: (v) => { S.aciNorm = v; redraw(); } });
  const reseed = button('New draw', () => { S.seed++; redraw(); }, { ghost: true });
  const simTable = h('div');

  // ------------------------------------------------------------------ synthetic charts
  const cap = (arr, m) => arr.map((v) => (Number.isFinite(v) ? v : (Number.isNaN(v) ? null : Math.sign(v) * m)));
  const sPlot = plotDiv('');
  const sCh = chart(sPlot, (t) => {
    const ymax = Math.max(...sim.y.map(Math.abs)) * 1.15;
    const tr = [];
    for (const k of ['split', 'norm', 'aci']) {
      const st = modelStyle(STY[k], t);
      tr.push({ x: tt, y: cap(sim.M[k].hi, ymax), type: 'scatter', mode: 'lines', line: { color: st.color, width: 1.3 }, name: NAMES[k], legendgroup: k, hoverinfo: 'skip' },
        { x: tt, y: cap(sim.M[k].lo, ymax), type: 'scatter', mode: 'lines', line: { color: st.color, width: 1.3 }, legendgroup: k, showlegend: false, hoverinfo: 'skip' });
    }
    const miss = sim.stats[S.hl].cov;
    const hit = tt.filter((i) => miss[i] !== 0), mis = tt.filter((i) => miss[i] === 0);
    tr.push({ x: hit, y: hit.map((i) => sim.y[i]), type: 'scatter', mode: 'markers', marker: { size: 3, color: alpha(t.ink2, 0.55) }, name: 'y', hovertemplate: 't %{x}: %{y:.2f}<extra></extra>' });
    tr.push({ x: mis, y: mis.map((i) => sim.y[i]), type: 'scatter', mode: 'markers', marker: { size: 6, color: t.crit, symbol: 'x-thin-open', line: { width: 1.5, color: t.crit } }, name: `outside ${NAMES[S.hl]}`, hovertemplate: 'miss t %{x}: %{y:.2f}<extra></extra>' });
    return { data: tr, layout: baseLayout(t, { margin: { t: 30 }, xaxis: { title: { text: 't' } }, yaxis: { title: { text: 'y (forecast ŷ = 0)' }, range: [-ymax, ymax] }, shapes: [vline(TB, t)] }) };
  });
  const rPlot = plotDiv('sm');
  const rCh = chart(rPlot, (t) => ({
    data: ['split', 'norm', 'aci'].map((k) => ({ x: tt, y: sim.stats[k].roll, type: 'scatter', mode: 'lines', line: { color: modelStyle(STY[k], t).color, width: 1.6 }, name: NAMES[k] })),
    layout: baseLayout(t, { margin: { t: 30 }, xaxis: { title: { text: 't' } }, yaxis: { title: { text: 'coverage, last 50' }, range: [0.3, 1.02] }, shapes: [hline(0.9, t, { dash: 'dash' }), vline(TB, t)] }),
  }));
  const wPlot = plotDiv('sm');
  const wCh = chart(wPlot, (t) => ({
    data: ['split', 'norm', 'aci'].map((k) => ({ x: tt, y: cap(sim.stats[k].width, 40), type: 'scatter', mode: 'lines', line: { color: modelStyle(STY[k], t).color, width: 1.4 }, name: NAMES[k] })),
    layout: baseLayout(t, { margin: { t: 30 }, xaxis: { title: { text: 't' } }, yaxis: { title: { text: 'interval width' }, rangemode: 'tozero' }, shapes: [vline(TB, t)] }),
  }));
  const aPlot = plotDiv('sm');
  const aCh = chart(aPlot, (t) => ({
    data: [{ x: tt, y: sim.M.aci.a.map((v) => (Number.isFinite(v) ? v : null)), type: 'scatter', mode: 'lines', line: { color: modelStyle('gp+aci', t).color, width: 1.6 }, name: 'αₜ (ACI working miss level)', showlegend: true }],
    layout: baseLayout(t, { margin: { t: 30 }, xaxis: { title: { text: 't' } }, yaxis: { title: { text: 'αₜ' }, rangemode: 'tozero' }, shapes: [hline(A, t, { dash: 'dash' }), vline(TB, t)] }),
  }));
  function renderSimTable() {
    clear(simTable).append(sortableTable({
      columns: [
        { key: 'm', label: 'method', align: 'left' },
        { key: 'before', label: 'cov. before', fmt: (v) => pct(v, 1) },
        { key: 'after100', label: 'first 100 after', fmt: (v) => pct(v, 1) },
        { key: 'after', label: 'all after', fmt: (v) => pct(v, 1) },
        { key: 'all', label: 'overall', fmt: (v) => pct(v, 1) },
        { key: 'wB', label: 'width before', fmt: (v) => g4(v) },
        { key: 'wA', label: 'width after', fmt: (v) => g4(v) },
      ],
      rows: ['split', 'norm', 'aci'].map((k) => ({ m: NAMES[k], ...sim.stats[k] })),
    }));
  }
  function redraw() { simulate(); sCh.update(); rCh.update(); wCh.update(); aCh.update(); renderSimTable(); }

  // ------------------------------------------------------------------ real results
  const [metrics, hyp] = await Promise.all([ctx.getJSON('metrics.json'), ctx.getJSON('hypotheses.json')]);
  const s3 = hyp.H3.summary;
  const stageSeg = segmented({ label: 'Stage', value: S.stage, options: [{ value: 'dev', label: 'dev 2000–14' }, { value: 'test', label: 'test 2015–26' }, { value: 'hist', label: 'hist 1936–99' }], onchange: (v) => { S.stage = v; cvCh.update(); } });
  const cvPlot = plotDiv('tall');
  const cvCh = chart(cvPlot, (t) => {
    const rows = metrics[`${S.stage}_main`];
    const tasks = meta.sortTasks([...new Set(rows.map((r) => r.task))]).reverse();
    const get = (task, m) => { const r = rows.find((x) => x.task === task && x.model === m); return r ? r.cov90 : null; };
    return {
      data: ['gp', 'gp+cp', 'gp+aci'].map((m, i) => ({
        type: 'scatter', mode: 'markers', y: tasks.map((tk) => taskTick(meta, tk)), x: tasks.map((tk) => get(tk, m)),
        marker: { color: modelStyle(m, t).color, size: 8, symbol: ['circle', 'diamond', 'square'][i], line: { color: t.surface, width: 1 } }, name: m,
        hovertemplate: `${m} %{y}: %{x:.3f}<extra></extra>`,
      })),
      layout: baseLayout(t, {
        margin: { l: 110, t: 26 }, xaxis: { title: { text: 'coverage of the central 90% interval' } }, yaxis: { tickfont: { family: t.mono, size: 10, color: t.ink2 } },
        shapes: [{ type: 'rect', yref: 'paper', y0: 0, y1: 1, x0: 0.875, x1: 0.925, fillcolor: alpha(t.c[2], 0.12), line: { width: 0 }, layer: 'below' }, vline(0.9, t, { dash: 'dash' })],
      }),
    };
  });
  const indPlot = plotDiv('sm');
  chart(indPlot, (t) => {
    const ms = Object.keys(s3.independence_rejections);
    return {
      data: [{ type: 'bar', x: ms, y: ms.map((m) => s3.independence_rejections[m]), marker: { color: ms.map((m) => modelStyle(m, t).color) }, hovertemplate: '%{x}: %{y} of ' + s3.tasks + ' tasks<extra></extra>', showlegend: false }],
      layout: baseLayout(t, { margin: { t: 10 }, yaxis: { title: { text: `tasks rejecting independence (of ${s3.tasks})` }, range: [0, s3.tasks + 1] }, showlegend: false, bargap: 0.35 }),
    };
  });
  const h3Models = [...new Set(hyp.H3.table.map((r) => r.model))];
  let h3Model = 'gp+aci';
  const h3Wrap = h('div');
  const h3Sel = selectEl({ label: 'Model', value: h3Model, options: [{ value: 'all', label: 'all models' }, ...h3Models.map((m) => ({ value: m, label: m }))], onchange: (v) => { h3Model = v; renderH3(); } });
  function renderH3() {
    const rows = hyp.H3.table.filter((r) => h3Model === 'all' || r.model === h3Model);
    clear(h3Wrap).append(sortableTable({
      columns: [
        { key: 'task', label: 'task', align: 'left', fmt: (v) => taskTick(meta, v) },
        { key: 'model', label: 'model', align: 'left' },
        { key: 'n', label: 'n' },
        { key: 'cov50', label: 'cov 50', fmt: (v) => num(v, 3) },
        { key: 'cov90', label: 'cov 90', fmt: (v) => num(v, 3) },
        { key: 'cov95', label: 'cov 95', fmt: (v) => num(v, 3) },
        { key: 'abs_err90', label: '|cov90 − 0.9|', fmt: (v) => num(v, 3), cls: (v) => (v > 0.025 ? 'strong' : '') },
        { key: 'kupiec90_p', label: 'Kupiec p', fmt: (v) => pval(v), cls: (v) => (v < 0.05 ? 'sig' : '') },
        { key: 'indep90_p', label: 'indep. p', fmt: (v) => pval(v), cls: (v) => (v < 0.05 ? 'sig' : '') },
        { key: 'ks_p', label: 'KS p', fmt: (v) => pval(v) },
        { key: 'berkowitz_p', label: 'Berkowitz p', fmt: (v) => pval(v) },
      ],
      rows, sortKey: 'task', maxHeight: '420px',
    }));
  }

  el.append(
    card(null,
      controls(brkSl.el, gSl.el, wSl.el, field('Highlight misses of', hlSel), normCb.el, reseed),
      h('p', { class: 'mwf-note' }, synthBadge('synthetic stream · the real results are further down')),
      note('y_t = σ_t ε_t with σ_t = 1 before t = 300 and the slider value after; the point forecast is 0. Split conformal uses the ⌈(n+1)(1 − a)⌉-th smallest absolute residual of the last W; the normalised version divides residuals by an EWMA volatility (λ = 0.94) and multiplies back; ACI updates its working miss level αₜ₊₁ = αₜ + γ(a − errₜ), which guarantees long-run coverage on any sequence. Target 90%.')),
    grid('mwf-gside',
      card(['Stream and intervals', '90% target, misses marked'], sPlot),
      h('div', { class: 'mwf-stack' }, card(['Rolling coverage', 'last 50 points'], rPlot), card(['Coverage and width', 'by segment'], simTable))),
    grid('mwf-g2', card(['Interval width', 'adapts after the break?'], wPlot), card(['ACI working level αₜ', 'falls when it misses'], aPlot)),
    card(['Real results: 90% coverage by task', 'gp, gp + split conformal, gp + ACI'],
      controls(h('div', { class: 'mwf-field' }, h('label', null, 'Stage'), stageSeg.el)),
      cvPlot,
      note('Shaded: the pre-registered tolerance 90% ± 2.5 pp. Conformal wrappers are applied to stored out-of-sample GP forecasts with a 260-forecast window (minimum 52); the test stage may calibrate on development forecasts. † licensed data: derived statistics only.')),
    grid('mwf-g2',
      card(['H3 (test stage)', 'pre-registered'],
        h('div', { class: 'mwf-kpis' },
          kpi('ACI within ±2.5 pp', `${s3['aci_within_2.5pp']} / ${s3.tasks}`, pct(s3.aci_share_within, 0) + ' (rule ≥ 80%)'),
          kpi('Kupiec rejections', `${s3.kupiec_rejections_gp} → ${s3.kupiec_rejections_aci}`, 'gp → gp+aci')),
        h('p', { class: 'mwf-prose', style: { marginTop: '10px' } }, verdict(s3.H3a_supported ? 'ok' : 'no', 'H3a ' + (s3.H3a_supported ? 'supported' : 'not supported')), ' · ', verdict(s3.H3b_supported ? 'ok' : 'no', 'H3b ' + (s3.H3b_supported ? 'supported' : 'not supported'))),
        note('Conformal calibration repairs marginal coverage. It cannot repair conditional coverage: misses still cluster in time (Christoffersen independence test), for every model.')),
      card(['Independence of 90% misses', 'Christoffersen test rejections, test stage'], indPlot)),
    card(['H3 table', 'coverage and tests per task and model, test stage'], controls(field('Model', h3Sel)), h3Wrap));
  redraw();
  renderH3();
  return {};
}
