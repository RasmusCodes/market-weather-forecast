// 08 Calibration: per stage/task/model PIT histogram, reliability diagram, interval coverage vs nominal and the rolling
// 52-week coverage of the 90% interval (calibration.json, ~4 MB, loaded on first open), plus mini PIT histograms of
// every model of the task as small multiples.
import { h, card, controls, field, selectEl, segmented, note, grid, plotDiv, num, pct, pval, clear, licBadge, simpleTable } from '../ui.js';
import { chart, baseLayout, modelStyle, alpha, hline, sortModels, miniBars } from '../plots.js';

export async function mount(el, ctx) {
  const { meta } = ctx;
  const [cal, metrics] = await Promise.all([ctx.getJSON('calibration.json'), ctx.getJSON('metrics.json')]);
  const S = { stage: 'test', task: 'EQ-chg-h21', model: 'gp', cmp: 'gp+aci' };

  const tasksOf = () => meta.sortTasks(Object.keys(cal[S.stage] || {}));
  const modelsOf = () => sortModels(Object.keys((cal[S.stage] || {})[S.task] || {}));
  const C = (m) => ((cal[S.stage] || {})[S.task] || {})[m];
  const M = (m) => (metrics[`${S.stage}_main`] || []).find((r) => r.task === S.task && r.model === m);

  const stageSeg = segmented({ label: 'Stage', value: S.stage, options: [{ value: 'dev', label: 'dev' }, { value: 'test', label: 'test' }, { value: 'hist', label: 'hist' }], onchange: (v) => { S.stage = v; refresh(); } });
  const taskSel = selectEl({ label: 'Task', value: S.task, options: [], onchange: (v) => { S.task = v; refresh(false); } });
  const modelSel = selectEl({ label: 'Model', value: S.model, options: [], onchange: (v) => { S.model = v; draw(); } });
  const cmpSel = selectEl({ label: 'Compare with', value: S.cmp, options: [], onchange: (v) => { S.cmp = v; draw(); } });
  const licNote = h('div');
  const statsBox = h('div');
  const minis = h('div', { class: 'mwf-minis' });

  function refresh(resetTask = true) {
    const tasks = tasksOf();
    if (resetTask || !tasks.includes(S.task)) S.task = tasks.includes(S.task) ? S.task : tasks[0];
    clear(taskSel).append(...tasks.map((tk) => h('option', { value: tk }, `${tk}${meta.isLicensed(tk) ? ' † licensed' : ''}`)));
    taskSel.value = S.task;
    const ms = modelsOf();
    if (!ms.includes(S.model)) S.model = ms.includes('gp') ? 'gp' : ms[0];
    if (S.cmp !== 'none' && !ms.includes(S.cmp)) S.cmp = 'none';
    clear(modelSel).append(...ms.map((m) => h('option', { value: m }, m)));
    clear(cmpSel).append(h('option', { value: 'none' }, 'none'), ...ms.map((m) => h('option', { value: m }, m)));
    modelSel.value = S.model; cmpSel.value = S.cmp;
    draw();
  }

  const shown = () => [S.model, ...(S.cmp !== 'none' && S.cmp !== S.model ? [S.cmp] : [])].filter((m) => C(m));
  const sty = (m, t, i) => { const s = modelStyle(m, t); return i === 1 && s.color === modelStyle(S.model, t).color ? { ...s, color: t.neutral } : s; };

  // ------------------------------------------------------------------ charts
  const pitPlot = plotDiv('sm');
  const pitCh = chart(pitPlot, (t) => {
    const ms = shown();
    const n = C(S.model)?.n || 1;
    const band = 1.96 * Math.sqrt(0.1 * 0.9 / n) / 0.1;
    return {
      data: ms.map((m, i) => {
        const c = C(m);
        const tot = c.pit_hist.reduce((a, b) => a + b, 0) || 1;
        return { type: 'bar', x: c.pit_hist.map((_, j) => (j + 0.5) / 10), y: c.pit_hist.map((v) => v / tot * 10), name: m, marker: { color: sty(m, t, i).color, opacity: i ? 0.65 : 1 }, width: ms.length > 1 ? 0.045 : 0.09, offset: ms.length > 1 ? (i ? 0 : -0.045) : -0.045, hovertemplate: `${m} PIT %{x:.2f}: density %{y:.2f}<extra></extra>` };
      }),
      layout: baseLayout(t, {
        margin: { t: 26 }, barmode: 'overlay', xaxis: { title: { text: 'PIT' }, range: [0, 1], dtick: 0.1 }, yaxis: { title: { text: 'density (1 = uniform)' }, rangemode: 'tozero' },
        shapes: [{ type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: 1 - band, y1: 1 + band, fillcolor: alpha(t.neutral, 0.15), line: { width: 0 }, layer: 'below' }, hline(1, t, { dash: 'dash' })],
      }),
    };
  });
  const relPlot = plotDiv('sm');
  const relCh = chart(relPlot, (t) => {
    const ps = Array.from({ length: 19 }, (_, i) => (i + 1) * 0.05);
    const n = C(S.model)?.n || 1;
    return {
      data: [
        { x: ps, y: ps.map((p) => p + 1.96 * Math.sqrt(p * (1 - p) / n)), type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
        { x: ps, y: ps.map((p) => p - 1.96 * Math.sqrt(p * (1 - p) / n)), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: alpha(t.neutral, 0.15), name: '95% band if calibrated', hoverinfo: 'skip' },
        { x: [0, 1], y: [0, 1], type: 'scatter', mode: 'lines', line: { color: t.muted, dash: 'dash', width: 1 }, name: 'ideal', hoverinfo: 'skip' },
        ...shown().map((m, i) => ({ x: ps, y: C(m).reliability, type: 'scatter', mode: 'lines+markers', line: { color: sty(m, t, i).color, width: 1.8, dash: sty(m, t, i).dash }, marker: { size: 5 }, name: m, hovertemplate: `${m}: P(F(y) ≤ %{x:.2f}) = %{y:.3f}<extra></extra>` })),
      ],
      layout: baseLayout(t, { margin: { t: 26 }, xaxis: { title: { text: 'nominal probability p' }, range: [0, 1] }, yaxis: { title: { text: 'observed share with PIT ≤ p' }, range: [0, 1] } }),
    };
  });
  const covPlot = plotDiv('sm');
  const covCh = chart(covPlot, (t) => {
    const lv = ['50', '80', '90', '95'];
    const ms = shown();
    return {
      data: [
        ...ms.map((m, i) => ({ type: 'bar', x: lv.map((l) => `${l}%`), y: lv.map((l) => C(m).coverage[l]), name: m, marker: { color: sty(m, t, i).color, opacity: i ? 0.65 : 1 }, hovertemplate: `${m} %{x}: %{y:.3f}<extra></extra>` })),
        { type: 'scatter', mode: 'markers', x: lv.map((l) => `${l}%`), y: lv.map((l) => Number(l) / 100), marker: { symbol: 'line-ew-open', size: 30, line: { width: 2.5, color: t.ink } }, name: 'nominal', hovertemplate: 'nominal %{y:.2f}<extra></extra>' },
      ],
      layout: baseLayout(t, { margin: { t: 26 }, barmode: 'group', bargap: 0.35, xaxis: { title: { text: 'central interval' } }, yaxis: { title: { text: 'coverage' }, range: [0, 1.02] } }),
    };
  });
  const rollPlot = plotDiv('sm');
  const rollCh = chart(rollPlot, (t) => {
    const band = 1.96 * Math.sqrt(0.09 / 52);
    return {
      data: shown().map((m, i) => ({ x: C(m).roll90_dates, y: C(m).roll90, type: 'scatter', mode: 'lines', line: { color: sty(m, t, i).color, width: 1.6, dash: sty(m, t, i).dash }, name: m, connectgaps: false, hovertemplate: `${m} %{x}: %{y:.3f}<extra></extra>` })),
      layout: baseLayout(t, {
        margin: { t: 26 }, xaxis: { type: 'date' }, yaxis: { title: { text: '90% coverage, trailing 52 weeks' }, range: [0.4, 1.02] },
        shapes: [{ type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: 0.9 - band, y1: 0.9 + band, fillcolor: alpha(t.neutral, 0.15), line: { width: 0 }, layer: 'below' }, hline(0.9, t, { dash: 'dash' })],
      }),
    };
  });

  function renderMinis() {
    clear(minis);
    for (const m of modelsOf()) {
      const c = C(m);
      if (!c) continue;
      const tot = c.pit_hist.reduce((a, b) => a + b, 0) || 1;
      const dens = c.pit_hist.map((v) => v / tot * 10);
      const bars = miniBars(dens, { max: Math.max(2, ...dens), ref: 1 });
      const btn = h('button', { type: 'button', class: 'mwf-minicard', 'aria-pressed': String(m === S.model), title: `Select ${m}`, onclick: () => { S.model = m; modelSel.value = m; draw(); } },
        h('div', { class: 'mwf-minicard-head' }, h('span', null, m), h('span', null, pct(c.coverage['90'], 0))), bars);
      bars.querySelectorAll('span').forEach((s) => { s.style.background = `var(--mwf-c${slotOf(m)}, var(--mwf-neutral))`; });
      minis.append(btn);
    }
  }
  function renderStats() {
    clear(statsBox).append(simpleTable(['model', 'n', 'cov50', 'cov80', 'cov90', 'cov95', 'PIT mean', 'KS p', 'Berkowitz p', 'Kupiec p', 'indep. p'],
      shown().map((m) => { const c = C(m), r = M(m) || {}; return [m, String(c.n), num(c.coverage['50'], 3), num(c.coverage['80'], 3), num(c.coverage['90'], 3), num(c.coverage['95'], 3), num(r.pit_mean, 3), pval(r.ks_p), pval(r.berkowitz_p), pval(r.kupiec90_p), pval(r.indep90_p)]; })));
  }
  function draw() {
    clear(licNote).append(meta.isLicensed(S.task) ? h('p', { class: 'mwf-caveat' }, licBadge(), ' ', `${S.task} uses a licensed series: only these derived statistics are shown.`) : null);
    pitCh.update(); relCh.update(); covCh.update(); rollCh.update(); renderMinis(); renderStats();
  }

  el.append(
    card(null,
      controls(h('div', { class: 'mwf-field' }, h('label', null, 'Stage'), stageSeg.el), field('Task', taskSel), field('Model', modelSel), field('Compare with', cmpSel)),
      licNote,
      note('PIT = F(y), the predictive CDF at the outcome: uniform if and only if the forecast is calibrated. A hump means too-wide intervals, a U shape too narrow; a slope means bias. Grey bands: 95% sampling range under perfect calibration.')),
    card(['PIT histograms of every model', 'click to select · value = 90% coverage'], minis),
    grid('mwf-g2',
      card(['PIT histogram', '10 bins'], pitPlot),
      card(['Reliability diagram', 'observed vs nominal quantile level'], relPlot),
      card(['Interval coverage vs nominal', '50 / 80 / 90 / 95%'], covPlot),
      card(['Rolling 90% coverage', 'trailing 52 weekly origins'], rollPlot)),
    card(['Tests', 'from metrics.json, same stage and task'], statsBox));
  refresh();
  return {};
}

const SLOTS = { gp: 1, garch: 2, hetgp: 3, ar: 4, 'gp+aci': 5, gp_time: 6, 'gp+cp': 7, blr: 8, ols: 8, ewma: 2, 'ar+cp': 4, iv_raw: 6, iv_cal: 6, rnd: 7 };
function slotOf(m) { return SLOTS[m] || 'x'; }
