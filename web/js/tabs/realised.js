// 09 Forecast vs realised (open-data tasks only): realised target against a model's mean and 50/90% bands over the test
// stage, misses highlighted, CRPS over time, and a client-side CSV of the shown task.
import { h, card, controls, field, selectEl, button, note, grid, plotDiv, num, pct, g4, kpi, clear, downloadText, spct } from '../ui.js';
import { chart, baseLayout, modelStyle, alpha, sortModels } from '../plots.js';

export async function mount(el, ctx) {
  const { meta } = ctx;
  const open = meta.sortTasks(meta.tasks.filter((t) => t.open).map((t) => t.task));
  const S = { task: open.includes('UST10Y-chg-h5') ? 'UST10Y-chg-h5' : open[0], model: 'gp', roll: 26 };
  let F = null;

  const taskSel = selectEl({ label: 'Task', value: S.task, options: open.map((tk) => ({ value: tk, label: `${tk} · ${meta.taskLabel(tk)}` })), onchange: (v) => { S.task = v; load(); } });
  const modelSel = selectEl({ label: 'Model', value: S.model, options: [], onchange: (v) => { S.model = v; draw(); } });
  const csvBtn = button('Download CSV (this task, all models)', () => csv(), { ghost: true });
  const kpis = h('div', { class: 'mwf-kpis' });
  const status = h('p', { class: 'mwf-note' });

  async function load() {
    status.textContent = `loading forecasts/${S.task}.json …`;
    try { F = await ctx.getJSON(`forecasts/${S.task}.json`); } catch (e) { status.textContent = `could not load: ${e.message}`; return; }
    status.textContent = `${F.name} · ${F.units} · ${F.origins.length} weekly origins ${F.origins[0]} to ${F.origins[F.origins.length - 1]} · licence: ${F.licence}`;
    const ms = sortModels(Object.keys(F.models));
    if (!ms.includes(S.model)) S.model = ms.includes('gp') ? 'gp' : ms[0];
    clear(modelSel).append(...ms.map((m) => h('option', { value: m }, m)));
    modelSel.value = S.model;
    draw();
  }

  const xOf = () => F.target_end.map((d, i) => d || F.origins[i]);
  function stats(m) {
    const d = F.models[m];
    let n = 0, c50 = 0, c90 = 0, cr = 0, nc = 0, miss = 0;
    F.y.forEach((y, i) => {
      if (y == null) return;
      n++;
      if (y >= d.q25[i] && y <= d.q75[i]) c50++;
      if (y >= d.q05[i] && y <= d.q95[i]) c90++; else miss++;
      if (d.crps[i] != null) { cr += d.crps[i]; nc++; }
    });
    return { n, c50: c50 / n, c90: c90 / n, crps: cr / nc, miss };
  }

  let xr = null; // x range shared from the main chart's zoom to the CRPS chart
  const mPlot = plotDiv('lg');
  const mCh = chart(mPlot, (t) => {
    if (!F) return null;
    const d = F.models[S.model], X = xOf(), c = modelStyle(S.model, t).color;
    const hit = [], mis = [];
    F.y.forEach((y, i) => { if (y == null) return; (y >= d.q05[i] && y <= d.q95[i] ? hit : mis).push(i); });
    return {
      data: [
        { x: X, y: d.q95, type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
        { x: X, y: d.q05, type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: alpha(c, 0.16), name: '90% band', hoverinfo: 'skip' },
        { x: X, y: d.q75, type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
        { x: X, y: d.q25, type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: alpha(c, 0.32), name: '50% band', hoverinfo: 'skip' },
        { x: X, y: d.mean, type: 'scatter', mode: 'lines', line: { color: c, width: 1.4 }, name: `${S.model} mean`, hovertemplate: '%{x}: mean %{y:.4g}<extra></extra>' },
        { x: hit.map((i) => X[i]), y: hit.map((i) => F.y[i]), type: 'scatter', mode: 'markers', marker: { size: 3.5, color: alpha(t.ink2, 0.7) }, name: 'realised, inside 90%', hovertemplate: '%{x}: realised %{y:.4g}<extra></extra>' },
        { x: mis.map((i) => X[i]), y: mis.map((i) => F.y[i]), type: 'scatter', mode: 'markers', marker: { size: 7, symbol: 'x-thin-open', color: t.crit, line: { width: 1.6, color: t.crit } }, name: 'realised, outside 90% (miss)', hovertemplate: '%{x}: MISS %{y:.4g}<extra></extra>' },
      ],
      layout: baseLayout(t, {
        margin: { t: 30, b: 30 },
        xaxis: { type: 'date', rangeselector: { buttons: [{ count: 1, label: '1y', step: 'year', stepmode: 'backward' }, { count: 3, label: '3y', step: 'year', stepmode: 'backward' }, { step: 'all', label: 'all' }], bgcolor: t.surface2, activecolor: t.ruleStrong, font: { size: 10, color: t.ink2 }, x: 1, xanchor: 'right', y: 1.0, yanchor: 'bottom' } },
        yaxis: { title: { text: F.units } }, legend: { y: -0.08, yanchor: 'top', x: 0 }, hovermode: 'closest',
      }),
    };
  }, { onFirstDraw: (div) => div.on && div.on('plotly_relayout', (ev) => {
    if (!ev) return;
    const r = ev['xaxis.range'] || (ev['xaxis.range[0]'] ? [ev['xaxis.range[0]'], ev['xaxis.range[1]']] : null);
    xr = ev['xaxis.autorange'] ? null : r || xr;
    cCh.update();
  }) });

  const cPlot = plotDiv('sm');
  const cCh = chart(cPlot, (t) => {
    if (!F) return null;
    const X = xOf();
    const roll = (arr) => arr.map((_, i) => { if (i < S.roll - 1) return null; let s = 0, k = 0; for (let j = i - S.roll + 1; j <= i; j++) if (arr[j] != null) { s += arr[j]; k++; } return k ? s / k : null; });
    const d = F.models[S.model];
    const tr = [
      { x: X, y: d.crps, type: 'bar', marker: { color: alpha(modelStyle(S.model, t).color, 0.35) }, name: `${S.model} CRPS per origin`, hovertemplate: '%{x}: %{y:.4g}<extra></extra>' },
      { x: X, y: roll(d.crps), type: 'scatter', mode: 'lines', line: { color: modelStyle(S.model, t).color, width: 2 }, name: `${S.model}, ${S.roll}-week mean` },
    ];
    if (S.model !== 'naive' && F.models.naive) tr.push({ x: X, y: roll(F.models.naive.crps), type: 'scatter', mode: 'lines', line: { color: t.neutral, width: 1.5, dash: 'dash' }, name: `naive, ${S.roll}-week mean` });
    return { data: tr, layout: baseLayout(t, { margin: { t: 30 }, xaxis: { type: 'date', range: xr || undefined }, yaxis: { title: { text: `CRPS (${F.units})` }, rangemode: 'tozero' }, bargap: 0 }) };
  });

  function renderKpis() {
    const s = stats(S.model), nv = F.models.naive ? stats('naive') : null;
    clear(kpis).append(
      kpi('realised outcomes', String(s.n), `${F.origins.length} origins, h = ${F.h}`),
      kpi('50% coverage', pct(s.c50, 1), 'nominal 50%'),
      kpi('90% coverage', pct(s.c90, 1), `${s.miss} misses, nominal 10%`),
      kpi('mean CRPS', g4(s.crps), F.units),
      kpi('skill vs naive', nv ? spct(1 - s.crps / nv.crps, 1) : '–', 'on these origins'));
  }
  function draw() { if (!F) return; renderKpis(); mCh.update(); cCh.update(); }

  function csv() {
    if (!F) return;
    const lines = ['task,origin,target_end,y,model,mean,q05,q25,q75,q95,pit,crps'];
    const f = (v) => (v == null ? '' : String(v));
    for (const m of sortModels(Object.keys(F.models))) {
      const d = F.models[m];
      F.origins.forEach((o, i) => lines.push([F.task, o, f(F.target_end[i]), f(F.y[i]), m, f(d.mean[i]), f(d.q05[i]), f(d.q25[i]), f(d.q75[i]), f(d.q95[i]), f(d.pit[i]), f(d.crps[i])].join(',')));
    }
    downloadText(`${F.task}_test_forecasts.csv`, lines.join('\n') + '\n');
  }

  el.append(
    card(null, controls(field('Task (open data)', taskSel), field('Model', modelSel), csvBtn), status,
      note('Each point is one weekly forecast made at its origin for the change (or log realised variance) over the next h trading days, plotted at the date the outcome was known. Licensed series (credit spread, S&P 500 options, VIX) are not shown here: their realised values cannot be published.')),
    kpis,
    card(['Realised vs predicted', 'test stage 2015–2026; drag to zoom'], mPlot),
    card(['CRPS over time', 'per origin and rolling mean (follows the zoom above)'], cPlot));
  await load();
  return {};
}
