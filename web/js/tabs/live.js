// 02 Live: forecasts written down before their outcome exists (mwf.live), the latest ones as fans in levels, and the
// ledger's running scores. Open data only. Every other tab shows the historical walk-forward.
import { h, card, controls, field, selectEl, note, plotDiv, kpi, pct, spct, g4, clear, simpleTable, sortableTable } from '../ui.js';
import { chart, baseLayout, modelStyle, alpha, sortModels } from '../plots.js';
import { dataURL } from '../data.js';

const NAMES = { UST2Y: '2-year Treasury yield', UST10Y: '10-year Treasury yield', BRENT: 'Brent crude oil', HH: 'Henry Hub natural gas' };
const day = (s) => (s ? String(s).slice(0, 10) : '–');

export async function mount(el, ctx) {
  let L = null;
  try { L = await ctx.getJSON('live.json'); } catch (e) { L = null; }
  if (!L || !L.series) {
    el.append(card(null, note('This build has no live ledger yet (web/data/live.json). In a checkout, ', h('code', null, 'mwf live'),
      ' refreshes the open data, forecasts the latest complete week and writes it.')));
    return {};
  }
  const sids = L.rules.series.filter((s) => L.series[s]);
  const S = { sid: sids.includes('UST10Y') ? 'UST10Y' : sids[0], model: 'gp', cmp: 'garch', table: 'all' };
  const fanModels = () => (L.latest[S.sid] ? sortModels(Object.keys(L.latest[S.sid].fan)) : []);
  const bench = (sid, hh) => L.benchmarks[`${sid}-chg-h${hh}`];

  // ------------------------------------------------------------------ controls
  const sidSel = selectEl({ label: 'Series', value: S.sid, options: sids.map((s) => ({ value: s, label: `${s} · ${NAMES[s] || s}` })), onchange: (v) => { S.sid = v; syncModels(); draw(); } });
  const modelSel = selectEl({ label: 'Model', value: S.model, options: [], onchange: (v) => { S.model = v; draw(); } });
  const cmpSel = selectEl({ label: 'Compare with', value: S.cmp, options: [], onchange: (v) => { S.cmp = v; draw(); } });
  function syncModels() {
    const ms = fanModels();
    if (!ms.includes(S.model)) S.model = ms.includes('gp') ? 'gp' : ms[0];
    if (!ms.includes(S.cmp)) S.cmp = ms.includes('garch') ? 'garch' : ms[0];
    for (const [sel, v] of [[modelSel, S.model], [cmpSel, S.cmp]]) {
      clear(sel).append(...ms.map((m) => h('option', { value: m }, m)));
      sel.value = v;
    }
  }

  // ------------------------------------------------------------------ fan chart (levels)
  const fPlot = plotDiv('lg');
  const fCh = chart(fPlot, (t) => {
    const ser = L.series[S.sid], f = L.latest[S.sid];
    const data = [{ x: ser.dates, y: ser.values, type: 'scatter', mode: 'lines', line: { color: t.ink2, width: 1.4 },
      name: `${S.sid}, weekly close`, hovertemplate: '%{x}: %{y:.4g}<extra></extra>' }];
    let xmax = ser.dates[ser.dates.length - 1];
    if (f && f.fan[S.model]) {
      const pts = (m) => [{ x: f.origin, q05: f.level_at_origin, q25: f.level_at_origin, q50: f.level_at_origin, q75: f.level_at_origin, q95: f.level_at_origin }]
        .concat(f.fan[m].map((p) => ({ x: p.target_end_est, ...p })));
      const P = pts(S.model), c = modelStyle(S.model, t).color, X = P.map((p) => p.x);
      xmax = X[X.length - 1];
      data.push(
        { x: X, y: P.map((p) => p.q95), type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
        { x: X, y: P.map((p) => p.q05), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: alpha(c, 0.16), name: `${S.model} 90%`, hoverinfo: 'skip' },
        { x: X, y: P.map((p) => p.q75), type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
        { x: X, y: P.map((p) => p.q25), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: alpha(c, 0.32), name: `${S.model} 50%`, hoverinfo: 'skip' },
        { x: X, y: P.map((p) => p.q50), type: 'scatter', mode: 'lines+markers', line: { color: c, width: 1.6 }, marker: { size: 5 }, name: `${S.model} median`,
          customdata: P.map((p) => [p.q05, p.q95, p.h || 0]), hovertemplate: '%{x} (h = %{customdata[2]}): median %{y:.4g}, 90% %{customdata[0]:.4g} to %{customdata[1]:.4g}<extra></extra>' });
      if (S.cmp && S.cmp !== S.model && f.fan[S.cmp]) {
        const Q = pts(S.cmp), cc = modelStyle(S.cmp, t).color, XQ = Q.map((p) => p.x);
        for (const [k, nm, w] of [['q05', `${S.cmp} 5%`, 1], ['q50', `${S.cmp} median`, 1.6], ['q95', `${S.cmp} 95%`, 1]]) {
          data.push({ x: XQ, y: Q.map((p) => p[k]), type: 'scatter', mode: 'lines', line: { color: cc, width: w, dash: k === 'q50' ? 'dash' : 'dot' },
            name: k === 'q05' ? `${S.cmp} 5% and 95%` : nm, showlegend: k !== 'q95', hovertemplate: `%{x}: ${nm} %{y:.4g}<extra></extra>` });
        }
      }
    }
    const x0 = ser.dates[Math.max(0, ser.dates.length - 30)];
    const end = new Date(xmax); end.setDate(end.getDate() + 7);
    return { data, layout: baseLayout(t, { margin: { t: 30, b: 30 }, hovermode: 'closest',
      xaxis: { type: 'date', range: [x0, end.toISOString().slice(0, 10)] }, yaxis: { title: { text: ser.units } },
      legend: { y: -0.1, yanchor: 'top', x: 0 } }) };
  });

  // ------------------------------------------------------------------ tables
  const latestWrap = h('div');
  function renderLatest() {
    const f = L.latest[S.sid];
    clear(latestWrap);
    if (!f) { latestWrap.append(note('No forecast for this series yet (its data were stale at every run so far).')); return; }
    const rows = [];
    for (const m of fanModels()) {
      for (const p of f.fan[m]) {
        const star = bench(S.sid, p.h) === m ? ' ★' : '';
        rows.push({ h: p.h, cells: [m + star, String(p.h), day(p.target_end_est), g4(p.q50), `${g4(p.q05)} – ${g4(p.q95)}`, `${g4(p.q25)} – ${g4(p.q75)}`] });
      }
    }
    rows.sort((a, b) => a.h - b.h);
    latestWrap.append(
      simpleTable(['Model', 'h (days)', 'Target date (est.)', 'Median', '90% interval', '50% interval'], rows, { left: [2] }),
      note(`Origin ${f.origin}, level ${g4(f.level_at_origin)} ${L.series[S.sid].units}; written ${day(f.created_at)}`,
        f.strictly_live ? ', before the first day of the target window (strictly live).' : ', after the target window had begun: the data source lags, so this row is kept but flagged as not strictly live.',
        ' ★ = the task’s pre-registered best simple model.'));
  }

  const kpis = h('div', { class: 'mwf-kpis' });
  function renderKpis() {
    const s = L.summary;
    clear(kpis).append(
      kpi('forecasts on record', String(s.rows), `since origin ${s.first_origin || '–'}`),
      kpi('matured', String(s.matured), `${s.matured_strictly_live} of them strictly live`),
      kpi('strictly live', s.rows ? pct(s.strictly_live_rows / s.rows, 0) : '–', 'written before the target window began'),
      kpi('last update', day(L.updated), `data through ${L.series[S.sid].data_through}`));
  }

  const scoreWrap = h('div');
  const scoreTable = (ms) => sortableTable({ columns: [
    { key: 'model', label: 'Model', align: 'left' }, { key: 'n', label: 'Matured' },
    { key: 'coverage50', label: '50% cov.', fmt: (v) => pct(v, 0) }, { key: 'coverage90', label: '90% cov.', fmt: (v) => pct(v, 0) },
    { key: 'coverage98', label: '98% cov.', fmt: (v) => pct(v, 0) }, { key: 'crps_q', label: 'CRPS', fmt: g4 },
    { key: 'skill_vs_naive', label: 'CRPS skill vs naive', fmt: (v) => spct(v, 1), defaultDir: -1 },
  ], rows: sortModels(Object.keys(ms)).map((m) => ({ model: m, ...ms[m] })) });
  function renderScores() {
    const live = L.summary.models || {}, lagged = L.summary.models_lagged || {};
    clear(scoreWrap);
    if (Object.keys(live).length) scoreWrap.append(scoreTable(live));
    else {
      const due = L.rows.filter((r) => r.strictly_live && r.y == null).map((r) => r.target_end_est).filter(Boolean).sort()[0];
      scoreWrap.append(note(`No strictly live forecast has matured yet${due ? `; the first outcomes are due around ${due}` : ''}. Scores appear here as they come in.`));
    }
    if (Object.keys(lagged).length) {
      scoreWrap.append(h('h4', { class: 'mwf-sub' }, 'Rows written after their target window had begun (lagging sources), kept apart'), scoreTable(lagged));
    }
  }

  const ledgerWrap = h('div');
  const tableSel = selectEl({ label: 'Rows', value: S.table, options: [{ value: 'all', label: 'all series' }, ...sids.map((s) => ({ value: s, label: s }))], onchange: (v) => { S.table = v; renderLedger(); } });
  function renderLedger() {
    const rows = L.rows.filter((r) => S.table === 'all' || r.task.startsWith(S.table + '-'));
    clear(ledgerWrap).append(sortableTable({ maxHeight: '440px', columns: [
      { key: 'origin', label: 'Origin', align: 'left' }, { key: 'task', label: 'Task', align: 'left' }, { key: 'model', label: 'Model', align: 'left' },
      { key: 'created_at', label: 'Written', fmt: day }, { key: 'strictly_live', label: 'Strictly live', fmt: (v) => (v ? '✓' : '–') },
      { key: 'q0.500', label: 'Median', fmt: g4 },
      { key: 'q0.050', label: '90% interval', fmt: (v, r) => `${g4(v)} – ${g4(r['q0.950'])}`, sort: false },
      { key: 'y', label: 'Outcome', fmt: g4 }, { key: 'hit90', label: 'In 90%?', fmt: (v) => (v == null ? 'open' : v ? 'yes' : 'MISS') },
      { key: 'crps_q', label: 'CRPS', fmt: g4 },
    ], rows }));
  }

  function draw() { renderKpis(); fCh.update(); renderLatest(); }

  el.append(
    card(null,
      note('A record, not yet a result. Every other tab is a historical walk-forward: out of sample, but the holdout lies in the past. Here the frozen models (same code, kernels and seed as the holdout) forecast the newest complete week of the open series, the forecast is written to an append-only ledger with a hash, and it is scored only when the outcome arrives. Treasury data are daily; EIA prices arrive with a lag of a week or more, so their rows are usually flagged as not strictly live. Fama/French returns (a month or more late) and licensed series are not part of the ledger.'),
      controls(field('Series', sidSel), field('Model', modelSel), field('Compare with', cmpSel))),
    kpis,
    card(['Latest forecast', 'levels: weekly history, then the median and 50% / 90% bands at h = 1, 5, 21 trading days'], fPlot),
    card(['The numbers', 'the latest origin, every model'], latestWrap),
    card(['Running scores', 'matured forecasts only'], scoreWrap,
      note('CRPS here is approximated from the 99 stored percentiles (quantile score); PIT is interpolated between them. A few dozen matured forecasts say little: the pre-registered holdout (2015–2026) is the evidence, the ledger is how it will be checked going forward.')),
    card(['Ledger', 'every row ever written'], controls(field('Rows', tableSel),
      h('a', { href: dataURL('downloads/live_forecasts.csv'), download: 'live_forecasts.csv' }, 'Download the full ledger (CSV, all 99 percentiles)')), ledgerWrap));
  syncModels();
  draw();
  renderScores();
  renderLedger();
  return { onTheme: () => fCh.update() };
}
