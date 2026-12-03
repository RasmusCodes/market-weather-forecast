// 12 Panels: semiconductor revenue growth (SEC filings; GP vs regression vs company guidance) and S&P 500 earnings
// (Compustat ROA, licensed: derived statistics only). P1 and P2 results.
import { h, card, controls, segmented, checkbox, note, grid, plotDiv, num, pct, spct, g4, pval, kpi, sortableTable, simpleTable, verdict, licBadge, clear } from '../ui.js';
import { chart, baseLayout, modelStyle, alpha } from '../plots.js';

export async function mount(el, ctx) {
  const [panels, metrics, hyp] = await Promise.all([ctx.getJSON('panels.json'), ctx.getJSON('metrics.json'), ctx.getJSON('hypotheses.json')]);
  const P = hyp.P;
  const S = { stage: 'test', extra: false };

  // category labels must not look numeric (Plotly would read '1980' as a category index)
  const label = (key, per) => (key === 'roa' ? `FY${per}` : per);
  const lineChart = (div, key, base, extraModels, stageStart, ytitle) => chart(div, (t) => {
    const p = panels[key];
    const ms = [...base, ...(S.extra ? extraModels : [])].filter((m) => p.crps[m]);
    const xs = p.periods.map((per) => label(key, per));
    stageStart = label(key, stageStart.replace(/^FY/, ''));
    return {
      data: ms.map((m) => { const s = modelStyle(m, t); return { x: xs, y: p.crps[m], type: 'scatter', mode: 'lines+markers', line: { color: s.color, width: m === 'gp' ? 2.2 : 1.5, dash: s.dash }, marker: { size: 4 }, name: m, connectgaps: false, hovertemplate: `${m} %{x}: %{y:.4f}<extra></extra>` }; }),
      layout: baseLayout(t, {
        margin: { t: 40 }, xaxis: { type: 'category', tickangle: -45, nticks: 14 }, yaxis: { title: { text: ytitle }, rangemode: 'tozero' }, hovermode: 'x unified',
        shapes: [{ type: 'rect', yref: 'paper', y0: 0, y1: 1, x0: stageStart, x1: xs[xs.length - 1], fillcolor: alpha(t.c[0], 0.06), line: { width: 0 }, layer: 'below' }],
        annotations: [{ x: stageStart, y: 1, yref: 'paper', xanchor: 'left', yanchor: 'top', text: ' test stage', showarrow: false, font: { size: 10, color: t.muted } }],
      }),
    };
  });

  const extraCb = checkbox({ label: 'show naive, OLS, rolling and gp + conformal too', checked: S.extra, onchange: (v) => { S.extra = v; semCh.update(); roaCh.update(); } });
  const semPlot = plotDiv('');
  const semCh = lineChart(semPlot, 'semis', ['gp', 'blr', 'guidance', 'guidance+cp'], ['naive', 'ols', 'rolling', 'gp+cp'], '2021Q1', 'mean CRPS of next-quarter revenue growth');
  const roaPlot = plotDiv('');
  const roaCh = lineChart(roaPlot, 'roa', ['gp', 'blr', 'ols', 'naive'], ['rolling', 'gp+cp'], '2005', 'mean CRPS of next-year ROA');

  const stageSeg = segmented({ label: 'Stage', value: S.stage, options: [{ value: 'dev', label: 'dev' }, { value: 'test', label: 'test (holdout)' }], onchange: (v) => { S.stage = v; renderTable(); } });
  const tableWrap = h('div');
  function renderTable() {
    const rows = metrics[`${S.stage}_panels`];
    clear(tableWrap).append(sortableTable({
      columns: [
        { key: 'table', label: 'panel', align: 'left', fmt: (v) => (v.startsWith('roa') ? `${v} †` : v) },
        { key: 'model', label: 'model', align: 'left' },
        { key: 'crps', label: 'CRPS', fmt: g4 },
        { key: 'skill_vs_naive', label: 'skill vs naive', fmt: (v) => spct(v, 1), defaultDir: -1 },
        { key: 'dm_vs_best_simple_p', label: 'DM p vs OLS', fmt: (v) => pval(v) },
        { key: 'cov50', label: 'cov50', fmt: (v) => num(v, 3) },
        { key: 'cov90', label: 'cov90', fmt: (v) => num(v, 3) },
        { key: 'cov95', label: 'cov95', fmt: (v) => num(v, 3) },
        { key: 'width90', label: 'width90', fmt: g4 },
        { key: 'pit_mean', label: 'PIT mean', fmt: (v) => num(v, 3) },
        { key: 'ks_p', label: 'KS p', fmt: (v) => pval(v) },
        { key: 'n', label: 'rows' },
        { key: 'periods', label: 'periods' },
      ],
      rows, sortKey: 'table', rowClass: (r) => (r.model === 'gp' ? 'sel' : null),
    }));
  }

  const pRows = [['P1', 'guidance + conformal vs gp, guided quarters (one-sided)', P.P1_guidance_cp_vs_gp, 'p_a_better'],
    ['P1 extra', 'guidance midpoint vs gp (exploratory)', P.P1_extra_guidance_vs_gp, 'p_a_better'],
    ['P2 semis', 'gp vs blr, semiconductors (two-sided)', P.P2_semis_gp_vs_blr, 'p_two'],
    ['P2 ROA †', 'gp vs blr, S&P 500 ROA (two-sided)', P.P2_roa_gp_vs_blr, 'p_two']];
  const pTable = simpleTable(['test', 'comparison', 'CRPS a', 'CRPS b', 'skill', 'DM', 'p', 'rows / periods', 'verdict'],
    pRows.map(([id, txt, r, pk]) => [id, txt, g4(r.crps_a), g4(r.crps_b), spct(r.skill, 1), num(r.dm, 2), pval(r[pk]), `${r.n_rows} / ${r.n_periods}`,
      verdict(r[pk] < 0.05 ? 'ok' : 'no', r[pk] < 0.05 ? (r.skill > 0 ? `${r.a} better` : `${r.b} better`) : 'no difference')]), { left: [1, 8], cls: 'wrap' });

  el.append(
    h('div', { class: 'mwf-kpis' },
      kpi('guidance beat rate, test', pct(panels.semis.guidance_beat_rate_test, 1), 'realised revenue above the guidance midpoint'),
      kpi('P1 guidance + CP vs gp', spct(P.P1_guidance_cp_vs_gp.skill, 0), `CRPS skill, p ${pval(P.P1_guidance_cp_vs_gp.p_a_better)}`),
      kpi('P2 semis gp vs blr', spct(P.P2_semis_gp_vs_blr.skill, 1), `p ${pval(P.P2_semis_gp_vs_blr.p_two)}`),
      kpi('P2 ROA gp vs blr', spct(P.P2_roa_gp_vs_blr.skill, 1), `p ${pval(P.P2_roa_gp_vs_blr.p_two)}`)),
    card(null, controls(extraCb.el), note('Panels are evaluated per period (quarter or fiscal year); Diebold-Mariano tests use the period-averaged CRPS. Guidance is the company’s own revenue guidance midpoint; guidance + CP adds conformal intervals calibrated on past guidance errors.')),
    grid('mwf-g2',
      card(['Semiconductor revenue growth', '49 US companies, per-quarter mean CRPS'], semPlot,
        note('Company guidance is far sharper than any statistical model: management knows the order book. Companies beat their own guidance midpoint in most guided quarters (beat rate above); conformal calibration on past guidance errors turns the midpoint into a calibrated predictive distribution.')),
      card(['S&P 500 return on assets', 'per fiscal year, mean CRPS'], roaPlot,
        h('p', { class: 'mwf-note' }, licBadge(), ' Compustat fundamentals are licensed: only per-year CRPS is shown. Point-in-time S&P 500 membership.'))),
    card(['Pre-registered panel tests', 'test stage'], pTable),
    card(['Panel metrics', 'sortable'], controls(h('div', { class: 'mwf-field' }, h('label', null, 'Stage'), stageSeg.el)), tableWrap));
  renderTable();
  return {};
}
