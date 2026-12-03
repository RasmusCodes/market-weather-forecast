// 11 Stress & sizing: US equity volatility since 1927 with stress onsets, the H4 event study (log predictive sd from
// week -12 to +6 around onsets, against placebo weeks), early-warning AUCs, and the H5 position-sizing results.
import { h, card, controls, segmented, note, grid, plotDiv, num, pct, signed, pval, sortableTable, simpleTable, verdict, clear } from '../ui.js';
import { chart, baseLayout, modelStyle, alpha, hline, vline } from '../plots.js';

export async function mount(el, ctx) {
  const [stress, sizing, hyp] = await Promise.all([ctx.getJSON('stress.json'), ctx.getJSON('sizing.json'), ctx.getJSON('hypotheses.json')]);
  const S = { rule: 'vol', stage: 'hist' };
  const RULE = { vol: 'volatility onsets', dd: 'drawdown onsets' };
  const MEAS_LABEL = { garch: 'GARCH', gp: 'GP (total sd)', gp_epistemic: 'GP epistemic sd', hetgp: 'heteroscedastic GP', blr: 'Bayesian regression', naive: 'naive' };

  // ------------------------------------------------------------------ volatility history
  const vw = stress.vol_weekly;
  const idxOf = new Map(vw.dates.map((d, i) => [d, i]));
  const nearest = (d) => {
    if (idxOf.has(d)) return idxOf.get(d);
    let lo = 0, hi = vw.dates.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (vw.dates[mid] < d) lo = mid + 1; else hi = mid; }
    return lo;
  };
  const volPlot = plotDiv('lg');
  chart(volPlot, (t) => {
    const mk = (dates, kind) => {
      const hold = new Set(stress.holdout[kind].events);
      const pts = dates.map((d) => ({ d, i: nearest(d), h: hold.has(d) }));
      const sym = kind === 'vol' ? 'triangle-down' : 'diamond';
      const col = kind === 'vol' ? t.c[1] : t.c[6];
      const mult = kind === 'vol' ? 1.35 : 1.8;
      return [true, false].map((inHold) => {
        const ps = pts.filter((p) => p.h === inHold);
        return { x: ps.map((p) => p.d), y: ps.map((p) => vw.values[p.i] * mult), type: 'scatter', mode: 'markers', name: `${kind === 'vol' ? 'volatility' : 'drawdown'} onset${inHold ? ' (holdout)' : ' (outside holdout)'}`,
          marker: { symbol: inHold ? sym : `${sym}-open`, size: 8, color: col, line: { width: 1.2, color: inHold ? t.surface : col } }, hovertemplate: `${kind} onset %{x}<extra></extra>` };
      });
    };
    return {
      data: [
        { x: vw.dates, y: vw.values, type: 'scatter', mode: 'lines', line: { color: t.ink2, width: 1 }, name: '21-day realised vol, annualised', hovertemplate: '%{x}: %{y:.1f}%<extra></extra>' },
        ...mk(stress.onsets_all.vol, 'vol'), ...mk(stress.onsets_all.dd, 'dd'),
      ],
      layout: baseLayout(t, {
        margin: { t: 44 }, xaxis: { type: 'date' }, yaxis: { type: 'log', title: { text: 'realised volatility, % (log scale)' }, tickvals: [2, 5, 10, 20, 50, 100, 200], ticktext: ['2', '5', '10', '20', '50', '100', '200'] },
        shapes: [
          { type: 'rect', yref: 'paper', y0: 0, y1: 1, x0: '1936-01-01', x1: '1999-12-31', fillcolor: alpha(t.c[0], 0.06), line: { width: 0 }, layer: 'below' },
          { type: 'rect', yref: 'paper', y0: 0, y1: 1, x0: '2015-01-01', x1: vw.dates[vw.dates.length - 1], fillcolor: alpha(t.c[0], 0.06), line: { width: 0 }, layer: 'below' },
        ],
        annotations: [
          { x: '1968-01-01', y: 0.02, yref: 'paper', text: 'history holdout 1936–1999', showarrow: false, font: { size: 10, color: t.muted }, yanchor: 'bottom' },
          { x: '2007-06-01', y: 0.02, yref: 'paper', text: 'dev', showarrow: false, font: { size: 10, color: t.muted }, yanchor: 'bottom' },
          { x: '2020-06-01', y: 0.02, yref: 'paper', text: 'test', showarrow: false, font: { size: 10, color: t.muted }, yanchor: 'bottom' },
        ],
      }),
    };
  });

  // ------------------------------------------------------------------ event study small multiples
  const ruleSeg = segmented({ label: 'Onset rule', value: S.rule, options: [{ value: 'vol', label: 'volatility rule' }, { value: 'dd', label: 'drawdown rule' }], onchange: (v) => { S.rule = v; esCharts.forEach((c) => c.update()); aucCh.update(); renderAuc(); } });
  const H = () => stress.holdout[S.rule];
  const range = () => {
    let lo = 0, hi = 0;
    for (const r of H().event_study) {
      for (const p of r.path) if (Number.isFinite(p.mean)) { lo = Math.min(lo, p.mean); hi = Math.max(hi, p.mean); }
      const b = 1.96 * r.placebo_sd / Math.sqrt(r.n_events);
      lo = Math.min(lo, r.placebo_mean - b); hi = Math.max(hi, r.placebo_mean + b);
    }
    const pad = 0.08 * (hi - lo || 1);
    return [lo - pad, hi + pad];
  };
  const measures = H().event_study.map((r) => r.measure);
  const esCharts = [];
  const esDivs = measures.map((m) => {
    const div = plotDiv('xs');
    esCharts.push(chart(div, (t) => {
      const r = H().event_study.find((x) => x.measure === m);
      if (!r) return null;
      const st = modelStyle(m, t);
      const b = 1.96 * r.placebo_sd / Math.sqrt(r.n_events);
      const sigp = r.p_holm < 0.05;
      return {
        data: [{ x: r.path.map((p) => p.week), y: r.path.map((p) => p.mean), type: 'scatter', mode: 'lines+markers', line: { color: st.color, width: 2, dash: st.dash === 'dot' ? 'dot' : 'solid' }, marker: { size: 4 }, name: m, hovertemplate: 'week %{x}: %{y:+.3f}<extra></extra>', showlegend: false }],
        layout: baseLayout(t, {
          margin: { l: 40, r: 6, t: 36, b: 28 }, showlegend: false,
          title: { text: `${MEAS_LABEL[m] || m}${sigp ? ' · rises' : ''}`, font: { size: 11.5, color: t.ink, family: t.sans }, x: 0.01, xanchor: 'left', y: 0.97 },
          xaxis: { range: [-12.5, 6.5], dtick: 3, title: { text: 'weeks from onset' } }, yaxis: { range: range(), tickformat: '+.2f' },
          shapes: [
            { type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: r.placebo_mean - b, y1: r.placebo_mean + b, fillcolor: alpha(t.neutral, 0.2), line: { width: 0 }, layer: 'below' },
            hline(0, t, { dash: 'solid', color: t.ruleStrong }), vline(-9, t), vline(-1, t), vline(0, t, { dash: 'solid', color: t.ruleStrong }),
          ],
          annotations: [{ xref: 'paper', yref: 'paper', x: 0.01, y: 1.0, xanchor: 'left', yanchor: 'bottom', showarrow: false, align: 'left',
            text: `Δ8w ${signed(r.mean_change, 3)} · p ${pval(r.pvalue, { mc: true })} · Holm ${pval(r.p_holm, { mc: true })}`, font: { size: 10, color: t.muted, family: t.mono } }],
        }),
      };
    }));
    return div;
  });

  // ------------------------------------------------------------------ early warning
  const aucPlot = plotDiv('sm');
  const aucCh = chart(aucPlot, (t) => {
    const rows = [...H().early_warning].reverse();
    const rv = rows.find((r) => /realized_vol/.test(r.signal));
    return {
      data: [{
        type: 'scatter', mode: 'markers', y: rows.map((r) => r.signal.replace(' (benchmark)', ' (bench.)')), x: rows.map((r) => r.auc),
        error_x: { type: 'data', symmetric: false, array: rows.map((r) => r.ci_high - r.auc), arrayminus: rows.map((r) => r.auc - r.ci_low), color: t.muted, thickness: 1.2, width: 4 },
        marker: { size: 9, color: rows.map((r) => modelStyle(r.signal.replace(' (benchmark)', ''), t).color), line: { color: t.surface, width: 1 } },
        hovertemplate: '%{y}: AUC %{x:.3f}<extra></extra>', showlegend: false,
      }],
      layout: baseLayout(t, { margin: { l: 130, t: 10 }, xaxis: { title: { text: 'AUC of the 8-week change, onset within 4 weeks (95% bootstrap CI)' }, range: [0.35, 0.9] }, yaxis: { tickfont: { family: t.mono, size: 10, color: t.ink2 } },
        shapes: [rv ? vline(rv.auc, t, { dash: 'dash', color: t.ink2 }) : null, vline(0.5, t, { dash: 'dot' })].filter(Boolean), showlegend: false }),
    };
  });
  const aucTable = h('div');
  function renderAuc() {
    const rv = H().early_warning.find((r) => /realized_vol/.test(r.signal));
    const es = new Map(H().event_study.map((r) => [r.measure, r]));
    clear(aucTable).append(simpleTable(['signal', 'Δ8w (event − placebo)', 'Holm p (rise)', 'AUC', '95% CI', 'rises', 'adds warning'],
      H().early_warning.map((r) => {
        const e = es.get(r.signal);
        const isRv = /realized_vol/.test(r.signal);
        return [r.signal, e ? signed(e.mean_change - e.placebo_mean, 3) : '–', e ? pval(e.p_holm, { mc: true }) : '–', num(r.auc, 3), `[${num(r.ci_low, 3)}, ${num(r.ci_high, 3)}]`,
          e ? verdict(e.p_holm < 0.05 ? 'ok' : 'no', e.p_holm < 0.05 ? 'yes' : 'no') : '–',
          isRv ? 'benchmark' : verdict(rv && r.ci_low > rv.auc ? 'ok' : 'no', rv && r.ci_low > rv.auc ? 'yes' : 'no')];
      }), { left: [5, 6] }));
  }

  // ------------------------------------------------------------------ sizing
  const stageSeg = segmented({ label: 'Stage', value: S.stage, options: [{ value: 'hist', label: '1936–1999 (primary)' }, { value: 'test', label: '2015–2026 (confirmation)' }], onchange: (v) => { S.stage = v; eqCh.update(); renderSizing(); } });
  const eqPlot = plotDiv('lg');
  const eqCh = chart(eqPlot, (t) => {
    const st = sizing.stages[S.stage];
    return {
      data: Object.entries(st.curves).map(([rule, c]) => {
        const s = modelStyle(rule, t);
        return { x: st.dates, y: c.wealth, type: 'scatter', mode: 'lines', line: { color: s.color, width: rule === 'constant' ? 2.2 : 1.4, dash: s.dash }, name: rule, hovertemplate: `${rule} %{x}: %{y:.3f}<extra></extra>` };
      }),
      layout: baseLayout(t, { margin: { t: 54 }, xaxis: { type: 'date' }, yaxis: { type: 'log', title: { text: 'wealth (log scale), net of 2 bp per unit turnover' } }, hovermode: 'x unified' }),
    };
  });
  const sizeTable = h('div');
  const testTable = h('div');
  function renderSizing() {
    const rows = sizing.stages[S.stage].table;
    clear(sizeTable).append(sortableTable({
      columns: [
        { key: 'rule', label: 'rule', align: 'left' },
        { key: 'ann_return', label: 'return p.a.', fmt: (v) => pct(v, 1) },
        { key: 'ann_vol', label: 'vol p.a.', fmt: (v) => pct(v, 1) },
        { key: 'sharpe', label: 'Sharpe', fmt: (v) => num(v, 3), defaultDir: -1 },
        { key: 'max_dd', label: 'max DD', fmt: (v) => pct(v, 1) },
        { key: 'avg_w', label: 'avg weight', fmt: (v) => num(v, 2) },
        { key: 'turnover_pa', label: 'turnover p.a.', fmt: (v) => num(v, 2) },
        { key: 'dSharpe_vs_constant', label: 'Δ Sharpe vs const.', fmt: (v) => (v == null ? '–' : signed(v, 3)) },
        { key: 'ci_low', label: '95% CI', fmt: (v, r) => (v == null ? '–' : `[${signed(r.ci_low, 3)}, ${signed(r.ci_high, 3)}]`), sort: false },
        { key: 'p_two_sided', label: 'p', fmt: (v) => pval(v) },
      ],
      rows, sortKey: 'sharpe', sortDir: -1,
    }));
    const T = (key) => hyp.H5[key].tests;
    const st = S.stage;
    clear(testTable).append(simpleTable(['test', 'comparison', 'Δ Sharpe (2 bp)', '95% CI', 'p', 'Holm p', 'Δ Sharpe (10 bp)', 'Holm p (10 bp)', 'verdict'],
      ['H5a', 'H5b', 'H5c'].map((k) => {
        const a = T(`${st}_cost2`)[k], b = T(`${st}_cost10`)[k];
        return [k, `${a.a} − ${a.b}`, signed(a.diff, 3), `[${signed(a.ci_low, 3)}, ${signed(a.ci_high, 3)}]`, pval(a.p), pval(a.p_holm), signed(b.diff, 3), pval(b.p_holm),
          verdict(a.p_holm < 0.05 ? 'ok' : 'no', a.p_holm < 0.05 ? (a.diff > 0 ? `${a.a} better` : `${a.b} better`) : 'no difference')];
      }), { left: [1, 8] }));
  }

  el.append(
    card(['US equity market volatility since 1927', 'weekly, 21-day realised, with stress onsets'], volPlot,
      note('Onsets are dated with information available at each weekly origin: the volatility rule fires when 21-day volatility exceeds 1.75× its trailing 52-week median after 13 calm weeks; the drawdown rule when the market is 15% below its trailing one-year high after 26 weeks with drawdowns under 5%. Filled markers: events in the holdout (1936–1999 and 2015–2026) used for H4.')),
    card(['H4 event study', 'mean change of log predictive sd (21-day return) relative to week −9'],
      controls(h('div', { class: 'mwf-field' }, h('label', null, 'Onset rule'), ruleSeg.el)),
      h('div', { class: 'mwf-grid mwf-g3' }, ...esDivs),
      note('Lines: mean over events of u(t₀ + k) − u(t₀ − 9), where u is the log predictive standard deviation of the model’s 21-day return forecast. The test statistic is the 8-week change at week −1 (dotted lines at −9 and −1), compared with placebo weeks at least 26 weeks from any onset (one-sided Monte Carlo p, Holm across the six measures). Grey band: placebo mean ± 1.96 sd/√n, the normal-approximation null range of the event mean.')),
    grid('mwf-g2',
      card(['Early warning', 'AUC vs the realised-volatility benchmark (dashed)'], aucPlot),
      card(['H4 decision table', 'rises = Holm p < 0.05; adds warning = AUC CI above the benchmark AUC'], aucTable)),
    card(['H5: sizing with forecast uncertainty', 'EQ-chg-h5, weekly rebalancing'],
      controls(h('div', { class: 'mwf-field' }, h('label', null, 'Stage'), stageSeg.el)),
      eqPlot,
      note('vt:X = volatility targeting with model X’s predictive sd; kelly:X = Kelly fraction from X’s predictive mean and variance (capped at 2); constant = always fully invested. Costs 2 bp per unit turnover (10 bp in the tests table).')),
    grid('mwf-g2',
      card(['Rules', 'net of 2 bp; Δ Sharpe with a stationary-bootstrap CI'], sizeTable),
      card(['Pre-registered tests', 'Holm over H5a–c; primary = 1936–1999, confirmation = same sign 2015–2026'], testTable)));
  renderAuc();
  renderSizing();
  return {};
}
