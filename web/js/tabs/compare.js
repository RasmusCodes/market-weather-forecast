// 07 Model comparison: CRPS skill heatmap (tasks x models), a sortable metrics table with DM tests, coverage and PIT
// tests, the pre-registered H1 table (Holm) and the development-stage kernel study.
import { h, card, controls, field, selectEl, segmented, note, grid, plotDiv, num, pct, spct, g4, pval, sortableTable, clear, licBadge } from '../ui.js';
import { chart, baseLayout, divScale, seqScale, sortModels } from '../plots.js';
import { taskTick } from '../data.js';
import { SHORT } from '../kernelui.js';

export async function mount(el, ctx) {
  const { meta } = ctx;
  const [metrics, hyp] = await Promise.all([ctx.getJSON('metrics.json'), ctx.getJSON('hypotheses.json')]);
  const S = { stage: 'test', task: 'all', kfam: 'gp', kval: 'skill' };

  const rowsOf = () => metrics[`${S.stage}_main`];
  const stageSeg = segmented({ label: 'Stage', value: S.stage, options: [{ value: 'dev', label: 'dev 2000–14' }, { value: 'test', label: 'test 2015–26 (holdout)' }, { value: 'hist', label: 'hist 1936–99 (holdout)' }], onchange: (v) => { S.stage = v; refreshTaskSel(); hm.update(); renderTable(); renderH1(); } });

  // ------------------------------------------------------------------ heatmap
  const hmPlot = plotDiv('tall');
  const hm = chart(hmPlot, (t) => {
    const rows = rowsOf();
    const tasks = meta.sortTasks([...new Set(rows.map((r) => r.task))]).reverse();
    const models = sortModels([...new Set(rows.map((r) => r.model))]);
    const lookup = new Map(rows.map((r) => [`${r.task}|${r.model}`, r]));
    const z = tasks.map((tk) => models.map((m) => { const r = lookup.get(`${tk}|${m}`); return r && Number.isFinite(r.skill_vs_naive) ? r.skill_vs_naive : null; }));
    const text = z.map((row) => row.map((v) => (v == null ? '' : (v * 100).toFixed(1))));
    const cd = tasks.map((tk) => models.map((m) => { const r = lookup.get(`${tk}|${m}`); return r ? [r.crps, r.dm_vs_naive_p, r.n] : [null, null, null]; }));
    return {
      data: [{
        type: 'heatmap', x: models, y: tasks.map((tk) => taskTick(meta, tk)), z, text, customdata: cd,
        texttemplate: '%{text}', textfont: { family: t.mono, size: 9 },
        colorscale: divScale(t), zmid: 0, zmin: -0.2, zmax: 0.2, xgap: 1, ygap: 1,
        colorbar: { thickness: 8, outlinewidth: 0, tickformat: '.0%', tickfont: { family: t.mono, size: 9, color: t.muted }, title: { text: 'skill', font: { size: 10, color: t.muted } } },
        hovertemplate: '%{y} · %{x}<br>skill vs naive %{z:.2%}<br>CRPS %{customdata[0]:.4g}, DM p %{customdata[1]:.3g}, n %{customdata[2]}<extra></extra>',
        hoverongaps: false,
      }],
      layout: baseLayout(t, { margin: { l: 110, r: 8, t: 8, b: 70 }, xaxis: { tickangle: -40, showgrid: false, ticks: '', side: 'bottom', tickfont: { family: t.mono, size: 10, color: t.ink2 } }, yaxis: { showgrid: false, ticks: '', tickfont: { family: t.mono, size: 10, color: t.ink2 } }, showlegend: false, plot_bgcolor: t.surface2 }),
    };
  });

  // ------------------------------------------------------------------ metrics table
  const taskSel = selectEl({ label: 'Task', value: S.task, options: [], onchange: (v) => { S.task = v; renderTable(); } });
  function refreshTaskSel() {
    const tasks = meta.sortTasks([...new Set(rowsOf().map((r) => r.task))]);
    clear(taskSel).append(h('option', { value: 'all' }, 'all tasks'), ...tasks.map((tk) => h('option', { value: tk }, `${tk}${meta.isLicensed(tk) ? ' † licensed' : ''}`)));
    if (S.task !== 'all' && !tasks.includes(S.task)) S.task = 'all';
    taskSel.value = S.task;
  }
  const tableWrap = h('div');
  const sig = (v) => (v != null && v < 0.05 ? 'sig' : '');
  function renderTable() {
    let rows = rowsOf();
    if (S.task !== 'all') rows = rows.filter((r) => r.task === S.task);
    const cols = [
      ...(S.task === 'all' ? [{ key: 'task', label: 'task', align: 'left', fmt: (v) => taskTick(meta, v) }] : []),
      { key: 'model', label: 'model', align: 'left' },
      { key: 'crps', label: 'CRPS', fmt: g4, title: 'mean CRPS (lower is better)' },
      { key: 'skill_vs_naive', label: 'skill', fmt: (v) => spct(v, 1), title: '1 − CRPS / CRPS(naive)', defaultDir: -1 },
      { key: 'dm_vs_naive_p', label: 'DM p naive', fmt: (v) => pval(v), cls: sig, title: 'two-sided Diebold-Mariano p vs naive (Newey-West)' },
      { key: 'best_simple', label: 'best simple', align: 'left' },
      { key: 'dm_vs_best_simple_p', label: 'DM p best', fmt: (v) => pval(v), cls: sig, title: 'two-sided DM p vs the pre-registered best simple model' },
      { key: 'cov50', label: 'cov50', fmt: (v) => num(v, 3) },
      { key: 'cov80', label: 'cov80', fmt: (v) => num(v, 3) },
      { key: 'cov90', label: 'cov90', fmt: (v) => num(v, 3) },
      { key: 'cov95', label: 'cov95', fmt: (v) => num(v, 3) },
      { key: 'width90', label: 'width90', fmt: g4 },
      { key: 'is90', label: 'IS90', fmt: g4, title: 'interval score at 90%' },
      { key: 'kupiec90_p', label: 'Kupiec p', fmt: (v) => pval(v), cls: sig },
      { key: 'indep90_p', label: 'indep. p', fmt: (v) => pval(v), cls: sig, title: 'Christoffersen independence of 90% misses' },
      { key: 'ks_p', label: 'KS p', fmt: (v) => pval(v), cls: sig, title: 'Kolmogorov-Smirnov test of PIT uniformity' },
      { key: 'berkowitz_p', label: 'Berkowitz p', fmt: (v) => pval(v), cls: sig },
      { key: 'pit_mean', label: 'PIT mean', fmt: (v) => num(v, 3) },
      { key: 'logscore', label: 'log score', fmt: g4 },
      { key: 'qlike', label: 'QLIKE', fmt: g4 },
      { key: 'n', label: 'n' },
    ];
    clear(tableWrap).append(sortableTable({ columns: cols, rows, sortKey: S.task === 'all' ? 'task' : 'crps', maxHeight: '460px', rowClass: (r) => (r.model === 'gp' ? 'sel' : null) }));
  }

  // ------------------------------------------------------------------ H1
  const h1Wrap = h('div');
  function renderH1() {
    const key = S.stage === 'hist' ? 'H1_hist' : 'H1_test';
    const rows = hyp[key];
    clear(h1Wrap).append(
      S.stage === 'dev' ? note('H1 is evaluated on the holdout stages only; showing the test stage.') : null,
      sortableTable({
        columns: [
          { key: 'task', label: 'task', align: 'left', fmt: (v) => taskTick(meta, v) },
          { key: 'b', label: 'benchmark', align: 'left' },
          { key: 'crps_a', label: 'CRPS gp', fmt: g4 },
          { key: 'crps_b', label: 'CRPS bench', fmt: g4 },
          { key: 'skill', label: 'skill', fmt: (v) => spct(v, 1), defaultDir: -1 },
          { key: 'dm', label: 'DM stat', fmt: (v) => num(v, 2) },
          { key: 'p_a_better', label: 'p (gp better)', fmt: (v) => pval(v), title: 'one-sided DM p that gp has lower CRPS' },
          { key: 'p_holm', label: 'Holm p', fmt: (v) => pval(v), cls: sig },
          { key: 'win', label: 'win', fmt: (v) => (v ? '✓ win' : '–'), cls: (v) => (v ? 'strong' : '') },
          { key: 'gp_vs_blr_skill', label: 'vs blr skill', fmt: (v) => spct(v, 1), title: 'H1b: gp vs Bayesian linear regression' },
          { key: 'gp_vs_blr_p_holm', label: 'vs blr Holm p', fmt: (v) => pval(v), cls: sig },
          { key: 'n', label: 'n', fmt: (v, r) => String(r.n ?? r.n_rows ?? '–') },
        ],
        rows, sortKey: 'skill', sortDir: -1, rowClass: (r) => (r.win ? 'sel' : null),
      }));
  }

  // ------------------------------------------------------------------ kernel study
  const kfamSeg = segmented({ label: 'GP family', value: S.kfam, options: [{ value: 'gp', label: 'feature GP (gp)' }, { value: 'gpt', label: 'time GP (gp_time)' }], onchange: (v) => { S.kfam = v; kCh.update(); renderKSum(); } });
  const kvalSeg = segmented({ label: 'Show', value: S.kval, options: [{ value: 'skill', label: 'skill vs naive' }, { value: 'rank', label: 'rank' }], onchange: (v) => { S.kval = v; kCh.update(); } });
  const kPlot = plotDiv('tall');
  const kCh = chart(kPlot, (t) => {
    const rows = metrics.dev_kernels.filter((r) => r.family === S.kfam);
    const tasks = meta.sortTasks([...new Set(rows.map((r) => r.task))]).reverse();
    const kernels = [...new Set(rows.map((r) => r.kernel))];
    const sumKey = S.kfam === 'gp' ? 'gp' : 'gp_time';
    const order = (meta.kernel_summary[sumKey] || []).map((r) => r.kernel);
    kernels.sort((a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99));
    const look = new Map(rows.map((r) => [`${r.task}|${r.kernel}`, r]));
    const val = (r) => (!r ? null : S.kval === 'rank' ? r.rank : r.skill_vs_naive);
    const z = tasks.map((tk) => kernels.map((k) => val(look.get(`${tk}|${k}`))));
    const isRank = S.kval === 'rank';
    return {
      data: [{
        type: 'heatmap', x: kernels.map((k) => SHORT[k] || k), y: tasks.map((tk) => taskTick(meta, tk)), z,
        text: z.map((r) => r.map((v) => (v == null ? '' : isRank ? String(v) : (v * 100).toFixed(1)))), texttemplate: '%{text}', textfont: { family: t.mono, size: 9 },
        colorscale: isRank ? seqScale(t).map(([p, c]) => [1 - p, c]).reverse() : divScale(t), // rank 1 = strongest colour
        zmid: isRank ? undefined : 0, zmin: isRank ? 1 : -0.3, zmax: isRank ? kernels.length : 0.3, xgap: 1, ygap: 1,
        colorbar: { thickness: 8, outlinewidth: 0, tickfont: { family: t.mono, size: 9, color: t.muted }, tickformat: isRank ? 'd' : '.0%' },
        hovertemplate: `%{y} · %{x}<br>${isRank ? 'rank %{z}' : 'skill vs naive %{z:.2%}'}<extra></extra>`, hoverongaps: false,
      }],
      layout: baseLayout(t, { margin: { l: 110, r: 8, t: 8, b: 40 }, xaxis: { showgrid: false, ticks: '', tickfont: { family: t.mono, size: 10, color: t.ink2 } }, yaxis: { showgrid: false, ticks: '', tickfont: { family: t.mono, size: 10, color: t.ink2 } }, showlegend: false, plot_bgcolor: t.surface2 }),
    };
  });
  const kSum = h('div');
  function renderKSum() {
    const key = S.kfam === 'gp' ? 'gp' : 'gp_time';
    const chosen = S.kfam === 'gp' ? meta.config.gp_kernel : meta.config.gp_time_kernel;
    clear(kSum).append(sortableTable({
      columns: [
        { key: 'kernel', label: 'kernel', align: 'left', fmt: (v) => `${SHORT[v] || v}${v === chosen ? ' ← chosen' : ''}` },
        { key: 'avg_rank', label: 'avg rank', fmt: (v) => num(v, 2) },
        { key: 'mean_skill', label: 'mean skill', fmt: (v) => spct(v, 2) },
        { key: 'wins', label: 'wins' },
        { key: 'n_tasks', label: 'tasks' },
      ],
      rows: meta.kernel_summary[key] || [], sortKey: 'avg_rank', rowClass: (r) => (r.kernel === chosen ? 'sel' : null),
    }));
  }

  el.append(
    card(null, controls(h('div', { class: 'mwf-field' }, h('label', null, 'Stage'), stageSeg.el)),
      note('CRPS skill = 1 − CRPS(model) / CRPS(naive) on the common origins of each task; positive is better than the random walk with an empirical spread. Diebold-Mariano tests use Newey-West lags ⌈h/5⌉. † licensed data: derived statistics only.')),
    card(['CRPS skill vs naive', 'tasks × models, % (colour capped at ±20%)'], h('div', { class: 'mwf-scroll-x' }, hmPlot)),
    card(['Metrics', 'sortable; gp highlighted; p < 0.05 in bold'], controls(field('Task', taskSel)), tableWrap),
    card(['H1: gp vs the pre-registered best simple model', 'one-sided DM, Holm across tasks'], h1Wrap,
      note('Benchmarks are fixed in the pre-registration (Appendix A): the lowest development-stage CRPS among naive, rolling, AR/HAR, GARCH and EWMA (panels: naive, rolling, OLS). H1b compares gp with blr on the same features (two-sided, Holm).')),
    grid('mwf-gside',
      card(['Kernel study (development stage)', 'how the kernels were chosen'], controls(h('div', { class: 'mwf-field' }, h('label', null, 'GP family'), kfamSeg.el), h('div', { class: 'mwf-field' }, h('label', null, 'Show'), kvalSeg.el)), h('div', { class: 'mwf-scroll-x' }, kPlot)),
      card(['Kernel summary', 'rule: lowest average CRPS rank'], kSum, note(meta.config.rule, '. Ranks are within each task (1 = lowest CRPS).'))));
  refreshTaskSel();
  renderTable();
  renderH1();
  renderKSum();
  return {};
}
