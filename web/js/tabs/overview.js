// 01 Overview: the question, headline holdout results (hypotheses.json), data sources, stages, pre-registration.
import { h, card, kpi, num, pct, spct, signed, pval, simpleTable, verdict, licBadge, prose, grid, plotDiv, note } from '../ui.js';
import { chart, baseLayout, hline } from '../plots.js';
import { REPO, taskTick } from '../data.js';

export async function mount(el, ctx) {
  const { meta } = ctx;
  const hyp = await ctx.getJSON('hypotheses.json');
  const commit = hyp.preregistration_commit || meta.preregistration_commit;
  const commitURL = `${REPO}/commit/${commit}`;

  // ------------------------------------------------------------------ H1
  const h1 = hyp.H1_test, h1h = hyp.H1_hist;
  const wins = h1.filter((r) => r.win), better = h1.filter((r) => r.skill > 0), worseSig = h1.filter((r) => r.skill < 0 && r.p_two < 0.05);
  const winsH = h1h.filter((r) => r.win);
  const blrSig = h1.filter((r) => r.gp_vs_blr_p_holm != null && r.gp_vs_blr_p_holm < 0.05);
  const blrSigH = h1h.filter((r) => r.gp_vs_blr_p_holm != null && r.gp_vs_blr_p_holm < 0.05);
  const names = (rs) => rs.map((r) => r.task).join(', ') || 'none';

  // ------------------------------------------------------------------ H3
  const s3 = hyp.H3.summary;
  // ------------------------------------------------------------------ H4
  const h4 = (rule) => {
    const H = hyp.H4[rule];
    const rv = H.early_warning.find((r) => /realized_vol/.test(r.signal));
    return {
      n: H.n_events,
      rises: H.event_study.filter((r) => r.p_holm < 0.05).map((r) => r.measure),
      flat: H.event_study.filter((r) => !(r.p_holm < 0.05)).map((r) => r.measure),
      adds: H.early_warning.filter((r) => !/realized_vol/.test(r.signal) && rv && r.ci_low > rv.auc),
      rv,
    };
  };
  const hv = h4('vol'), hd = h4('dd');
  // ------------------------------------------------------------------ H5
  const T2 = hyp.H5.hist_cost2.tests, X2 = hyp.H5.test_cost2.tests;
  const O = hyp.O, P = hyp.P;

  const finding = (id, kind, vtext, ...text) => h('div', { class: 'mwf-finding' },
    h('div', { class: 'mwf-finding-id' }, id), h('div', { class: 'mwf-finding-text' }, verdict(kind, vtext), ...text));

  const h5line = (k, label) => {
    const a = T2[k], b = X2[k];
    const sig = a.p_holm < 0.05, same = Math.sign(a.diff) === Math.sign(b.diff);
    const kind = sig && same ? 'ok' : (b.p_holm < 0.05 ? 'mixed' : 'no');
    const vt = sig && same ? 'supported' : (b.p_holm < 0.05 ? 'test stage only' : 'not supported');
    return finding(k, kind, vt, `${label}: ${a.a} − ${a.b} net Sharpe ${signed(a.diff, 3)} [${signed(a.ci_low, 3)}, ${signed(a.ci_high, 3)}], Holm p ${pval(a.p_holm)} in 1936–1999 (2 bp costs); test stage ${signed(b.diff, 3)}, Holm p ${pval(b.p_holm)}.`);
  };

  const findings = card(['Pre-registered holdout results', 'one line per hypothesis'],
    h('div', { class: 'mwf-findings' },
      finding('H1 test', wins.length ? 'mixed' : 'no', `${wins.length} of ${h1.length} wins`,
        `GP beat its pre-registered best simple model after Holm correction on ${names(wins)}; it had lower CRPS on ${better.length} of ${h1.length} tasks and significantly higher CRPS (two-sided p < 0.05, unadjusted) on ${worseSig.length}. As pre-registered: wins on short-horizon variance, losses on changes and returns.`),
      finding('H1 history', winsH.length ? 'mixed' : 'no', `${winsH.length} of ${h1h.length} wins`,
        `US equity 1936–1999: wins on ${names(winsH)}, no win on returns.`),
      finding('H1b', blrSig.length + blrSigH.length ? 'mixed' : 'no', blrSig.length + blrSigH.length ? `${blrSig.length + blrSigH.length} differences` : 'no difference',
        `GP vs Bayesian linear regression on the same features (two-sided, Holm): significant on ${blrSig.length} of ${h1.length} test tasks${blrSig.length ? ` (${blrSig.map((r) => `${r.task}: gp ${r.gp_vs_blr_skill > 0 ? 'better' : 'worse'}`).join(', ')})` : ''} and ${blrSigH.length} of ${h1h.length} history tasks${blrSigH.length ? ` (${blrSigH.map((r) => `${r.task}: gp ${r.gp_vs_blr_skill > 0 ? 'better' : 'worse'}`).join(', ')})` : ''}. Non-linearity rarely pays.`),
      finding('H3a', s3.H3a_supported ? 'ok' : 'no', s3.H3a_supported ? 'supported' : 'not supported',
        `gp+aci 90% coverage within ±2.5 pp of nominal on ${s3['aci_within_2.5pp']} of ${s3.tasks} tasks (${pct(s3.aci_share_within, 0)}; rule ≥ 80%).`),
      finding('H3b', s3.H3b_supported ? 'ok' : 'no', s3.H3b_supported ? 'supported' : 'not supported',
        `Kupiec rejections at 90%: ${s3.kupiec_rejections_gp} for raw gp, ${s3.kupiec_rejections_aci} for gp+aci. Christoffersen independence is still rejected for gp+aci on ${s3.independence_rejections['gp+aci']} of ${s3.tasks}: marginal coverage is repaired, conditional coverage is not.`),
      finding('H4 vol', hv.rises.length ? (hv.adds.length ? 'ok' : 'mixed') : 'no', `${hv.rises.length} of 6 rise`,
        `${hv.n} volatility onsets: log predictive sd rises in the 8 weeks before onset for ${hv.rises.join(', ') || 'no measure'} (Holm p < 0.05), not for ${hv.flat.join(', ')}. Early warning beyond trailing realised vol (AUC ${num(hv.rv.auc, 2)}): ${hv.adds.length ? hv.adds.map((r) => `${r.signal} ${num(r.auc, 2)} [${num(r.ci_low, 2)}, ${num(r.ci_high, 2)}]`).join(', ') : 'none'}.`),
      finding('H4 dd', hd.rises.length ? (hd.adds.length ? 'ok' : 'mixed') : 'no', `${hd.rises.length} of 6 rise`,
        `${hd.n} drawdown onsets: rises for ${hd.rises.join(', ') || 'no measure'}; early warning beyond realised vol (AUC ${num(hd.rv.auc, 2)}): ${hd.adds.length ? hd.adds.map((r) => r.signal).join(', ') : 'none'}.`),
      h5line('H5a', 'volatility targeting with GARCH vs constant exposure'),
      h5line('H5b', 'GP vs GARCH volatility targeting'),
      h5line('H5c', 'Kelly sizing on the GP vs GP volatility targeting'),
      finding('O1', O.O1_iv_cal_vs_blr.p_a_better < 0.05 ? 'ok' : 'no', O.O1_iv_cal_vs_blr.p_a_better < 0.05 ? 'supported' : 'not supported',
        `Calibrated implied vol beats the best non-implied model (blr) on S&P 500 21-day realised variance: CRPS skill ${spct(O.O1_iv_cal_vs_blr.skill)}, one-sided p ${pval(O.O1_iv_cal_vs_blr.p_a_better)} (raw implied vol ${spct(O.O1_extra_iv_raw_vs_blr.skill)}, p ${pval(O.O1_extra_iv_raw_vs_blr.p_a_better)}).`),
      finding('O2', 'mixed', 'as expected',
        `Risk-neutral density: 90% coverage ${pct(O.O2_rnd_calibration.cov90)} (Kupiec p ${pval(O.O2_rnd_calibration.kupiec90_p)}), 95% coverage ${pct(O.O2_rnd_calibration.cov95)}, PIT mean ${num(O.O2_rnd_calibration.pit_mean, 3)}; PIT not uniform (KS p ${pval(O.O2_rnd_calibration.ks_p)}). Risk premia, not a forecast error.`),
      finding('O3', O.O3_rnd_vs_garch.p_two < 0.05 ? 'ok' : 'no', O.O3_rnd_vs_garch.p_two < 0.05 ? (O.O3_rnd_vs_garch.skill > 0 ? 'RND better' : 'GARCH better') : 'no difference',
        `Risk-neutral density vs GARCH on S&P 500 21-day returns: CRPS skill ${spct(O.O3_rnd_vs_garch.skill)}, two-sided p ${pval(O.O3_rnd_vs_garch.p_two)}.`),
      finding('P1', P.P1_guidance_cp_vs_gp.p_a_better < 0.05 ? 'ok' : 'no', P.P1_guidance_cp_vs_gp.p_a_better < 0.05 ? 'supported' : 'not supported',
        `Semiconductor revenue: conformal intervals around company guidance beat the GP by ${spct(P.P1_guidance_cp_vs_gp.skill, 0)} CRPS on ${P.P1_guidance_cp_vs_gp.n_rows} guided company-quarters (p ${pval(P.P1_guidance_cp_vs_gp.p_a_better)}).`),
      finding('P2', P.P2_semis_gp_vs_blr.p_two < 0.05 || P.P2_roa_gp_vs_blr.p_two < 0.05 ? 'mixed' : 'no', 'no difference',
        `GP vs blr: semiconductors ${spct(P.P2_semis_gp_vs_blr.skill)} (p ${pval(P.P2_semis_gp_vs_blr.p_two)}), S&P 500 ROA ${spct(P.P2_roa_gp_vs_blr.skill)} (p ${pval(P.P2_roa_gp_vs_blr.p_two)}).`)));

  // ------------------------------------------------------------------ KPIs
  const kpis = h('div', { class: 'mwf-kpis' },
    kpi('H1 wins, test', `${wins.length} / ${h1.length}`, 'gp vs best simple, Holm 5%'),
    kpi('H1 wins, history', `${winsH.length} / ${h1h.length}`, 'US equity 1936–1999'),
    kpi('H3a ACI coverage', `${s3['aci_within_2.5pp']} / ${s3.tasks}`, `within ±2.5 pp of 90% (${pct(s3.aci_share_within, 0)})`),
    kpi('H3b Kupiec rejections', `${s3.kupiec_rejections_gp} → ${s3.kupiec_rejections_aci}`, 'raw gp → gp+aci'),
    kpi('H4 rises before stress', `${hv.rises.length} / 6`, 'measures, volatility onsets'),
    kpi('H5a vol targeting', signed(T2.H5a.diff, 3), `Δ Sharpe, Holm p ${pval(T2.H5a.p_holm)}`),
    kpi('O1 implied vol', spct(O.O1_iv_cal_vs_blr.skill), `CRPS skill vs blr, p ${pval(O.O1_iv_cal_vs_blr.p_a_better)}`),
    kpi('P1 guidance + CP', spct(P.P1_guidance_cp_vs_gp.skill, 0), 'CRPS skill vs gp'));

  // ------------------------------------------------------------------ H1 chart
  const rows = [...h1].sort((a, b) => a.skill - b.skill);
  const h1Plot = plotDiv('tall');
  chart(h1Plot, (t) => ({
    data: [{
      type: 'bar', orientation: 'h', y: rows.map((r) => taskTick(meta, r.task)), x: rows.map((r) => r.skill * 100),
      marker: { color: rows.map((r) => (r.skill >= 0 ? t.divPos : t.divNeg)), line: { width: 0 } },
      text: rows.map((r) => (r.win ? '★ Holm' : '')), textposition: 'outside', textfont: { color: t.ink, size: 10, family: t.mono },
      cliponaxis: false,
      customdata: rows.map((r) => [r.b, r.crps_a, r.crps_b, r.p_a_better, r.p_holm]),
      hovertemplate: '%{y}<br>gp vs %{customdata[0]}: skill %{x:.1f}%<br>CRPS %{customdata[1]:.4g} vs %{customdata[2]:.4g}<br>p (one-sided) %{customdata[3]:.3g}, Holm %{customdata[4]:.3g}<extra></extra>',
      showlegend: false,
    }],
    layout: baseLayout(t, {
      margin: { l: 110, r: 50, t: 6, b: 48 },
      xaxis: { title: { text: 'CRPS skill of gp vs pre-registered benchmark, %' }, zeroline: true, ticksuffix: '' },
      yaxis: { automargin: true, tickfont: { family: t.mono, size: 10, color: t.ink2 } },
      bargap: 0.25, showlegend: false,
    }),
  }));

  // ------------------------------------------------------------------ data sources, provenance, stages
  const licClass = (l) => (l === 'vendor' ? 'lic' : l === 'open' ? 'open' : 'plain');
  const srcTable = simpleTable(['Source', 'Provider', 'Licence', 'In this terminal'],
    meta.data_sources.map((s) => [
      h('span', null, s.url ? h('a', { href: s.url.replace('{year}', '2026'), rel: 'noopener' }, s.title) : s.title),
      s.provider,
      h('span', { class: `mwf-badge ${licClass(s.licence)}` }, s.licence),
      s.licence === 'vendor' ? licBadge() : (s.demo === 'rows' ? 'levels and values shown' : 'derived values (returns, realised volatility)'),
    ]), { left: [1, 2, 3], cls: 'wrap' });

  const provTable = simpleTable(['Table', 'Rows', 'From', 'To', 'Licence', 'SHA-256'],
    meta.data_provenance.map((p) => [p.table, p.rows.toLocaleString('en-US'), p.start, p.end,
      p.sources.map((s) => s.licence).filter((v, i, a) => a.indexOf(v) === i).join(', '), h('code', { title: p.sha256 }, p.sha256.slice(0, 12))]), { left: [4] });

  const stageRole = { dev: 'development: model building and kernel selection; never a test', test: 'holdout, all tasks (forecasts did not exist when the plan was registered)', hist: 'holdout, US equity tasks only' };
  const stageTable = simpleTable(['Stage', 'Origins', 'Role'],
    Object.entries(meta.stages).map(([k, v]) => [k, v, stageRole[k] || '']), { left: [1, 2], cls: 'wrap' });

  el.append(
    card(null,
      h('p', { class: 'mwf-question' }, 'Can a “market weather forecast” – a full predictive distribution for next week’s yields, oil, gas and equity moves – beat simple benchmarks out of sample, and is it honest about its own uncertainty?'),
      prose('Every model forecasts a distribution, not a point. Scores are proper (CRPS) and calibration is tested directly (PIT, interval coverage, Kupiec and Christoffersen tests). Hypotheses, benchmarks and the model configuration were frozen in a pre-registration before any holdout forecast existed; the ',
        h('a', { href: commitURL, rel: 'noopener' }, `pre-registration commit ${String(commit).slice(0, 10)}`), ' is the record, and every result below is reported whatever its sign.')),
    kpis,
    grid('mwf-gside', findings,
      card(['H1: gp vs benchmark, test stage', 'CRPS skill'], h1Plot,
        note('Positive = gp has lower mean CRPS than the task’s pre-registered best simple model (lowest development CRPS among naive, rolling, AR/HAR, GARCH, EWMA; OLS for panels). ★ = one-sided DM test significant after Holm correction across all 25 tasks. † licensed data: derived statistics only.'))),
    grid('mwf-g2',
      card(['Stages', 'weekly origins'], stageTable,
        note('Training pairs end at t − h with spacing max(5, h) days, so no target overlaps the origin; no feature, scaler or hyperparameter uses data after the origin. Kernel choice on development data: ',
          h('b', null, `rational quadratic (feature GP), Matérn 1/2 (time GP)`), '.')),
      card(['Pre-registration', String(commit).slice(0, 12)],
        h('dl', { class: 'mwf-dl' },
          h('dt', null, 'commit'), h('dd', null, h('a', { href: commitURL, rel: 'noopener' }, String(commit).slice(0, 12))),
          h('dt', null, 'results generated'), h('dd', null, String(hyp.generated || '').slice(0, 16).replace('T', ' ')),
          h('dt', null, 'model version'), h('dd', null, meta.model_version),
          h('dt', null, 'GP kernel / time kernel'), h('dd', null, `${meta.config.gp_kernel} / ${meta.config.gp_time_kernel}`),
          h('dt', null, 'tasks with forecasts shown'), h('dd', null, String(meta.tasks.filter((t) => t.open).length))),
        note('Selection rule: ', meta.config.rule, '. Anything computed after the registration and not listed in it is labelled exploratory.'))),
    card(['Data sources', 'licence and what is shown'], srcTable,
      note('Licensed series (Moody’s credit spread, OptionMetrics S&P 500 prices and surfaces, Cboe VIX, Compustat ROA) appear only as metrics, PIT histograms and coverage: ', licBadge(), '. No level or realised value of a licensed series is shipped.')),
    card(['Data provenance', 'built tables'], provTable));
  return {};
}
