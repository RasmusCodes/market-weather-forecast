// 14 Downloads: result tables from data/downloads/ (listed from manifest.json) and the JSON files this terminal reads.
import { h, card, note, simpleTable, licBadge } from '../ui.js';
import { dataURL, REPO } from '../data.js';

const kb = (b) => (b == null ? '–' : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} kB`);

const APP_FILES = [
  ['meta.json', 'mwf.web/1', 'tasks (task, series, kind, h, name, units, open, licence), models, frozen config, kernel summary, data sources, provenance (rows, dates, sha256), stages, commits'],
  ['hypotheses.json', '–', 'pre-registered holdout results H1, H3, H4, H5, O, P and the pre-registration commit (same content as holdout_results.json)'],
  ['metrics.json', '–', 'dev_main / test_main / hist_main rows per (task, model); dev_panels / test_panels per (table, model); dev_kernels'],
  ['calibration.json', '–', 'per stage, task and model: n, 10-bin PIT histogram, reliability at p = 0.05 … 0.95, coverage at 50/80/90/95%, rolling 52-week 90% coverage (licensed tasks included: derived statistics only)'],
  ['forecasts/<task>.json', '–', 'open-data tasks, test stage: origins, target_end, realised y, and per model mean, q05, q25, q75, q95, PIT, CRPS'],
  ['series.json', '–', 'open level series for the live GP: UST2Y, UST10Y (percent), BRENT, HH (log price), EQ_VOL (weekly 21-day realised volatility, derived)'],
  ['stress.json', 'mwf.stress/1', 'weekly realised volatility since 1927, all onsets (volatility and drawdown rules), holdout event studies and early-warning AUCs'],
  ['sizing.json', 'mwf.sizing/1', 'H5 wealth and weight paths per sizing rule (history and test stages) and the rule tables'],
  ['panels.json', 'mwf.panels/1', 'per-period mean CRPS for the semiconductor and ROA panels, guidance beat rate'],
  ['live.json', 'mwf.live/1', 'live ledger: rules, registered benchmarks, weekly level history and the latest fans per open series, every ledger row (forecast, outcome, PIT, quantile CRPS, 90% hit) and running scores per model; full rows in downloads/live_forecasts.csv (schemas/live_forecast_row.schema.json)'],
  ['gp_golden.json', 'mwf.gp_golden/1', 'Python GP reference outputs (kernels, K, LML and gradient, predictions, one optimised fit) for the browser parity test'],
];

export async function mount(el, ctx) {
  let man = null;
  try { man = await ctx.getJSON('downloads/manifest.json'); } catch (e) { man = { files: [] }; }
  const dl = simpleTable(['File', 'Stage', 'Rows', 'Size', 'Contents'],
    man.files.map((f) => [h('a', { href: dataURL('downloads/' + f.name), download: f.name }, f.name), f.stage || '', f.rows == null ? '–' : String(f.rows), kb(f.bytes), f.description]),
    { left: [1, 4], cls: 'wrap' });
  const app = simpleTable(['File', 'schema id', 'Contents'],
    APP_FILES.map(([f, s, d]) => [f.includes('<') ? f : h('a', { href: dataURL(f), rel: 'noopener' }, f), s, d]), { left: [1, 2], cls: 'wrap' });
  el.append(
    card(['Result tables', 'CSV and JSON'], dl,
      note('Columns follow the metrics in the Model comparison tab; one row per (stage, task, model) with an experiment_id. ', licBadge(), ' rows for BAA10Y, SPX and ROA contain scores and calibration statistics only.')),
    card(['Data files read by this terminal', 'JSON'], app,
      note('Formats: files that carry a top-level ', h('code', null, 'schema'), ' field name their format and version (mwf.web/1, mwf.stress/1, mwf.sizing/1, mwf.panels/1, mwf.live/1, mwf.gp_golden/1); the other files are plain containers whose fields are listed above, and null marks a value that does not exist (e.g. QLIKE for change targets, a DM test of naive against itself). JSON Schema documents for the result rows, the live ledger, holdout_results.json and the quant-terminal entries are in the repository’s ', h('a', { href: `${REPO}/tree/main/schemas`, rel: 'noopener' }, 'schemas/'), ' folder.')),
    card(['Source', 'code, data recipes and documentation'], h('p', { class: 'mwf-prose' }, 'Everything, including the scripts that produce these files (', h('code', null, 'mwf.export'), ') and the parity test of this terminal’s GP engine, is in ', h('a', { href: REPO, rel: 'noopener' }, 'RasmusCodes/market-weather-forecast'), '. Licensed data (WRDS, Moody’s) are never part of the repository or of these files.')));
  return {};
}
