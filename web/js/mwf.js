// Market Weather Forecast research terminal: entry module. Finds #mwf-app, builds the shell (status bar, section
// navigation, panels) and lazy-loads each section's module and data the first time it is opened.
// Data and assets resolve relative to this module, so the same files run standalone (web/index.html) and under
// /apps/market-weather/ on the website. The ?v= tag of this module's URL is passed on to data and section modules.
import { h, clear, onThemeChange } from './ui.js';
import { setVersion, getJSON, makeMeta, REPO } from './data.js';
import { loadPlotly, setThemeRoot, rethemeAll, refreshPanel } from './plots.js';

const V = (() => { try { return new URL(import.meta.url).search; } catch (e) { return ''; } })();
setVersion(V);

const TABS = [
  { id: 'overview', label: 'Overview', desc: 'The question, the pre-registered holdout results, data sources and stages.' },
  { id: 'live', label: 'Live', desc: 'This week’s forecasts from the frozen models, written down before the outcome exists and scored when it arrives.' },
  { id: 'explorer', label: 'Forecast explorer', desc: 'A Gaussian process fitted live in your browser to an open market series, with hyperparameter optimisation.' },
  { id: 'kernels', label: 'Kernel lab', desc: 'Covariance functions, sums and products of kernels, and what their prior samples look like.' },
  { id: 'mechanics', label: 'GP mechanics', desc: 'Inside one fit: K, its Cholesky factor, the weights α, the mean as a sum of kernels, and the likelihood surface.' },
  { id: 'blr', label: 'Bayesian regression', desc: 'Sequential updating of a line, and why an unknown noise variance gives a Student-t predictive.' },
  { id: 'conformal', label: 'Conformal', desc: 'Split, normalised and adaptive conformal intervals under a volatility break, then the real coverage results (H3).' },
  { id: 'compare', label: 'Model comparison', desc: 'CRPS skill against the random walk, Diebold-Mariano tests, calibration tests, H1 and the kernel study.' },
  { id: 'calibration', label: 'Calibration', desc: 'PIT histograms, reliability, interval coverage and rolling coverage for every task and model.' },
  { id: 'realised', label: 'Forecast vs realised', desc: 'Predictive bands against realised outcomes on the open-data tasks, 2015–2026.' },
  { id: 'options', label: 'Options & implied', desc: 'Implied volatility and risk-neutral densities as forecasts (O1–O3) and a Breeden-Litzenberger demo.' },
  { id: 'stress', label: 'Stress & sizing', desc: 'Does forecast uncertainty rise before market stress (H4)? Can it size positions (H5)?' },
  { id: 'panels', label: 'Panels', desc: 'Semiconductor revenue growth and S&P 500 earnings: GP against regression and company guidance (P1, P2).' },
  { id: 'math', label: 'Math', desc: 'The key equations behind every model and test, with links to the full derivations.' },
  { id: 'downloads', label: 'Downloads', desc: 'Result tables and the JSON files this terminal reads.' },
];

async function init() {
  const root = document.getElementById('mwf-app');
  if (!root || root.dataset.mwfInit) return;
  root.dataset.mwfInit = '1';
  root.classList.add('mwf');
  setThemeRoot(root);
  clear(root).append(h('p', { class: 'mwf-loading' }, 'Loading the Market Weather Forecast terminal…'));
  loadPlotly().catch((e) => console.error(e)); // start the 4.8 MB download early, in parallel with the data
  let meta;
  try {
    meta = makeMeta(await getJSON('meta.json'));
  } catch (e) {
    clear(root).append(h('p', { class: 'mwf-error' }, `Could not load the data bundle (${e.message}).`));
    return;
  }
  const short = (s) => String(s || '').slice(0, 7);
  const commitURL = `${REPO}/commit/${meta.preregistration_commit}`;

  // ---------------------------------------------------------------- status bar
  const bar = h('div', { class: 'mwf-bar' },
    h('div', { class: 'mwf-brand' }, h('span', { class: 'mwf-logo', 'aria-hidden': 'true' }, 'MWF'), h('span', null, 'Market Weather Forecast'), h('span', { class: 'mwf-brand-sub' }, 'probabilistic forecasting lab')),
    h('div', { class: 'mwf-status' },
      h('span', null, h('b', null, 'model '), meta.model_version),
      h('span', null, h('b', null, 'prereg '), h('a', { href: commitURL, rel: 'noopener', title: 'Pre-registration commit' }, short(meta.preregistration_commit))),
      h('span', null, h('b', null, 'tasks '), String(meta.tasks.length)),
      h('span', null, h('b', null, 'built '), String(meta.generated || '').slice(0, 10))));

  // ---------------------------------------------------------------- navigation + panels
  const nav = h('nav', { class: 'mwf-nav', 'aria-label': 'Terminal sections' });
  const list = h('div', { class: 'mwf-navlist', role: 'tablist', 'aria-orientation': 'vertical' });
  nav.append(list);
  const main = h('div', { class: 'mwf-main' });
  const ctx = { meta, getJSON, root, V };
  let active = null;

  TABS.forEach((t, i) => {
    t.btn = h('button', { type: 'button', role: 'tab', id: `mwf-tab-${t.id}`, 'aria-controls': `mwf-panel-${t.id}`, class: 'mwf-navbtn', 'data-tab': t.id },
      h('span', { class: 'mwf-navnum' }, String(i + 1).padStart(2, '0')), h('span', { class: 'mwf-navlabel' }, t.label));
    t.btn.addEventListener('click', () => select(t.id, { push: true }));
    t.btn.addEventListener('keydown', (e) => {
      const n = TABS.length;
      let j = null;
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') j = (i + 1) % n;
      else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') j = (i - 1 + n) % n;
      else if (e.key === 'Home') j = 0;
      else if (e.key === 'End') j = n - 1;
      if (j != null) { e.preventDefault(); select(TABS[j].id, { push: true }); TABS[j].btn.focus(); }
    });
    t.body = h('div', { class: 'mwf-panel-body' });
    t.panel = h('section', { role: 'tabpanel', id: `mwf-panel-${t.id}`, 'aria-labelledby': `mwf-tab-${t.id}`, class: 'mwf-panel', tabindex: '-1', hidden: true, 'data-state': 'idle' },
      h('header', { class: 'mwf-panel-head' }, h('h2', null, h('span', { class: 'mwf-navnum' }, String(i + 1).padStart(2, '0')), ' ', t.label), h('p', null, t.desc)),
      t.body);
    list.append(t.btn);
    main.append(t.panel);
  });

  const footer = h('footer', { class: 'mwf-foot' },
    h('p', null, 'Every model, test and number comes from the pre-registered walk-forward evaluation in ',
      h('a', { href: REPO, rel: 'noopener' }, 'RasmusCodes/market-weather-forecast'),
      '. The Gaussian processes in the explorer, kernel lab and mechanics tabs run in your browser on an engine that reproduces the Python package to 1e−8 (',
      h('a', { href: new URL('../test/parity.html', import.meta.url).href, rel: 'noopener' }, 'parity test'),
      '). Licensed series (Moody’s credit spread, OptionMetrics S&P 500, Cboe VIX, Compustat) appear only as derived statistics. Research tool, not investment advice.'));

  clear(root).append(bar, h('div', { class: 'mwf-shell' }, nav, main), footer);

  async function select(id, { push = false } = {}) {
    const t = TABS.find((x) => x.id === id) || TABS[0];
    active = t.id;
    root.dataset.activeTab = t.id;
    for (const x of TABS) {
      const on = x === t;
      x.btn.setAttribute('aria-selected', String(on));
      x.btn.tabIndex = on ? 0 : -1;
      x.panel.hidden = !on;
    }
    if (push) { try { history.replaceState(null, '', `#mwf-${t.id}`); } catch (e) { /* sandboxed */ } }
    if (!t.loaded) {
      t.loaded = true;
      t.panel.dataset.state = 'loading';
      t.body.append(h('p', { class: 'mwf-loading' }, 'Loading…'));
      try {
        const mod = await import(`./tabs/${t.id}.js${V}`);
        const host = h('div', { class: 'mwf-tab' });
        t.view = (await mod.mount(host, ctx)) || {};
        clear(t.body).append(host);
        t.panel.dataset.state = 'ready';
      } catch (e) {
        console.error(`section ${t.id} failed`, e);
        clear(t.body).append(h('p', { class: 'mwf-error' }, `This section could not be loaded: ${e.message}`));
        t.panel.dataset.state = 'error';
      }
    }
    if (active === t.id) {
      refreshPanel(t.panel);
      if (t.view && t.view.onShow) { try { t.view.onShow(); } catch (e) { console.error(e); } }
    }
  }

  onThemeChange(() => {
    rethemeAll();
    for (const t of TABS) if (t.view && t.view.onTheme) { try { t.view.onTheme(); } catch (e) { console.error(e); } }
  });

  const m = /^#mwf-([a-z]+)$/.exec(location.hash || '');
  select(m && TABS.some((t) => t.id === m[1]) ? m[1] : 'overview');
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
