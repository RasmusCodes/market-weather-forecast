// Plotly loader, theme (read from the host site's CSS tokens), per-model styles and a chart registry
// that re-themes every chart on a light/dark change and draws hidden charts when their tab is shown.

let plotlyPromise = null;
/** Load the vendored Plotly bundle once (classic script; sets window.Plotly). */
export function loadPlotly() {
  if (window.Plotly && window.Plotly.react) return Promise.resolve(window.Plotly);
  if (!plotlyPromise) {
    plotlyPromise = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = new URL('../vendor/plotly-4.1.1.min.js', import.meta.url).href;
      s.async = true;
      s.onload = () => (window.Plotly && window.Plotly.react ? resolve(window.Plotly) : reject(new Error('Plotly did not register')));
      s.onerror = () => { plotlyPromise = null; reject(new Error('could not load vendor/plotly-4.1.1.min.js')); };
      document.head.appendChild(s);
    });
  }
  return plotlyPromise;
}

let themeRoot = document.documentElement;
export function setThemeRoot(el) { themeRoot = el; }

/** Current colours and fonts, read from CSS custom properties (light or dark, whichever is active). */
export function theme() {
  const cs = getComputedStyle(themeRoot);
  const v = (n, fb) => cs.getPropertyValue(n).trim() || fb;
  const t = {
    bg: v('--bg', '#fbfaf6'), surface: v('--surface', '#ffffff'), surface2: v('--surface-2', '#f3f1ea'),
    ink: v('--ink', '#1a1a18'), ink2: v('--ink-2', '#2f2e2a'), muted: v('--muted', '#6b6963'), faint: v('--faint', '#8f8c84'),
    rule: v('--rule', '#e6e2d8'), ruleStrong: v('--rule-strong', '#d3cec1'), accent: v('--accent', '#14594b'),
    sans: v('--sans', 'system-ui, sans-serif'), mono: v('--mono', 'ui-monospace, monospace'),
    c: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--mwf-c${i}`, '#2a78d6')),
    neutral: v('--mwf-neutral', '#8f8c84'),
    crit: v('--mwf-crit', '#d03b3b'), good: v('--mwf-good', '#0ca30c'), warn: v('--mwf-warn', '#fab219'),
    seq: [0, 1, 2, 3, 4, 5, 6].map((i) => v(`--mwf-seq-${i}`, '#2a78d6')),
    divNeg: v('--mwf-div-neg', '#e34948'), divMid: v('--mwf-div-mid', '#f0efec'), divPos: v('--mwf-div-pos', '#2a78d6'),
  };
  t.dark = luminance(t.surface) < 0.35;
  return t;
}

function luminance(c) {
  const m = /^#?([0-9a-f]{6})$/i.exec(c.trim());
  if (!m) { const r = /rgba?\(([^)]+)\)/.exec(c); if (!r) return 1; const [a, b, d] = r[1].split(',').map(Number); return (0.2126 * a + 0.7152 * b + 0.0722 * d) / 255; }
  const n = parseInt(m[1], 16);
  return (0.2126 * ((n >> 16) & 255) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255;
}

/** Hex/rgb colour with alpha. */
export function alpha(c, a) {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(c).trim());
  if (m) { const n = parseInt(m[1], 16); return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`; }
  const r = /rgba?\(([^)]+)\)/.exec(c);
  if (r) { const p = r[1].split(',').slice(0, 3).join(','); return `rgba(${p},${a})`; }
  return c;
}

// ------------------------------------------------------------------ model colours (one style per model everywhere)
// Categorical slots in the validated fixed order (1 blue, 2 orange, 3 aqua, 4 yellow, 5 magenta, 6 green, 7 violet,
// 8 red); related variants share a hue and differ by dash (secondary encoding); baselines are neutral grey.
const MODEL_SLOT = {
  gp: [1, 'solid'], garch: [2, 'solid'], hetgp: [3, 'solid'], ar: [4, 'solid'], 'gp+aci': [5, 'solid'],
  gp_time: [6, 'solid'], 'gp+cp': [7, 'solid'], blr: [8, 'solid'],
  ols: [8, 'dash'], ewma: [2, 'dash'], 'ar+cp': [4, 'dash'], iv_raw: [6, 'dot'], iv_cal: [6, 'dash'], rnd: [7, 'dash'],
  guidance: [6, 'solid'], 'guidance+cp': [6, 'dash'], gp_epistemic: [1, 'dot'],
  naive: [0, 'solid'], rolling: [0, 'dash'], realized_vol: [0, 'dot'],
};
export const MODEL_ORDER = ['naive', 'rolling', 'ar', 'ols', 'blr', 'garch', 'ewma', 'gp', 'hetgp', 'gp_time', 'gp+cp', 'gp+aci', 'ar+cp', 'iv_raw', 'iv_cal', 'rnd', 'guidance', 'guidance+cp'];

export function modelStyle(model, t) {
  let key = model, dash = null;
  if (model === 'constant') return { color: t.ink2, dash: 'solid' };
  if (model.startsWith('vt:')) key = model.slice(3);
  else if (model.startsWith('kelly:')) { key = model.slice(6); dash = 'dash'; }
  if (model.startsWith('realized_vol')) key = 'realized_vol';
  const [slot, d] = MODEL_SLOT[key] || [0, 'dot'];
  return { color: slot ? t.c[slot - 1] : t.neutral, dash: dash || d };
}
export const sortModels = (ms) => [...ms].sort((a, b) => (MODEL_ORDER.indexOf(a) + 1 || 99) - (MODEL_ORDER.indexOf(b) + 1 || 99));

// ------------------------------------------------------------------ layout helpers
export function axis(t, o = {}) {
  return {
    gridcolor: t.rule, linecolor: t.ruleStrong, zerolinecolor: t.ruleStrong, zerolinewidth: 1,
    tickfont: { family: t.mono, size: 10, color: t.muted }, title: { font: { family: t.sans, size: 11, color: t.muted }, standoff: 6 },
    ticks: 'outside', tickcolor: t.ruleStrong, ticklen: 3, showline: true, automargin: true, ...o,
  };
}

export function baseLayout(t, o = {}) {
  const { xaxis, yaxis, legend, margin, ...rest } = o;
  return {
    paper_bgcolor: t.surface, plot_bgcolor: t.surface,
    font: { family: t.sans, size: 11, color: t.ink2 },
    margin: { l: 48, r: 12, t: 10, b: 34, ...(margin || {}) },
    xaxis: axis(t, xaxis || {}), yaxis: axis(t, yaxis || {}),
    hoverlabel: { bgcolor: t.surface, bordercolor: t.ruleStrong, font: { family: t.mono, size: 11, color: t.ink } },
    legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1.0, yanchor: 'bottom', traceorder: 'normal', font: { size: 11, color: t.ink2 }, bgcolor: 'rgba(0,0,0,0)', ...(legend || {}) },
    showlegend: true,
    ...rest,
  };
}

export function seqScale(t) { return t.seq.map((c, i) => [i / (t.seq.length - 1), c]); }
export function divScale(t) { return [[0, t.divNeg], [0.5, t.divMid], [1, t.divPos]]; }

/** Horizontal reference line across the plot. */
export function hline(y, t, { dash = 'dot', color, width = 1 } = {}) {
  return { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: y, y1: y, line: { color: color || t.muted, width, dash }, layer: 'below' };
}
export function vline(x, t, { dash = 'dot', color, width = 1 } = {}) {
  return { type: 'line', yref: 'paper', y0: 0, y1: 1, x0: x, x1: x, line: { color: color || t.muted, width, dash }, layer: 'below' };
}
export function vband(x0, x1, color, opacity = 1) {
  return { type: 'rect', yref: 'paper', y0: 0, y1: 1, x0, x1, fillcolor: color, opacity, line: { width: 0 }, layer: 'below' };
}

/** Band between lo and hi as two traces (upper, then lower with fill). */
export function band(x, lo, hi, color, name, { legend = true, group } = {}) {
  return [
    { x, y: hi, type: 'scatter', mode: 'lines', line: { width: 0, color }, hoverinfo: 'skip', showlegend: false, legendgroup: group || name },
    { x, y: lo, type: 'scatter', mode: 'lines', line: { width: 0, color }, fill: 'tonexty', fillcolor: color, name, hoverinfo: 'skip', showlegend: legend, legendgroup: group || name },
  ];
}

// ------------------------------------------------------------------ chart registry
const CONFIG = {
  responsive: true, displaylogo: false, displayModeBar: 'hover',
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d', 'toggleSpikelines', 'hoverClosestCartesian', 'hoverCompareCartesian'],
  toImageButtonOptions: { format: 'png', scale: 2, filename: 'market-weather' },
};
const registry = new Set();
const isVisible = (el) => el.isConnected && el.getClientRects().length > 0;

/**
 * Register a chart: build(theme) returns {data, layout, config?}. Returns {el, update()}.
 * Charts in hidden panels are drawn when refreshPanel() is called for that panel.
 */
export function chart(el, build, opts = {}) {
  const c = { el, build, opts, stale: true, drawn: false, pending: null, again: false };
  registry.add(c);
  schedule(c);
  return { el, update: () => schedule(c) };
}

function schedule(c) {
  c.stale = true;
  if (c.pending) { c.again = true; return; }
  if (!isVisible(c.el)) return;
  c.pending = draw(c).catch((e) => console.error('chart draw failed', e)).finally(() => {
    c.pending = null;
    if (c.again) { c.again = false; schedule(c); }
  });
}

async function draw(c) {
  const P = await loadPlotly();
  if (!c.el.isConnected) { registry.delete(c); return; }
  if (!isVisible(c.el)) { c.stale = true; return; }
  c.stale = false;
  const spec = c.build(theme());
  if (!spec) return;
  // phones: two legend entries per row and no hover mode bar, so the legend does not eat the plot
  const narrow = c.el.clientWidth < 560;
  const lg = spec.layout.legend || {};
  if (narrow && spec.layout.showlegend !== false && lg.orientation !== 'v') {
    spec.layout.legend = { ...lg, font: { ...(lg.font || {}), size: 10 }, entrywidthmode: 'fraction', entrywidth: 0.5, itemwidth: 22, tracegroupgap: 0 };
  }
  await P.react(c.el, spec.data, spec.layout, { ...CONFIG, ...(spec.config || {}), ...(c.opts.config || {}), ...(narrow ? { displayModeBar: false } : {}) });
  if (!c.drawn) { c.drawn = true; if (c.opts.onFirstDraw) c.opts.onFirstDraw(c.el, P); }
}

/** Draw stale charts inside a container that just became visible, and resize the others. */
export function refreshPanel(container) {
  for (const c of registry) {
    if (!c.el.isConnected) { registry.delete(c); continue; }
    if (container && !container.contains(c.el)) continue;
    if (c.stale) schedule(c);
    else if (isVisible(c.el) && window.Plotly && c.drawn) { try { window.Plotly.Plots.resize(c.el); } catch (e) { /* ignore */ } }
  }
}

/** Re-theme every chart (visible ones now, hidden ones when shown). */
export function rethemeAll() {
  for (const c of registry) {
    if (!c.el.isConnected) { registry.delete(c); continue; }
    schedule(c);
  }
}

/** Mini SVG-free bar strip (HTML) used for dense small multiples, coloured by CSS variables. */
export function miniBars(values, { max, ref, cls = '' } = {}) {
  const m = max ?? Math.max(...values, ref || 0, 1e-9);
  const wrap = document.createElement('div');
  wrap.className = 'mwf-mini ' + cls;
  for (const v of values) {
    const b = document.createElement('span');
    b.style.height = `${Math.max(0, Math.min(1, v / m)) * 100}%`;
    wrap.appendChild(b);
  }
  if (ref != null) {
    const r = document.createElement('i');
    r.style.bottom = `${Math.min(1, ref / m) * 100}%`;
    wrap.appendChild(r);
  }
  return wrap;
}
