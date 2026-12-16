// DOM helpers, number formatting, accessible controls and tables for the terminal.

let uid = 0;
export const nextId = (p = 'mwf') => `${p}-${++uid}`;

function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

/** Element builder: h('div', {class: 'x', onclick: f}, ...children). */
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'value' || k === 'checked' || k === 'disabled' || k === 'selected') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  append(el, children);
  return el;
}

/** Empty an element; the returned object's append() skips null/false children (unlike Element.append). */
export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return { el, append: (...children) => { append(el, children); return el; } };
}

// ------------------------------------------------------------------ formatting
export const MINUS = '−';
const nfCache = {};
function fixed(x, d) {
  if (x == null || !Number.isFinite(x)) return '–';
  const f = nfCache[d] || (nfCache[d] = new Intl.NumberFormat('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }));
  const out = f.format(Math.abs(x));
  return (x < 0 && Number(out.replace(/,/g, '')) !== 0 ? MINUS : '') + out;
}
export const num = (x, d = 2) => fixed(x, d);
export const signed = (x, d = 2) => (x != null && Number.isFinite(x) && x > 0 && Number(fixed(x, d).replace(/,/g, '')) !== 0 ? '+' : '') + fixed(x, d);
export const pct = (x, d = 1) => (x != null && Number.isFinite(x) ? fixed(x * 100, d) + '%' : '–');
export const spct = (x, d = 1) => (x != null && Number.isFinite(x) ? signed(x * 100, d) + '%' : '–');
export const sci = (x, d = 1) => (x != null && Number.isFinite(x) ? (x === 0 ? '0' : x.toExponential(d).replace('-', MINUS).replace('e+', 'e')) : '–');
/** General-purpose: 4 significant digits, scientific outside [1e-3, 1e5). */
export function g4(x) {
  if (x == null || !Number.isFinite(x)) return '–';
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return sci(x, 2);
  return fixed(x, a >= 100 ? 1 : a >= 10 ? 2 : a >= 1 ? 3 : 4);
}
/** p-values: 3 decimals, scientific below 0.001, "0" kept honest as "<1e−6" style when exactly 0 from a Monte Carlo. */
export function pval(p, { mc = false } = {}) {
  if (p == null || !Number.isFinite(p)) return '–';
  if (p === 0) return mc ? '<1e−4' : '<1e−7';
  if (p < 0.001) return sci(p, 1);
  return fixed(p, 3);
}
export function shortDate(s) { return s ? String(s).slice(0, 10) : '–'; }

// ------------------------------------------------------------------ controls
export function field(label, control, opts = {}) {
  const id = control.id || (control.id = nextId('f'));
  return h('div', { class: 'mwf-field' + (opts.cls ? ' ' + opts.cls : '') },
    h('label', { for: id, title: opts.title || null }, label), control);
}

export function selectEl({ options, value, onchange, label, id, title }) {
  const sel = h('select', { id: id || nextId('sel'), 'aria-label': label || null, title: title || null },
    options.map((o) => (o.group
      ? h('optgroup', { label: o.group }, o.options.map((x) => h('option', { value: x.value, disabled: x.disabled || null }, x.label)))
      : h('option', { value: o.value, disabled: o.disabled || null }, o.label))));
  sel.value = value;
  if (onchange) sel.addEventListener('change', () => onchange(sel.value));
  return sel;
}

/** Range slider with label and live output. log=true: the thumb moves in log10 space. */
export function slider({ label, min, max, step, value, fmt = (v) => g4(v), oninput, onchange, title, log = false }) {
  const id = nextId('rng');
  const toPos = (v) => (log ? Math.log10(Math.min(Math.max(v, min), max)) : v);
  const fromPos = (p) => (log ? Math.pow(10, p) : p);
  const inp = h('input', { type: 'range', id, min: log ? Math.log10(min) : min, max: log ? Math.log10(max) : max, step: log ? (step || 0.01) : step });
  let cur = value;
  inp.value = toPos(value);
  const out = h('output', { for: id, class: 'mwf-num' }, fmt(value));
  const wrap = h('div', { class: 'mwf-slider' }, h('div', { class: 'mwf-slider-top' }, h('label', { for: id, title: title || null }, label), out), inp);
  const show = (v) => { out.textContent = fmt(v); inp.setAttribute('aria-valuetext', fmt(v)); };
  show(value);
  inp.addEventListener('input', () => { cur = fromPos(Number(inp.value)); show(cur); oninput && oninput(cur); });
  if (onchange) inp.addEventListener('change', () => onchange(cur));
  return {
    el: wrap, input: inp,
    get value() { return cur; },
    set(v, silent = true) { cur = v; inp.value = toPos(v); show(v); if (!silent && oninput) oninput(v); },
    show(on) { wrap.hidden = !on; },
  };
}

/** Segmented control from radio inputs. */
export function segmented({ label, options, value, onchange }) {
  const name = nextId('seg');
  const group = h('div', { class: 'mwf-seg', role: 'radiogroup', 'aria-label': label });
  for (const o of options) {
    const id = nextId('r');
    const inp = h('input', { type: 'radio', name, id, value: o.value });
    inp.checked = o.value === value;
    inp.addEventListener('change', () => inp.checked && onchange(o.value));
    group.append(inp, h('label', { for: id, title: o.title || null }, o.label));
  }
  return { el: group, set(v) { group.querySelectorAll('input').forEach((i) => { i.checked = i.value === v; }); } };
}

export function checkbox({ label, checked, onchange, title }) {
  const id = nextId('cb');
  const inp = h('input', { type: 'checkbox', id, checked: !!checked });
  inp.addEventListener('change', () => onchange(inp.checked));
  return { el: h('label', { class: 'mwf-check', for: id, title: title || null }, inp, label), input: inp };
}

export function button(label, onclick, { ghost = false, title, cls } = {}) {
  return h('button', { type: 'button', class: 'mwf-btn' + (ghost ? ' mwf-btn-ghost' : '') + (cls ? ' ' + cls : ''), title: title || null, onclick }, label);
}

// ------------------------------------------------------------------ blocks
export function card(title, ...children) {
  let sub = null;
  if (Array.isArray(title)) { sub = title[1]; title = title[0]; }
  return h('section', { class: 'mwf-card' },
    title ? h('header', { class: 'mwf-card-head' }, h('h3', { class: 'mwf-card-title' }, title), sub ? h('span', { class: 'mwf-card-sub' }, sub) : null) : null,
    ...children);
}
export const note = (...c) => h('p', { class: 'mwf-note' }, ...c);
export const prose = (...c) => h('p', { class: 'mwf-prose' }, ...c);
export const controls = (...c) => h('div', { class: 'mwf-controls' }, ...c);
export const grid = (cls, ...c) => h('div', { class: 'mwf-grid ' + cls }, ...c);
export const plotDiv = (cls = '') => h('div', { class: 'mwf-plot ' + cls });

export function kpi(label, value, sub, cls = '') {
  return h('div', { class: 'mwf-kpi ' + cls }, h('div', { class: 'mwf-kpi-label' }, label), h('div', { class: 'mwf-kpi-value' }, value), sub ? h('div', { class: 'mwf-kpi-sub' }, sub) : null);
}

export const LIC_TEXT = 'licensed data: derived statistics only';
export const licBadge = (text = LIC_TEXT) => h('span', { class: 'mwf-badge lic', title: 'The underlying series is licensed; only metrics, PIT histograms and coverage are shown.' }, text);

/** Marks a demo that runs on simulated data or on a prior alone: an illustration, never a result. */
export const synthBadge = (text = 'synthetic data · illustration, not a result') =>
  h('span', { class: 'mwf-badge plain', title: 'Generated in your browser from a known model; nothing here is market data.' }, text);

/** Verdict chip with a symbol, so meaning never rests on colour alone. kind: ok | no | mixed */
export function verdict(kind, text) {
  const sym = kind === 'ok' ? '✓' : kind === 'mixed' ? '◐' : '✗';
  return h('span', { class: 'mwf-verdict ' + kind }, h('span', { 'aria-hidden': 'true' }, sym + ' '), text);
}

export function eq(...lines) { return h('div', { class: 'mwf-eq' }, lines.map((l) => h('div', { html: l }))); }

// ------------------------------------------------------------------ tables
/** Sortable table. columns: [{key, label, fmt?(v,row), align?, title?, sort?:false, cls?(v,row)}]. */
export function sortableTable({ columns, rows, sortKey = null, sortDir = 1, caption, rowClass, maxHeight }) {
  let key = sortKey, dir = sortDir;
  const table = h('table', { class: 'mwf-table' });
  const render = () => {
    clear(table);
    if (caption) table.append(h('caption', { class: 'mwf-sr' }, caption));
    const sorted = key ? [...rows].sort((a, b) => {
      const x = a[key], y = b[key];
      if (typeof x === 'string' || typeof y === 'string') return dir * String(x ?? '').localeCompare(String(y ?? ''));
      const xn = Number.isFinite(x) ? x : Infinity, yn = Number.isFinite(y) ? y : Infinity;
      if (xn === yn) return 0;
      if (!Number.isFinite(x)) return 1;
      if (!Number.isFinite(y)) return -1;
      return dir * (xn - yn);
    }) : rows;
    table.append(h('thead', null, h('tr', null, columns.map((c) => {
      const active = c.key === key;
      const th = h('th', { scope: 'col', class: c.align === 'left' ? 'l' : '', title: c.title || null,
        'aria-sort': active ? (dir > 0 ? 'ascending' : 'descending') : (c.sort === false ? null : 'none') });
      if (c.sort === false) th.append(c.label);
      else th.append(h('button', { type: 'button', class: 'mwf-th-btn', onclick: () => { if (key === c.key) dir = -dir; else { key = c.key; dir = c.defaultDir ?? 1; } render(); } },
        c.label, h('span', { class: 'mwf-sort', 'aria-hidden': 'true' }, active ? (dir > 0 ? '▲' : '▼') : '')));
      return th;
    }))));
    table.append(h('tbody', null, sorted.map((r) => h('tr', { class: rowClass ? rowClass(r) : null }, columns.map((c, i) => {
      const v = c.fmt ? c.fmt(r[c.key], r) : r[c.key];
      const cell = h(i === 0 ? 'th' : 'td', { scope: i === 0 ? 'row' : null, class: [c.align === 'left' ? 'l' : '', c.cls ? c.cls(r[c.key], r) || '' : ''].join(' ').trim() || null });
      if (v instanceof Node) cell.append(v); else cell.textContent = v ?? '–';
      return cell;
    })))));
  };
  render();
  return h('div', { class: 'mwf-table-wrap', style: maxHeight ? { maxHeight } : null }, table);
}

/** Static table: head = [labels], body = [[cells]] (strings or nodes); opts.left = column indexes left-aligned. */
export function simpleTable(head, body, opts = {}) {
  const left = new Set([0, ...(opts.left || [])]);
  return h('div', { class: 'mwf-table-wrap', style: opts.maxHeight ? { maxHeight: opts.maxHeight } : null }, h('table', { class: 'mwf-table' + (opts.cls ? ' ' + opts.cls : '') },
    opts.caption ? h('caption', { class: 'mwf-sr' }, opts.caption) : null,
    h('thead', null, h('tr', null, head.map((x, i) => h('th', { scope: 'col', class: left.has(i) ? 'l' : null }, x)))),
    h('tbody', null, body.map((row) => h('tr', { class: row.cls || null }, (row.cells || row).map((x, i) =>
      h(i === 0 ? 'th' : 'td', { scope: i === 0 ? 'row' : null, class: left.has(i) ? 'l' : null }, x)))))));
}

// ------------------------------------------------------------------ misc
export function onThemeChange(cb) {
  let pending = false;
  const fire = () => { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; cb(); }); };
  const mq = window.matchMedia('(prefers-color-scheme: dark)');
  if (mq.addEventListener) mq.addEventListener('change', fire); else if (mq.addListener) mq.addListener(fire);
  new MutationObserver(fire).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] });
}

export function rafThrottle(fn) {
  let id = 0, args = null;
  return (...a) => { args = a; if (id) return; id = requestAnimationFrame(() => { id = 0; fn(...args); }); };
}

export function downloadText(filename, text, mime = 'text/csv') {
  const url = URL.createObjectURL(new Blob([text], { type: mime + ';charset=utf-8' }));
  const a = h('a', { href: url, download: filename, style: { display: 'none' } });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 1000);
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
