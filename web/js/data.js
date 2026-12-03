// Data access: every file is resolved relative to this module (../data/), so the same code runs from web/index.html
// and under /apps/market-weather/ on the website. The entry module passes its ?v= cache tag along.

let version = '';
export function setVersion(v) { version = v || ''; }
export function getVersion() { return version; }

export function dataURL(path) { return new URL('../data/' + path, import.meta.url).href + version; }

const cache = new Map();
/** Fetch and parse a JSON file once (cached promise; failures are not cached). */
export function getJSON(path) {
  if (!cache.has(path)) {
    const p = fetch(dataURL(path)).then((r) => {
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return r.json();
    });
    p.catch(() => cache.delete(path));
    cache.set(path, p);
  }
  return cache.get(path);
}

export const REPO = 'https://github.com/RasmusCodes/market-weather-forecast';
export const MATH_DIR = `${REPO}/blob/main/docs/math/`;
export const MATH_TREE = `${REPO}/tree/main/docs/math`;

/** Helpers over meta.json. */
export function makeMeta(meta) {
  const taskMap = new Map(meta.tasks.map((t) => [t.task, t]));
  const isLicensed = (task) => {
    if (task === 'panel:roa' || task === 'roa' || /^roa/.test(task)) return true;
    const t = taskMap.get(task);
    return t ? (!t.open || t.licence === 'vendor') : false;
  };
  const taskLabel = (task) => {
    const t = taskMap.get(task);
    if (!t) return task;
    const what = t.kind === 'rv' ? 'realised variance' : 'change';
    return `${t.name}: ${what}, h = ${t.h}`;
  };
  const sortTasks = (tasks) => [...tasks].sort((a, b) => {
    const ta = taskMap.get(a), tb = taskMap.get(b);
    if (!ta || !tb) return a.localeCompare(b);
    return ta.series.localeCompare(tb.series) || ta.kind.localeCompare(tb.kind) || ta.h - tb.h;
  });
  const modelInfo = new Map(meta.models.map((m) => [m.name, m]));
  return { ...meta, taskMap, isLicensed, taskLabel, sortTasks, modelInfo };
}

/** Task label with a dagger for licensed series. */
export function taskTick(meta, task) { return meta.isLicensed(task) ? `${task} †` : task; }
