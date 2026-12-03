// Shared parity check: the browser GP engine (web/js/gp.js) against the Python reference outputs in
// web/data/gp_golden.json (written by scripts/make_golden.py). Used by gp_parity.mjs (Node, CI) and parity.html.
//
// Tolerances: K, LML (and its parts), LML gradient, predictive mean, latent sd and observation sd within
// 1e-8 relative; entries whose reference value is ~0 (|ref| < 1e-3) within 1e-6 absolute instead.
// The optimiser must reach the Python optimum's LML within 1e-3.

export const REL_TOL = 1e-8;
export const ABS_TOL = 1e-6;
export const ZERO_CUT = 1e-3;
export const OPT_TOL = 1e-3;

/** Compare arrays; returns {maxRel, maxAbs, nBad, n} with maxRel over |ref| >= ZERO_CUT and maxAbs over |ref| < ZERO_CUT. */
export function compare(got, ref) {
  const a = Array.from(got).flat(Infinity), b = Array.from(ref).flat(Infinity);
  if (a.length !== b.length) return { maxRel: Infinity, maxAbs: Infinity, nBad: Math.max(a.length, b.length), n: b.length, note: `length ${a.length} vs ${b.length}` };
  let maxRel = 0, maxAbs = 0, nBad = 0;
  for (let i = 0; i < b.length; i++) {
    const e = Math.abs(a[i] - b[i]);
    if (!Number.isFinite(a[i]) && a[i] !== b[i]) { nBad++; maxRel = Infinity; continue; }
    if (Math.abs(b[i]) >= ZERO_CUT) {
      const r = e / Math.abs(b[i]);
      if (r > maxRel) maxRel = r;
      if (r > REL_TOL) nBad++;
    } else {
      if (e > maxAbs) maxAbs = e;
      if (e > ABS_TOL) nBad++;
    }
  }
  return { maxRel, maxAbs, nBad, n: b.length };
}

function flatMatrix(M) { return M.flat(Infinity); }

export function runParity(golden, GP) {
  const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
  const rows = [];
  const add = (cas, check, res) => rows.push({ case: cas, check, ...res, pass: res.nBad === 0 });
  for (const c of golden.cases) {
    try {
      const k = GP.fromDict(c.kernel);
      add(c.name, 'theta', compare(k.theta, c.theta));
      const namesOk = JSON.stringify(k.thetaNames) === JSON.stringify(c.theta_names);
      rows.push({ case: c.name, check: 'theta_names', maxRel: 0, maxAbs: 0, nBad: namesOk ? 0 : 1, n: c.theta_names.length, pass: namesOk, note: namesOk ? '' : `${k.thetaNames} vs ${c.theta_names}` });
      const X = GP.as2d(c.X);
      add(c.name, 'K', compare(k.K(X), flatMatrix(c.K)));
      const gp = new GP.GaussianProcess(k, { noiseVariance: c.noise_variance, normalizeY: c.normalize_y, jitter: 1e-10 });
      gp.fit(c.X, c.y, { optimize: false });
      const r = gp.lml(gp.phi, { grad: true });
      add(c.name, 'lml', compare([r.lml], [c.lml]));
      add(c.name, 'lml_grad', compare(r.grad, c.lml_grad));
      const parts = gp.lml(null, { parts: true });
      add(c.name, 'lml_parts', compare([parts.data_fit, parts.complexity, parts.constant, parts.lml],
        [c.lml_parts.data_fit, c.lml_parts.complexity, c.lml_parts.constant, c.lml_parts.lml]));
      const pf = gp.predict(c.Xs, { returnStd: true });
      const py = gp.predict(c.Xs, { returnStd: true, includeNoise: true });
      add(c.name, 'mean', compare(pf.mean, c.mean));
      add(c.name, 'std_f', compare(pf.std, c.std_f));
      add(c.name, 'std_y', compare(py.std, c.std_y));
    } catch (e) {
      rows.push({ case: c.name, check: 'error', maxRel: Infinity, maxAbs: Infinity, nBad: 1, n: 0, pass: false, note: String(e && e.message || e) });
    }
  }
  // optimiser: same start, bounds and data as scripts/make_golden.py
  let opt = null;
  try {
    const o = golden.optimised;
    const gp = new GP.GaussianProcess(GP.fromDict(o.kernel_start), { noiseVariance: o.noise_start, noiseBounds: o.noise_bounds, normalizeY: true });
    gp.fit(golden.X, golden.y, { optimize: true });
    const diff = Math.abs(gp.lmlValue - o.lml_opt);
    opt = { lml: gp.lmlValue, lml_ref: o.lml_opt, diff, phi: gp.phi, phi_ref: o.phi_opt, iters: gp.trace.last.iter, nEval: gp.trace.last.nEval, message: gp.trace.last.message, pass: diff <= OPT_TOL };
  } catch (e) {
    opt = { pass: false, error: String(e && e.message || e) };
  }
  const ms = (typeof performance !== 'undefined' ? performance : Date).now() - t0;
  const maxBy = (check) => {
    const rs = rows.filter((r) => r.check === check);
    return { maxRel: Math.max(0, ...rs.map((r) => r.maxRel)), maxAbs: Math.max(0, ...rs.map((r) => r.maxAbs)), pass: rs.every((r) => r.pass), n: rs.length };
  };
  const summary = {};
  for (const ch of ['theta', 'theta_names', 'K', 'lml', 'lml_parts', 'lml_grad', 'mean', 'std_f', 'std_y']) summary[ch] = maxBy(ch);
  const pass = rows.every((r) => r.pass) && opt && opt.pass;
  return { pass, rows, summary, opt, ms, nCases: golden.cases.length, schema: golden.schema };
}

const sci = (x) => (x === 0 ? '0' : Number.isFinite(x) ? x.toExponential(2) : String(x));

export function formatReport(r) {
  const out = [];
  out.push(`GP parity (${r.schema}): ${r.nCases} golden cases, ${r.rows.length} checks, ${r.ms.toFixed(0)} ms`);
  out.push(`tolerance: ${REL_TOL} relative (|ref| >= ${ZERO_CUT}), ${ABS_TOL} absolute (|ref| < ${ZERO_CUT}); optimiser LML within ${OPT_TOL}`);
  out.push('');
  out.push('check        max rel err   max abs err (|ref|<1e-3)   result');
  for (const [k, s] of Object.entries(r.summary)) out.push(`${k.padEnd(12)} ${sci(s.maxRel).padEnd(13)} ${sci(s.maxAbs).padEnd(26)} ${s.pass ? 'pass' : 'FAIL'}`);
  out.push('');
  if (r.opt && r.opt.error) out.push(`optimiser: ERROR ${r.opt.error}`);
  else if (r.opt) {
    out.push(`optimiser: LML ${r.opt.lml.toFixed(9)} vs Python ${r.opt.lml_ref.toFixed(9)} (diff ${sci(r.opt.diff)}) ${r.opt.pass ? 'pass' : 'FAIL'}`);
    out.push(`           phi ${r.opt.phi.map((v) => v.toFixed(6)).join(', ')}  vs  ${r.opt.phi_ref.map((v) => v.toFixed(6)).join(', ')}`);
    out.push(`           ${r.opt.iters} iterations, ${r.opt.nEval} evaluations, ${r.opt.message}`);
  }
  const bad = r.rows.filter((x) => !x.pass);
  if (bad.length) {
    out.push('');
    out.push('FAILURES:');
    for (const b of bad) out.push(`  ${b.case} ${b.check}: rel ${sci(b.maxRel)} abs ${sci(b.maxAbs)} bad ${b.nBad}/${b.n} ${b.note || ''}`);
  }
  out.push('');
  out.push('per case (max rel err over K, lml, grad, mean, std_f, std_y):');
  const cases = [...new Set(r.rows.map((x) => x.case))];
  for (const c of cases) {
    const rs = r.rows.filter((x) => x.case === c && x.check !== 'theta_names');
    out.push(`  ${c.padEnd(14)} ${sci(Math.max(...rs.map((x) => x.maxRel)))}  ${rs.every((x) => x.pass) ? 'pass' : 'FAIL'}`);
  }
  out.push('');
  out.push(r.pass ? 'RESULT: PASS' : 'RESULT: FAIL');
  return out.join('\n');
}
