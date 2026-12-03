// Node runner for the GP parity test (CI): node web/test/gp_parity.mjs
// Exit code 0 when every golden case and the optimiser check pass, 1 otherwise.
import { readFileSync } from 'node:fs';
import * as GP from '../js/gp.js';
import { runParity, formatReport } from './parity_core.mjs';

const golden = JSON.parse(readFileSync(new URL('../data/gp_golden.json', import.meta.url), 'utf8'));
const result = runParity(golden, GP);
console.log(formatReport(result));
process.exit(result.pass ? 0 : 1);
