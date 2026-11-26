'use strict';
// ── Claro.AI standard test runner ────────────────────────────────────────────
//
// Runs the standard LOCAL automated suite: every test/*.test.js that can run
// without credentials, paid services, or network access. Suites that cannot
// run in the current environment are reported as SKIPPED with an explicit
// reason — never silently passed.
//
//   npm test            → this runner (standard local suite)
//   npm run test:python → test/ml_pipeline.py (needs python3 + sklearn/pandas)
//   npm run test:space  → space/test_*.py (self-contained; fake ML modules)
//   npm run test:external → opt-in suites needing real network/services
//   npm run test:all    → standard + python + space + external
//
// Discovery is explicit: every test/*.test.js is run exactly once, in sorted
// order. Exit code is non-zero if any suite FAILS. SKIPPED suites do not
// affect the exit code but are listed with their reason.

const { spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const TEST_DIR = path.join(__dirname);

// Suites outside the standard local category. Everything else in test/*.test.js
// is standard. Keep this map documented in docs/TESTING.md.
const CATEGORY = {
  // Real network to huggingface.co (free metadata API; no credentials).
  // Opt-in: never runs under plain `npm test`. Self-skips when offline.
  'hf_model_access_real.test.js': 'external',
  // Requires a Python env with torch/transformers/peft/datasets and downloads
  // models + datasets from the Hub (real training execution). Self-skips
  // when no capable interpreter is available.
  'training_lora.test.js': 'external-heavy',
};

// Suites whose subject is the TEMPORARILY SUSPENDED Training Cell UI
// (TRAINING_SUSPENDED = true in public/dashboard-app.js). They are kept and
// their assertions preserved; they run only when the suspension is lifted.
const SUSPENDED_SUITES = new Set([
  'test_model_playground.test.js',
  'training_cell_frontend.test.js',
]);

function trainingSuspended() {
  try {
    return /const TRAINING_SUSPENDED = true;/.test(
      fs.readFileSync(path.join(TEST_DIR, '..', 'public', 'dashboard-app.js'), 'utf8'));
  } catch (_) {
    return false;
  }
}

function summarize(lastLines) {
  // Normalize the various per-suite summary formats into { passed, failed }.
  // Order matters: the most specific patterns first.
  const joined = lastLines.join('\n');
  let m = /=== Results: (\d+) passed, (\d+) failed ===/.exec(joined);
  if (m) return { passed: +m[1], failed: +m[2] };
  m = /All .* passed \((\d+) checks\)/.exec(joined);
  if (m) return { passed: +m[1], failed: 0 };
  m = /Ran (\d+) tests/.exec(joined);
  if (m) return { passed: +m[1], failed: 0 };
  m = /Results: (\d+) passed, (\d+) failed/.exec(joined);
  if (m) return { passed: +m[1], failed: +m[2] };
  // universal fallback: count per-check output lines (✓ / ✗)
  const passed = lastLines.filter((l) => l.trimStart().startsWith('✓')).length;
  const failed = lastLines.filter((l) => l.trimStart().startsWith('✗')).length;
  if (passed || failed) return { passed, failed };
  return null;
}

function runSuite(file, timeoutMs) {
  const res = spawnSync(process.execPath, [file], {
    cwd: TEST_DIR,
    encoding: 'utf8',
    timeout: timeoutMs,
    env: process.env,
  });
  const out = `${res.stdout || ''}${res.stderr || ''}`;
  const lines = out.split('\n').filter(Boolean);
  return { file, res, out, lines };
}

function main() {
  const onlyExternal = process.argv.includes('--external-only');
  const includeExternal = process.argv.includes('--with-external') || onlyExternal;

  const suspended = trainingSuspended();
  const files = fs.readdirSync(TEST_DIR)
    .filter((f) => f.endsWith('.test.js'))
    .sort();

  const results = [];
  for (const f of files) {
    const category = CATEGORY[f] || 'standard';
    const isSuspendedSubject = SUSPENDED_SUITES.has(f);

    if (onlyExternal && category !== 'external' && category !== 'external-heavy') continue;

    if (category === 'external' && !includeExternal) {
      results.push({ file: f, status: 'SKIP', reason: 'external suite (opt-in; run: npm run test:external)' });
      continue;
    }
    if (isSuspendedSubject && suspended && !onlyExternal) {
      results.push({ file: f, status: 'SKIP', reason: 'subject is the suspended Training Cell UI (assertions preserved; runs when TRAINING_SUSPENDED=false or via npm run test:all)' });
      continue;
    }

    // External-heavy suites self-skip when their interpreter cannot run them;
    // the runner still enforces a wall-clock cap.
    const r = runSuite(path.join(TEST_DIR, f), category.startsWith('external') ? 15 * 60_000 : 5 * 60_000);

    if (r.res.error && r.res.error.code === 'ABORT_ERR') {
      results.push({ file: f, status: 'FAIL', reason: 'timeout' });
      continue;
    }

    const skipMarker = /^\s*(⊘|SKIP:)/m.exec(r.out);
    if (skipMarker && r.res.status === 0) {
      const reasonLine = r.lines.filter((l) => /⊘|SKIP:/.test(l)).slice(-1)[0] || 'skipped by suite';
      const s = summarize(r.lines);
      results.push({ file: f, status: 'SKIP', reason: reasonLine.trim(), summary: s });
      continue;
    }

    if (r.res.status === 0) {
      const s = summarize(r.lines);
      results.push({ file: f, status: 'PASS', summary: s });
    } else {
      results.push({ file: f, status: 'FAIL', summary: summarize(r.lines), tail: r.lines.slice(-25) });
    }
  }

  // ── report ──
  let pass = 0, fail = 0, skip = 0, passedChecks = 0;
  console.log('\n════════════════════════════════════════════════════════════');
  console.log(' Claro.AI standard test suite — per-suite results');
  console.log('════════════════════════════════════════════════════════════');
  for (const r of results) {
    const label = r.file.padEnd(40);
    if (r.status === 'PASS') {
      pass += 1;
      passedChecks += r.summary ? r.summary.passed : 0;
      console.log(` PASS  ${label}${r.summary ? `${r.summary.passed} passed, 0 failed` : ''}`);
    } else if (r.status === 'SKIP') {
      skip += 1;
      if (r.summary && r.summary.passed) passedChecks += r.summary.passed;
      console.log(` SKIP  ${label}${r.reason ? `— ${r.reason}` : ''}`);
    } else {
      fail += 1;
      console.log(` FAIL  ${label}${r.summary ? `${r.summary.passed} passed, ${r.summary.failed} FAILED` : ''}`);
    }
  }
  console.log('────────────────────────────────────────────────────────────');
  console.log(` Suites: ${results.length} | passed: ${pass} | failed: ${fail} | skipped: ${skip}`);
  console.log(` Individual checks (where reported): ${passedChecks} passed`);
  if (fail) {
    console.log('\n───────── failing suite output (tail) ─────────');
    for (const r of results.filter((x) => x.status === 'FAIL')) {
      console.log(`\n── ${r.file} ──`);
      for (const l of r.tail || []) console.log(l);
    }
  }
  console.log('────────────────────────────────────────────────────────────');
  if (fail) {
    console.log('RESULT: FAILING — see tails above. Fix or categorize before shipping.');
    process.exit(1);
  }
  console.log('RESULT: OK (skips are reported, not hidden).');
}

main();
