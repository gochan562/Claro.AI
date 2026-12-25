'use strict';
// ML experiment lifecycle tests: concurrency limit, process/slot cleanup,
// and explicit opt-in retention/cleanup.
//
// Runs without torch/real training: a fake interpreter simulates long-running
// and failing experiments. Retention tests write synthetic experiment records
// and workspaces, then verify the sweep never touches active experiments or
// user workspace data.
const assert = require('assert');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');

const MODULE_PATH = require.resolve('../ml_experiment_backend');
const EXPERIMENTS_DIR = path.join(__dirname, '..', 'ml_experiments');
const WORKSPACES_DIR = path.join(__dirname, '..', 'ml_workspaces');
const ENV_KEYS = ['PYTHON_BIN', 'ML_MAX_CONCURRENT_EXPERIMENTS', 'ML_EXPERIMENT_RETENTION_DAYS',
  'ML_MAX_TRAIN_TIME_SEC', 'ML_TRAIN_TIMEOUT_GRACE_SEC'];

function loadBackend(env) {
  const saved = {};
  for (const k of ENV_KEYS) saved[k] = process.env[k];
  Object.assign(process.env, env || {});
  delete require.cache[MODULE_PATH];
  const ml = require('../ml_experiment_backend');
  return {
    ml,
    restore() {
      for (const k of ENV_KEYS) {
        if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k];
      }
      delete require.cache[MODULE_PATH];
    },
  };
}

function tmpdir() { return fs.mkdtempSync(path.join(os.tmpdir(), 'claro-ml-lifecycle-')); }

function writeFakePython(dir) {
  const file = path.join(dir, 'fake_python.sh');
  fs.writeFileSync(file, `#!/bin/sh
if [ -n "$FAKE_PY_PID_FILE" ]; then echo "$$" >> "$FAKE_PY_PID_FILE"; fi
case "$FAKE_MODE" in
  slow) sleep 1.5 ;;
  hang) sleep 30 ;;
  fail) echo "boom" >&2; exit 3 ;;
  signal) kill -KILL $$ ;;
esac
echo '{"type":"result","status":"finished","record":{"metrics":{"test":{}},"runtime_sec":1,"target_column":"y","feature_columns":["x"],"model_family":"Fake","search":null,"children":[]}}'
exit 0
`);
  fs.chmodSync(file, 0o755);
  return file;
}

function validConfig(ml, wsId) {
  return ml.validateExperimentConfig({
    workspace_id: wsId,
    task: 'classification',
    target_column: 'bought',
    feature_columns: ['age', 'income'],
    dataset_view: {},
    split: { strategy: 'train_val_test', train_frac: 0.7, val_frac: 0.15, test_frac: 0.15 },
    preprocessing: {},
    model: { family: 'LogisticRegression', params: {} },
  });
}

function newId(prefix) { return prefix + crypto.randomBytes(6).toString('hex'); }

async function waitUntil(fn, timeoutMs = 8000, intervalMs = 25) {
  const deadline = Date.now() + timeoutMs;
  let v = fn();
  while (!v && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, intervalMs));
    v = fn();
  }
  return v;
}

function countLines(file) {
  try { return fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).length; } catch (_) { return 0; }
}

function expectThrow(fn, code, status) {
  let err = null;
  try { fn(); } catch (e) { err = e; }
  assert(err, 'expected an error to be thrown');
  if (code) assert.strictEqual(err.code, code, `expected code ${code}, got ${err.code}: ${err.message}`);
  if (status) assert.strictEqual(err.status, status, `expected status ${status}, got ${err.status}`);
  return err;
}

function writeDiskExperiment(id, { status, ageDays, parentId = null, rerunOf = null, wsId }) {
  const dir = path.join(EXPERIMENTS_DIR, id);
  fs.mkdirSync(dir, { recursive: true });
  const created = new Date(Date.now() - ageDays * 86400000);
  const rec = {
    experiment_id: id,
    name: 'test',
    status,
    task: 'classification',
    created_at: created.toISOString(),
    updated_at: created.toISOString(),
    config: { workspace_id: wsId },
    metrics: status === 'finished' ? { test: {} } : null,
    runtime_sec: 1,
    error: status === 'failed' ? 'boom' : null,
    parent_id: parentId,
    rerun_of: rerunOf,
  };
  fs.writeFileSync(path.join(dir, 'experiment.json'), JSON.stringify(rec, null, 2));
  fs.writeFileSync(path.join(dir, 'model.joblib'), 'x'.repeat(128));
  return dir;
}

function makeWorkspace(wsId) {
  const dir = path.join(WORKSPACES_DIR, wsId);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'data.csv'), 'a,b\n1,2\n');
  fs.writeFileSync(path.join(dir, 'userfile.txt'), 'user data');
  return dir;
}

function removeDir(p) { try { fs.rmSync(p, { recursive: true, force: true }); } catch (_) {} }

function cleanupInstance(ml) {
  for (const rec of ml.experiments.values()) {
    if (rec._proc) { try { rec._proc.kill('SIGKILL'); } catch (_) {} }
    removeDir(path.join(EXPERIMENTS_DIR, rec.experiment_id));
  }
  ml.experiments.clear();
}

async function testConcurrencyLimitOne() {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const pids = path.join(dir, 'pids.txt');
  fs.writeFileSync(pids, '');
  const loaded = loadBackend({
    PYTHON_BIN: py,
    ML_MAX_CONCURRENT_EXPERIMENTS: '1',
    ML_EXPERIMENT_RETENTION_DAYS: '0',
  });
  process.env.FAKE_PY_PID_FILE = pids;
  process.env.FAKE_MODE = 'slow';
  const wsId = newId('mlw_');
  makeWorkspace(wsId);
  try {
    const ml = loaded.ml;
    const cfg = validConfig(ml, wsId);
    const a = ml.runExperiment(cfg);
    await waitUntil(() => countLines(pids) >= 1, 5000);
    assert.strictEqual(ml.getActiveExperimentCount(), 1, 'one active slot');

    // Repeated request while active must be rejected without spawning/record.
    const before = ml.listExperiments().length;
    expectThrow(() => ml.runExperiment(cfg), 'experiment_limit_reached', 429);
    assert.strictEqual(countLines(pids), 1, 'rejected request did not spawn a process');
    assert.strictEqual(ml.listExperiments().length, before, 'rejected request did not create a record');

    // Slot is released after the active run finishes.
    const doneA = await waitUntil(() => {
      const rec = ml.getExperiment(a.experiment_id);
      return rec && (rec.status === 'finished' || rec.status === 'failed') ? rec : null;
    });
    assert.strictEqual(doneA.status, 'finished');
    assert.strictEqual(ml.getActiveExperimentCount(), 0, 'slot released after completion');

    process.env.FAKE_MODE = 'fast';
    const c = ml.runExperiment(cfg);
    const doneC = await waitUntil(() => {
      const rec = ml.getExperiment(c.experiment_id);
      return rec && (rec.status === 'finished' || rec.status === 'failed') ? rec : null;
    });
    assert.strictEqual(doneC.status, 'finished', 'slot reusable after completion');
    assert.strictEqual(ml.getActiveExperimentCount(), 0);
    console.log('✓ concurrency limit 1 rejects repeats, spawns nothing extra, releases slot');
  } finally {
    cleanupInstance(loaded.ml);
    delete process.env.FAKE_PY_PID_FILE;
    delete process.env.FAKE_MODE;
    loaded.restore();
    removeDir(dir);
    removeDir(path.join(WORKSPACES_DIR, wsId));
  }
}

async function testConcurrencyLimitTwo() {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const pids = path.join(dir, 'pids.txt');
  fs.writeFileSync(pids, '');
  const loaded = loadBackend({
    PYTHON_BIN: py,
    ML_MAX_CONCURRENT_EXPERIMENTS: '2',
    ML_EXPERIMENT_RETENTION_DAYS: '0',
  });
  process.env.FAKE_PY_PID_FILE = pids;
  process.env.FAKE_MODE = 'slow';
  const wsId = newId('mlw_');
  makeWorkspace(wsId);
  try {
    const ml = loaded.ml;
    const cfg = validConfig(ml, wsId);
    const a = ml.runExperiment(cfg);
    const b = ml.runExperiment(cfg);
    await waitUntil(() => countLines(pids) >= 2, 5000);
    assert.strictEqual(ml.getActiveExperimentCount(), 2, 'two active slots');

    expectThrow(() => ml.runExperiment(cfg), 'experiment_limit_reached', 429);
    assert.strictEqual(countLines(pids), 2, 'third request did not spawn a process');

    process.env.FAKE_MODE = 'fast';
    const done = await waitUntil(() => {
      const ra = ml.getExperiment(a.experiment_id);
      const rb = ml.getExperiment(b.experiment_id);
      return ra && rb && (ra.status === 'finished' || ra.status === 'failed') &&
        (rb.status === 'finished' || rb.status === 'failed') ? ra : null;
    });
    assert.strictEqual(done.status, 'finished');
    assert.strictEqual(ml.getActiveExperimentCount(), 0, 'slots released after completion');
    const d = ml.runExperiment(cfg);
    const doneD = await waitUntil(() => {
      const rec = ml.getExperiment(d.experiment_id);
      return rec && (rec.status === 'finished' || rec.status === 'failed') ? rec : null;
    });
    assert.strictEqual(doneD.status, 'finished', 'slots reusable after completion');
    console.log('✓ configurable limit 2 allows two, rejects third, releases slots');
  } finally {
    cleanupInstance(loaded.ml);
    delete process.env.FAKE_PY_PID_FILE;
    delete process.env.FAKE_MODE;
    loaded.restore();
    removeDir(dir);
    removeDir(path.join(WORKSPACES_DIR, wsId));
  }
}

async function testFailedRunReleasesSlot() {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const loaded = loadBackend({
    PYTHON_BIN: py,
    ML_MAX_CONCURRENT_EXPERIMENTS: '1',
    ML_EXPERIMENT_RETENTION_DAYS: '0',
  });
  const wsId = newId('mlw_');
  makeWorkspace(wsId);
  try {
    const ml = loaded.ml;
    const cfg = validConfig(ml, wsId);
    process.env.FAKE_MODE = 'fail';
    const a = ml.runExperiment(cfg);
    const doneA = await waitUntil(() => {
      const rec = ml.getExperiment(a.experiment_id);
      return rec && (rec.status === 'finished' || rec.status === 'failed') ? rec : null;
    });
    assert.strictEqual(doneA.status, 'failed');
    assert.ok(doneA.error, 'failed run records an error');
    assert.strictEqual(ml.getActiveExperimentCount(), 0, 'slot released after failure');

    process.env.FAKE_MODE = 'fast';
    const b = ml.runExperiment(cfg);
    const doneB = await waitUntil(() => {
      const rec = ml.getExperiment(b.experiment_id);
      return rec && (rec.status === 'finished' || rec.status === 'failed') ? rec : null;
    });
    assert.strictEqual(doneB.status, 'finished', 'slot reusable after failure');
    console.log('✓ failed process cleanup releases the concurrency slot');
  } finally {
    cleanupInstance(loaded.ml);
    delete process.env.FAKE_MODE;
    loaded.restore();
    removeDir(dir);
    removeDir(path.join(WORKSPACES_DIR, wsId));
  }
}

async function testProcessFailureTelemetry() {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const wsId = newId('mlw_');
  makeWorkspace(wsId);
  const loaded = loadBackend({
    PYTHON_BIN: py,
    ML_MAX_CONCURRENT_EXPERIMENTS: '1',
    ML_EXPERIMENT_RETENTION_DAYS: '0',
    ML_MAX_TRAIN_TIME_SEC: '1',
    ML_TRAIN_TIMEOUT_GRACE_SEC: '1',
  });
  try {
    const ml = loaded.ml;
    const cfg = validConfig(ml, wsId);
    const waitDone = (expId) => waitUntil(() => {
      const r = ml.getExperiment(expId);
      return r && (r.status === 'finished' || r.status === 'failed') ? r : null;
    }, 10000);

    // Non-zero exit code: unexpected_exit, no traceback in the browser payload.
    process.env.FAKE_MODE = 'fail';
    const a = ml.runExperiment(cfg);
    const doneA = await waitDone(a.experiment_id);
    assert.strictEqual(doneA.status, 'failed');
    assert.strictEqual(doneA.failure_kind, 'unexpected_exit');
    assert.strictEqual(doneA.exit_code, 3);
    assert.strictEqual(doneA.termination_signal, null);
    assert(/code 3/.test(doneA.error), `unexpected exit error: ${doneA.error}`);
    assert(!/\bTraceback\b/.test(doneA.error), 'must not expose a traceback');
    assert.strictEqual(ml.getActiveExperimentCount(), 0, 'slot released after non-zero exit');

    // Signal termination (SIGKILL): report signal, list OOM as unconfirmed.
    process.env.FAKE_MODE = 'signal';
    const b = ml.runExperiment(cfg);
    const doneB = await waitDone(b.experiment_id);
    assert.strictEqual(doneB.status, 'failed');
    assert.strictEqual(doneB.failure_kind, 'signal');
    assert.strictEqual(doneB.termination_signal, 'SIGKILL');
    assert.strictEqual(doneB.exit_code, null);
    assert(/not confirmed/i.test(doneB.error), `signal should list OOM as unconfirmed: ${doneB.error}`);
    assert(!/out-of-memory indication/i.test(doneB.error), 'must not claim OOM without evidence');
    assert.strictEqual(ml.getActiveExperimentCount(), 0, 'slot released after signal');

    // Backend-enforced timeout (1s limit + 1s grace) kills the hang.
    process.env.FAKE_MODE = 'hang';
    const c = ml.runExperiment(cfg);
    const doneC = await waitDone(c.experiment_id);
    assert.strictEqual(doneC.status, 'failed');
    assert.strictEqual(doneC.failure_kind, 'timeout');
    assert.strictEqual(doneC.timed_out, true);
    assert(/exceeded/i.test(doneC.error), `timeout error: ${doneC.error}`);
    assert.strictEqual(ml.getActiveExperimentCount(), 0, 'slot released after timeout');
    console.log('✓ process telemetry: non-zero exit, signal (no unconfirmed OOM), backend timeout');
  } finally {
    cleanupInstance(loaded.ml);
    delete process.env.FAKE_MODE;
    loaded.restore();
    removeDir(dir);
    removeDir(path.join(WORKSPACES_DIR, wsId));
  }
}

function setupRetentionFixture(retentionDays, extraEnv) {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const loaded = loadBackend(Object.assign({
    PYTHON_BIN: py,
    ML_MAX_CONCURRENT_EXPERIMENTS: '1',
    ML_EXPERIMENT_RETENTION_DAYS: String(retentionDays),
  }, extraEnv || {}));
  const oldId = newId('exp_');
  const recentId = newId('exp_');
  const oldDir = writeDiskExperiment(oldId, { status: 'finished', ageDays: 2, wsId: newId('mlw_') });
  const recentDir = writeDiskExperiment(recentId, { status: 'finished', ageDays: 0.01, wsId: newId('mlw_') });
  const wsId = newId('mlw_');
  const wsDir = makeWorkspace(wsId);
  return { dir, loaded, oldId, recentId, oldDir, recentDir, wsId, wsDir };
}

async function testExplicitDeleteRunningReleasesSlot() {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const loaded = loadBackend({
    PYTHON_BIN: py,
    ML_MAX_CONCURRENT_EXPERIMENTS: '1',
    ML_EXPERIMENT_RETENTION_DAYS: '0',
  });
  process.env.FAKE_MODE = 'slow';
  const wsId = newId('mlw_');
  makeWorkspace(wsId);
  let running = null;
  try {
    const ml = loaded.ml;
    const cfg = validConfig(ml, wsId);
    running = ml.runExperiment(cfg);
    await waitUntil(() => ml.getExperiment(running.experiment_id).status === 'running', 5000);
    assert.strictEqual(ml.getActiveExperimentCount(), 1);

    // Explicit user delete (not the retention sweep) must kill the child and
    // free the concurrency slot.
    const del = ml.deleteExperiment(running.experiment_id);
    assert.strictEqual(del.deleted, true);
    assert(!fs.existsSync(path.join(EXPERIMENTS_DIR, running.experiment_id)));
    await waitUntil(() => ml.getActiveExperimentCount() === 0, 5000);

    process.env.FAKE_MODE = 'fast';
    const next = ml.runExperiment(cfg);
    const done = await waitUntil(() => {
      const rec = ml.getExperiment(next.experiment_id);
      return rec && (rec.status === 'finished' || rec.status === 'failed') ? rec : null;
    });
    assert.strictEqual(done.status, 'finished', 'slot reusable after explicit delete of a running run');
    console.log('✓ explicit delete of a running run kills the process and releases the slot');
  } finally {
    delete process.env.FAKE_MODE;
    if (running) removeDir(path.join(EXPERIMENTS_DIR, running.experiment_id));
    cleanupInstance(loaded.ml);
    loaded.restore();
    removeDir(dir);
    removeDir(path.join(WORKSPACES_DIR, wsId));
  }
}

async function testRetentionDisabled() {
  const f = setupRetentionFixture(0);
  try {
    const r = f.loaded.ml.pruneExperiments();
    assert.strictEqual(r.enabled, false, 'retention disabled by default');
    assert.strictEqual(r.deleted.length, 0);
    assert(fs.existsSync(f.oldDir), 'old experiment preserved when disabled');
    assert(fs.existsSync(path.join(f.wsDir, 'userfile.txt')), 'workspace preserved when disabled');
    console.log('✓ retention disabled by default deletes nothing');
  } finally {
    f.loaded.restore();
    removeDir(f.dir);
    removeDir(f.oldDir); removeDir(f.recentDir); removeDir(f.wsDir);
  }
}

async function testRetentionDryRun() {
  const f = setupRetentionFixture(1);
  try {
    const r = f.loaded.ml.pruneExperiments({ dryRun: true });
    assert.strictEqual(r.enabled, true);
    assert.strictEqual(r.deleted.length, 1);
    assert.strictEqual(r.deleted[0].experiment_id, f.oldId);
    assert.strictEqual(r.deleted[0].would_delete, true);
    assert(fs.existsSync(f.oldDir), 'dry run must not delete');
    assert(fs.existsSync(f.recentDir), 'recent experiment kept');
    assert(fs.existsSync(path.join(f.wsDir, 'userfile.txt')), 'workspace kept in dry run');
    console.log('✓ retention dry-run reports without deleting');
  } finally {
    f.loaded.restore();
    removeDir(f.dir);
    removeDir(f.oldDir); removeDir(f.recentDir); removeDir(f.wsDir);
  }
}

async function testRetentionRealCleanup() {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const loaded = loadBackend({
    PYTHON_BIN: py,
    ML_MAX_CONCURRENT_EXPERIMENTS: '1',
    ML_EXPERIMENT_RETENTION_DAYS: '1',
  });
  process.env.FAKE_PY_PID_FILE = path.join(dir, 'pids.txt');
  fs.writeFileSync(process.env.FAKE_PY_PID_FILE, '');
  process.env.FAKE_MODE = 'slow';
  const oldId = newId('exp_');
  const recentId = newId('exp_');
  const oldFailedId = newId('exp_');
  const oldDir = writeDiskExperiment(oldId, { status: 'finished', ageDays: 2, wsId: newId('mlw_') });
  const recentDir = writeDiskExperiment(recentId, { status: 'finished', ageDays: 0.01, wsId: newId('mlw_') });
  const oldFailedDir = writeDiskExperiment(oldFailedId, { status: 'failed', ageDays: 2, wsId: newId('mlw_') });
  const wsId = newId('mlw_');
  const wsDir = makeWorkspace(wsId);
  try {
    const ml = loaded.ml;
    const cfg = validConfig(ml, wsId);
    const active = ml.runExperiment(cfg);
    await waitUntil(() => countLines(process.env.FAKE_PY_PID_FILE) >= 1, 5000);

    const r = ml.pruneExperiments();
    assert.strictEqual(r.enabled, true);
    assert(!fs.existsSync(oldDir), 'old finished experiment directory removed');
    assert(fs.existsSync(recentDir), 'recent experiment retained');
    assert(fs.existsSync(path.join(wsDir, 'userfile.txt')), 'workspace/user data retained');
    const activeRec = ml.getExperiment(active.experiment_id);
    assert(activeRec && fs.existsSync(path.join(EXPERIMENTS_DIR, active.experiment_id)),
      'active experiment retained');
    assert(r.deleted.some((d) => d.experiment_id === oldId));
    assert(r.retained.some((x) => x.experiment_id === active.experiment_id && x.reason === 'active'));
    assert(r.retained.some((x) => x.experiment_id === recentId));
    assert(fs.existsSync(oldFailedDir), 'failed experiment retained by default (conservative)');

    // Opt-in failure retention via the explicit policy flag.
    const r2 = ml.pruneExperiments({ includeFailed: true });
    assert(!fs.existsSync(oldFailedDir), 'old failed experiment deleted only when opted in');
    assert(r2.deleted.some((d) => d.experiment_id === oldFailedId));

    // Clean up the active run (natural completion) and its artifacts.
    await waitUntil(() => {
      const rec = ml.getExperiment(active.experiment_id);
      return rec && (rec.status === 'finished' || rec.status === 'failed') ? rec : null;
    });
    console.log('✓ retention deletes only old finished experiments, never active/workspace data');
  } finally {
    delete process.env.FAKE_PY_PID_FILE;
    delete process.env.FAKE_MODE;
    cleanupInstance(loaded.ml);
    loaded.restore();
    removeDir(dir);
    removeDir(oldDir); removeDir(recentDir); removeDir(oldFailedDir); removeDir(wsDir);
  }
}

async function testRetentionProtectsLineage() {
  const f = setupRetentionFixture(1);
  const parentId = newId('exp_');
  const childId = newId('exp_');
  const unrelatedId = newId('exp_');
  // Overwrite the fixture's old/recent with a lineage scenario:
  // old parent, recent child (references parent), old unrelated.
  removeDir(f.oldDir); removeDir(f.recentDir);
  const parentDir = writeDiskExperiment(parentId, { status: 'finished', ageDays: 2, wsId: newId('mlw_') });
  const childDir = writeDiskExperiment(childId, { status: 'finished', ageDays: 0.01, parentId, wsId: newId('mlw_') });
  const unrelatedDir = writeDiskExperiment(unrelatedId, { status: 'finished', ageDays: 2, wsId: newId('mlw_') });
  try {
    const r = f.loaded.ml.pruneExperiments();
    assert(!fs.existsSync(unrelatedDir), 'unrelated old experiment deleted');
    assert(fs.existsSync(parentDir), 'referenced parent retained');
    assert(fs.existsSync(childDir), 'recent child retained');
    assert(r.retained.some((x) => x.experiment_id === parentId && x.reason === 'referenced'));
    console.log('✓ retention protects referenced lineage and recent experiments');
  } finally {
    f.loaded.restore();
    removeDir(f.dir);
    removeDir(parentDir); removeDir(childDir); removeDir(unrelatedDir);
    removeDir(f.wsDir);
  }
}

async function testExplicitDeleteKeepsWorkspace() {
  const dir = tmpdir();
  const loaded = loadBackend({
    PYTHON_BIN: 'python3',
    ML_MAX_CONCURRENT_EXPERIMENTS: '1',
    ML_EXPERIMENT_RETENTION_DAYS: '0',
  });
  const id = newId('exp_');
  const wsId = newId('mlw_');
  const expDir = writeDiskExperiment(id, { status: 'finished', ageDays: 0, wsId });
  const wsDir = makeWorkspace(wsId);
  try {
    const del = loaded.ml.deleteExperiment(id);
    assert.strictEqual(del.deleted, true);
    assert(!fs.existsSync(expDir), 'experiment directory removed');
    assert(fs.existsSync(path.join(wsDir, 'userfile.txt')), 'workspace/user data not deleted');
    console.log('✓ explicit experiment delete removes only the experiment, not workspace data');
  } finally {
    loaded.restore();
    removeDir(dir);
    removeDir(expDir); removeDir(wsDir);
  }
}

async function main() {
  const tests = [
    testConcurrencyLimitOne,
    testConcurrencyLimitTwo,
    testFailedRunReleasesSlot,
    testProcessFailureTelemetry,
    testExplicitDeleteRunningReleasesSlot,
    testRetentionDisabled,
    testRetentionDryRun,
    testRetentionRealCleanup,
    testRetentionProtectsLineage,
    testExplicitDeleteKeepsWorkspace,
  ];
  let failed = 0;
  for (const t of tests) {
    try {
      await t();
    } catch (e) {
      failed++;
      console.error(`✗ ${t.name}: ${e.message}`);
      console.error(e.stack);
    }
  }
  console.log(`\n=== Results: ${tests.length - failed} passed, ${failed} failed ===`);
  if (failed > 0) process.exit(1);
}

main();