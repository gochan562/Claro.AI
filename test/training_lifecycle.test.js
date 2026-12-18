'use strict';
// Terminal lifecycle regression tests.
// Every terminal training failure (local non-zero/exit-0-after-error,
// watchdog timeout, process termination/stop, ZeroGPU API failure) must:
//   - set end_time
//   - preserve the actual error message
//   - emit exactly one terminal `done` event (live and to late attachers)
//   - save available artifacts
// Uses a fake interpreter that answers the dependency probe and simulates
// trainer output/termination without loading a model.
const assert = require('assert');
const fs = require('fs');
const net = require('net');
const os = require('os');
const path = require('path');
const tb = require('../training_backend');

const ARTIFACTS = path.join(__dirname, '..', 'training_outputs');

function tmpdir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'claro-lifecycle-'));
}

function writeFakePython(dir) {
  const file = path.join(dir, 'fake_python.sh');
  fs.writeFileSync(file, `#!/bin/sh
# Answer the backend's dependency probe so it keeps using this interpreter.
if [ "$1" = "-c" ]; then exit 0; fi
case "$FAKE_MODE" in
  fail_exit)
    echo "[TRAIN] training_error: boom: disk full"
    sleep 0.5
    exit 1
    ;;
  exit0_after_error)
    echo "[TRAIN] training_error: boom exit 0"
    exit 0
    ;;
  hang)
    echo "[TRAIN] training_error: worker stuck"
    while true; do sleep 1; done
    ;;
  hang_silent)
    while true; do sleep 1; done
    ;;
  ok)
    echo '{"step":1,"epoch":1,"train_loss":1.0,"eval_loss":1.1}'
    echo "[TRAIN] finished"
    exit 0
    ;;
esac
exit 0
`);
  fs.chmodSync(file, 0o755);
  return file;
}

function validConfig(overrides) {
  return tb.validateTrainingRequest(Object.assign({
    model_id: 'a/b',
    dataset_id: 'c/d',
    task_type: 'text-classification',
    epochs: 1,
    batch_size: 2,
    learning_rate: 2e-5,
    validation_split: 0,
  }, overrides || {}));
}

function fakeRes() {
  return {
    writes: [],
    write(s) { this.writes.push(s); },
    on() {},
    events() {
      return this.writes.join('').split('\n\n').filter(Boolean).map((f) => {
        const ev = (f.match(/^event:\s*(.*)$/m) || [])[1] || '';
        const dm = f.match(/^data:\s*([\s\S]*)$/m);
        return { event: ev.trim(), data: dm ? dm[1].trim() : '' };
      });
    },
  };
}

function cleanupJobs() {
  for (const j of tb.jobs.values()) {
    try { fs.rmSync(path.join(ARTIFACTS, j.job_id), { recursive: true, force: true }); } catch (_) {}
  }
  tb.clearAllJobs();
}

async function waitFor(fn, timeoutMs = 8000, intervalMs = 25) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const v = fn();
    if (v) return v;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error('waitFor timed out');
}

async function withFakePython(mode, opts, fn) {
  const dir = tmpdir();
  const py = writeFakePython(dir);
  const old = {};
  const set = (k, v) => { old[k] = process.env[k]; process.env[k] = v; };
  const prevPy = process.env.PYTHON_BIN;
  set('PYTHON_BIN', py);
  set('FAKE_MODE', mode);
  for (const [k, v] of Object.entries(opts.env || {})) set(k, v);
  try {
    return await fn(py);
  } finally {
    for (const k of Object.keys(old)) {
      if (old[k] === undefined) delete process.env[k]; else process.env[k] = old[k];
    }
    if (prevPy === undefined) delete process.env.PYTHON_BIN; else process.env.PYTHON_BIN = prevPy;
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

async function runFailure(mode, opts = {}) {
  return withFakePython(mode, opts, async () => {
    cleanupJobs();
    const job = tb.createJob(validConfig(opts.config), 'local-user');
    if (opts.maxTimeSec) job.config.max_time_sec = opts.maxTimeSec;
    const live = fakeRes();
    tb.attachSSE(job.job_id, live);
    tb.startJob(job);
    await waitFor(() => { const j = tb.getJob(job.job_id); return j && j.end_time; }, opts.timeoutMs || 8000);
    const liveDone = live.events().filter((e) => e.event === 'done');
    const late = fakeRes();
    tb.attachSSE(job.job_id, late);
    const lateDone = late.events().filter((e) => e.event === 'done');
    return { job: tb.getJob(job.job_id), liveDone, lateDone };
  });
}

function assertTerminalFailure(result, messagePart, opts = {}) {
  const { job, liveDone, lateDone } = result;
  assert.strictEqual(job.status, 'failed');
  assert.ok(job.end_time, 'end_time must be set');
  assert.strictEqual(liveDone.length, 1, 'exactly one live done event');
  assert.strictEqual(lateDone.length, 1, 'exactly one late done replay');
  const payload = JSON.parse(lateDone[0].data);
  assert.strictEqual(payload.status, 'failed');
  assert.ok(job.error_message, 'error_message must be stored');
  if (messagePart) {
    assert.ok(String(job.error || '').includes(messagePart),
      `job.error must preserve "${messagePart}", got: ${job.error}`);
    assert.ok(String(payload.message || '').includes(messagePart),
      `done message must preserve "${messagePart}", got: ${payload.message}`);
  }
  assert.strictEqual(job.error_code, opts.code || 'training_error');
  assert.strictEqual(payload.code, opts.code || 'training_error');
  // artifacts saved
  const dir = path.join(ARTIFACTS, job.job_id);
  assert.ok(fs.existsSync(path.join(dir, 'job.json')), 'job.json saved');
  const saved = JSON.parse(fs.readFileSync(path.join(dir, 'job.json'), 'utf8'));
  assert.strictEqual(saved.status, 'failed');
  assert.ok(fs.existsSync(path.join(dir, 'error.json')), 'error.json saved');
  assert.ok(JSON.parse(fs.readFileSync(path.join(dir, 'error.json'), 'utf8')).error,
    'error.json carries the error');
}

async function testLocalNonZeroFailure() {
  const result = await runFailure('fail_exit');
  assertTerminalFailure(result, 'boom: disk full');
  console.log('✓ local non-zero exit: message, one done, artifacts, late replay');
}

async function testLocalExitZeroAfterError() {
  // Regression: exit 0 after a runner-reported training_error used to leave
  // the job failed without end_time/done (the close handler's edge branch).
  const result = await runFailure('exit0_after_error');
  assertTerminalFailure(result, 'boom exit 0');
  console.log('✓ local exit 0 after training_error still finalizes once');
}

async function testWatchdogTimeout() {
  for (const mode of ['hang_silent', 'hang']) {
    const result = await runFailure(mode, {
      maxTimeSec: 1,
      timeoutMs: 10000,
      env: { TRAIN_WATCHDOG_GRACE_SEC: '1', TRAIN_WATCHDOG_INTERVAL_MS: '200' },
    });
    assertTerminalFailure(result, 'max training time 1s exceeded');
    if (mode === 'hang') {
      // pending runner error must survive into the watchdog finalization
      assert.ok(result.job.error_message.includes('worker stuck'),
        `watchdog must preserve the pending error, got: ${result.job.error_message}`);
    }
    console.log(`✓ watchdog timeout (${mode}): message, one done, artifacts, late replay`);
  }
}

async function testStopTermination() {
  await withFakePython('hang_silent', {}, async () => {
    cleanupJobs();
    const job = tb.createJob(validConfig(), 'local-user');
    const live = fakeRes();
    tb.attachSSE(job.job_id, live);
    tb.startJob(job);
    await new Promise((r) => setTimeout(r, 500)); // let the process start
    const stopped = tb.stopJob(job.job_id, { caller: 'test', userInitiated: true });
    assert.strictEqual(stopped.status, 'failed');
    assert.strictEqual(stopped.error, 'stopped_by_user', 'stable cancellation sentinel preserved');
    assert.strictEqual(stopped.error_message, 'stopped by user');
    assert.ok(stopped.end_time, 'end_time set');
    const liveDone = live.events().filter((e) => e.event === 'done');
    assert.strictEqual(liveDone.length, 1, 'exactly one live done on stop');
    const late = fakeRes();
    tb.attachSSE(job.job_id, late);
    const lateDone = late.events().filter((e) => e.event === 'done');
    assert.strictEqual(lateDone.length, 1, 'one late done replay on stop');
    const payload = JSON.parse(lateDone[0].data);
    assert.strictEqual(payload.message, 'stopped by user');
    assert.strictEqual(payload.code, 'stopped_by_user');
    const dir = path.join(ARTIFACTS, job.job_id);
    assert.ok(fs.existsSync(path.join(dir, 'error.json')), 'stop saved artifacts');
    console.log('✓ stop/process termination: sentinel, one done, artifacts, late replay');
  });
}

async function testZeroGpuFailure() {
  // Find a closed port for a guaranteed connection-refused ZeroGPU failure.
  const srv = net.createServer();
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  await new Promise((r) => srv.close(r));
  const deadApi = `http://127.0.0.1:${port}`;

  const oldProvider = process.env.TRAINING_PROVIDER;
  const oldApi = process.env.ZEROGPU_TRAIN_API;
  process.env.TRAINING_PROVIDER = 'zerogpu';
  process.env.ZEROGPU_TRAIN_API = deadApi;
  try {
    await withFakePython('fail_exit', {}, async () => {
      cleanupJobs();
      const job = tb.createJob(validConfig(), 'local-user');
      const live = fakeRes();
      tb.attachSSE(job.job_id, live);
      tb.startJob(job);
      await waitFor(() => { const j = tb.getJob(job.job_id); return j && j.end_time; }, 8000);
      const liveDone = live.events().filter((e) => e.event === 'done');
      assert.strictEqual(liveDone.length, 1, 'exactly one live ZeroGPU done');
      const late = fakeRes();
      tb.attachSSE(job.job_id, late);
      const lateDone = late.events().filter((e) => e.event === 'done');
      assert.strictEqual(lateDone.length, 1, 'one late ZeroGPU done replay');
      const finalized = tb.getJob(job.job_id);
      assert.strictEqual(finalized.status, 'failed');
      assert.ok(finalized.end_time, 'end_time set');
      assert.ok(String(finalized.error || '').includes('ZeroGPU'),
        `ZeroGPU error preserved, got: ${finalized.error}`);
      assert.strictEqual(finalized.error_code, 'space_unavailable');
      const payload = JSON.parse(lateDone[0].data);
      assert.strictEqual(payload.code, 'space_unavailable');
      assert.ok(String(payload.message || '').includes('ZeroGPU'));
      const dir = path.join(ARTIFACTS, job.job_id);
      assert.ok(fs.existsSync(path.join(dir, 'error.json')), 'ZeroGPU failure saved artifacts');
      console.log('✓ ZeroGPU API failure: message, one done, artifacts, late replay');
    });
  } finally {
    if (oldProvider === undefined) delete process.env.TRAINING_PROVIDER; else process.env.TRAINING_PROVIDER = oldProvider;
    if (oldApi === undefined) delete process.env.ZEROGPU_TRAIN_API; else process.env.ZEROGPU_TRAIN_API = oldApi;
  }
}

async function testSuccessStillFinalizesOnce() {
  await withFakePython('ok', {}, async () => {
    cleanupJobs();
    const job = tb.createJob(validConfig(), 'local-user');
    const live = fakeRes();
    tb.attachSSE(job.job_id, live);
    tb.startJob(job);
    await waitFor(() => { const j = tb.getJob(job.job_id); return j && j.end_time; }, 8000);
    const done = live.events().filter((e) => e.event === 'done');
    assert.strictEqual(done.length, 1, 'exactly one done on success');
    assert.strictEqual(JSON.parse(done[0].data).status, 'finished');
    const finalized = tb.getJob(job.job_id);
    assert.strictEqual(finalized.status, 'finished');
    assert.ok(finalized.end_time);
    assert.ok(fs.existsSync(path.join(ARTIFACTS, job.job_id, 'README.txt')), 'success artifacts saved');
    console.log('✓ success path still finalizes once and saves artifacts');
  });
}

async function main() {
  const tests = [
    testLocalNonZeroFailure,
    testLocalExitZeroAfterError,
    testWatchdogTimeout,
    testStopTermination,
    testZeroGpuFailure,
    testSuccessStillFinalizesOnce,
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
  cleanupJobs();
  console.log(`\n=== Results: ${tests.length - failed} passed, ${failed} failed ===`);
  if (failed > 0) process.exit(1);
}

main();