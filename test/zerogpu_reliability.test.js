'use strict';
// ZeroGPU reliability regression tests — one suite per audited failure class:
//   * GPU unavailable / quota / capacity: classification + retry policy
//   * Space sleeping / unreachable: bounded transient retry
//   * request timeout / cancellation: caller signal honoured between attempts
//   * worker crashes / malformed responses: typed codes, never retried
//   * Hugging Face auth failures: typed 401, actionable message
//   * Space API schema mismatch: typed 404/502
//   * SSE inactivity watchdog: a stalled stream cannot hang the request
//   * frontend error table: every code produces an actionable message
//
// ALL MOCKED (fetch stubs) — no real Space, no quota, no credentials.
// Retry backoff is 1ms via env so the suite stays fast.

process.env.ZEROGPU_RETRY_BACKOFF_MS = '1';
const assert = require('assert');
const path = require('path');
const { ZeroGPUBackend, GpuError, __clearInflightRequestsForTests } =
  require('../gpu_backends.js');

let passed = 0, failed = 0;
async function test(name, fn) {
  // The module-level dedup cache outlives a run() by ~1s by design; clear it
  // so each test's identical request bodies cannot resolve from a stale
  // cached success.
  __clearInflightRequestsForTests();
  try { await fn(); passed++; }
  catch (e) { console.log(`✗ ${name}: ${e.message}`); failed++; return; }
  console.log(`✓ ${name}`);
}

const BASE = { ZEROGPU_SPACE: 'Gochan562/claro_ai_gpu' };
const REQ = (over = {}) => Object.assign({
  model_id: 'o/m', task: 'text-generation',
  inputs: { prompt: 'p', max_new_tokens: 8 },
}, over);

const sse = (inner) => `event: ${inner.event}\ndata: ${JSON.stringify(inner.data)}\n\n`;
const POST = /\/gradio_api\/call\/v2\/generate$/;
const stream = (id) => new RegExp(`/gradio_api/call/generate/${id}$`);

// ── stub: routes consume ordered responses (the last one repeats) ────────────
//   route = { match: RegExp, method?: 'POST', responses: [resp, ...], stall? }
//   resp  = { status?, json?, text?, body? (SSE string), throw? }
function makeStub() {
  const calls = [];
  const routes = [];
  const stub = async (url, init = {}) => {
    const u = String(url);
    const method = init.method || 'GET';
    calls.push({ url: u, method });
    for (const r of routes) {
      const m = r.match instanceof RegExp ? r.match.exec(u) : (u === r.match ? [u] : null);
      if (m && (r.method === undefined || r.method === method)) {
        if (r.throw) throw (typeof r.throw === 'function' ? r.throw() : r.throw);
        // `dynamic: (callIndex) => resp` overrides the ordered list per call
        const resp = (typeof r.dynamic === 'function')
          ? (r.dynamic(calls.length) || {})
          : (r.responses && r.responses.length
            ? (r.responses[Math.min(r._i ?? 0, r.responses.length - 1)] || {})
            : {});
        r._i = (r._i ?? 0) + 1;
        if (resp.throw) throw (typeof resp.throw === 'function' ? resp.throw() : resp.throw);
        // `text` may be a function (e.g. to abort mid-read); resolve it here
        const rawText = typeof resp.text === 'function' ? await resp.text() : resp.text;
        const responseText = rawText ?? (resp.json !== undefined ? JSON.stringify(resp.json) : '');
        const responseHeaders = resp.headers || {
          'content-type': resp.body !== undefined ? 'text/event-stream' : 'application/json',
        };
        return {
          ok: resp.ok ?? ((resp.status ?? 200) >= 200 && (resp.status ?? 200) < 300),
          status: resp.status ?? 200,
          headers: { get: (n) => responseHeaders[n.toLowerCase()] ?? null },
          async json() { return resp.json; },
          async text() { return responseText; },
          get body() {
            if (resp.body === null || resp.body === undefined) return null;
            const { ReadableStream } = require('stream/web');
            const chunks = String(resp.body).split(/(?<=\n)/).map((s) => new TextEncoder().encode(s));
            const rs = new ReadableStream({
              start(c) { chunks.forEach((x) => c.enqueue(x)); if (!r.stall) c.close(); },
            });
            return rs;
          },
        };
      }
    }
    throw new Error(`unexpected fetch: ${method} ${u}`);
  };
  stub.calls = calls;
  stub.route = (r) => { routes.push(r); return r; };
  return { stub, calls, routes };
}

async function main() {
  // ── 1a. capacity wait: typed, transient (retryable) ──
  await test('1a. capacity wait ("No GPU was available after Ns") → zerogpu_timeout, TRANSIENT', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [{ json: { event_id: 'evt-cap' } }] });
    stub.route({ match: stream('evt-cap'), responses: [{ body: sse(
      { event: 'error', data: { error: 'ZeroGPU queue timeout. No GPU was available after 30.0s.', title: 'ZeroGPU queue timeout' } }) }] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert(err instanceof GpuError, `typed error, got ${err}`);
    assert.strictEqual(err.code, 'zerogpu_timeout');
    assert.strictEqual(err.transient, true, 'capacity wait is transient (retryable)');
    assert(err.message.includes('ZeroGPU timeout'), 'actionable message');
  });

  // ── 1b. quota denial: typed, never retried ──
  await test('1b. quota denial → zerogpu_quota, NOT transient (never retried)', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [{ json: { event_id: 'evt-q' } }] });
    stub.route({ match: stream('evt-q'), responses: [{ body: sse(
      { event: 'error', data: { error: 'You have exceeded your ZeroGPU runs limit. Authenticate with a Hugging Face token for more quota.', title: 'ZeroGPU quota exceeded' } }) }] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert.strictEqual(err.code, 'zerogpu_quota');
    assert.notStrictEqual(err.transient, true, 'quota denial is never retryable');
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 1,
      'exactly one POST — no retry for quota');
  });

  // ── 2a. sleeping Space: transient retry succeeds ──
  await test('2a. sleeping Space (503) → retried, succeeds on attempt 2', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [
      { status: 503, text: 'Space is sleeping right now. Try again.', ok: false },
      { json: { event_id: 'evt-wake' } },
    ] });
    stub.route({ match: stream('evt-wake'), responses: [{ body: sse(
      { event: 'complete', data: ['woke up'] }) }] });
    const r = await d.run(REQ(), new AbortController().signal);
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 2,
      'retried after the transient 503');
    assert(r.output.includes('woke up'), 'the retry succeeded end-to-end');
  });

  // ── 2b. retry bounded ──
  await test('2b. retry is BOUNDED: 3 consecutive 503s → fails after 3 attempts', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [
      { status: 503, text: 'still sleeping', ok: false },
      { status: 503, text: 'still sleeping', ok: false },
      { status: 503, text: 'still sleeping', ok: false },
    ] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert.strictEqual(err.code, 'space_unavailable');
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 3,
      '1 initial + 2 retries (bounded)');
  });

  // ── 2c. network blip: transient retry ──
  await test('2c. network blip (TypeError → 504) is transient and retried', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [
      { throw: () => new TypeError('fetch failed') },
      { json: { event_id: 'evt-net' } },
    ] });
    stub.route({ match: stream('evt-net'), responses: [{ body: sse(
      { event: 'complete', data: ['recovered'] }) }] });
    const r = await d.run(REQ(), new AbortController().signal);
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 2);
    assert(r.output.includes('recovered'));
  });

  // ── 2d. cancellation honoured after a transient failure ──
  await test('2d. cancellation after a transient failure is honoured (no retry)', async () => {
    const d = new ZeroGPUBackend(BASE);
    const ctrl = new AbortController();
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [
      // the 503's detail read aborts the controller: the transient failure
      // is classified, then the backoff honours the cancellation
      { status: 503, ok: false,
        text: async () => { ctrl.abort(); return 'sleeping'; } },
    ] });
    let err = null;
    try { await d.run(REQ(), ctrl.signal); } catch (e) { err = e; }
    assert(err && err.code === 'cancelled',
      `cancellation must surface as a typed cancelled error, got ${err && err.code}: ${err && err.message}`);
    assert.strictEqual(err.status, 499, 'cancelled maps to HTTP 499');
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 1,
      'no further attempts after cancellation');
  });

  // ── 3a. invalid requests never retried ──
  await test('3a. invalid model (Gradio validation error) → never retried', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [{ json: { event_id: 'evt-val' } }] });
    stub.route({ match: stream('evt-val'), responses: [{ body: sse(
      { event: 'error', data: { error: 'Value 999 is greater than maximum value 2048.', title: 'Error' } }) }] });
    let err = null;
    try { await d.run(REQ({ inputs: { prompt: 'x', max_new_tokens: 999 } }), new AbortController().signal); } catch (e) { err = e; }
    assert(err instanceof GpuError);
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 1,
      'invalid requests are never retried');
  });

  // ── 3b. worker crash / malformed complete frame ──
  await test('3b. worker crash (malformed complete frame) → typed, never retried', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [{ json: { event_id: 'evt-mal' } }] });
    stub.route({ match: stream('evt-mal'), responses: [{ body: 'event: complete\ndata: not-json-at-all\n\n' }] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert.strictEqual(err.code, 'malformed_response');
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 1,
      'worker crashes are never retried');
  });

  // ── 3c/3d. worker-crash title classification ──
  await test('3c. worker-crash title without quota language → zerogpu_runtime (not quota)', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [{ json: { event_id: 'evt-crash' } }] });
    stub.route({ match: stream('evt-crash'), responses: [{ body: sse(
      { event: 'error', data: { error: 'The upstream Gradio app has raised an exception: unresolved.', title: 'ZeroGPU worker error' } }) }] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert.strictEqual(err.code, 'zerogpu_runtime',
      'a worker crash without quota language must not be misreported as billing');
    assert(err.message.includes('ZeroGPU worker crashed'), 'actionable crash message');
  });

  await test('3d. worker-crash title WITH quota language → zerogpu_quota (kept)', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [{ json: { event_id: 'evt-wq' } }] });
    stub.route({ match: stream('evt-wq'), responses: [{ body: sse(
      { event: 'error', data: { error: 'You have exceeded your ZeroGPU runs limit.', title: 'ZeroGPU worker error' } }) }] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert.strictEqual(err.code, 'zerogpu_quota');
  });

  // ── 4a. HF auth failure ──
  await test('4a. POST 401 (invalid HF token) → huggingface_auth_required, never retried', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [
      { status: 401, json: { message: 'Invalid credentials in Authorization header' }, ok: false },
    ] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert.strictEqual(err.code, 'huggingface_auth_required');
    assert.strictEqual(err.status, 401);
    assert(err.message.includes('HF_TOKEN'), 'actionable: points at the server config');
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 1,
      'auth failures are never retried');
  });

  // ── 5. schema mismatch on the HTTP path ──
  await test('5. POST 404 (endpoint renamed / v2 absent) → space_api_mismatch', async () => {
    const d = new ZeroGPUBackend(BASE);
    const { stub, calls } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [
      { status: 404, text: '404: Not Found', ok: false },
    ] });
    let err = null;
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert.strictEqual(err.code, 'space_api_mismatch');
    assert(err.message.includes('redeploy'), 'redeploy guidance present');
    assert.strictEqual(calls.filter((c) => c.method === 'POST').length, 1,
      'schema mismatch is never retried');
  });

  // ── 6. SSE inactivity watchdog ──
  await test('6. stalled stream (no bytes, no close) → watchdog aborts, typed timeout', async () => {
    const d = new ZeroGPUBackend(Object.assign({ ZEROGPU_STREAM_IDLE_MS: 120, ZEROGPU_RETRY_ATTEMPTS: 0 }, BASE));
    const { stub } = makeStub();
    global.fetch = stub;
    stub.route({ match: POST, method: 'POST', responses: [{ json: { event_id: 'evt-stall' } }] });
    stub.route({ match: stream('evt-stall'), stall: true, responses: [{ body: sse(
      { event: 'heartbeat', data: 'x' }) }] });
    let err = null;
    const started = Date.now();
    try { await d.run(REQ(), new AbortController().signal); } catch (e) { err = e; }
    assert(err instanceof GpuError, `typed error, got ${err}`);
    assert.strictEqual(err.code, 'zerogpu_timeout',
      `stall must surface as a typed timeout (got ${err.code}: ${err.message})`);
    assert(err.message.includes('stalled'), 'actionable stall message');
    const elapsed = Date.now() - started;
    assert(elapsed < 5000, `the watchdog bounded the wait (${elapsed}ms), not an unbounded hang`);
  });

  // ── 7. frontend error table ──
  await test('7. frontend formatZeroGpuRunError: every code gets an actionable message', async () => {
    const { JSDOM } = require('jsdom');
    const fs = require('fs');
    const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>',
      { url: 'http://localhost:5000/', runScripts: 'outside-only' });
    const w = dom.window;
    const appSrc = fs.readFileSync(path.join(__dirname, '..', 'public', 'dashboard-app.js'), 'utf8');
    const m = appSrc.match(/\[TEST-HOOK:zeroGpuRunErrorFormat:START\]([\s\S]*?)\[TEST-HOOK:zeroGpuRunErrorFormat:END\]/);
    assert(m, 'TEST-HOOK markers present');
    w.eval('// ' + m[1] + '\n; window.__fn = formatZeroGpuRunError;');
    const fn = w.__fn;
    const cases = {
      gpu_unavailable: /unavailable right now/i,
      zerogpu_quota: /quota\/capacity/i,
      zerogpu_quota_exceeded: /quota\/capacity/i,
      zerogpu_timeout: /try a smaller model or run again/i,
      huggingface_auth_required: /Hugging Face auth/i,
      space_api_mismatch: /Space API mismatch/i,
      malformed_response: /broken response/i,
    };
    for (const [code, re] of Object.entries(cases)) {
      const lines = fn({ code, error: `detail for ${code}` });
      const text = lines.map((l) => l.text).join(' ');
      assert(re.test(text), `${code}: actionable message missing (got: ${text})`);
      assert(lines[0].color, 'a terminal colour is set');
    }
    const generic = fn({ code: 'something_new', error: 'mystery' });
    assert(generic[0].text.includes('something_new') && generic[0].text.includes('mystery'),
      'unknown codes surface the raw detail');
  });

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  if (failed) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
