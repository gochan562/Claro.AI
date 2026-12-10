'use strict';
// ZeroGPU request-contract tests: deduplication, abort/cancel handling, and
// the error-cache eviction rule. All against a stubbed fetch — no network,
// no GPU, no quota consumption. (These are MOCKED provider tests: passing
// them does NOT prove real GPU inference works.)
//
// Complements zerogpu_provider.test.js (request shape + error mapping) and
// zerogpu_auth_schema.test.js (token forwarding + deployed-schema gate).

const assert = require('assert');
const path = require('path');
const { ZeroGPUBackend, GpuError, __clearInflightRequestsForTests } = require(path.join(__dirname, '..', 'gpu_backends.js'));

// The dedup cache is module-level and outlives a run() by ~1s by design;
// clear it before every check so tests stay order-independent.
function isolatedBackend() {
  __clearInflightRequestsForTests();
  return new ZeroGPUBackend(BASE);
}

let passed = 0, failed = 0;
async function test(name, fn) {
  try { await fn(); console.log(`✓ ${name}`); passed++; }
  catch (e) { console.log(`✗ ${name}: ${e.message}`); failed++; }
}

const BASE = { ZEROGPU_SPACE: 'Gochan562/claro_ai_gpu' };
const REQ = (over = {}) => Object.assign({
  model_id: 'owner/m', task: 'text-generation',
  inputs: { prompt: 'p', max_new_tokens: 8 },
}, over);

function stubSse(eventId, text, delayMs = 0) {
  return async (url, init = {}) => {
    if (String(url).endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') {
      return { ok: true, status: 200, headers: { get: () => 'application/json' }, text: async () => JSON.stringify({ event_id: eventId }) };
    }
    if (String(url).includes(`/gradio_api/call/generate/${eventId}`)) {
      if (delayMs) await new Promise((r) => setTimeout(r, delayMs));
      const sse = `event: complete\ndata: [${JSON.stringify(text)}]\n\n`;
      const { Readable } = require('stream');
      const chunks = sse.split(/(?<=\n)/).map((s) => new TextEncoder().encode(s));
      return {
        ok: true, status: 200,
        headers: { get: () => 'text/event-stream' },
        text: async () => sse,
        body: new ReadableStream({
          start(c) { chunks.forEach((x) => c.enqueue(x)); c.close(); },
        }),
      };
    }
    throw new Error(`unexpected fetch: ${url}`);
  };
}

const sseBody = (text) => {
  const { ReadableStream } = require('stream/web');
  const bytes = new TextEncoder().encode(`event: complete\ndata: [${JSON.stringify(text)}]\n\n`);
  return new ReadableStream({ start(c) { c.enqueue(bytes); c.close(); } });
};

async function main() {
  // ── 1. concurrent identical requests are deduplicated to ONE Space call ──
  await test('1. identical in-flight requests share one Space call', async () => {
    let posts = 0;
    const realFetch = global.fetch;
    global.fetch = async (url, init) => {
      if (String(url).endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') {
        posts += 1;
        await new Promise((r) => setTimeout(r, 30)); // keep it in-flight briefly
        return { ok: true, status: 200, headers: { get: () => 'application/json' }, text: async () => JSON.stringify({ event_id: 'evt-dedup' }) };
      }
      if (String(url).includes('/gradio_api/call/generate/evt-dedup')) {
        return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: sseBody('shared') };
      }
      throw new Error(`unexpected fetch: ${url}`);
    };
    try {
      const b = isolatedBackend();
      const [a1, a2] = await Promise.all([b.run(REQ({ model_id: 'owner/dedup' }), new AbortController().signal), b.run(REQ({ model_id: 'owner/dedup' }), new AbortController().signal)]);
      assert.strictEqual(posts, 1, `one POST for two identical in-flight requests (got ${posts})`);
      assert(a1.output === a2.output && a1.output.includes('shared'), 'both callers receive the same result');
    } finally { global.fetch = realFetch; }
  });

  // ── 2. a completed result is briefly cached for rapid re-requests ──
  await test('2. rapid re-request within the cache window reuses the result (quota protection)', async () => {
    let posts = 0;
    const realFetch = global.fetch;
    global.fetch = async (url, init) => {
      if (String(url).endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') { posts += 1; return { ok: true, status: 200, headers: { get: () => 'application/json' }, text: async () => JSON.stringify({ event_id: 'evt-cache' }) }; }
      if (String(url).includes('/gradio_api/call/generate/evt-cache')) {
        return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: sseBody('cached') };
      }
      throw new Error(`unexpected fetch: ${url}`);
    };
    try {
      const b = isolatedBackend();
      await b.run(REQ({ model_id: 'owner/cache' }), new AbortController().signal);
      await b.run(REQ({ model_id: 'owner/cache' }), new AbortController().signal); // immediately after success
      assert.strictEqual(posts, 1, `second rapid request must reuse the cached result (posts=${posts})`);
    } finally { global.fetch = realFetch; }
  });

  // ── 3. failures are never replayed to later callers ──
  // (non-transient failure: a DNS TypeError would now be retried in-run and
  // succeed — that path is covered by test/zerogpu_reliability.test.js 2c)
  await test('3. a failed request is evicted immediately — the retry makes a REAL call', async () => {
    let posts = 0;
    const realFetch = global.fetch;
    global.fetch = async (url, init) => {
      if (String(url).endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') {
        posts += 1;
        if (posts === 1) { // first call fails with a NON-retryable auth error
          return { ok: false, status: 401, headers: { get: () => 'application/json' }, text: async () => JSON.stringify({ message: 'Invalid credentials in Authorization header' }) };
        }
        return { ok: true, status: 200, headers: { get: () => 'application/json' }, text: async () => JSON.stringify({ event_id: 'evt-retry' }) };
      }
      if (String(url).includes('/gradio_api/call/generate/evt-retry')) {
        return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: sseBody('recovered') };
      }
      throw new Error(`unexpected fetch: ${url}`);
    };
    try {
      const b = isolatedBackend();
      await assert.rejects(() => b.run(REQ({ model_id: 'owner/retry' }), new AbortController().signal), /Hugging Face rejected/);
      const r = await b.run(REQ({ model_id: 'owner/retry' }), new AbortController().signal); // same body, fresh attempt
      assert(r.output.includes('recovered'), 'retry gets a fresh, successful result');
      assert.strictEqual(posts, 2, 'the retry must make a real second POST (never replay errors)');
    } finally { global.fetch = realFetch; }
  });

  // ── 4. caller abort is classified as cancelled (499), never a false success ──
  await test('4. aborting mid-call rejects with cancelled (499)', async () => {
    const realFetch = global.fetch;
    global.fetch = async (url, init) => {
      if (String(url).endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') {
        return new Promise((_, reject) => {
          init.signal.addEventListener('abort', () => {
            const e = new Error('The operation was aborted');
            e.name = 'AbortError';
            reject(e);
          });
        });
      }
      throw new Error(`unexpected fetch: ${url}`);
    };
    try {
      const b = new ZeroGPUBackend(BASE);
      const ctrl = new AbortController();
      const p = b.run(REQ({ model_id: 'owner/abort' }), ctrl.signal);
      setTimeout(() => ctrl.abort(), 20);
      let err = null;
      try { await p; } catch (e) { err = e; }
      assert(err instanceof GpuError, 'typed error thrown');
      assert.strictEqual(err.code, 'cancelled', `abort must classify as cancelled, got ${err.code}`);
      assert.strictEqual(err.status, 499);
    } finally { global.fetch = realFetch; }
  });

  // ── 5. distinct requests are never cross-deduplicated ──
  await test('5. requests differing in model/prompt/task_inputs get separate calls', async () => {
    let posts = 0;
    const realFetch = global.fetch;
    global.fetch = async (url, init) => {
      if (String(url).endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') { posts += 1; return { ok: true, status: 200, headers: { get: () => 'application/json' }, text: async () => JSON.stringify({ event_id: 'evt-x' + posts }) }; }
      if (String(url).includes('/gradio_api/call/generate/evt-x')) {
        return { ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: sseBody(`o${posts}`) };
      }
      throw new Error(`unexpected fetch: ${url}`);
    };
    try {
      const b = new ZeroGPUBackend(BASE);
      await b.run(REQ(), new AbortController().signal);
      await b.run(REQ({ model_id: 'owner/other' }), new AbortController().signal);
      await b.run(REQ({ inputs: { prompt: 'other prompt', max_new_tokens: 8 } }), new AbortController().signal);
      assert.strictEqual(posts, 3, `distinct requests must not share results (posts=${posts})`);
    } finally { global.fetch = realFetch; }
  });

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  if (failed) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
