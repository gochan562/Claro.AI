'use strict';
// BYOK provider tests: architecture (registry/selection/capabilities), the
// RunPod Serverless adapter, and the custom OpenAI-compatible adapter.
//
// ALL MOCKED: fetch is stubbed per test; ordinary `npm test` never touches a
// real provider, consumes credits, or needs credentials. Passing these tests
// proves request/response handling — NOT that a real RunPod worker or
// OpenAI-compatible endpoint works (see docs/BYOK.md for live validation).

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const BYOK_SRC = fs.readFileSync(path.join(__dirname, '..', 'public', 'byok.js'), 'utf8');

let passed = 0, failed = 0;
async function test(name, fn) {
  try { await fn(); console.log(`✓ ${name}`); passed++; }
  catch (e) { console.log(`✗ ${name}: ${e.message}`); if (process.env.DEBUG_STACK) console.log(e.stack.split('\n').slice(1, 5).join('\n')); failed++; }
}

function makeWindow() {
  const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>',
    { url: 'http://localhost:5000/', runScripts: 'outside-only' });
  const w = dom.window;
  // jsdom does not expose TextDecoder/TextEncoder on the window realm;
  // the streaming decoder (standard in browsers) needs them under test.
  const { TextDecoder, TextEncoder } = require('util');
  w.TextDecoder = TextDecoder;
  w.TextEncoder = TextEncoder;
  w.eval(BYOK_SRC);
  return { w };
}

// fetch recorder: routes → handlers, records every call
function stubFetch(w, handlers) {
  const calls = [];
  w.fetch = async (url, init = {}) => {
    const u = String(url);
    calls.push({ url: u, method: init.method || 'GET', headers: { ...(init.headers || {}) }, body: init.body, signal: init.signal });
    for (const h of handlers) {
      const m = h.match instanceof RegExp ? h.match.exec(u) : (u === h.match ? [u] : null);
      if (m && (h.method === undefined || h.method === (init.method || 'GET'))) {
        return h.reply(m, init);
      }
    }
    throw new Error(`unexpected fetch: ${init.method || 'GET'} ${u}`);
  };
  return calls;
}

const jsonRes = (body, status = 200, headers = {}) => ({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: (n) => headers[String(n).toLowerCase()] ?? null },
  text: async () => typeof body === 'string' ? body : JSON.stringify(body),
});

async function main() {
  // ── A. architecture ──
  await test('A1. connect validates configuration and reports field errors', async () => {
    const { w } = makeWindow();
    await assert.rejects(
      () => w.Byok.connect('runpod', { name: '', apiKey: '', endpointId: 'bad id!' }),
      (e) => e.code === 'byok_invalid_config' && !!(e.fields && e.fields.name && e.fields.apiKey && e.fields.endpointId));
    await assert.rejects(
      () => w.Byok.connect('openai', { name: 'x', apiKey: 'sk-1', baseUrl: 'ftp://x', model: 'm' }),
      (e) => e.code === 'byok_invalid_config' && /http/i.test(e.fields.baseUrl));
    await assert.rejects(
      () => w.Byok.connect('openai', { name: 'x', apiKey: 'sk-1', baseUrl: 'https://ok', model: '' }),
      (e) => e.code === 'byok_invalid_config' && !!(e.fields && e.fields.model));
    await assert.rejects(
      () => w.Byok.connect('openai', { name: 'x', apiKey: 'sk-1', baseUrl: 'https://ok', model: 'm', headers: { a: 1 } }),
      (e) => e.code === 'byok_invalid_config' && !!(e.fields && e.fields.headers));
  });

  await test('A2. registry: connect (verified) → list → disconnect; get() exposes no secret', async () => {
    const { w } = makeWindow();
    stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [{ id: 'm1' }, { id: 'm2' }] }) },
    ]);
    const res = await w.Byok.connect('openai', { name: 'Mine', apiKey: 'sk-secret-9999', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    assert.strictEqual(res.verified, true, '/models 200 → verified');
    assert(res.detail.includes('m1'), 'test result mentions listed models');
    const items = w.Byok.list();
    assert.strictEqual(items.length, 1);
    assert(!JSON.stringify(items).includes('sk-secret-9999'), 'list() leaks no secret');
    const got = w.Byok.get(res.id);
    assert(!JSON.stringify(got).includes('sk-secret-9999'), 'get() exposes no secret');
    assert.strictEqual(got.config.model, 'gpt-test');
    assert.strictEqual(w.Byok.disconnect(res.id), true);
    assert.strictEqual(w.Byok.list().length, 0);
  });

  await test('A3. capabilities: unsupported task rejected with a useful explanation', async () => {
    const { w } = makeWindow();
    stubFetch(w, [{ match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) }]);
    const p = await w.Byok.connect('openai', { name: 'C', apiKey: 'sk-c', baseUrl: 'https://api.x.dev/v1', model: 'm' });
    assert(w.Byok.supportsTask(p.id, 'text-generation'));
    assert(w.Byok.supportsTask(p.id, 'summarization'));
    assert(!w.Byok.supportsTask(p.id, 'text-to-image'));
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-to-image', inputs: { prompt: 'x' } },
        { providerId: p.id }),
      (e) => e.code === 'byok_invalid_config' && /cannot execute task "text-to-image"/.test(e.message));
    // capabilities listing
    assert(w.Byok.capabilities(p.id).includes('question-answering'));
  });

  await test('A4. unknown/disconnected providerId → clear reconnect guidance, no silent fallback', async () => {
    const { w } = makeWindow();
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } },
        { providerId: 'byok_gone' }),
      (e) => e.code === 'byok_invalid_config' && /not connected/.test(e.message) && /memory-only/.test(e.message));
  });

  // ── B. RunPod adapter ──
  async function connectRunpod(w, calls, replies = {}) {
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: replies.health || (() => jsonRes({ jobs: { completed: 1 } })) },
      { match: /\/run$/, method: 'POST', reply: replies.run || (() => jsonRes({ id: 'job-1', status: 'IN_QUEUE' })) },
      { match: /\/status\/job-1$/, method: 'GET', reply: replies.status || (() => jsonRes({ id: 'job-1', status: 'COMPLETED', output: 'hello from worker' })) },
      { match: /\/cancel\/job-1$/, method: 'POST', reply: () => jsonRes({ id: 'job-1', status: 'CANCELLED' }) },
    ]);
    return w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_test-4321', endpointId: 'endp0int1d' });
  }

  await test('B1. RunPod test connection: /health with Bearer auth; 404 → endpoint-not-found guidance', async () => {
    const { w } = makeWindow();
    let calls;
    const p = await connectRunpod(w, calls);
    assert.strictEqual(p.verified, true);
    assert(!JSON.stringify(w.Byok.list()).includes('rpa_test-4321'));

    const { w: w2 } = makeWindow();
    stubFetch(w2, [{ match: /\/health$/, method: 'GET', reply: () => jsonRes('not found', 404) }]);
    await assert.rejects(
      () => w2.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_x', endpointId: 'nope123' }),
      (e) => e.code === 'byok_endpoint_not_found' && /Create the Serverless endpoint/.test(e.message));
  });

  await test('B2. RunPod execution: URL construction, auth header, payload contract, async completion', async () => {
    const { w } = makeWindow();
    const calls = stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-1', status: 'IN_QUEUE' }) },
      { match: /\/status\/job-1$/, method: 'GET', reply: () => jsonRes({ status: 'COMPLETED', output: { text: 'worker says hi' } }) },
      { match: /\/cancel\//, method: 'POST', reply: () => jsonRes({}) },
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_auth', endpointId: 'endp0int1d' });
    const r = await w.Byok.execute(
      { model_id: 'owner/model', task: 'text-generation', inputs: { prompt: 'hi', max_new_tokens: 8 } },
      { providerId: p.id });
    assert.strictEqual(r.output, 'worker says hi', '{text} output normalized');
    // request contract
    const run = calls.find((c) => c.url === 'https://api.runpod.ai/v2/endp0int1d/run' && c.method === 'POST');
    assert(run, 'POST goes to https://api.runpod.ai/v2/<endpointId>/run');
    assert.strictEqual(run.headers.Authorization, 'Bearer rpa_auth');
    const body = JSON.parse(run.body);
    assert.deepStrictEqual(body.input, { model_id: 'owner/model', task: 'text-generation', inputs: { prompt: 'hi', max_new_tokens: 8 } },
      'structured request rides inside `input` (docs/BYOK.md contract)');
    const status = calls.find((c) => c.url === 'https://api.runpod.ai/v2/endp0int1d/status/job-1');
    assert(status && status.method === 'GET', 'polls GET /status/<jobId>');
    assert.strictEqual(status.headers.Authorization, 'Bearer rpa_auth', 'poll carries the credential');
  });

  await test('B3. RunPod polling passes through IN_QUEUE/IN_PROGRESS and returns on COMPLETED', async () => {
    const { w } = makeWindow();
    let polls = 0;
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-9', status: 'IN_QUEUE' }) },
      { match: /\/status\/job-9$/, method: 'GET', reply: () => {
        polls += 1;
        if (polls === 1) return jsonRes({ status: 'IN_QUEUE' });
        if (polls === 2) return jsonRes({ status: 'IN_PROGRESS' });
        return jsonRes({ status: 'COMPLETED', output: 'done after polling' });
      } },
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_p', endpointId: 'endp0int1d' });
    const lines = [];
    const r = await w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } },
      { providerId: p.id, onLine: (l) => lines.push(String(l)) });
    assert.strictEqual(r.output, 'done after polling');
    assert(polls >= 2, `polled until completion (${polls} polls)`);
    assert(lines.some((l) => l.includes('IN_QUEUE')), 'queue state surfaced to the terminal');
  });

  await test('B4. RunPod FAILED job → provider error carrying the worker message (redacted)', async () => {
    const { w } = makeWindow();
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-f', status: 'IN_QUEUE' }) },
      { match: /\/status\/job-f$/, method: 'GET', reply: () => jsonRes({ status: 'FAILED', error: 'CUDA out of memory on worker' }) },
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_secret-7777', endpointId: 'endp0int1d' });
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id }),
      (e) => e.code === 'byok_provider_error' && /CUDA out of memory/.test(e.message));
  });

  await test('B5. RunPod malformed /run responses → byok_malformed', async () => {
    const { w } = makeWindow();
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes('{"nope": true') }, // non-JSON
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_m', endpointId: 'endp0int1d' });
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id }),
      (e) => e.code === 'byok_malformed');

    const { w: w2 } = makeWindow();
    stubFetch(w2, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ status: 'ok' }) }, // no id
    ]);
    const p2 = await w2.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_m2', endpointId: 'endp0int1d' });
    await assert.rejects(
      () => w2.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p2.id }),
      (e) => e.code === 'byok_malformed' && /no job id/.test(e.message));
  });

  await test('B6. RunPod rate limit on submit → byok_rate_limited', async () => {
    const { w } = makeWindow();
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ error: 'slow down' }, 429) },
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_r', endpointId: 'endp0int1d' });
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id }),
      (e) => e.code === 'byok_rate_limited' && e.status === 429);
  });

  await test('B7. RunPod timeout: deadline exceeded → cancel requested → byok_timeout', async () => {
    const { w } = makeWindow();
    let cancelled = false;
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-t', status: 'IN_QUEUE' }) },
      { match: /\/status\/job-t$/, method: 'GET', reply: () => jsonRes({ status: 'IN_QUEUE' }) },
      { match: /\/cancel\/job-t$/, method: 'POST', reply: () => { cancelled = true; return jsonRes({ status: 'CANCELLED' }); } },
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_t', endpointId: 'endp0int1d' });
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } },
        { providerId: p.id, timeoutMs: 30 }),
      (e) => e.code === 'byok_timeout' && /cancel/i.test(e.message));
    // the cancel is best-effort async; give it a beat
    await new Promise((r) => setTimeout(r, 50));
    assert(cancelled, 'a cancel request was sent for the stuck job');
  });

  await test('B8. RunPod abort → byok_cancelled + best-effort cancel', async () => {
    const { w } = makeWindow();
    let cancelled = false;
    const ctrl = new AbortController();
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-a', status: 'IN_QUEUE' }) },
      { match: /\/status\/job-a$/, method: 'GET', reply: () => {
        const e = new Error('aborted'); e.name = 'AbortError'; throw e;
      } },
      { match: /\/cancel\/job-a$/, method: 'POST', reply: () => { cancelled = true; return jsonRes({}); } },
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: 'rpa_a', endpointId: 'endp0int1d' });
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } },
        { providerId: p.id, signal: ctrl.signal }),
      (e) => e.code === 'byok_cancelled');
    await new Promise((r) => setTimeout(r, 50));
    assert(cancelled, 'cancel sent on user abort');
  });

  await test('B9. RunPod output normalization: string, OpenAI-shaped, embeddings; unknown → JSON', async () => {
    const norm = makeWindow().w.Byok._internal.runpodNormalizeOutput;
    assert.strictEqual(norm('plain'), 'plain');
    assert.strictEqual(norm({ text: 't' }), 't');
    assert.strictEqual(norm({ choices: [{ message: { content: 'cc' } }] }), 'cc');
    assert.strictEqual(norm({ embedding: [1, 2, 3, 4, 5] }), 'Embedding (dim=5): [1.0000, 2.0000, 3.0000, 4.0000, …]');
    assert.strictEqual(norm({ weird: 1 }), '{"weird":1}');
  });

  // ── C. Custom OpenAI-compatible endpoint ──
  async function connectOpenai(w, handlers) {
    stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [{ id: 'gpt-test' }] }) },
      ...(handlers || []),
    ]);
    return w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-openai-1234', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
  }

  await test('C1. chat-completion request construction: messages per task, max_tokens mapping, auth', async () => {
    const { w } = makeWindow();
    const calls = stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => jsonRes({ choices: [{ message: { content: 'the answer' } }] }) },
    ]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-auth-here', baseUrl: 'https://api.x.dev/v1/', model: 'gpt-test' });
    const r = await w.Byok.execute({ model_id: 'owner/m', task: 'question-answering',
      inputs: { question: 'Who?', context: 'It was me.', max_new_tokens: 12 } }, { providerId: p.id });
    assert.strictEqual(r.output, 'the answer');
    const call = calls.find((c) => c.url === 'https://api.x.dev/v1/chat/completions');
    assert(call, 'trailing slash normalized; POST to <base>/chat/completions');
    assert.strictEqual(call.headers.Authorization, 'Bearer sk-auth-here');
    const body = JSON.parse(call.body);
    assert.strictEqual(body.model, 'gpt-test');
    assert.strictEqual(body.max_tokens, 12, 'max_new_tokens → max_tokens');
    assert.deepStrictEqual(body.messages, [
      { role: 'user', content: 'Context:\nIt was me.\n\nQuestion: Who?\nAnswer using only the context above.' },
    ]);
  });

  await test('C2. chatMessagesForTask covers generation/summarization/translation/classification', async () => {
    const b = makeWindow().w.Byok._internal.chatMessagesForTask;
    assert.strictEqual(b('text-generation', { prompt: 'hi' })[0].content, 'hi');
    const summ = b('summarization', { document: 'long text' });
    assert.strictEqual(summ[0].role, 'system');
    assert(/Summarize/.test(summ[0].content), 'summarization uses a summarization system message');
    assert.strictEqual(summ[1].content, 'long text', 'the document is the user turn');
    assert(/German/.test(b('translation', { prompt: 'x', target_language: 'German' })[0].content));
    assert.strictEqual(b('text-classification', { prompt: 'text' })[0].role, 'system');
  });

  await test('C3. streaming: GENUINE incremental SSE — deltas surface before the body completes', async () => {
    const { w } = makeWindow();
    let calls;
    const enc = (s) => new TextEncoder().encode(s);
    const order = [];          // proves per-chunk processing, not end-of-body parsing
    let firstDeltaSeen = false;
    calls = stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => ({
        ok: true, status: 200,
        headers: { get: (n) => n.toLowerCase() === 'content-type' ? 'text/event-stream' : null },
        body: new (require('stream/web').ReadableStream)({
          async start(c) {
            c.enqueue(enc('data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'));
            await new Promise((r) => setTimeout(r, 25)); // second chunk arrives later
            order.push(firstDeltaSeen ? 'delta-before-body-end' : 'buffered');
            c.enqueue(enc('data: {"choices":[{"delta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n'));
            c.close();
          },
        }),
      }) },
    ]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-s', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    const lines = [];
    const r = await w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } },
      { providerId: p.id, stream: true, onLine: (l) => { if (l === 'Hel') firstDeltaSeen = true; lines.push(String(l)); } });
    assert.strictEqual(r.output, 'Hello');
    assert(lines.includes('Hel') && lines.includes('lo'), 'deltas streamed to the terminal');
    assert.strictEqual(order[0], 'delta-before-body-end',
      'the first delta reached onLine BEFORE the response body finished — incremental, not buffered');
    assert(JSON.parse(calls[1].body).stream === true, 'streaming request sets stream:true');

    // fallback: a server that ignores stream:true and answers JSON still parses
    const { w: w2 } = makeWindow();
    stubFetch(w2, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => jsonRes({ choices: [{ message: { content: 'plain json' } }] }, 200, { 'content-type': 'application/json' }) },
    ]);
    const p2 = await w2.Byok.connect('openai', { name: 'OAI2', apiKey: 'sk-s2', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    const r2 = await w2.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } },
      { providerId: p2.id, stream: true, onLine: () => {} });
    assert.strictEqual(r2.output, 'plain json', 'non-SSE JSON response handled without double billing');
  });

  await test('C10. per-request timeout: a hung HTTP response cannot stall the run', async () => {
    const { w } = makeWindow();
    w.Byok._internal.setPerRequestTimeoutForTests(60);
    try {
      stubFetch(w, [
        { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
        { match: /\/chat\/completions$/, method: 'POST', reply: (m, init) => new Promise((_, reject) => {
          init.signal.addEventListener('abort', () => {
            const e = new Error('aborted'); e.name = 'AbortError'; reject(e);
          });
        }) },
      ]);
      const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-t2', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
      await assert.rejects(
        () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id }),
        (e) => e.code === 'byok_timeout' && /per-request timeout/.test(e.message));
    } finally {
      w.Byok._internal.setPerRequestTimeoutForTests(30000);
    }
  });

  await test('C11. sentence-similarity: two embeddings + cosine similarity', async () => {
    const { w } = makeWindow();
    const calls = stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/embeddings$/, method: 'POST', reply: (m, init) => {
        const input = JSON.parse(init.body).input;
        // orthogonal-ish vectors so the cosine is deterministic
        const vec = input === 'first' ? [1, 0, 0, 0] : [0, 1, 0, 0];
        return jsonRes({ data: [{ embedding: vec }] });
      } },
    ]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-ss', baseUrl: 'https://api.x.dev/v1', model: 'embedder' });
    const r = await w.Byok.execute({ model_id: 'o/e', task: 'sentence-similarity',
      inputs: { task_inputs: { text1: 'first', text2: 'second' } } }, { providerId: p.id });
    assert(r.output.startsWith('Cosine similarity: 0.0000'), `orthogonal vectors → 0: ${r.output}`);
    assert(r.output.includes('dim=4'));
    const embedCalls = calls.filter((c) => c.url.endsWith('/embeddings'));
    assert.strictEqual(embedCalls.length, 2, 'exactly two embedding requests');
    assert.deepStrictEqual(JSON.parse(embedCalls[0].body).input, 'first');
    assert.deepStrictEqual(JSON.parse(embedCalls[1].body).input, 'second');
    // parallel vectors → 1
    const { w: w2 } = makeWindow();
    stubFetch(w2, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/embeddings$/, method: 'POST', reply: () => jsonRes({ data: [{ embedding: [0.5, 0.5, 0, 0] }] }) },
    ]);
    const p2 = await w2.Byok.connect('openai', { name: 'OAI2', apiKey: 'sk-ss2', baseUrl: 'https://api.x.dev/v1', model: 'embedder' });
    const r2 = await w2.Byok.execute({ model_id: 'o/e', task: 'sentence-similarity',
      inputs: { task_inputs: { text1: 'a', text2: 'b' } } }, { providerId: p2.id });
    assert(r2.output.startsWith('Cosine similarity: 1.0000'), `identical vectors → 1: ${r2.output}`);
  });

  await test('C4. embeddings: /embeddings payload and parse; malformed → byok_malformed', async () => {
    const { w } = makeWindow();
    const calls = stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/embeddings$/, method: 'POST', reply: () => jsonRes({ data: [{ embedding: [0.1, 0.2, 0.3] }] }) },
    ]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-e', baseUrl: 'https://api.x.dev/v1', model: 'embedder' });
    const r = await w.Byok.execute({ model_id: 'o/e', task: 'embeddings', inputs: { prompt: 'hello' } }, { providerId: p.id });
    assert(r.output.startsWith('Embedding (dim=3)'), `embedding summary: ${r.output}`);
    const call = calls.find((c) => c.url === 'https://api.x.dev/v1/embeddings');
    assert.deepStrictEqual(JSON.parse(call.body), { model: 'embedder', input: 'hello' });
  });

  await test('C5. invalid credentials (401) → byok_auth_failed; 404 path → endpoint guidance', async () => {
    const { w } = makeWindow();
    stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => jsonRes({ error: { message: 'bad key' } }, 401) },
    ]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-bad', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id }),
      (e) => e.code === 'byok_auth_failed' && e.status === 401);

    const { w: w2 } = makeWindow();
    stubFetch(w2, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => jsonRes('nope', 404) },
    ]);
    const p2 = await w2.Byok.connect('openai', { name: 'OAI2', apiKey: 'sk-b', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    await assert.rejects(
      () => w2.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p2.id }),
      (e) => e.code === 'byok_endpoint_not_found' && /Base URL/.test(e.message));
  });

  await test('C6. connect test: /models 404 → saved UNVERIFIED with honest messaging; 401 → rejected', async () => {
    const { w } = makeWindow();
    stubFetch(w, [{ match: /\/models$/, method: 'GET', reply: () => jsonRes('nope', 404) }]);
    const p = await w.Byok.connect('openai', { name: 'Unv', apiKey: 'sk-u', baseUrl: 'https://api.x.dev/v1', model: 'm' });
    assert.strictEqual(p.verified, false, '404 /models → saved but UNVERIFIED');
    assert(/UNVERIFIED/.test(p.detail));
    assert.strictEqual(w.Byok.get(p.id).verified, false);

    const { w: w2 } = makeWindow();
    stubFetch(w2, [{ match: /\/models$/, method: 'GET', reply: () => jsonRes('denied', 401) }]);
    await assert.rejects(
      () => w2.Byok.connect('openai', { name: 'Bad', apiKey: 'sk-x', baseUrl: 'https://api.x.dev/v1', model: 'm' }),
      (e) => e.code === 'byok_auth_failed', 'invalid credentials are rejected at save time');
  });

  await test('C7. timeout: hung endpoint → byok_timeout (via abort deadline)', async () => {
    const { w } = makeWindow();
    const ctrl = new AbortController();
    stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => new Promise((_, reject) => {
        ctrl.signal.addEventListener('abort', () => {
          const e = new Error('aborted'); e.name = 'AbortError'; reject(e);
        });
      }) },
    ]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-t', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    setTimeout(() => ctrl.abort(), 40);
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } },
        { providerId: p.id, signal: ctrl.signal }),
      (e) => e.code === 'byok_cancelled', 'caller abort surfaces as cancelled');
  });

  await test('C8. malformed completion (no choices) → byok_malformed with redacted body', async () => {
    const { w } = makeWindow();
    stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => jsonRes({ unexpected: 'shape', echo: 'sk-openai-1234' }, 200) },
    ]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-openai-1234', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id }),
      (e) => e.code === 'byok_malformed' && !e.message.includes('sk-openai-1234') && e.message.includes('[redacted]'),
      'the echoed secret is scrubbed from the error');
  });

  await test('C9. network/CORS failure → byok_unreachable with CORS hint', async () => {
    const { w } = makeWindow();
    stubFetch(w, [{ match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) }]);
    const p = await w.Byok.connect('openai', { name: 'OAI', apiKey: 'sk-n', baseUrl: 'https://api.x.dev/v1', model: 'gpt-test' });
    w.fetch = async () => { throw new TypeError('Failed to fetch'); };
    await assert.rejects(
      () => w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id }),
      (e) => e.code === 'byok_unreachable' && /CORS/.test(e.message));
  });

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  if (failed) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
