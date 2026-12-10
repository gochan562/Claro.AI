'use strict';

// End-to-end test for the ZeroGPU provider integration.
//
// Runs WITHOUT the real Hugging Face Space (which subjects us to ZeroGPU's
// anonymous quota).  We stub `global.fetch` with an httplib-style mock that
// answers the two endpoints we hit:
//   1. POST {base}/gradio_api/call/v2/generate           → {"event_id": "..."}
//   2. GET  {base}/gradio_api/call/generate/<event_id>    → SSE stream ending
//                                                            in `event: complete\ndata: ["<text>"]`
//
// Then we drive the same ZeroGPUBackend.run() that the express handler uses,
// assert the structured request maps correctly to {prompt, max_new_tokens},
// assert the SSE is parsed correctly, and assert error codes for the various
// failure modes the Space can return (quota, Not Found, malformed, …).

const assert = require('assert');
const path = require('path');
const { ZeroGPUBackend, normalizeStructuredRequest, GpuError } = require(path.join(__dirname, '..', 'gpu_backends.js'));

let calls = [];
function setBackendResponses(scenario) {
  calls = [];
  global.fetch = async (url, init = {}) => {
    const u = String(url);
    calls.push({ url: u, method: init.method || 'GET', body: init.body });
    const r = await scenario(u, init);
    if (r instanceof Error) throw r;
    const responseText = r.text ?? (r.json !== undefined ? JSON.stringify(r.json) : '');
    const responseHeaders = r.headers || { 'content-type': r.json !== undefined ? 'application/json' : 'text/event-stream' };
    return {
      ok: r.ok ?? true,
      status: r.status ?? 200,
      headers: {
        get: (name) => responseHeaders[name.toLowerCase()],
      },
      async json() { return r.json; },
      async text() { return responseText; },
      get body() {
        if (r.body === null || r.body === undefined) return null;
        const { Readable } = require('stream');
        const chunks = r.body.split(/(?<=\n)/).map((s) => new TextEncoder().encode(s));
        const rs = new ReadableStream({
          start(controller) { chunks.forEach((c) => controller.enqueue(c)); controller.close(); },
        });
        return rs;
      },
    };
  };
}

async function run() {
  const infra = { ZEROGPU_SPACE: 'Gochan562/claro_ai_gpu' };

  // ─── 1. Normal text-generation call ├──
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') {
      const b = JSON.parse(init.body);
      assert.strictEqual(typeof b.prompt, 'string');
      assert.strictEqual(typeof b.max_new_tokens, 'number');
      return { status: 200, json: { event_id: 'evt-1' } };
    }
    if (u.endsWith('/gradio_api/call/generate/evt-1') && init.method == null) {
      return {
        ok: true,
        status: 200,
        body:
          'event: complete\ndata: ["Once upon a time, there was a king who loved horses."]\n\n',
      };
    }
    return { status: 404, text: 'unexpected' };
  });
  const backend = new ZeroGPUBackend(infra);
  const result = await backend.run(
    { model_id: 'HuggingFaceTB/SmolLM3-3B', task: 'text-generation', inputs: { prompt: 'Once upon a time', max_new_tokens: 40 } },
    new AbortController().signal,
    () => {}
  );
  assert(result.output && result.output.includes('Once upon a time'), 'output should be a string');
  console.log('✓ test 1: normal text-generation succeeds');

  // verify request mapping — the Space now consumes model_id+task so the
  // backend actually uses the incoming structured request instead of the
  // hard-coded default.
  assert.deepStrictEqual(
    JSON.parse(calls[0].body),
    {
      prompt: 'Once upon a time',
      max_new_tokens: 40,
      model_id: 'HuggingFaceTB/SmolLM3-3B',
      task: 'text-generation',
    }
  );
  console.log('✓ test 1b: structured request maps to {prompt, max_new_tokens, model_id, task}');

  // ─── 1c. Regression: max_new_tokens + temperature + top_p reach the Space unchanged ─
  // Pins the exact URL and body so a future "soft-rejected with 404 during restart"
  // regression cannot silently alter the wire format.
  let capturedPost = null;
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') {
      capturedPost = { url: u, body: init.body };
      return { status: 200, json: { event_id: 'evt-reg' } };
    }
    if (u.endsWith('/gradio_api/call/generate/evt-reg')) {
      return { ok: true, status: 200, body: 'event: complete\ndata: ["ok"]\n\n' };
    }
    return { status: 404, text: 'unexpected' };
  });
  await new ZeroGPUBackend(infra).run(
    { model_id: 'SakanaAI/EvoLLM-JP-v1-7B', task: 'text-generation',
      inputs: { prompt: 'once upon a time,', max_new_tokens: 300, temperature: 0.5, top_p: 0.85 } },
    new AbortController().signal
  );
  assert(capturedPost && capturedPost.url.endsWith('/gradio_api/call/v2/generate'),
    'POST must hit /gradio_api/call/v2/generate');
  assert.deepStrictEqual(
    JSON.parse(capturedPost.body),
    { prompt: 'once upon a time,', max_new_tokens: 300, model_id: 'SakanaAI/EvoLLM-JP-v1-7B',
      task: 'text-generation', temperature: 0.5, top_p: 0.85 },
    'non-default temperature/top_p must be forwarded verbatim to the Space'
  );
  console.log('✓ test 1c: max_new_tokens=300 + temperature + top_p reach Space verbatim');

  // ─── 2. Quota exhausted ├──
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-q' } };
    if (u.endsWith('/gradio_api/call/generate/evt-q')) {
      return {
        ok: true,
        status: 200,
        body: 'event: error\ndata: {"error": "You have exceeded your ZeroGPU runs limit. Authenticate with a Hugging Face token for more quota - https://huggingface.co/settings/tokens", "title": "ZeroGPU quota exceeded"}\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  let err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'HuggingFaceTB/SmolLM3-3B', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err, 'expected an error');
  assert(err instanceof GpuError, 'should be GpuError');
  assert.strictEqual(err.code, 'zerogpu_quota', 'code should be zerogpu_quota');
  console.log('✓ test 2: ZeroGPU quota error mapped to code=zerogpu_quota');

  // ─── 3. Space API mismatch (404 on POST: endpoint renamed / v2 absent) ├──
  setBackendResponses(() => ({ status: 404, text: '404: Not Found' }));
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err && err.code === 'space_api_mismatch', 'code should be space_api_mismatch');
  console.log('✓ test 3: Space API mismatch (404 on POST) → code=space_api_mismatch');

  // ─── 4. Invalid model id (validator level) ├──
  err = null;
  try {
    normalizeStructuredRequest({ model_id: 'bad', task: 'text-generation', inputs: { prompt: 'x' } });
  } catch (e) { err = e; }
  assert(err && err.code === 'invalid_model_id');
  console.log('✓ test 4: invalid model_id raised before any network call');

  // ─── 5. Missing prompt ├──
  err = null;
  try {
    normalizeStructuredRequest({ model_id: 'm/m', task: 'text-generation', inputs: {} });
  } catch (e) { err = e; }
  assert(err && err.code === 'bad_request');
  console.log('✓ test 5: missing prompt → bad_request');

  // ─── 6. max_new_tokens over the hard limit → clear validation error ──
  // (never silently reduced)
  err = null;
  try {
    normalizeStructuredRequest({
      model_id: 'm/m', task: 'text-generation',
      inputs: { prompt: 'x', max_new_tokens: 99999 },
    });
  } catch (e) { err = e; }
  assert(err && err instanceof GpuError, 'expected GpuError');
  assert.strictEqual(err.code, 'bad_request', 'over-limit value must be rejected, not clamped');
  assert(err.message.includes('2048'), 'error should state the hard limit');
  assert.strictEqual(err.status, 400);
  console.log('✓ test 6: max_new_tokens=99999 rejected with 400/bad_request (no silent clamp)');

  // An in-limit value passes through verbatim.
  const norm = normalizeStructuredRequest({
    model_id: 'm/m', task: 'text-generation',
    inputs: { prompt: 'x', max_new_tokens: 1500 },
  });
  assert.strictEqual(norm.max_new_tokens, 1500, 'in-limit value passes through untouched');
  console.log('✓ test 6b: max_new_tokens=1500 (≤2048) passes through unchanged');

  // Gradio can also reject with the slider-max error; surface it.
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-999' } };
    if (u.endsWith('/gradio_api/call/generate/evt-999')) {
      return {
        ok: true,
        status: 200,
        body: 'event: error\ndata: {"error": "Value 999 is greater than maximum value 2048.", "title": "Error"}\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 999 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err && err instanceof GpuError);
  assert(err.message.includes('greater than maximum value 2048'));
  console.log('✓ test 7: Gradio validation error surfaced');

  // ─── 8. Malformed response (stream ends without complete frame) ├──
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-mal' } };
    if (u.endsWith('/gradio_api/call/generate/evt-mal')) return { ok: true, status: 200, body: 'event: heartbeat\ndata: ...\n\n' };
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err && err.code === 'malformed_response');
  console.log('✓ test 8: stream without complete frame → malformed_response');

  // ─── 9. Status probe discovers the Space via /gradio_api/info ├──
  setBackendResponses((u) => {
    if (u.endsWith('/gradio_api/info')) return { ok: true, status: 200, text: '{}' };
    if (u.endsWith('/gradio_api/config')) return { ok: false, status: 404, text: '404' };
    return { ok: false, status: 404, text: '?' };
  });
  const st = await new ZeroGPUBackend(infra).status();
  assert.strictEqual(st.state, 'connected');
  assert.strictEqual(st.space, 'Gochan562/claro_ai_gpu');
  console.log('✓ test 9: status() probes /gradio_api/info and reports connected');

  // ─── 10. Space returns [CLARO:invalid_model_id] inside the success frame ├──
  // The Space, after becoming a generic backend, surfaces model-load failures
  // as structured strings in the `event: complete` data rather than falling
  // back to SmolLM3-3B.  The local provider must convert that into a typed
  // GpuError so the dashboard can show a real error instead of fake text.
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-claro' } };
    if (u.endsWith('/gradio_api/call/generate/evt-claro')) {
      return {
        ok: true, status: 200,
        body: 'event: complete\ndata: "[CLARO:model_load_error] Could not read AutoConfig for some/bad-repo"\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'some/bad-repo', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err instanceof GpuError, 'should be GpuError');
  assert.strictEqual(err.code, 'model_load_error', 'code parsed from [CLARO:...] prefix');
  assert(err.message.includes('Could not read AutoConfig for some/bad-repo'));
  console.log('✓ test 10: structured [CLARO:<code>] error from complete frame mapped to typed code');

  // ─── 11. Duplicate in-flight request deduplication ────────────────────────
  // Two identical concurrent run() calls (double-click / re-render) must
  // produce exactly ONE POST to the Space — a duplicate must never consume
  // GPU quota twice.
  setBackendResponses(async (u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate') && init.method === 'POST') {
      // Slow POST so the second request arrives while the first is in-flight.
      await new Promise((resolve) => setTimeout(resolve, 30));
      return { status: 200, json: { event_id: 'evt-dup' } };
    }
    if (u.endsWith('/gradio_api/call/generate/evt-dup')) {
      return { ok: true, status: 200, body: 'event: complete\ndata: ["dup-ok"]\n\n' };
    }
    return { status: 404, text: '?' };
  });
  const dupBackend = new ZeroGPUBackend(infra);
  const dupBody = { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'same prompt', max_new_tokens: 10 } };
  const [rA, rB] = await Promise.all([
    dupBackend.run(dupBody, new AbortController().signal),
    dupBackend.run(dupBody, new AbortController().signal),
  ]);
  assert(rA.output.includes('dup-ok') && rB.output.includes('dup-ok'), 'both callers get the result');
  const postCount = calls.filter((c) => c.method === 'POST').length;
  assert.strictEqual(postCount, 1, `duplicate request must reuse the in-flight call (got ${postCount} POSTs)`);
  console.log('✓ test 11: duplicate concurrent request deduplicated (1 POST for 2 runs)');

  // ─── 12. Space returns [CLARO:zerogpu_quota] inside the success frame ──
  // Scheduler-side GPU denials (quota/runs-limit) must arrive typed as
  // zerogpu_quota — never disguised as a model error — with an actionable
  // message (quota/billing), status 502.
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-quota' } };
    if (u.endsWith('/gradio_api/call/generate/evt-quota')) {
      return {
        ok: true, status: 200,
        body: 'event: complete\ndata: "[CLARO:zerogpu_quota] ZeroGPU cannot provide a GPU right now: You have exceeded your ZeroGPU runs limit"\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err instanceof GpuError, 'should be GpuError');
  assert.strictEqual(err.code, 'zerogpu_quota', 'quota string must map to zerogpu_quota, not model_runtime');
  assert.strictEqual(err.status, 502);
  console.log('✓ test 12: [CLARO:zerogpu_quota] from complete frame mapped to typed quota error');

  // ─── 13. Bare scheduler denial (e.g. AcceleratorError class) still classifies
  // by message: runs-limit text without a quota title must map to zerogpu_quota.
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-acc' } };
    if (u.endsWith('/gradio_api/call/generate/evt-acc')) {
      return {
        ok: true, status: 200,
        body: 'event: error\ndata: {"error": "AcceleratorError: You have exceeded your ZeroGPU runs limit"}\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err instanceof GpuError, 'should be GpuError');
  assert.strictEqual(err.code, 'zerogpu_quota', 'runs-limit denial must map to zerogpu_quota');
  assert(err.message.includes('quota') || err.message.includes('retry later'), 'message must be actionable');
  console.log('✓ test 13: scheduler denial by message maps to zerogpu_quota with actionable text');

  // ─── 14. Opaque worker error reclassifies by message ──
  // The exact live failure: complete frame "[CLARO:model_runtime]
  // unexpected error: 'RuntimeError: No CUDA GPUs are available'". This is
  // ZeroGPU infrastructure (no GPU allocated), not a model failure: code
  // gpu_unavailable, HTTP 502, friendly message, and neither
  // "unexpected error" nor "RuntimeError" reaches the user.
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-nogpu' } };
    if (u.endsWith('/gradio_api/call/generate/evt-nogpu')) {
      return {
        ok: true, status: 200,
        body: 'event: complete\ndata: "[CLARO:model_runtime] unexpected error: \'RuntimeError: No CUDA GPUs are available\'\\nTraceback (most recent call last): ..."\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err instanceof GpuError, 'should be GpuError');
  assert.strictEqual(err.code, 'gpu_unavailable', `no-GPU message must map to gpu_unavailable (got ${err && err.code})`);
  assert.strictEqual(err.status, 502, 'HTTP status stays 502 (never disguised as success)');
  assert(err.message.includes('GPU unavailable right now'), `friendly message expected (got ${err.message})`);
  assert(!err.message.includes('unexpected error'), 'opaque "unexpected error" must not leak');
  assert(!err.message.includes('RuntimeError'), 'raw "RuntimeError" must not leak');
  console.log('✓ test 14: opaque no-GPU complete frame maps to gpu_unavailable with friendly message');

  // ─── 15. Bare error frames classify the same way; quota keeps priority ──
  async function runErrorFrame(payload) {
    setBackendResponses((u, init) => {
      if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-ef' } };
      if (u.endsWith('/gradio_api/call/generate/evt-ef')) {
        return { ok: true, status: 200, body: `event: error\ndata: ${payload}\n\n` };
      }
      return { status: 404, text: '?' };
    });
    let caught = null;
    try {
      await new ZeroGPUBackend(infra).run(
        { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
        new AbortController().signal
      );
    } catch (e) { caught = e; }
    assert(caught instanceof GpuError, 'should be GpuError');
    return caught;
  }
  let e2 = await runErrorFrame('{"error": "RuntimeError: No CUDA GPUs are available"}');
  assert.strictEqual(e2.code, 'gpu_unavailable', 'bare no-GPU error frame must map to gpu_unavailable');
  assert(e2.message.includes('GPU unavailable right now'), 'friendly message expected');
  e2 = await runErrorFrame('{"error": "Worker cannot provide a GPU right now"}');
  assert.strictEqual(e2.code, 'gpu_unavailable', '"cannot provide a GPU" must map to gpu_unavailable');
  e2 = await runErrorFrame('{"error": "GPU unavailable: scheduler busy"}');
  assert.strictEqual(e2.code, 'gpu_unavailable', '"GPU unavailable" must map to gpu_unavailable');
  // Quota-flavored denial keeps its code even though it shares phrasing.
  e2 = await runErrorFrame('{"error": "ZeroGPU cannot provide a GPU right now: You have exceeded your ZeroGPU runs limit"}');
  assert.strictEqual(e2.code, 'zerogpu_quota', 'quota denial must keep zerogpu_quota, not gpu_unavailable');
  console.log('✓ test 15: error-frame GPU messages map to gpu_unavailable; quota keeps priority');

  // ─── 16. Unrelated RuntimeErrors are NOT swallowed ──
  // Only GPU-availability messages classify; anything else keeps its code.
  e2 = await runErrorFrame('{"error": "RuntimeError: connection reset by peer"}');
  assert.strictEqual(e2.code, 'zerogpu_runtime', `unrelated RuntimeError must stay zerogpu_runtime (got ${e2.code})`);
  e2 = await runErrorFrame('{"error": "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB"}');
  assert.strictEqual(e2.code, 'gpu_oom', `OOM must stay gpu_oom (got ${e2.code})`);
  e2 = await runErrorFrame('{"error": "some model exploded"}');
  assert.strictEqual(e2.code, 'zerogpu_runtime', `generic error must stay zerogpu_runtime (got ${e2.code})`);
  console.log('✓ test 16: unrelated RuntimeErrors keep their codes (never blanket-mapped)');

  // ─── 17. Opaque Gradio-wrapped worker RuntimeError reclassifies ──
  // Live shape when the worker dies without a GPU: code model_runtime with
  // only the bare quoted type name (the CUDA detail was lost by the
  // wrapper). Must map to gpu_unavailable; a RuntimeError WITH detail must
  // stay model_runtime.
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-opaque' } };
    if (u.endsWith('/gradio_api/call/generate/evt-opaque')) {
      return {
        ok: true, status: 200,
        body: 'event: complete\ndata: "[CLARO:model_runtime] unexpected error: \'RuntimeError\'\\ngradio.exceptions.Error: \'RuntimeError\'"\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err instanceof GpuError, 'should be GpuError');
  assert.strictEqual(err.code, 'gpu_unavailable', `opaque worker RuntimeError must map to gpu_unavailable (got ${err && err.code})`);
  assert.strictEqual(err.status, 502);
  assert(err.message.includes('GPU unavailable right now'), 'friendly message expected');
  assert(!err.message.includes('unexpected error') && !err.message.includes('RuntimeError'), 'opaque text must not leak');
  // Same bucket, but WITH detail: genuine model error, untouched.
  setBackendResponses((u, init) => {
    if (u.endsWith('/gradio_api/call/v2/generate')) return { status: 200, json: { event_id: 'evt-detail' } };
    if (u.endsWith('/gradio_api/call/generate/evt-detail')) {
      return {
        ok: true, status: 200,
        body: 'event: complete\ndata: "[CLARO:model_runtime] unexpected error: \'RuntimeError: mat1 and mat2 shapes cannot be multiplied\'"\n\n',
      };
    }
    return { status: 404, text: '?' };
  });
  err = null;
  try {
    await new ZeroGPUBackend(infra).run(
      { model_id: 'm/m', task: 'text-generation', inputs: { prompt: 'x', max_new_tokens: 5 } },
      new AbortController().signal
    );
  } catch (e) { err = e; }
  assert(err instanceof GpuError, 'should be GpuError');
  assert.strictEqual(err.code, 'model_runtime', `detailed RuntimeError must stay model_runtime (got ${err && err.code})`);
  assert(err.message.includes('mat1'), 'model detail must be preserved');
  console.log('✓ test 17: opaque wrapped RuntimeError maps to gpu_unavailable; detailed one stays model_runtime');

  delete global.fetch;
  console.log('\nAll ZeroGPU integration tests passed.');
}

run().catch((e) => {
  console.error('TEST FAILED:', e);
  process.exit(1);
});
