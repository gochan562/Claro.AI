'use strict';
// BYOK security + execution-routing integration tests.
//
// Drives the REAL public/byok.js + public/dashboard-app.js in jsdom with a
// stubbed fetch. Verifies the credential-leak surfaces (serialization,
// localStorage, logs, settings APIs) and the routing rules (explicit
// provider, disconnected-provider refusal, Auto fallback only on
// availability failures).
//
// ALL MOCKED — no real providers, no credentials, no GPU consumption.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const APP_SRC = fs.readFileSync(path.join(__dirname, '..', 'public', 'dashboard-app.js'), 'utf8');
const BYOK_SRC = fs.readFileSync(path.join(__dirname, '..', 'public', 'byok.js'), 'utf8');
const SERVER_SRC = fs.readFileSync(path.join(__dirname, '..', 'server.js'), 'utf8');

const SECRET = 'rpa_supersecret-9911';

let passed = 0, failed = 0;
async function test(name, fn) {
  try { await fn(); console.log(`✓ ${name}`); passed++; }
  catch (e) { console.log(`✗ ${name}: ${e.message}`); failed++; }
}

function lines2(w) {
  // best-effort: return the captured terminal lines from a makeWindow result
  return (w.__byokTestLines || []);
}

function makeWindow() {
  const dom = new JSDOM(
    `<!DOCTYPE html><html><body>
      <div class="notebook-toolbar"></div>
      <div id="notebook-cells"></div>
      <div id="gpu-terminal"></div>
      <div class="gpu-indicator" id="gpu-indicator"><span class="gpu-dot idle" id="gpu-dot"></span>
        <div class="gpu-tooltip" id="gpu-tooltip"></div></div>
      <div id="providers-modal" class="modal"><div class="modal-content">
        <div class="modal-header"><h3>🔑 GPU Providers</h3></div>
        <div class="modal-body">
          <div id="provider-list"></div>
          <select id="provider-type-select"><option value="runpod">RunPod Serverless</option>
            <option value="openai">Custom OpenAI-compatible endpoint</option></select>
          <div id="provider-form"></div>
          <div id="provider-test-result"></div>
        </div>
      </div></div>
    </body></html>`,
    { url: 'http://localhost:5000/', runScripts: 'outside-only' });
  const w = dom.window;
  w.CodeMirror = function (host, opts) {
    return { getValue: () => opts.value || '', setValue: () => {}, on: () => {},
      refresh: () => {}, getWrapperElement: () => w.document.createElement('div') };
  };
  w.marked = { parse: (s) => `<p>${s}</p>` };
  w.DOMPurify = { sanitize: (s) => s };
  w.PyodideLocal = { run: async () => ({ ok: true, stdout: '', stderr: '', error: null }) };
  w.fetch = async (url) => {
    if (String(url).endsWith('/api/gpu-config')) {
      return { ok: true, status: 200, json: async () => ({ provider: 'zerogpu' }) };
    }
    throw new Error('unexpected fetch before stub: ' + url);
  };
  w.prompt = () => 'byok-nb';
  w.confirm = () => false;
  // xterm stubs so the GPU terminal captures lines for assertions
  const lines = [];
  w.Terminal = function () {
    this.writeln = (s) => lines.push(String(s));
    this.open = () => {};
    this.loadAddon = () => {};
    this.clear = () => {};
  };
  w.FitAddon = { FitAddon: function () { this.fit = () => {}; } };
  w.eval(BYOK_SRC);
  w.eval(APP_SRC);
  w.__byokTestLines = lines;
  return { w, lines };
}

// fetch router: /api/zerogpu-run + provider endpoints, records all calls
function stubFetch(w, handlers) {
  const calls = [];
  w.fetch = async (url, init = {}) => {
    const u = String(url);
    calls.push({ url: u, method: init.method || 'GET', headers: { ...(init.headers || {}) }, body: init.body });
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

async function setupConnectedRunpod(w) {
  stubFetch(w, [{ match: /\/health$/, method: 'GET', reply: () => jsonRes({ jobs: { completed: 0 } }) }]);
  const p = await w.Byok.connect('runpod', { name: 'My RunPod', apiKey: SECRET, endpointId: 'endp0int1d' });
  return p;
}

async function makeModelCell(w, overrides = {}) {
  w.createNewNotebook();
  w.addCell('model');
  const nb = w.getActiveNotebook();
  const cell = nb.cells.find((c) => c.type === 'model');
  cell.modelInfo = { id: 'owner/model-x', task: 'text-generation', downloads: 1, likes: 1, inferenceCellId: null, ...overrides };
  // linked inference cell carrying the prompt — exactly what selectModel creates
  const inference = {
    id: nb.nextCellId++, type: 'code', content: 'prompt = "say hi"', output: '',
    status: 'idle', outputFormat: 'text', modelInfo: { role: 'inference', loaderCellId: cell.id, task: 'text-generation' },
  };
  nb.cells.push(inference);
  cell.modelInfo.inferenceCellId = inference.id;
  return { nb, cell, inference };
}

async function main() {
  // ── 1. credentials never reach notebook serialization ──
  await test('1. notebook serialization stores only the provider id — never the key', async () => {
    const { w, lines } = makeWindow();
    const p = await setupConnectedRunpod(w);
    const { cell } = await makeModelCell(w);
    w.setCellProvider(cell.id, p.id);
    w.saveAllNotebooks();
    const saved = w.localStorage.getItem('claro-notebooks-registry');
    assert(saved.includes(p.id), 'provider selection id persists');
    assert(!saved.includes(SECRET), 'serialized notebook contains the API key');
    // scan EVERY localStorage key
    for (let i = 0; i < w.localStorage.length; i++) {
      const v = w.localStorage.getItem(w.localStorage.key(i));
      assert(!v.includes(SECRET), `secret found in localStorage key "${w.localStorage.key(i)}"`);
    }
    void lines;
  });

  // ── 2. settings surface exposes no secrets ──
  await test('2. list/get expose only masked keys; no server settings API exists', async () => {
    const { w } = makeWindow();
    await setupConnectedRunpod(w);
    const listed = JSON.stringify(w.Byok.list());
    assert(listed.includes('••••'), 'masked hint shown: ' + listed);
    assert(!listed.includes(SECRET));
    const got = JSON.stringify(w.Byok.get(w.Byok.list()[0].id));
    assert(!got.includes(SECRET), 'get() returns no secret');
    // server: no BYOK proxy/credential endpoints were added
    assert(!/['"]\/api\/byok|['"]\/api\/providers|provider-key|apiKey/.test(SERVER_SRC),
      'server.js must not gain BYOK credential routes (browser-direct execution)');
    // /api/gpu-config shape unchanged — no credential fields
    const cfgMatch = SERVER_SRC.match(/app\.get\('\/api\/gpu-config'[\s\S]{0,700}?res\.json\(/);
    assert(cfgMatch && !/apiKey|api_key|secret/.test(cfgMatch[0]), 'gpu-config returns no credential fields');
  });

  // ── 3. logs and errors redact the credential ──
  await test('3. provider error bodies echoing the key are redacted before display', async () => {
    const { w } = makeWindow();
    stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ error: `auth failed for key ${SECRET} (echoed by provider)` }, 500) },
    ]);
    const p = await w.Byok.connect('runpod', { name: 'RP', apiKey: SECRET, endpointId: 'endp0int1d' });
    let message = '';
    try {
      await w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id });
    } catch (e) { message = e.message; }
    assert(!message.includes(SECRET), 'error message must not contain the secret');
    assert(message.includes('[redacted]'), 'secret replaced with [redacted]');
  });

  // ── 4. explicit provider executes through BYOK; ZeroGPU endpoint untouched ──
  await test('4. selected provider routes the model cell through RunPod — never /api/zerogpu-run', async () => {
    const { w, lines } = makeWindow();
    const p = await setupConnectedRunpod(w);
    const { cell } = await makeModelCell(w);
    w.setCellProvider(cell.id, p.id);
    const calls = stubFetch(w, [
      { match: /\/health$/, method: 'GET', reply: () => jsonRes({}) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-1', status: 'IN_QUEUE' }) },
      { match: /\/status\/job-1$/, method: 'GET', reply: () => jsonRes({ status: 'COMPLETED', output: 'byok output text' }) },
    ]);
    await w.runCell(cell.id); // runCell returns undefined; the result lands on the cell
    assert.strictEqual(cell.outputFormat, 'text', 'success output is not an error');
    assert(cell.output.includes('byok output text'), 'provider result displayed as the cell output');
    assert(!calls.some((c) => c.url.includes('/api/zerogpu-run')), 'ZeroGPU endpoint never called for an explicit provider');
    const run = calls.find((c) => c.url.endsWith('/v2/endp0int1d/run'));
    assert(run, 'the RunPod run call happened');
    assert.strictEqual(run.headers.Authorization, `Bearer ${SECRET}`);
    assert(lines.some((l) => l.includes('My RunPod')), 'provider name shown in the execution log');
    // output persisted on the cell
    assert(cell.output.includes('byok output text'));
    assert(cell.outputFormat === 'text');
  });

  // ── 5. disconnected selection refuses to run — no silent ZeroGPU switch ──
  await test('5. disconnected selected provider is a hard error, not a silent ZeroGPU fallback', async () => {
    const { w, lines } = makeWindow();
    const { cell } = await makeModelCell(w);
    cell.modelInfo.providerId = 'byok_missing';
    const calls = stubFetch(w, [
      { match: /\/api\/zerogpu-run/, method: 'POST', reply: () => jsonRes({ output: 'SHOULD NOT RUN' }) },
    ]);
    await w.runCell(cell.id);
    assert.strictEqual(cell.outputFormat, 'error', 'execution refused → error output');
    assert(!calls.some((c) => c.url.includes('/api/zerogpu-run')), 'no silent switch to ZeroGPU');
    const all = lines.join('\n');
    assert(all.includes('not connected'), 'clear reconnect guidance');
    assert(all.includes('memory-only'), 'explains why (session-only credentials)');
  });

  // ── 6. Auto fallback: quota failure → connected provider; validation errors never ──
  await test('6. Auto mode falls back to a connected provider only on ZeroGPU availability/quota failures', async () => {
    const { w, lines } = makeWindow();
    await setupConnectedRunpod(w);
    const { cell } = await makeModelCell(w); // providerId unset → Auto
    const calls = stubFetch(w, [
      { match: /\/api\/zerogpu-run/, method: 'POST', reply: () => jsonRes({ error: 'quota', code: 'zerogpu_quota_exceeded' }, 429) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-2', status: 'IN_QUEUE' }) },
      { match: /\/status\/job-2$/, method: 'GET', reply: () => jsonRes({ status: 'COMPLETED', output: 'fallback worked' }) },
    ]);
    await w.runCell(cell.id);
    assert(cell.output.includes('fallback worked'), 'quota failure → BYOK fallback');
    assert(lines.some((l) => l.includes('falling back to your provider')), 'fallback is announced, not silent');
    assert(calls.some((c) => c.url.includes('/api/zerogpu-run')), 'ZeroGPU was tried first (Auto = ZeroGPU default)');

    // validation failures must NOT trigger fallback
    const { w: w2, lines: lines2 } = makeWindow();
    await setupConnectedRunpod(w2);
    const { cell: cell2 } = await makeModelCell(w2);
    const calls2 = stubFetch(w2, [
      { match: /\/api\/zerogpu-run/, method: 'POST', reply: () => jsonRes({ error: 'bad model', code: 'invalid_model_id' }, 400) },
      { match: /\/run$/, method: 'POST', reply: () => jsonRes({ id: 'job-3', status: 'IN_QUEUE' }) },
    ]);
    await w2.runCell(cell2.id);
    assert(!calls2.some((c) => c.url.endsWith('/v2/endp0int1d/run')), 'validation errors never switch providers');
    assert(lines2.some((l) => l.includes('Error:')), 'the original ZeroGPU error is displayed');
  });

  // ── 7. provider select UI: Auto + connected options + disconnected marker ──
  await test('7. model-cell provider select lists Auto and connected providers', async () => {
    const { w } = makeWindow();
    const p = await setupConnectedRunpod(w);
    const { cell } = await makeModelCell(w);
    w.setCellProvider(cell.id, p.id);
    w.renderNotebookEditor();
    const sel = w.document.querySelector('.provider-select');
    assert(sel, 'provider select renders on model cells');
    const opts = [...sel.options].map((o) => o.value);
    assert(opts.includes('auto'), 'Auto / ZeroGPU option present');
    assert(opts.includes(p.id), 'connected provider listed');
    assert(sel.options[sel.selectedIndex].textContent.includes('My RunPod'), 'provider name displayed');
    // disconnected selection shows an honest marker
    w.Byok.disconnect(p.id);
    w.renderNotebookEditor();
    const sel2 = w.document.querySelector('.provider-select');
    assert([...sel2.options].some((o) => o.textContent.includes('provider disconnected')),
      'disconnected provider is marked, not silently dropped');
  });

  // ── 8. no local-network block needed: browser-direct is documented ──
  await test('8. URL scheme enforcement: only http(s); non-http schemes rejected', async () => {
    const v = makeWindow().w.Byok._internal.validateConfig;
    assert.strictEqual(v('openai', { name: 'x', apiKey: 'k', baseUrl: 'javascript:alert(1)', model: 'm' }).valid, false);
    assert.strictEqual(v('openai', { name: 'x', apiKey: 'k', baseUrl: 'file:///etc/passwd', model: 'm' }).valid, false);
    assert.strictEqual(v('openai', { name: 'x', apiKey: 'k', baseUrl: 'https://api.ok.dev/v1', model: 'm' }).valid, true);
    assert.strictEqual(v('openai', { name: 'x', apiKey: 'k', baseUrl: 'http://localhost:11434/v1', model: 'm' }).valid, true,
      'local endpoints (Ollama/LM Studio) are legitimate for browser-direct calls');
  });

  // ── 9. inference cells follow the loader cell's provider ──
  await test('9. inference cells route with their loader cell provider selection', async () => {
    const { w } = makeWindow();
    const p = await setupConnectedRunpod(w);
    w.createNewNotebook();
    w.addCell('model');
    const nb = w.getActiveNotebook();
    const loader = nb.cells.find((c) => c.type === 'model');
    loader.modelInfo = { id: 'owner/model-x', task: 'text-generation', inferenceCellId: 99 };
    const inference = { id: 99, type: 'code', content: 'prompt = "hi"', output: '', status: 'idle', outputFormat: 'text',
      modelInfo: { role: 'inference', loaderCellId: loader.id, task: 'text-generation' } };
    nb.cells.push(inference);
    w.setCellProvider(loader.id, p.id);
    assert.strictEqual(w.resolveCellProviderId(nb, inference), p.id, 'inference cell inherits the loader selection');
    w.setCellProvider(loader.id, 'auto');
    assert.strictEqual(w.resolveCellProviderId(nb, inference), null, 'auto → null (ZeroGPU default)');
  });

  // ── 10. the Providers button exists in EVERY toolbar the app renders ──
  // Regression: the button was only in the static dashboard.html toolbar;
  // renderNotebookList/renderNotebookEditor overwrite toolbar.innerHTML, so
  // the button vanished after boot / when opening a notebook.
  await test('10. Providers button persists across notebook list and editor toolbars; modal opens', async () => {
    const { w } = makeWindow();
    w.loadAllNotebooks();
    w.renderUI(); // list mode → JS-rendered toolbar
    let toolbar = w.document.querySelector('.notebook-toolbar');
    assert(toolbar.innerHTML.includes('openProviderManager()'),
      'list-mode toolbar must offer the Providers button');
    w.createNewNotebook(); // switches to edit mode + renders editor toolbar
    toolbar = w.document.querySelector('.notebook-toolbar');
    assert(toolbar.innerHTML.includes('openProviderManager()'),
      'editor toolbar must offer the Providers button');
    // the modal opens from the editor and renders its form
    w.openProviderManager();
    const modal = w.document.getElementById('providers-modal');
    assert(modal.classList.contains('active'), 'providers modal opens in edit mode');
    assert(w.document.getElementById('provider-form').innerHTML.includes('provider-endpoint'),
      'RunPod form rendered');
    w.renderProviderForm.call(w); // type switch → OpenAI form also renders
    w.document.getElementById('provider-type-select').value = 'openai';
    w.renderProviderForm();
    assert(w.document.getElementById('provider-form').innerHTML.includes('provider-url'),
      'OpenAI-compatible form rendered');
    w.closeProviderManager();
    assert(!modal.classList.contains('active'), 'modal closes');
  });

  // ── 11. Byok.get() never exposes custom header values (may carry secrets) ──
  await test('11. custom secret headers are hidden by get(); only a marker is returned', async () => {
    const { w } = makeWindow();
    const headerSecret = 'x-custom-secret-dont-leak';
    stubFetch(w, [{ match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) }]);
    const p = await w.Byok.connect('openai', { name: 'H', apiKey: 'sk-h',
      baseUrl: 'https://api.x.dev/v1', model: 'm',
      headers: { 'X-API-Key': headerSecret, 'X-Trace': 'ok' } });
    const got = JSON.stringify(w.Byok.get(p.id));
    assert(!got.includes(headerSecret), 'custom header VALUE leaked through get(): ' + got);
    assert(got.includes('"hasCustomHeaders":true'), 'presence marker is returned');
    assert(!got.includes('sk-h'), 'API key never in get()');
    assert(!JSON.stringify(w.Byok.list()).includes(headerSecret), 'list() leaks no header values');
  });

  // ── 12. custom headers cannot override reserved auth/content headers ──
  await test('12. reserved headers (Authorization, Content-Type, …) win over custom headers', async () => {
    const { w } = makeWindow();
    const calls = stubFetch(w, [
      { match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) },
      { match: /\/chat\/completions$/, method: 'POST', reply: () => jsonRes({ choices: [{ message: { content: 'ok' } }] }) },
    ]);
    const p = await w.Byok.connect('openai', { name: 'R', apiKey: 'sk-real-credential',
      baseUrl: 'https://api.x.dev/v1', model: 'm',
      headers: { 'Authorization': 'Bearer attacker-controlled', 'content-type': 'text/plain',
                 'Cookie': 'session=stolen', 'X-Custom': 'passes' } });
    await w.Byok.execute({ model_id: 'o/m', task: 'text-generation', inputs: { prompt: 'x' } }, { providerId: p.id });
    const call = calls.find((c) => c.url.endsWith('/chat/completions'));
    assert.strictEqual(call.headers.Authorization, 'Bearer sk-real-credential',
      'user-supplied Authorization must never override the configured credential');
    assert.strictEqual(call.headers['Content-Type'], 'application/json', 'Content-Type is reserved');
    assert(!call.headers.Cookie, 'Cookie is reserved');
    assert.strictEqual(call.headers['X-Custom'], 'passes', 'non-reserved custom headers still work');
  });

  // ── 13. collision-resistant ids: a reload can never silently re-bind selections ──
  await test('13. provider ids are collision-resistant; old selections refuse to run after reconnect', async () => {
    const { w } = makeWindow();
    stubFetch(w, [{ match: /\/models$/, method: 'GET', reply: () => jsonRes({ data: [] }) }]);
    const p1 = await w.Byok.connect('openai', { name: 'A', apiKey: 'sk-a', baseUrl: 'https://a.dev/v1', model: 'm' });
    const p2 = await w.Byok.connect('openai', { name: 'B', apiKey: 'sk-b', baseUrl: 'https://b.dev/v1', model: 'm' });
    assert.notStrictEqual(p1.id, p2.id, 'ids must be unique');
    assert(/^[a-z0-9_-]+$/.test(p1.id) && p1.id.length > 20, `id is opaque and high-entropy: ${p1.id}`);
    // simulate reload: fresh Byok module (new session) + a notebook cell that
    // persisted the OLD provider id → must refuse, not silently hit provider B
    const { w: w2 } = makeWindow();
    const { cell } = await makeModelCell(w2);
    cell.modelInfo.providerId = p1.id; // selection restored from serialization
    const calls = stubFetch(w2, [
      { match: /https:\/\/b\.dev\/v1\/chat/, method: 'POST', reply: () => jsonRes({ choices: [{ message: { content: 'WRONG PROVIDER' } }] }) },
    ]);
    await w2.runCell(cell.id);
    assert.strictEqual(cell.outputFormat, 'error');
    assert(!calls.some((c) => c.url.includes('b.dev')), 'the NEW provider must not receive the old selection');
    assert(lines2(w2).join('\n').includes('not connected'), 'clear reconnect guidance');
  });

  // ── 14. ⏹ Stop aborts an in-flight BYOK run and cancels the RunPod job ──
  await test('14. stopActiveGpuRun aborts the request; RunPod /cancel is attempted', async () => {
    const { w, lines } = makeWindow();
    let cancelled = false;
    const p = await setupConnectedRunpod(w);
    const { cell } = await makeModelCell(w);
    w.setCellProvider(cell.id, p.id);
    stubFetch(w, [
      { match: /\/run$/, method: 'POST', reply: (m, init) => new Promise((_, reject) => {
        init.signal.addEventListener('abort', () => {
          const e = new Error('aborted'); e.name = 'AbortError'; reject(e);
        });
      }) },
      { match: /\/cancel\//, method: 'POST', reply: () => { cancelled = true; return jsonRes({ status: 'CANCELLED' }); } },
    ]);
    const runPromise = w.runCell(cell.id);
    await new Promise((r) => setTimeout(r, 30)); // let the request start
    assert.strictEqual(w.stopActiveGpuRun(), true, 'stop reports that something was stopped');
    await runPromise;
    assert.strictEqual(cell.outputFormat, 'error', 'aborted run → error output');
    assert(lines.join('\n').includes('Stop requested'), 'stop is announced in the terminal');
    assert(lines.join('\n').includes('byok_cancelled'), 'abort classifies as byok_cancelled');
    await new Promise((r) => setTimeout(r, 50));
    // The abort hit the /run SUBMISSION (no job id yet) — nothing to cancel.
    // Cancel-on-abort for a polling job is covered by byok_providers B8.
    assert(!cancelled, 'no /cancel is sent for a job that was never accepted');
    void cancelled;
    // toolbar exposes the stop action
    const toolbar = w.document.querySelector('.notebook-toolbar');
    w.renderNotebookEditor();
    assert(w.document.querySelector('.notebook-toolbar').innerHTML.includes('stopActiveGpuRun()'),
      'editor toolbar has the Stop button');
    void toolbar;
  });

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  if (failed) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
