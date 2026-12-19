'use strict';
// Notebook robustness: persistence round-trips, malformed/corrupt saved
// data, and execution-failure isolation.
//
// Drives the REAL public/dashboard-app.js in jsdom with stubbed
// browser-only dependencies. No network, no GPU, no real Python.
//
// Baseline gaps this suite closes:
//   - a corrupt localStorage registry used to crash app boot (unguarded
//     JSON.parse in loadAllNotebooks) — it must boot clean AND preserve the
//     corrupt value under a recovery key;
//   - garbage entries inside an otherwise valid registry must be tolerated;
//   - a failed cell execution must not corrupt notebook state.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const APP_SRC = fs.readFileSync(path.join(__dirname, '..', 'public', 'dashboard-app.js'), 'utf8');
const REGISTRY_KEY = 'claro-notebooks-registry';
const BACKUP_KEY = 'claro-notebooks-registry.corrupt-backup';

let passed = 0, failed = 0;
async function test(name, fn) {
  try { await fn(); console.log(`✓ ${name}`); passed++; }
  catch (e) { console.log(`✗ ${name}: ${e.message}`); failed++; }
}

function makeWindow() {
  const dom = new JSDOM(
    `<!DOCTYPE html><html><body>
      <div class="notebook-toolbar"></div>
      <div id="notebook-cells"></div>
      <div id="gpu-terminal"></div>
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
  w.fetch = async () => { throw new Error('no network in robustness tests'); };
  w.prompt = () => 'robust-nb';
  w.confirm = () => false;
  w.eval(APP_SRC);
  return { w };
}

async function main() {
  // ── 1. persistence round-trip: create → save → fresh boot sees the cells ──
  await test('1. notebook state persists across a fresh boot', async () => {
    const { w } = makeWindow();
    w.createNewNotebook();
    w.addCell('markdown');
    const nb = w.getActiveNotebook();
    nb.cells[nb.cells.length - 1].content = '# persisted heading';
    w.saveAllNotebooks();
    const snapshot = JSON.stringify(JSON.parse(w.localStorage.getItem(REGISTRY_KEY)).notebooks);

    // fresh window = fresh app boot over the same browser profile
    // (separate jsdom instances have isolated storage, so the saved payload
    // is transplanted exactly as the browser would hand it back)
    const savedRaw = w.localStorage.getItem(REGISTRY_KEY);
    const { w: w2 } = makeWindow();
    w2.localStorage.setItem(REGISTRY_KEY, savedRaw);
    w2.loadAllNotebooks();
    const restored = w2.getActiveNotebook(); // registry carries activeNotebookId
    assert(restored, 'active notebook restored from saved registry');
    assert.strictEqual(restored.name, 'robust-nb');
    assert.strictEqual(restored.cells.map((c) => c.type).join(','), 'code,markdown');
    assert.strictEqual(restored.cells[1].content, '# persisted heading');
    // and the saved payload is stable (no mutation on load)
    w2.saveAllNotebooks();
    const after = JSON.stringify(JSON.parse(w2.localStorage.getItem(REGISTRY_KEY)).notebooks);
    // migration may only ADD normalized training defaults; non-training
    // notebooks must round-trip identically
    assert.strictEqual(after, snapshot, 'non-training notebook payload must round-trip unchanged');
  });

  // ── 2. corrupt JSON registry: clean boot + value preserved for recovery ──
  await test('2. corrupt registry JSON boots clean and preserves the corrupt value', async () => {
    const { w } = makeWindow();
    const corrupt = '{"notebooks": { "notebook_1": { "id": "notebook_1"';
    w.localStorage.setItem(REGISTRY_KEY, corrupt);
    w.loadAllNotebooks(); // must not throw
    assert.strictEqual(w.getActiveNotebook(), undefined, 'clean workspace after corrupt load (no active notebook)');
    assert.strictEqual(w.localStorage.getItem(REGISTRY_KEY), corrupt,
      'unparseable value stays in place for manual recovery — never silently discarded');
    assert.strictEqual(w.localStorage.getItem(BACKUP_KEY), null,
      'no duplicate backup for unparseable JSON (the original key holds it)');
  });

  // ── 3. wrong-shape registry (parses but not a registry): backup + clean boot ──
  await test('3. wrong-shape registry is backed up, then boots clean', async () => {
    const { w } = makeWindow();
    const wrongShape = JSON.stringify({ hello: 'world', notebooks: 'not-an-object' });
    w.localStorage.setItem(REGISTRY_KEY, wrongShape);
    w.loadAllNotebooks(); // must not throw
    assert.strictEqual(w.getActiveNotebook(), undefined, 'clean workspace after shape mismatch');
    assert.strictEqual(w.localStorage.getItem(BACKUP_KEY), wrongShape,
      'parseable-but-wrong data must be preserved verbatim for recovery');
  });

  // ── 4. garbage inside a valid registry: tolerated, valid cells survive ──
  await test('4. null/garbage notebook and cell entries do not crash load or render', async () => {
    const { w } = makeWindow();
    const dirty = {
      notebooks: {
        notebook_1: null,                       // null notebook entry
        notebook_2: { id: 'notebook_2', name: 'ok', cells: [
          { id: 1, type: 'code', content: 'print(1)', output: '', status: 'idle', outputFormat: 'text', modelInfo: null },
          null,                                  // null cell
          { nope: true },                        // cell without type
          'just a string',                       // non-object cell
        ], nextCellId: 2 },
      },
      notebookOrder: ['notebook_1', 'notebook_2'],
      activeNotebookId: 'notebook_2',
      nextNotebookId: 3,
    };
    w.localStorage.setItem(REGISTRY_KEY, JSON.stringify(dirty));
    w.loadAllNotebooks(); // must not throw
    w.setActiveNotebook('notebook_2');
    w.renderNotebookEditor(); // must not throw on the garbage entries
    const html = w.document.getElementById('notebook-cells').innerHTML;
    assert(html.includes('<i data-lucide="code"></i> Code'), 'the one valid cell renders');
    // saving must not resurrect garbage into a crash: round-trip again
    w.saveAllNotebooks();
    const savedAfter = JSON.parse(w.localStorage.getItem(REGISTRY_KEY));
    const nb2 = savedAfter.notebooks.notebook_2;
    assert.strictEqual(nb2.cells.length, 1, 'unrenderable garbage cells are dropped, valid cell kept');
    assert.strictEqual(nb2.cells[0].content, 'print(1)');
    const { w: w2 } = makeWindow();
    w2.loadAllNotebooks();
    w2.setActiveNotebook('notebook_2');
    w2.renderNotebookEditor(); // still no crash on the second boot
  });

  // ── 5. failed execution: error surfaced, state intact, siblings untouched ──
  await test('5. failed cell execution marks the error and corrupts nothing', async () => {
    const { w } = makeWindow();
    w.createNewNotebook();
    w.addCell('code');
    const nb = w.getActiveNotebook();
    const target = nb.cells[1];
    target.content = 'raise ValueError("boom")';
    w.PyodideLocal = { run: async () => ({ ok: false, stdout: 'before boom', stderr: 'Traceback…', error: 'ValueError: boom' }) };

    await w.runCell(target.id);

    assert.strictEqual(target.outputFormat, 'error', 'failed execution is marked as error');
    assert(target.output.includes('ValueError: boom'), 'the error reaches the cell output');
    assert.strictEqual(target.status, 'idle', 'cell leaves the running state');
    // notebook structure intact: both cells still present and saveable
    assert.strictEqual(nb.cells.length, 2);
    const saved = JSON.parse(w.localStorage.getItem(REGISTRY_KEY));
    const restored = Object.values(saved.notebooks)[0];
    assert(restored.cells.length === 2 && restored.cells[1].output.includes('boom'),
      'failed output persists but does not damage the registry');
    // a following cell still executes normally
    const okCell = nb.cells[0];
    w.PyodideLocal = { run: async () => ({ ok: true, stdout: 'fine', stderr: '', error: null }) };
    await w.runCell(okCell.id);
    assert.strictEqual(okCell.outputFormat, 'text');
    assert(okCell.output.includes('fine'), 'sibling cell unaffected by earlier failure');
  });

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  if (failed) process.exit(1);
}

main().catch((e) => { console.error(e); process.exit(1); });
