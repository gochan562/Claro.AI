'use strict';
// XSS regression tests for public/dashboard-app.js training/metadata rendering.
// Malicious HTML in model labels, repo IDs, filenames, and server error
// messages must be rendered as text (or escaped) and must never produce live
// elements such as <img>/<script>/<b>.
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const ROOT = path.join(__dirname, '..');
const DASHBOARD_HTML = fs.readFileSync(path.join(ROOT, 'public', 'dashboard.html'), 'utf8');
const APP_SRC = fs.readFileSync(path.join(ROOT, 'public', 'dashboard-app.js'), 'utf8');
const UI_SRC = fs.readFileSync(path.join(ROOT, 'public', 'training_ui.js'), 'utf8');

const IMG = '<img src=x onerror="window.__xss=1">';
const IMG_PLAIN = '<img src=x onerror=alert(1)>';
const SCRIPT = '<script>window.__xss=1</script>';
const MODEL_ID = 'owner/<img src=x onerror=alert(1)>';
const MODEL_LABEL = '<b>bold</b><img src=x onerror=alert(1)>';
const ERROR_MSG = 'training failed: <script>window.__xss=1</script>';
const FILE_NAME = 'adapter<img src=x onerror=alert(1)>.safetensors';

function makeWindow(trainingOverrides = {}) {
  const dom = new JSDOM(DASHBOARD_HTML, {
    url: 'http://localhost:5000/dashboard.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.fetch = () => Promise.reject(new Error('no network in test'));
  window.eval(UI_SRC);
  window.eval(APP_SRC);

  const training = {
    model_preset: 'custom',
    dataset_preset: 'custom',
    model_id: 'owner/model',
    dataset_id: 'owner/dataset',
    task_type: 'text-classification',
    epochs: 1,
    batch_size: 8,
    learning_rate: 0.00002,
    validation_split: 10,
    max_steps: '',
    training_method: 'full',
    lora_r: 8,
    lora_alpha: 16,
    lora_dropout: 0.05,
    target_modules: 'auto',
    job_id: 'train_test123',
    status: 'failed',
    progress: {
      current_epoch: 0,
      current_step: 0,
      train_loss: 0.5,
      eval_loss: 0.6,
      eta: null,
      gpu_status: 'idle',
      training_method: 'full',
      trainable_params: 1000,
      total_params: 2000000,
    },
    metrics: [],
    logs: [],
    ...trainingOverrides,
  };

  const registry = {
    notebooks: {
      1: { id: 1, name: 'nb', cells: [{ id: 1, type: 'training', training }] },
    },
    notebookOrder: [1],
    activeNotebookId: 1,
  };
  window.localStorage.setItem('claro-notebooks-registry', JSON.stringify(registry));
  window.loadAllNotebooks();

  const cells = window.document.getElementById('notebook-cells');
  cells.innerHTML = '';

  const result = window.document.createElement('div');
  result.id = 'tr-1-test-result';
  cells.appendChild(result);

  const errorBox = window.document.createElement('div');
  errorBox.id = 'tr-1-errorbox';
  cells.appendChild(errorBox);

  const complete = window.document.createElement('div');
  complete.id = 'tr-1-complete';
  const completeInner = window.document.createElement('div');
  completeInner.id = 'tr-1-complete-inner';
  complete.appendChild(completeInner);
  cells.appendChild(complete);

  return { window, cells, result, errorBox, complete, completeInner };
}

let passed = 0;
let failed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`✓ ${name}`);
  } catch (e) {
    failed++;
    console.error(`✗ ${name}: ${e.message}`);
    console.error(e.stack);
  }
}
async function asyncTest(name, fn) {
  try {
    await fn();
    passed++;
    console.log(`✓ ${name}`);
  } catch (e) {
    failed++;
    console.error(`✗ ${name}: ${e.message}`);
    console.error(e.stack);
  }
}

function assertNoLiveHtml(container) {
  assert.strictEqual(container.querySelector('img'), null, 'unexpected <img> element');
  assert.strictEqual(container.querySelector('script'), null, 'unexpected <script> element');
  assert.strictEqual(container.querySelector('b'), null, 'unexpected <b> element');
}

async function main() {
  // ── renderTestResult: classification labels ──────────────────────────────
  test('renderTestResult escapes classification labels and scores', () => {
    const { window, result } = makeWindow();
    window.renderTestResult(1, {
      task: 'text-classification',
      prediction: { label: MODEL_LABEL, score: 0.93, raw_label: MODEL_LABEL },
      scores: [
        { label: MODEL_LABEL, score: 0.93 },
        { label: 'safe', score: 0.07 },
      ],
    });
    assertNoLiveHtml(result);
    assert.ok(result.textContent.includes(MODEL_LABEL), 'malicious label preserved as text');
  });

  // ── renderTestResult: token labels and entities ───────────────────────────
  test('renderTestResult escapes token labels and entity names', () => {
    const { window, result } = makeWindow();
    window.renderTestResult(1, {
      task: 'token-classification',
      tokens: [
        { token: MODEL_LABEL, label: 'B-PER' },
        { token: 'hello', label: MODEL_LABEL },
      ],
      entities: [{ token: MODEL_LABEL, label: 'B-LOC' }],
    });
    assertNoLiveHtml(result);
    assert.ok(result.textContent.includes(MODEL_LABEL), 'malicious token/entity text preserved');
  });

  // ── renderTestResult: generated output and JSON fallback ──────────────────
  test('renderTestResult escapes generated text and JSON output', () => {
    const { window, result } = makeWindow();
    window.renderTestResult(1, { task: 'text-generation', output: `Hello ${IMG}` });
    assertNoLiveHtml(result);
    assert.ok(result.textContent.includes(IMG), 'malicious output preserved as text');

    window.renderTestResult(1, { task: 'unknown', note: IMG_PLAIN });
    assertNoLiveHtml(result);
    assert.ok(result.textContent.includes(IMG_PLAIN), 'malicious JSON field preserved as text');
  });

  // ── Training error rendering: error message + streamed log lines ─────────
  test('renderTrainingStatus escapes the training error message', () => {
    const { window, errorBox } = makeWindow({
      status: 'failed',
      error: ERROR_MSG,
      logs: ['log one', 'second <b>bold</b>'],
    });
    window.renderTrainingStatus(1);
    assert.notStrictEqual(errorBox.style.display, 'none', 'error box must remain visible');
    assertNoLiveHtml(errorBox);
    assert.ok(errorBox.textContent.includes(ERROR_MSG), 'server error preserved as text');
  });

  test('renderTrainingStatus escapes each streamed log line before line breaks', () => {
    const { window, errorBox } = makeWindow({
      status: 'failed',
      error: 'training_error',
      logs: ['log one', `second ${IMG}`, 'third <b>bold</b>'],
    });
    window.renderTrainingStatus(1);
    assert.notStrictEqual(errorBox.style.display, 'none', 'error box must remain visible');
    assertNoLiveHtml(errorBox);
    assert.ok(errorBox.textContent.includes(`second ${IMG}`), 'log line 1 preserved as text');
    assert.ok(errorBox.textContent.includes('third <b>bold</b>'), 'log line 2 preserved as text');
  });

  // ── renderTrainingComplete: model/repo IDs and filenames ─────────────────
  await asyncTest('renderTrainingComplete escapes model IDs and filenames', async () => {
    const { window, complete } = makeWindow();
    window.fetch = async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'application/json' },
      json: async () => ({
        training_method: 'lora',
        base_model_id: MODEL_ID,
        adapter_dir: `../../models/${FILE_NAME}`,
        model_dir: `/models/${FILE_NAME}`,
        files: ['adapter_model.safetensors', FILE_NAME],
        task_type: 'text-classification',
      }),
    });
    await window.renderTrainingComplete(1);
    assertNoLiveHtml(complete);
    assert.ok(complete.textContent.includes(MODEL_ID), 'base model ID preserved as text');
    assert.ok(complete.textContent.includes(FILE_NAME), 'filename preserved as text');
    const useBtn = complete.querySelector('.training-complete-btn');
    assert.ok(useBtn, 'use-in-inference button rendered');
    assert.strictEqual(useBtn.dataset.jobId, 'train_test123', 'job id read from data attribute');
  });

  // ── renderTrainingComplete: server error message ─────────────────────────
  await asyncTest('renderTrainingComplete escapes server error messages', async () => {
    const { window, complete } = makeWindow();
    window.fetch = async () => ({
      ok: false,
      status: 500,
      headers: { get: () => 'application/json' },
      json: async () => ({ error: ERROR_MSG }),
    });
    await window.renderTrainingComplete(1);
    assertNoLiveHtml(complete);
    assert.ok(complete.textContent.includes(ERROR_MSG), 'server error preserved as text');
  });

  // ── Model cards: repository IDs and labels from the HF API ───────────────
  test('model/dataset/space cards escape repository IDs and metadata', () => {
    const { window } = makeWindow();
    const cards = [
      window.modelCard({ id: MODEL_ID, pipeline_tag: MODEL_LABEL, downloads: 1, likes: 1 }, 'x'),
      window.spaceCard({ id: MODEL_ID, sdk: MODEL_LABEL, likes: 1 }),
      window.datasetCard({ id: MODEL_ID, downloads: 1, likes: 1 }),
    ];
    for (const html of cards) {
      const container = window.document.createElement('div');
      container.innerHTML = html;
      assertNoLiveHtml(container);
      assert.ok(container.textContent.includes(MODEL_ID), 'repo ID preserved as text');
    }
  });

  test('blog card escapes title, link and description', () => {
    const { window } = makeWindow();
    const text = (sel) => sel === 'title'
      ? MODEL_LABEL
      : sel === 'link'
        ? 'https://example.com/?a=1&b=' + IMG
        : sel === 'pubDate'
          ? '2024-01-01'
          : `desc ${IMG}`;
    const item = { querySelector: (sel) => ({ textContent: text(sel) }) };
    const container = window.document.createElement('div');
    container.innerHTML = window.blogCard(item);
    assertNoLiveHtml(container);
    assert.ok(container.textContent.includes(MODEL_LABEL), 'blog title preserved as text');
  });

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  if (failed > 0) process.exit(1);
}

main();