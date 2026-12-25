'use strict';
// Experiment metadata contract: the Python runner is authoritative for run
// metadata, Node for lifecycle/config. Verifies the persistence boundary,
// fingerprint/seed/config survival, artifact verification, compare payloads,
// and frontend globals/section boundaries. No network.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const ml = require('../ml_experiment_backend');
const { readMLSources } = require('./helpers/ml-sources');
const ROOT = path.join(__dirname, '..');

function waitForTerminal(expId, timeoutMs = 120000) {
  const t0 = Date.now();
  return new Promise((resolve, reject) => {
    const t = setInterval(() => {
      let rec;
      try { rec = ml.getExperiment(expId); } catch (e) { clearInterval(t); reject(e); return; }
      if (rec.status === 'finished' || rec.status === 'failed') {
        clearInterval(t); resolve(rec);
      } else if (Date.now() - t0 > timeoutMs) {
        clearInterval(t); reject(new Error(`timeout waiting for ${expId} (${rec.status})`));
      }
    }, 50);
  });
}

function tinyCsv(n = 120) {
  let s = 'age,income,city,bought\n';
  let x = 23;
  const rnd = () => { x = (x * 1103515245 + 12345) & 0x7fffffff; return x / 0x7fffffff; };
  const cities = ['a', 'b', 'c'];
  for (let i = 0; i < n; i++) {
    const age = 18 + Math.floor(rnd() * 52);
    const income = Math.round(30000 + rnd() * 60000);
    const city = cities[Math.floor(rnd() * 3)];
    const bought = (income > 55000) !== (city === 'a') ? 'yes' : 'no';
    s += `${age},${income},${city},${bought}\n`;
  }
  return s;
}

function richRecord(overrides) {
  const rec = {
    experiment_id: 'exp_0123456789ab',
    created_at: '2026-01-01T00:00:00',
    dataset: {
      workspace_id: 'mlw_0123456789ab',
      source: 'upload',
      source_name: 'meta.csv',
      sha256: 'a'.repeat(64),
      rows: 42,
      columns: ['a', 'b', 'target'],
    },
    target_column: 'target',
    feature_columns: ['a', 'b'],
    split: {
      config: { strategy: 'train_val_test', train_frac: 0.7, val_frac: 0.15, test_frac: 0.15, seed: 123, shuffle: true, stratify: true },
      notes: ['stratified split'],
      counts: { train: 30, validation: 6, test: 6 },
    },
    preprocessing: {
      numeric_columns: ['a'],
      categorical_columns: ['b'],
      numeric: { impute: 'median', scaler: 'standard' },
      categorical: { impute: 'most_frequent', encoder: 'onehot' },
    },
    preprocessing_summary: 'Numeric 1 · impute median · scaler standard; Categorical 1 · impute most_frequent · encoder onehot',
    model_family: 'LogisticRegression',
    model_params: { C: 2, penalty: 'l2' },
    seed: 123,
    cv: { method: 'stratified', folds: 5, scoring: 'f1_macro', scores: [0.8, 0.9, 0.85, 0.95, 0.9], mean: 0.88, std: 0.05 },
    search: {
      method: 'grid', scoring: 'f1_macro',
      trials: [{ trial: 0, params: { C: 0.1 }, mean_score: 0.8, std_score: 0.02 },
               { trial: 1, params: { C: 1 }, mean_score: 0.85, std_score: 0.03 }],
      best_params: { C: 1 }, best_score: 0.85,
    },
    children: [{ trial: 0, params: { C: 0.1 }, mean_score: 0.8, std_score: 0.02 }],
    metrics: {
      task: 'classification',
      train: { accuracy: 0.9, f1_macro: 0.88 },
      test: { accuracy: 0.85, f1_macro: 0.83 },
      cv: { method: 'stratified', folds: 5, scoring: 'f1_macro', mean: 0.88, std: 0.05, scores: [0.8, 0.9, 0.85, 0.95, 0.9] },
      importance: { method: 'coefficients', features: [{ feature: 'a', value: 0.5 }] },
    },
    runtime_sec: 3.5,
    status: 'finished',
    software: { python: '3.12.0', 'scikit-learn': '1.5.0', numpy: '2.0.0', pandas: '2.2.0', joblib: '1.4.0' },
    artifacts: ['config.json', 'metrics.json', 'model.joblib', 'split.joblib', 'children/search.json'],
    evil_should_not_merge: 'must not survive',
  };
  return Object.assign(rec, overrides || {});
}

function testMergeContract() {
  const rec = {
    experiment_id: 'exp_0123456789ab',
    name: 'keep name',
    notes: 'keep notes',
    status: 'running',
    created_at: '2026-01-01T00:00:00.000Z',
    config: { workspace_id: 'mlw_0123456789ab', seed: 7, model: { family: 'X', params: { a: 1 } } },
    dataset: { workspace_id: 'mlw_0123456789ab', sha256: 'old', rows: 1, columns: ['x'] },
    metrics: { test: { accuracy: 0.1 } },
    runtime_sec: 1,
  };
  const patch = ml._mergePythonMetadata(rec, richRecord());

  assert.strictEqual(patch.dataset.workspace_id, 'mlw_0123456789ab');
  assert.strictEqual(patch.dataset.source, 'upload');
  assert.strictEqual(patch.dataset.sha256, 'a'.repeat(64));
  assert.strictEqual(patch.dataset.rows, 42);
  assert.deepStrictEqual(patch.dataset.columns, ['a', 'b', 'target']);
  assert.strictEqual(patch.target_column, 'target');
  assert.deepStrictEqual(patch.feature_columns, ['a', 'b']);
  assert.deepStrictEqual(patch.split.counts, { train: 30, validation: 6, test: 6 });
  assert.deepStrictEqual(patch.preprocessing.numeric_columns, ['a']);
  assert(patch.preprocessing_summary.includes('scaler standard'));
  assert.strictEqual(patch.model_family, 'LogisticRegression');
  assert.strictEqual(patch.model_params.C, 2);
  assert.strictEqual(patch.seed, 123);
  assert.strictEqual(patch.cv.folds, 5);
  assert.strictEqual(patch.search.best_params.C, 1);
  assert.strictEqual(patch.children.length, 1);
  assert.strictEqual(patch.metrics.test.accuracy, 0.85);
  assert.strictEqual(patch.runtime_sec, 3.5);
  assert.strictEqual(patch.software['scikit-learn'], '1.5.0');
  assert(patch.artifacts.includes('children/search.json'));

  // Lifecycle/config fields are never copied from Python output.
  for (const key of ['config', 'name', 'notes', 'created_at', 'updated_at', 'status', 'error', 'parent_id', 'rerun_of']) {
    assert(!(key in patch), `must not merge lifecycle/config field: ${key}`);
  }
  assert(!('evil_should_not_merge' in patch));

  // A minimal result cannot erase existing metadata field-by-field.
  const minimal = ml._mergePythonMetadata(
    { ...rec, dataset: rec.dataset, seed: 99, preprocessing_summary: 'keep summary' },
    { metrics: { test: { accuracy: 0.5 } } });
  assert.strictEqual(minimal.dataset, undefined);
  assert.strictEqual(minimal.seed, undefined);
  assert.strictEqual(minimal.preprocessing_summary, undefined);
  assert.deepStrictEqual(minimal.metrics, { test: { accuracy: 0.5 } });

  // Invalid fingerprints are ignored; valid rows/columns still merge.
  const invalid = ml._mergePythonMetadata(
    { dataset: { sha256: 'keep-me' } },
    { dataset: { sha256: 'not-a-sha256', rows: 5, columns: ['x'] } });
  assert.strictEqual(invalid.dataset.sha256, 'keep-me');
  assert.strictEqual(invalid.dataset.rows, 5);
  assert.deepStrictEqual(invalid.dataset.columns, ['x']);

  // Non-object/array Python output is ignored wholesale.
  assert.deepStrictEqual(ml._mergePythonMetadata(rec, null), {});
  assert.deepStrictEqual(ml._mergePythonMetadata(rec, []), {});
}

async function testRealRunAndApi() {
  const csv = tinyCsv(160);
  const up = ml.validateDatasetUpload({ filename: 'meta.csv', content: csv });
  const ing = await ml.ingestUpload(up);
  assert(/^mlw_[a-f0-9]{12}$/.test(ing.workspace_id), 'workspace id shape');

  const base = {
    workspace_id: ing.workspace_id,
    task: 'classification',
    target_column: 'bought',
    feature_columns: null,
    dataset_view: {},
    split: { strategy: 'train_val_test', train_frac: 0.7, val_frac: 0.15, test_frac: 0.15, seed: 777, shuffle: true, stratify: true },
    preprocessing: {},
    model: { family: 'LogisticRegression', params: {} },
    seed: 777,
    cv: { method: 'stratified', folds: 3, scoring: 'f1_macro', seed: 777 },
    search: { method: 'grid', params: { C: [0.1, 1.0] }, trials: 2, scoring: 'f1_macro', cv_folds: 3, seed: 777 },
    name: 'meta-e2e',
    notes: 'metadata contract',
  };

  const started = ml.runExperiment(ml.validateExperimentConfig(base));
  const done = await waitForTerminal(started.experiment_id);
  assert.strictEqual(done.status, 'finished', `experiment failed: ${done.error}`);

  const dir = path.join(ROOT, 'ml_experiments', done.experiment_id);
  const disk = JSON.parse(fs.readFileSync(path.join(dir, 'experiment.json'), 'utf8'));

  assert.strictEqual(disk.name, 'meta-e2e');
  assert.strictEqual(disk.notes, 'metadata contract');
  assert.strictEqual(disk.status, 'finished');
  assert.strictEqual(disk.config.workspace_id, ing.workspace_id);
  assert.strictEqual(disk.seed, 777, 'top-level seed preserved');
  assert.strictEqual(disk.dataset.workspace_id, ing.workspace_id);
  assert.strictEqual(disk.dataset.source, 'upload');
  assert.strictEqual(disk.dataset.sha256, ing.manifest.sha256, 'dataset fingerprint matches manifest');
  assert.strictEqual(disk.dataset.rows, disk.split.counts.train + disk.split.counts.validation + disk.split.counts.test);
  assert(disk.split.counts.test > 0 && disk.split.counts.validation > 0);
  assert(disk.preprocessing_summary, 'preprocessing summary persisted');
  assert(disk.model_params && typeof disk.model_params === 'object');
  assert(disk.cv && Array.isArray(disk.cv.scores) && disk.cv.scores.length === 3);
  assert(disk.search && disk.search.best_params && Array.isArray(disk.search.trials));
  assert(disk.search.best_params.C, 'search best params persisted');
  assert(disk.children.length > 0);
  assert(disk.software && disk.software.python && disk.software['scikit-learn']);
  assert(disk.artifacts.includes('children/search.json'));
  assert(fs.existsSync(path.join(dir, 'children', 'search.json')), 'search artifact on disk');
  assert(disk.metrics.test && typeof disk.metrics.test.accuracy === 'number');

  // Detail view exposes verified artifacts and the same metadata.
  const detail = ml.getExperiment(done.experiment_id);
  assert.strictEqual(detail.dataset.sha256, ing.manifest.sha256);
  assert.strictEqual(detail.seed, 777);
  assert(detail.available_artifacts.some((a) => a.name === 'model.joblib' && a.bytes > 0));
  assert(detail.available_artifacts.some((a) => a.name === 'children/search.json'));
  assert(detail.available_artifacts.some((a) => a.name === 'experiment.json'));

  // Comparison surfaces the fingerprint, dimensions and summary.
  const config2 = { ...base, name: 'meta-e2e-2', model: { family: 'RandomForestClassifier', params: { n_estimators: 5 } }, search: null, cv: null };
  const started2 = ml.runExperiment(ml.validateExperimentConfig(config2));
  const done2 = await waitForTerminal(started2.experiment_id);
  assert.strictEqual(done2.status, 'finished', `second experiment failed: ${done2.error}`);
  const cmp = ml.compareExperiments([done.experiment_id, done2.experiment_id]);
  assert.strictEqual(cmp.length, 2);
  assert.strictEqual(cmp[0].dataset_sha256, ing.manifest.sha256);
  assert.strictEqual(cmp[0].dataset_rows, disk.dataset.rows);
  assert.strictEqual(cmp[0].seed, 777);
  assert(cmp[0].preprocessing_summary);
  assert(cmp[0].artifacts.includes('model.joblib'));
  assert.strictEqual(cmp[1].dataset_sha256, ing.manifest.sha256, 'same dataset fingerprint in compare');
  assert.notStrictEqual(cmp[0].model_family, cmp[1].model_family, 'model families differ');
  assert.strictEqual(cmp[1].model_params.n_estimators, 5, 'second run hyperparameters persisted');

  ml.deleteExperiment(done.experiment_id);
  ml.deleteExperiment(done2.experiment_id);
  fs.rmSync(path.join(ROOT, 'ml_workspaces', ing.workspace_id), { recursive: true, force: true });
}

function testFrontendReproRendering() {
  const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>', { runScripts: 'dangerously' });
  const w = dom.window;
  const script = w.document.createElement('script');
  script.textContent = readMLSources();
  w.document.body.appendChild(script);

  const splitConfig = { strategy: 'train_val_test', train_frac: 0.7, val_frac: 0.15, test_frac: 0.15, seed: 123, shuffle: true, stratify: true };
  const preConfig = { numeric_columns: ['a'], categorical_columns: ['b'], numeric: { impute: 'median', scaler: 'standard' }, categorical: { impute: 'most_frequent', encoder: 'onehot' } };
  const rec = {
    experiment_id: 'exp_0123456789ab',
    name: 'rendered',
    status: 'finished',
    task: 'classification',
    created_at: '2026-01-01T00:00:00.000Z',
    updated_at: '2026-01-01T00:00:05.000Z',
    config: {
      workspace_id: 'mlw_0123456789ab', task: 'classification', target_column: 'target',
      feature_columns: ['a', 'b'],
      split: splitConfig,
      preprocessing: { numeric_columns: ['a'], categorical_columns: ['b'], numeric: { impute: 'median', scaler: 'standard' }, categorical: { impute: 'most_frequent', encoder: 'onehot' } },
      model: { family: 'LogisticRegression', params: { C: 2 } },
      seed: 123, cv: null, search: null, dataset_view: {},
    },
    dataset: { workspace_id: 'mlw_0123456789ab', source: 'upload', sha256: 'a'.repeat(64), rows: 42, columns: ['a', 'b', 'target'] },
    target_column: 'target',
    feature_columns: ['a', 'b'],
    split: { config: splitConfig, notes: ['stratified split'], counts: { train: 30, validation: 6, test: 6 } },
    preprocessing: preConfig,
    preprocessing_summary: 'Numeric 1 · impute median · scaler standard; Categorical 1 · impute most_frequent · encoder onehot',
    model_family: 'LogisticRegression',
    model_params: { C: 2 },
    seed: 123,
    cv: { method: 'stratified', folds: 5, scoring: 'f1_macro', mean: 0.88, std: 0.05 },
    search: { method: 'grid', best_params: { C: 1 }, trials: [{}, {}] },
    metrics: { task: 'classification', test: { accuracy: 0.85, f1_macro: 0.83 } },
    runtime_sec: 3.5,
    software: { python: '3.12.0', 'scikit-learn': '1.5.0' },
    artifacts: ['config.json', 'model.joblib'],
    available_artifacts: [{ name: 'model.joblib', bytes: 10 }, { name: 'experiment.json', bytes: 20 }],
    error: null,
    parent_id: null,
  };
  const html = w.mlExperimentReportHtml(rec);
  assert(html.includes('Dataset fingerprint'), 'fingerprint row missing');
  assert(html.includes('aaaaaaaaaaaa…aaaaaaaa'), 'fingerprint not shortened/rendered');
  assert(html.includes('Split counts'), 'split counts row missing');
  assert(html.includes('train 30'), 'split counts values missing');
  assert(html.includes('Preprocessing summary'), 'preprocessing summary missing');
  assert(html.includes('Used model parameters'), 'used params missing');
  assert(html.includes('Cross-validation result'), 'CV result missing');
  assert(html.includes('Search result'), 'search result missing');
  assert(html.includes('scikit-learn 1.5.0'), 'software missing');
  assert(html.includes('model.joblib (10 B)'), 'verified artifact size missing');
  assert(!html.includes('undefined'), 'rendered undefined value');

  // Older records without new metadata still render with explicit fallbacks.
  const legacy = { experiment_id: 'exp_0123456789ab', name: 'legacy', status: 'finished', task: 'classification',
    config: { workspace_id: 'mlw_0123456789ab', task: 'classification', target_column: 'target',
      feature_columns: ['a'], split: { strategy: 'train_test', train_frac: 0.8, test_frac: 0.2, seed: 1 },
      preprocessing: {}, model: { family: 'LogisticRegression', params: {} }, seed: 1, cv: null, search: null } };
  const legacyHtml = w.mlExperimentReportHtml(legacy);
  assert(legacyHtml.includes('not recorded'), 'legacy fallback missing');
  assert(!legacyHtml.includes('undefined'), 'legacy render produced undefined');
}

function testFrontendBoundaries() {
  const src = readMLSources();
  for (const banner of [
    'Module 1 · Shared ML foundation',
    'Module 2 · Dataset',
    'Module 3 · Pipeline configuration',
    'Module 4 · Results',
    'Module 5 · Experiment management',
  ]) {
    assert(src.includes(banner), `missing module boundary: ${banner}`);
  }

  const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>', { runScripts: 'dangerously' });
  const w = dom.window;
  const script = w.document.createElement('script');
  script.textContent = src;
  w.document.body.appendChild(script);
  for (const fn of [
    'mlRunCell', 'buildMlCellElement', 'defaultMlCell', 'mlBuildExperimentConfig',
    'mlParseSearchText', 'mlCoerceParams', 'mlHfSearch', 'mlHfSelect',
    'mlLoadHfDataset', 'mlTrainPredictor', 'mlRunEvaluate', 'mlRunPredict',
    'mlOpenExperiment', 'mlCompareSelected', 'mlExperimentReportHtml',
    'mlRenderConfigReport', 'mlReproBlock', 'mlRenderPanelCharts',
  ]) {
    assert.strictEqual(typeof w[fn], 'function', `frontend must expose global ${fn}()`);
  }
  // Inline handlers and dashboard-app.js must keep working after the refactor.
  for (const fn of ['mlRunCell', 'mlOpenExperiment', 'mlCompareSelected', 'mlRerunExperiment',
    'mlCloneExperiment', 'mlRenameExperiment', 'mlDeleteExperiment']) {
    assert.strictEqual(typeof w[fn], 'function', `inline handler missing: ${fn}()`);
  }
}

async function main() {
  console.log('=== Experiment metadata contract ===\n');
  testMergeContract();
  console.log('✓ metadata merge: whitelisted fields only, lifecycle preserved, partial results safe');
  await testRealRunAndApi();
  console.log('✓ real run: fingerprint, seed, split counts, preprocessing/model/CV/search, software, artifacts persisted');
  console.log('✓ detail + compare expose fingerprint, rows, seed, summary and verified artifacts');
  testFrontendBoundaries();
  testFrontendReproRendering();
  console.log('✓ frontend reproducibility panel renders recorded metadata and legacy fallbacks');
  console.log('✓ frontend module boundaries and globals intact');
  console.log('\nAll metadata contract tests passed.');
}

main().catch((e) => { console.error('TEST FAILED:', e); process.exit(1); });