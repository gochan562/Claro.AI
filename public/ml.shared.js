/* Claro.AI classical-ML frontend — Module 1 · Shared ML foundation.
 *
 * Cell types, shared helpers, the /api/ml client, configuration defaults and
 * notebook integration. Dataset, pipeline, results and experiment-management
 * responsibilities live in ml.dataset.js, ml.pipeline.js, ml.results.js and
 * ml.experiments.js; ml_experiment.js is the compatibility entry/integration
 * layer. Classic scripts (no bundler/ESM): globals stay shared and all entry
 * points remain available to inline onclick handlers. Loaded before dashboard-app.js.
 */
'use strict';

// Chart.js cannot read CSS variables; palette mirrors design-tokens.css.
if (typeof Chart !== 'undefined') {
  Chart.defaults.color = '#6A6A6A';
  Chart.defaults.borderColor = 'rgba(128,128,128,0.18)';
  Chart.defaults.font.family = "'Public Sans', 'Helvetica Neue', Arial, sans-serif";
  Chart.defaults.font.size = 11;
}

const ML_CELL_TYPES = ['dataset', 'split', 'preprocess', 'predictor', 'evaluate', 'predict'];
const ML_CELL_LABELS = {
  dataset: '<i data-lucide="database"></i> Dataset', split: '<i data-lucide="git-branch"></i> Split', preprocess: '<i data-lucide="brush"></i> Preprocess',
  predictor: '<i data-lucide="git-fork"></i> Predictor', evaluate: '<i data-lucide="bar-chart-3"></i> Evaluate', predict: '<i data-lucide="scan-search"></i> Predict',
};

// Orientation aid only — cells remain independently create/configure/run-able.
const ML_PIPELINE = [
  { key: 'dataset', label: 'Dataset', note: 'Load and inspect data; choose the target and features.' },
  { key: 'split', label: 'Split', note: 'Create train, validation and test subsets.' },
  { key: 'preprocess', label: 'Preprocess', note: 'Impute, scale, encode and select features.' },
  { key: 'predictor', label: 'Predictor', note: 'Choose a model and train it.' },
  { key: 'evaluate', label: 'Evaluate', note: 'Measure performance on held-out data.' },
  { key: 'predict', label: 'Predict', note: 'Run the fitted pipeline on new rows.' },
];

function mlPipelineHtml(kind) {
  const current = Math.max(0, ML_PIPELINE.findIndex((s) => s.key === kind));
  const steps = ML_PIPELINE.map((s, i) =>
    `<span class="ml-pipe-step${i === current ? ' is-current' : ''}"${i === current ? ' aria-current="step"' : ''}>${mlEsc(s.label)}</span>` +
    (i < ML_PIPELINE.length - 1 ? '<span class="ml-pipe-sep" aria-hidden="true">→</span>' : '')
  ).join('');
  return `<div class="ml-pipeline" role="list" aria-label="Classical ML workflow">` +
    steps +
    `<span class="ml-help-tooltip" data-tooltip="Typical flow: Dataset → Split → Preprocess → Predictor → Evaluate → Predict. Cells are independent: you can insert, configure and run them in any order, and later cells can reuse earlier outputs.">?</span>` +
    `</div>`;
}

function mlEsc(v) {
  return String(v == null ? '' : v)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

async function mlApi(path, opts) {
  opts = opts || {};
  const res = await fetch(path, {
    method: opts.method || 'GET',
    headers: { 'Content-Type': 'application/json' },
    body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch (_) { data = null; }
  if (!res.ok) {
    const err = new Error((data && data.error) || `HTTP ${res.status}`);
    // Preserve structured fields — mlApi callers (and the console) would
    // otherwise lose the backend's sanitized `diagnostics` object.
    if (data && typeof data === 'object') {
      err.code = data.code;
      if (data.diagnostics) err.diagnostics = data.diagnostics;
    }
    throw err;
  }
  return data;
}

// ── Model catalog mirror (families must match ml/models.py CATALOG keys;
// ── enforced by test). Parameter schemas drive the predictor params form. ──
const ML_CLASSIFICATION_MODELS = ['LogisticRegression', 'DecisionTreeClassifier',
  'RandomForestClassifier', 'GradientBoostingClassifier', 'HistGradientBoostingClassifier',
  'SVC', 'KNeighborsClassifier', 'GaussianNB'];
const ML_REGRESSION_MODELS = ['LinearRegression', 'Ridge', 'Lasso',
  'DecisionTreeRegressor', 'RandomForestRegressor', 'GradientBoostingRegressor',
  'HistGradientBoostingRegressor', 'SVR', 'KNeighborsRegressor'];

const ML_PARAM_SCHEMAS = {
  LogisticRegression: [
    { name: 'C', label: 'C', type: 'float', def: 1.0 },
    { name: 'max_iter', label: 'Max iterations', type: 'int', def: 1000 },
  ],
  DecisionTreeClassifier: [
    { name: 'max_depth', label: 'Max depth (0 = unlimited)', type: 'int', def: 0 },
    { name: 'min_samples_split', label: 'Min samples split', type: 'int', def: 2 },
    { name: 'min_samples_leaf', label: 'Min samples leaf', type: 'int', def: 1 },
  ],
  RandomForestClassifier: [
    { name: 'n_estimators', label: 'Trees', type: 'int', def: 100 },
    { name: 'max_depth', label: 'Max depth (0 = unlimited)', type: 'int', def: 0 },
    { name: 'min_samples_split', label: 'Min samples split', type: 'int', def: 2 },
    { name: 'min_samples_leaf', label: 'Min samples leaf', type: 'int', def: 1 },
    { name: 'max_features', label: 'Max features', type: 'choice', def: 'sqrt', options: ['sqrt', 'log2'] },
  ],
  GradientBoostingClassifier: [
    { name: 'n_estimators', label: 'Estimators', type: 'int', def: 100 },
    { name: 'learning_rate', label: 'Learning rate', type: 'float', def: 0.1 },
    { name: 'max_depth', label: 'Max depth', type: 'int', def: 3 },
  ],
  HistGradientBoostingClassifier: [
    { name: 'max_iter', label: 'Iterations', type: 'int', def: 100 },
    { name: 'learning_rate', label: 'Learning rate', type: 'float', def: 0.1 },
    { name: 'max_depth', label: 'Max depth (0 = unlimited)', type: 'int', def: 0 },
  ],
  SVC: [
    { name: 'C', label: 'C', type: 'float', def: 1.0 },
    { name: 'kernel', label: 'Kernel', type: 'choice', def: 'rbf', options: ['rbf', 'linear', 'poly'] },
  ],
  KNeighborsClassifier: [{ name: 'n_neighbors', label: 'Neighbors', type: 'int', def: 5 }],
  GaussianNB: [],
  LinearRegression: [],
  Ridge: [{ name: 'alpha', label: 'Alpha', type: 'float', def: 1.0 }],
  Lasso: [
    { name: 'alpha', label: 'Alpha', type: 'float', def: 1.0 },
    { name: 'max_iter', label: 'Max iterations', type: 'int', def: 5000 },
  ],
  DecisionTreeRegressor: [
    { name: 'max_depth', label: 'Max depth (0 = unlimited)', type: 'int', def: 0 },
    { name: 'min_samples_split', label: 'Min samples split', type: 'int', def: 2 },
    { name: 'min_samples_leaf', label: 'Min samples leaf', type: 'int', def: 1 },
  ],
  RandomForestRegressor: [
    { name: 'n_estimators', label: 'Trees', type: 'int', def: 100 },
    { name: 'max_depth', label: 'Max depth (0 = unlimited)', type: 'int', def: 0 },
    { name: 'min_samples_split', label: 'Min samples split', type: 'int', def: 2 },
    { name: 'min_samples_leaf', label: 'Min samples leaf', type: 'int', def: 1 },
  ],
  GradientBoostingRegressor: [
    { name: 'n_estimators', label: 'Estimators', type: 'int', def: 100 },
    { name: 'learning_rate', label: 'Learning rate', type: 'float', def: 0.1 },
    { name: 'max_depth', label: 'Max depth', type: 'int', def: 3 },
  ],
  HistGradientBoostingRegressor: [
    { name: 'max_iter', label: 'Iterations', type: 'int', def: 100 },
    { name: 'learning_rate', label: 'Learning rate', type: 'float', def: 0.1 },
    { name: 'max_depth', label: 'Max depth (0 = unlimited)', type: 'int', def: 0 },
  ],
  SVR: [
    { name: 'C', label: 'C', type: 'float', def: 1.0 },
    { name: 'kernel', label: 'Kernel', type: 'choice', def: 'rbf', options: ['rbf', 'linear', 'poly'] },
  ],
  KNeighborsRegressor: [{ name: 'n_neighbors', label: 'Neighbors', type: 'int', def: 5 }],
};

const ML_SCORING = {
  classification: ['f1_macro', 'f1_weighted', 'accuracy', 'balanced_accuracy', 'roc_auc', 'average_precision', 'neg_log_loss'],
  regression: ['r2', 'neg_mae', 'neg_mse', 'neg_rmse'],
};

const ML_MODEL_HELP = {
  LogisticRegression: 'Linear baseline with interpretable coefficients; good for roughly linear problems.',
  DecisionTreeClassifier: 'Rule-based tree that is easy to interpret but can overfit.',
  RandomForestClassifier: 'Ensemble of trees; a strong general-purpose default.',
  GradientBoostingClassifier: 'Sequential tree boosting with strong accuracy; slower to train.',
  HistGradientBoostingClassifier: 'Histogram-based boosting that is fast on larger tabular data.',
  SVC: 'Margin-based classifier that can work well in smaller, high-dimensional spaces.',
  KNeighborsClassifier: 'Instance-based model that predicts from nearby examples.',
  GaussianNB: 'Fast probabilistic baseline that assumes feature independence.',
  LinearRegression: 'Linear baseline with interpretable coefficients.',
  Ridge: 'Linear model with L2 regularization to control complexity.',
  Lasso: 'Linear model with L1 regularization that can shrink features to zero.',
  DecisionTreeRegressor: 'Rule-based regression tree; easy to interpret but can overfit.',
  RandomForestRegressor: 'Ensemble of regression trees; a strong general-purpose default.',
  GradientBoostingRegressor: 'Sequential tree boosting with strong accuracy; slower to train.',
  HistGradientBoostingRegressor: 'Histogram-based boosting that is fast on larger tabular data.',
  SVR: 'Margin-based regressor that can work well in smaller, high-dimensional spaces.',
  KNeighborsRegressor: 'Instance-based regressor that predicts from nearby examples.',
};

// ── Notebook integration helpers (dashboard-app.js owns the registry) ──
function mlActiveNotebook() {
  return (typeof getActiveNotebook === 'function') ? getActiveNotebook() : null;
}

function mlFindCell(cellId) {
  const nb = mlActiveNotebook();
  if (!nb) return null;
  return (nb.cells || []).find((c) => String(c.id) === String(cellId)) || null;
}

function mlSaveAndRender() {
  if (typeof updateNotebook === 'function') updateNotebook();
  if (typeof renderNotebookEditor === 'function') renderNotebookEditor();
}

function mlDatasetCells() {
  const nb = mlActiveNotebook();
  if (!nb) return [];
  return (nb.cells || []).filter((c) => c.ml && c.ml.kind === 'dataset' && c.ml.workspace_id);
}

function mlPredictorCells(withExperiment) {
  const nb = mlActiveNotebook();
  if (!nb) return [];
  return (nb.cells || []).filter((c) => c.ml && c.ml.kind === 'predictor' &&
    (!withExperiment || c.ml.experiment_id));
}

function defaultMlCell(type) {
  const base = { kind: type, version: 1, status: 'idle', error: '' };
  if (type === 'dataset') {
    return { ...base, source: 'huggingface', filename: '', dataset_id: '', hf_title: '',
      hf_config: '', hf_split: '',
      workspace_id: '', profile: null,
      view: { drop_columns: [], filters: [], sample: {} },
      target_column: '', feature_columns: null, exploreOpen: false };
  }
  if (type === 'split') {
    return { ...base, dataset_cell_id: '', strategy: 'train_val_test',
      train_frac: 70, val_frac: 15, test_frac: 15, seed: 42,
      shuffle: true, stratify: true, group_column: '', time_column: '',
      split_column: '', split_values: { train: 'train', validation: 'validation', test: 'test' },
      preview: null };
  }
  if (type === 'preprocess') {
    return { ...base, dataset_cell_id: '',
      numeric_columns: [], categorical_columns: [],
      numeric: { impute: 'median', impute_value: 0, scaler: 'standard', log_columns: [] },
      categorical: { impute: 'most_frequent', impute_value: 'missing', encoder: 'onehot' } };
  }
  if (type === 'predictor') {
    return { ...base, dataset_cell_id: '', split_cell_id: '', preprocess_cell_id: '',
      task: 'auto', model_family: '', model_params: {},
      cv: { method: 'auto', folds: 5, scoring: '' },
      search: { method: 'none', params_text: '', trials: 10, seed: 42, cv_folds: 3, scoring: '' },
      seed: 42, experiment_id: null, last_metrics: null };
  }
  if (type === 'evaluate') {
    return { ...base, predictor_cell_id: '', result: null };
  }
  if (type === 'predict') {
    return { ...base, predictor_cell_id: '', mode: 'rows', csv_text: '', max_rows: 500,
      result: null };
  }
  return base;
}

function mlSetStatus(cell, status, error) {
  cell.ml.status = status;
  cell.ml.error = error || '';
  mlSaveAndRender();
}

// Small control builders (reuse dashboard .cell-btn / .toolbar-btn styling).
function mlTextInput(id, val, placeholder, width) {
  return `<input class="ml-input" data-ml-field="${id}" value="${mlEsc(val === undefined || val === null ? '' : val)}"` +
    (placeholder ? ` placeholder="${mlEsc(placeholder)}"` : '') +
    (width ? ` style="width:${width}"` : '') + `>`;
}

function mlSelect(id, options, current) {
  return `<select class="ml-input" data-ml-field="${id}">` +
    options.map((o) => {
      const v = Array.isArray(o) ? o[0] : o;
      const label = Array.isArray(o) ? o[1] : o;
      return `<option value="${mlEsc(v)}"${String(v) === String(current) ? ' selected' : ''}>${mlEsc(label)}</option>`;
    }).join('') + `</select>`;
}

function mlCheckbox(id, checked, label) {
  return `<label class="ml-check"><input type="checkbox" data-ml-field="${id}"${checked ? ' checked' : ''}> ${mlEsc(label)}</label>`;
}

// Read all [data-ml-field] inputs inside a cell element into a flat object.
function mlReadForm(cellId) {
  const el = document.getElementById(`cell-${cellId}`);
  const out = {};
  if (!el) return out;
  el.querySelectorAll('[data-ml-field]').forEach((input) => {
    const k = input.getAttribute('data-ml-field');
    if (input.type === 'checkbox') out[k] = !!input.checked;
    else if (input.type === 'number') out[k] = input.value === '' ? '' : Number(input.value);
    else out[k] = input.value;
  });
  return out;
}

function mlErrorHtml(cell) {
  if (!cell.ml.error) return '';
  return `<div class="ml-error"><i data-lucide="triangle-alert"></i> ${mlEsc(cell.ml.error)}</div>`;
}

function mlStatusChip(cell) {
  const s = cell.ml.status || 'idle';
  const map = { idle: 'idle', working: 'working', ready: 'ready', error: 'error' };
  return `<span class="ml-status ml-status-${map[s] || 'idle'}">${mlEsc(s)}</span>`;
}

function mlPollActionsHtml(cell) {
  if (!cell.ml || !cell.ml.poll_resumable) return '';
  return `<div class="ml-cell-actions">
    <button class="cell-btn" onclick="mlResumePolling(${cell.id})">Resume polling</button>
    <button class="cell-btn" onclick="mlStopPolling(${cell.id}, 'Polling stopped by user. The experiment may still be running; check Experiments or resume polling.')">Stop polling</button>
    <span class="ml-hint">Last progress: ${mlEsc(cell.ml.last_progress || 'n/a')}</span>
  </div>`;
}

// ── Module 2 · Dataset — uploads, Hugging Face selection, profiling and exploration ──