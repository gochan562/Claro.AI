/* Claro.AI classical-ML frontend layer (local tabular experiments).
 *
 * Additive companion to dashboard-app.js (which owns notebooks, cells,
 * rendering, and the HF/GPU paths — all untouched). This module owns:
 *   - /api/ml/* client
 *   - dataset / split / preprocess / predictor / evaluate / predict cells
 *   - data explorer tables + Chart.js visualizations (aggregates only)
 *   - experiment tracking panel (list/open/rerun/clone/rename/delete/compare)
 *
 * Loaded as a classic script before dashboard-app.js; all entry points are
 * globals following the existing onclick="fn(...)" convention.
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

function mlOnDatasetSourceChange(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const el = document.getElementById(`cell-${cellId}`);
  const sel = el && el.querySelector('[data-ml-field="source"]');
  if (sel) cell.ml.source = sel.value;
  mlSaveAndRenderLite(cellId);
}

// ── Dataset cell ──
function mlDatasetBody(cell) {
  const m = cell.ml;
  let h = `<div class="ml-section">
    <div class="ml-section-label">Import data<span class="ml-help-tooltip" data-tooltip="Upload a local CSV/TSV/JSON file or choose a Hugging Face dataset. The app stores a profile — counts, previews and aggregates — and uses raw rows when you train or predict.">?</span></div>
    <div class="ml-row"><label>Source <select class="ml-input" data-ml-field="source" onchange="mlOnDatasetSourceChange(${cell.id})">` +
    [['upload', 'CSV/TSV/JSON upload'], ['huggingface', 'Hugging Face dataset']].map((o) =>
      `<option value="${o[0]}"${String(o[0]) === String(m.source) ? ' selected' : ''}>${mlEsc(o[1])}</option>`).join('') +
    `</select></label></div>`;
  if (m.source === 'upload') {
    h += `<div class="ml-row"><label>File <input type="file" data-ml-file="${cell.id}" accept=".csv,.tsv,.tab,.json"></label>` +
      `<button class="cell-btn" onclick="mlUploadDataset(${cell.id})">Upload</button></div>`;
  } else {
    h += mlHfBrowserHtml(cell);
  }
  h += `</div>`;

  if (!m.profile) {
    h += `<div class="ml-empty"><i data-lucide="database"></i><div><strong>No dataset loaded</strong><span>Import a file or dataset above. You'll immediately see the source, row/column counts, duplicates, the target column and which features are selected before you train.</span></div></div>`;
    return h;
  }

  const p = m.profile;
  const name = m.source === 'huggingface' ? m.dataset_id : m.filename;
  const allNonTarget = (p.columns || []).filter((c) => c !== m.target_column);
  const featureCount = m.feature_columns ? m.feature_columns.length : allNonTarget.length;
  h += `<div class="ml-dataset-summary">
    <div class="ml-ds-head">
      <div class="ml-ds-id"><strong>${mlEsc(name)}</strong><span>${m.source === 'huggingface' ? 'Hugging Face' : 'Local file'}${m.hf_title ? ' · ' + mlEsc(m.hf_title) : ''}</span></div>
      <div class="ml-ds-stats">
        <span><strong>${p.row_count}</strong> rows</span>
        <span><strong>${p.column_count}</strong> columns</span>
        ${p.duplicate_rows ? `<span><strong>${p.duplicate_rows}</strong> duplicates</span>` : ''}
        ${p.truncated ? '<span>truncated to server cap</span>' : ''}
      </div>
    </div>
    <div class="ml-row">
      <label>Target ${mlSelect('target_column', [['', '(choose target)']].concat((p.columns || []).map((c) => [c, c])), m.target_column)}</label>
      <button class="cell-btn" onclick="mlSaveDatasetConfig(${cell.id})">Save selection</button>
      <button class="cell-btn" onclick="mlToggleExplore(${cell.id})">${m.exploreOpen ? 'Hide explorer' : 'Explore data'}</button>
    </div>
    <div class="ml-features">
      <div class="ml-features-head"><span>Features</span><span class="ml-hint">${featureCount} of ${allNonTarget.length} non-target columns · unchecked = all</span></div>
      <div class="ml-cols">${(p.columns || []).map((c) => {
        const checked = !m.feature_columns || m.feature_columns.includes(c);
        const locked = c === m.target_column;
        return `<label class="ml-check"><input type="checkbox" data-ml-feature="${mlEsc(c)}"${checked && !locked ? ' checked' : ''}${locked ? ' disabled' : ''}> ${mlEsc(c)}${locked ? ' <em>(target)</em>' : ''}</label>`;
      }).join('')}</div>
    </div>
    <details class="ml-advanced">
      <summary>Advanced: drop columns &amp; sampling</summary>
      <div class="ml-advanced-panel">
        <div class="ml-row">
          <label>Drop columns ${mlTextInput('drop_columns', (m.view.drop_columns || []).join(', '), 'col_a, col_b', '220px')}</label>
          <label>Sample rows ${mlTextInput('sample_n', (m.view.sample && m.view.sample.n) || '', 'e.g. 1000', '110px')}</label>
          <button class="cell-btn" onclick="mlRefreshProfile(${cell.id})">Apply view</button>
        </div>
        <div class="ml-hint">Dropping columns or sampling changes the view used by downstream splits and training. Apply the view, then save the dataset selection.</div>
      </div>
    </details>
  </div>`;
  if (m.exploreOpen) h += mlExploreHtml(cell);
  return h;
}

async function mlUploadDataset(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const input = document.querySelector(`#cell-${cellId} [data-ml-file]`);
  const file = input && input.files && input.files[0];
  if (!file) { mlSetStatus(cell, 'error', 'Choose a file first.'); return; }
  mlSetStatus(cell, 'working', '');
  try {
    const content = await file.text();
    const data = await mlApi('/api/ml/datasets/upload', {
      method: 'POST', body: { filename: file.name, content },
    });
    Object.assign(cell.ml, {
      filename: file.name, workspace_id: data.workspace_id,
      profile: data.profile,
      target_column: data.profile.columns[0] || '',
      feature_columns: null,
      view: { drop_columns: [], filters: [], sample: {} },
    });
    mlSetStatus(cell, 'ready', '');
  } catch (e) {
    mlSetStatus(cell, 'error', e.message);
  }
}

// ── Hugging Face dataset browser (metadata only; contents load on demand) ──
// Ephemeral browse state lives outside cell.ml (never persisted); selection
// (dataset_id/title/config/split) is persisted in cell.ml like before.
const mlHfUi = {};

function mlHfState(cellId) {
  const k = String(cellId);
  if (!mlHfUi[k]) {
    mlHfUi[k] = { q: '', task: '', language: '', sort: 'downloads',
      results: [], next_cursor: null, searching: false, searched: false,
      selected_info: null, info_loading: false, info_loaded_for: '', error: '' };
  }
  return mlHfUi[k];
}

const ML_HF_TASKS = [['', '(any task)'], ['text-classification', 'text classification'],
  ['tabular-classification', 'tabular classification'], ['tabular-regression', 'tabular regression'],
  ['token-classification', 'token classification'], ['question-answering', 'question answering'],
  ['summarization', 'summarization'], ['translation', 'translation'],
  ['text-generation', 'text generation'], ['image-classification', 'image classification']];
const ML_HF_SORTS = [['downloads', 'Downloads'], ['likes', 'Likes'], ['lastModified', 'Recently updated']];

function mlHfBrowserHtml(cell) {
  const m = cell.ml;
  const ui = mlHfState(cell.id);
  let h = `<div class="ml-row">` +
    `<input class="ml-input" data-ml-hf="q" value="${mlEsc(ui.q)}" aria-label="Search datasets" autocomplete="off" placeholder="Search datasets…" style="flex:1;min-width:160px"` +
    ` onkeydown="if(event.key==='Enter'){event.preventDefault();mlHfSearch(${cell.id},true);}">` +
    `<button class="cell-btn run" onclick="mlHfSearch(${cell.id},true)">Search</button></div>`;
  h += `<div class="ml-row">` +
    `<label>Task ${mlSelectHtml('hf_task', ML_HF_TASKS, ui.task)}</label>` +
    `<label>Language ${mlTextInput('hf_language', ui.language, 'e.g. en', '90px')}</label>` +
    `<label>Sort ${mlSelectHtml('hf_sort', ML_HF_SORTS, ui.sort)}</label></div>`;
  if (ui.searching) h += `<div class="ml-hint">Searching Hugging Face…</div>`;
  if (ui.error) h += `<div class="ml-error"><i data-lucide="triangle-alert"></i> ${mlEsc(ui.error)}</div>`;
  if (!ui.searching && !ui.results.length && !ui.error) {
    h += `<div class="ml-hint">Search above, or pick from popular datasets below.</div>`;
  }
  if (ui.results.length) {
    h += `<div class="ml-hf-results">` + ui.results.map((d) => (
      `<div class="ml-hf-row"><div class="ml-hf-main">` +
      `<div class="ml-hf-id">${mlEsc(d.id)}</div>` +
      (d.description ? `<div class="ml-hf-desc">${mlEsc(d.description.slice(0, 160))}</div>` : '') +
      `<div class="ml-hf-meta">${d.downloads ? `<i data-lucide="download"></i> ${mlFmtCount(d.downloads)} · ` : ''}` +
      `${d.likes ? `<i data-lucide="thumbs-up"></i> ${mlFmtCount(d.likes)}` : ''}` +
      `${(d.tasks || []).slice(0, 3).map((t) => ` <span class="ml-tag">${mlEsc(t)}</span>`).join('')}` +
      `</div></div>` +
      `<button class="cell-btn" onclick="mlHfSelect(${cell.id},'${mlEsc(d.id).replace(/'/g, '&#39;')}')">Select</button></div>`
    )).join('') + `</div>`;
    if (ui.next_cursor) {
      h += `<div class="ml-row"><button class="cell-btn" onclick="mlHfMore(${cell.id})">Load more</button></div>`;
    }
  }
  // Selection + split/config + load (existing ingest path).
  h += `<div class="ml-sec"><strong>Selected dataset</strong>`;
  if (m.dataset_id) {
    h += `<div class="ml-summary"><strong>${mlEsc(m.dataset_id)}</strong>` +
      (m.hf_title ? ` — ${mlEsc(m.hf_title)}` : '') + `</div>`;
    h += mlHfSelectionHtml(cell, ui);
  } else {
    h += `<div class="ml-hint">No dataset selected yet.</div>`;
  }
  h += `<div class="ml-row"><label>Manual ID ${mlTextInput('dataset_id_manual', '', 'owner/name', '200px')}</label>` +
    `<button class="cell-btn" onclick="mlHfManual(${cell.id})">Use ID</button></div>`;
  h += `</div>`;
  // Auto-load popular datasets once per cell when the browser is untouched.
  if (!m.workspace_id && !ui.searched && !ui.searching && !ui.results.length && !ui.error) {
    ui.searching = true;
    setTimeout(() => mlHfPopular(cell.id), 0);
  }
  return h;
}

function mlSelectHtml(field, options, current) {
  return `<select class="ml-input" data-ml-hf="${field}">` +
    options.map((o) => `<option value="${mlEsc(o[0])}"${String(o[0]) === String(current) ? ' selected' : ''}>${mlEsc(o[1])}</option>`).join('') +
    `</select>`;
}

function mlFmtCount(n) {
  n = Number(n) || 0;
  if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'k';
  return String(n);
}

function mlHfSelectionHtml(cell, ui) {
  const m = cell.ml;
  const info = ui.selected_info;
  let h = '';
  if (ui.info_loading) return `<div class="ml-hint">Loading dataset details…</div>`;
  if (info) {
    if (info.description) h += `<div class="ml-hf-desc">${mlEsc(info.description.slice(0, 300))}</div>`;
    const cfgs = info.configs || [];
    if (cfgs.length > 1) {
      h += `<div class="ml-row"><label>Configuration ${mlSelectHtml('hf_config_sel', cfgs.map((c) => [c, c]), m.hf_config || cfgs[0])}</label></div>`;
    } else if (cfgs.length === 1 && !m.hf_config) {
      m.hf_config = cfgs[0];
    }
    const splits = info.splits || {};
    const cfgKey = (m.hf_config && splits[m.hf_config]) ? m.hf_config : (cfgs[0] || Object.keys(splits)[0]);
    const opts = (cfgKey && splits[cfgKey]) || [];
    if (opts.length) {
      h += `<div class="ml-row"><label>Split ${mlSelectHtml('hf_split_sel', opts.map((s) => [s, s]), m.hf_split || opts[0])}</label></div>`;
    } else {
      h += `<div class="ml-row"><label>Split ${mlTextInput('hf_split_manual', m.hf_split, 'train (blank = auto)', '160px')}</label></div>`;
    }
  } else {
    h += `<div class="ml-row"><label>Split ${mlTextInput('hf_split_manual', m.hf_split, 'train (blank = auto)', '160px')}</label></div>`;
  }
  h += `<div class="ml-row"><button class="cell-btn run" onclick="mlLoadHfDataset(${cell.id})">Load Dataset</button></div>`;
  return h;
}

function mlHfReadBar(cellId) {
  const el = document.getElementById(`cell-${cellId}`);
  const out = { q: '', task: '', language: '', sort: 'downloads' };
  if (!el) return out;
  el.querySelectorAll('[data-ml-hf]').forEach((input) => {
    out[input.getAttribute('data-ml-hf')] = input.value;
  });
  return out;
}

async function mlHfSearch(cellId, reset) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const ui = mlHfState(cellId);
  const bar = mlHfReadBar(cellId);
  ui.q = bar.q; ui.task = bar.task; ui.language = bar.language; ui.sort = bar.sort;
  if (reset) { ui.results = []; ui.next_cursor = null; }
  ui.searching = true; ui.error = '';
  mlRerenderCell(cellId);
  try {
    const qs = new URLSearchParams({ sort: ui.sort || 'downloads', limit: '20' });
    if (ui.q.trim()) qs.set('q', ui.q.trim());
    if (ui.task) qs.set('task', ui.task);
    if (ui.language.trim()) qs.set('language', ui.language.trim());
    const data = await mlApi(`/api/ml/datasets/search?${qs.toString()}`);
    ui.results = data.datasets || [];
    ui.next_cursor = data.next_cursor || null;
    ui.searched = true;
  } catch (e) {
    ui.error = e.message;
  }
  ui.searching = false;
  mlSaveAndRenderLite(cellId);
}

async function mlHfPopular(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const ui = mlHfState(cellId);
  try {
    const data = await mlApi('/api/ml/datasets/search?sort=downloads&limit=8');
    const still = mlFindCell(cellId);
    if (!still) return;
    const u2 = mlHfState(cellId);
    if (u2.searched) return; // user searched meanwhile; don't clobber
    u2.results = data.datasets || [];
    u2.next_cursor = null;
    u2.searched = true;
  } catch (e) {
    const still = mlFindCell(cellId);
    if (still) mlHfState(cellId).error = e.message;
  }
  const still = mlFindCell(cellId);
  if (still) {
    mlHfState(cellId).searching = false;
    mlSaveAndRenderLite(cellId);
  }
}

async function mlHfMore(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const ui = mlHfState(cellId);
  if (!ui.next_cursor || ui.searching) return;
  ui.searching = true; ui.error = '';
  mlRerenderCell(cellId);
  try {
    const qs = new URLSearchParams({ sort: ui.sort || 'downloads', limit: '20', cursor: ui.next_cursor });
    if (ui.q.trim()) qs.set('q', ui.q.trim());
    if (ui.task) qs.set('task', ui.task);
    if (ui.language.trim()) qs.set('language', ui.language.trim());
    const data = await mlApi(`/api/ml/datasets/search?${qs.toString()}`);
    const seen = new Set(ui.results.map((d) => d.id));
    (data.datasets || []).forEach((d) => { if (!seen.has(d.id)) ui.results.push(d); });
    ui.next_cursor = data.next_cursor || null;
  } catch (e) {
    ui.error = e.message;
  }
  ui.searching = false;
  mlSaveAndRenderLite(cellId);
}

async function mlHfSelect(cellId, datasetId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  cell.ml.dataset_id = datasetId;
  cell.ml.hf_title = '';
  cell.ml.hf_config = '';
  cell.ml.hf_split = '';
  const ui = mlHfState(cellId);
  ui.selected_info = null;
  ui.info_loaded_for = '';
  ui.error = '';
  mlSaveAndRenderLite(cellId);
  await mlHfEnsureInfo(cellId);
}

async function mlHfManual(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const f = mlReadForm(cellId);
  const val = String(f.dataset_id_manual || '').trim();
  if (!val) return;
  cell.ml.dataset_id = val;
  cell.ml.hf_title = '';
  cell.ml.hf_config = '';
  cell.ml.hf_split = '';
  const ui = mlHfState(cellId);
  ui.selected_info = null;
  ui.info_loaded_for = '';
  ui.error = '';
  mlSaveAndRenderLite(cellId);
  await mlHfEnsureInfo(cellId);
}

async function mlHfEnsureInfo(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell || !cell.ml.dataset_id) return;
  const ui = mlHfState(cellId);
  if (ui.info_loading) return;
  if (ui.selected_info && ui.info_loaded_for === cell.ml.dataset_id) return;
  ui.info_loading = true;
  ui.error = '';
  mlRerenderCell(cellId);
  try {
    const info = await mlApi(`/api/ml/datasets/info?dataset_id=${encodeURIComponent(cell.ml.dataset_id)}`);
    const still = mlFindCell(cellId);
    if (!still || still.ml.dataset_id !== cell.ml.dataset_id) return;
    const u2 = mlHfState(cellId);
    u2.selected_info = info;
    u2.info_loaded_for = cell.ml.dataset_id;
    if (info.title || info.name) still.ml.hf_title = info.title || info.name;
    const cfgs = info.configs || [];
    if (cfgs.length && !still.ml.hf_config) still.ml.hf_config = cfgs[0];
    const splitsByCfg = (info.splits && typeof info.splits === 'object') ? info.splits : {};
    const cfgKey = (still.ml.hf_config && splitsByCfg[still.ml.hf_config])
      ? still.ml.hf_config : (cfgs[0] || Object.keys(splitsByCfg)[0]);
    const splits = (cfgKey && splitsByCfg[cfgKey]) || [];
    if (splits.length && !still.ml.hf_split) still.ml.hf_split = splits[0];
  } catch (e) {
    const still = mlFindCell(cellId);
    if (still) mlHfState(cellId).error = e.message;
  }
  const still = mlFindCell(cellId);
  if (still) {
    mlHfState(cellId).info_loading = false;
    mlSaveAndRenderLite(cellId);
  }
}

function mlRerenderCell(cellId) {
  // Lightweight re-render of one cell body (no full notebook render, so
  // search input focus and scroll position survive).
  try {
    const cell = mlFindCell(cellId);
    if (!cell) return;
    const body = document.querySelector(`#cell-${cellId} .ml-cell-body`);
    if (!body || cell.ml.kind !== 'dataset') return;
    body.innerHTML = mlDatasetBody(cell);
  } catch (_) {}
}

function mlSaveAndRenderLite(cellId) {
  if (typeof updateNotebook === 'function') {
    try { updateNotebook(); } catch (_) {}
  }
  const cell = (typeof mlFindCell === 'function') ? mlFindCell(cellId) : null;
  if (cell && cell.ml && cell.ml.kind === 'dataset') mlRerenderCell(cellId);
  else if (typeof renderNotebookEditor === 'function') {
    try { renderNotebookEditor(); } catch (_) {}
  }
}

async function mlLoadHfDataset(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const ui = mlHfState(cellId);
  const el = document.getElementById(`cell-${cellId}`);
  const pick = (sel) => {
    const n = el && el.querySelector(`[data-ml-hf="${sel}"], [data-ml-field="${sel}"]`);
    return (n && n.value !== undefined ? String(n.value) : '').trim();
  };
  const cfgSel = pick('hf_config_sel');
  const splitSel = pick('hf_split_sel') || pick('hf_split_manual');
  const manualId = pick('dataset_id_manual');
  const dataset_id = (cell.ml.dataset_id || manualId).trim();
  if (!dataset_id) {
    mlSetStatus(cell, 'error', 'Select a dataset or enter its ID first.');
    return;
  }
  mlSetStatus(cell, 'working', '');
  try {
    const data = await mlApi('/api/ml/datasets/hf', {
      method: 'POST',
      body: { dataset_id, split: splitSel || null, config: cfgSel || null },
    });
    const info = ui.selected_info;
    Object.assign(cell.ml, {
      dataset_id, hf_config: cfgSel || cell.ml.hf_config || '',
      hf_split: splitSel || cell.ml.hf_split || '',
      hf_title: (info && (info.title || info.name)) || cell.ml.hf_title || '',
      workspace_id: data.workspace_id, profile: data.profile,
      target_column: data.profile.columns[0] || '',
      feature_columns: null,
      view: { drop_columns: [], filters: [], sample: {} },
    });
    mlSetStatus(cell, 'ready', '');
  } catch (e) {
    // Surface the root cause when the backend attached structured
    // diagnostics (e.g. Errno 122 disk quota): "msg — root cause: Type: m".
    let msg = e.message;
    const d = e.diagnostics;
    if (d && d.root_cause_type) {
      const cause = `${d.root_cause_type}: ${d.root_cause_message || ''}`.slice(0, 160);
      if (!msg.includes(cause)) msg = `${msg} — root cause: ${cause}`;
    }
    if (e.diagnostics) console.error('[ML-DIAG]', e.diagnostics);
    mlSetStatus(cell, 'error', msg);
  }
}

function mlSaveDatasetConfig(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const f = mlReadForm(cellId);
  const el = document.getElementById(`cell-${cellId}`);
  const feats = [];
  if (el) {
    el.querySelectorAll('[data-ml-feature]').forEach((box) => {
      if (box.checked && !box.disabled) feats.push(box.getAttribute('data-ml-feature'));
    });
  }
  const all = (cell.ml.profile.columns || []).filter((c) => c !== f.target_column);
  const explicit = feats.length && feats.length !== all.length ? feats : null;
  cell.ml.target_column = f.target_column || '';
  cell.ml.feature_columns = explicit;
  const drops = String(f.drop_columns || '').split(',').map((s) => s.trim()).filter(Boolean);
  cell.ml.view = cell.ml.view || { drop_columns: [], filters: [], sample: {} };
  cell.ml.view.drop_columns = drops;
  const n = parseInt(f.sample_n, 10);
  cell.ml.view.sample = Number.isFinite(n) && n > 0 ? { n, seed: 42 } : {};
  mlSaveAndRender();
}

async function mlRefreshProfile(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell || !cell.ml.workspace_id) return;
  mlSaveDatasetConfig(cellId);
  mlSetStatus(cell, 'working', '');
  try {
    const data = await mlApi(`/api/ml/datasets/${cell.ml.workspace_id}`);
    // Recompute the profile under the current view client-side is unsafe;
    // ask the server for a view-aware profile via split-preview style call:
    // (profile endpoint returns stored profile; refresh = re-upload view)
    cell.ml.profile = data.profile;
    mlSetStatus(cell, 'ready', '');
  } catch (e) {
    mlSetStatus(cell, 'error', e.message);
  }
}

function mlToggleExplore(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  cell.ml.exploreOpen = !cell.ml.exploreOpen;
  mlSaveAndRender();
}

// ── Data explorer (aggregates only — raw rows never leave the profile) ──
function mlExploreSection(title, hint, body, open) {
  return `<details class="ml-ex-sec${open ? ' is-open' : ''}"${open ? ' open' : ''}>` +
    `<summary><span class="ml-ex-title">${title}</span><span class="ml-ex-hint">${hint}</span></summary>` +
    `<div class="ml-ex-body">${body}</div></details>`;
}

function mlExploreHtml(cell) {
  const p = cell.ml.profile;
  const cols = p.columns || [];
  const previewRows = (p.preview || []).slice(0, 10);
  const previewTable = `<div class="ml-table-wrap"><table class="ml-table"><thead><tr>` +
    cols.map((c) => `<th>${mlEsc(c)}</th>`).join('') + `</tr></thead><tbody>` +
    (previewRows.length
      ? previewRows.map((r) => `<tr>${cols.map((c) => `<td>${mlEsc(r[c])}</td>`).join('')}</tr>`).join('')
      : `<tr><td colspan="${Math.max(1, cols.length)}"><em>No preview rows returned.</em></td></tr>`) +
    `</tbody></table></div>`;

  const columnTable = `<div class="ml-table-wrap"><table class="ml-table"><thead><tr>` +
    `<th>column</th><th>type</th><th>missing</th><th>unique</th><th>details</th></tr></thead><tbody>` +
    (p.column_metadata || []).map((m) => {
      const det = m.kind === 'numeric' && m.mean !== undefined
        ? `mean ${mlNum(m.mean)} · std ${mlNum(m.std)} · min ${mlNum(m.min)} · max ${mlNum(m.max)}`
        : ((m.top_values || []).slice(0, 3).map((t) => `${mlEsc(t.value)} (${t.count})`).join(', ') || '—');
      return `<tr><td>${mlEsc(m.name)}</td><td>${mlEsc(m.kind)}</td><td>${m.missing}</td><td>${m.unique}</td><td>${det}</td></tr>`;
    }).join('') + `</tbody></table></div>`;

  let h = `<div class="ml-explore" data-ml-cell="${cell.id}">
    <div class="ml-explore-head"><h4>Data explorer</h4><span class="ml-hint">Aggregates only · previews are limited</span></div>`;

  h += mlExploreSection('Preview', 'first 10 rows', previewTable, true);
  h += mlExploreSection('Columns', 'type, missing, unique', columnTable, true);

  const nums = Object.keys(p.numeric_summary || {});
  if (nums.length) {
    const first = nums[0];
    h += mlExploreSection('Distributions', 'numeric histograms',
      `<div class="ml-row"><label>Column ${mlSelect('hist_col_' + cell.id, nums, first)}</label>` +
      `<button class="cell-btn" onclick="mlDrawHistogram(${cell.id})">Draw</button></div>` +
      `<canvas id="ml-hist-${cell.id}" height="120"></canvas>`, false);

    h += mlExploreSection('Box plots', 'numeric ranges',
      `<div class="ml-boxplot">${mlBoxHtml(p)}</div>`, false);
  }

  if (p.scatter && p.scatter.points && p.scatter.points.length) {
    h += mlExploreSection('Scatter', `${mlEsc(p.scatter.x)} × ${mlEsc(p.scatter.y)}`,
      `<canvas id="ml-scatter-${cell.id}" height="140"></canvas>`, false);
  }

  if (p.correlation && p.correlation.columns.length > 1) {
    h += mlExploreSection('Correlations', 'numeric column pairs',
      `<div class="ml-table-wrap">${mlCorrHtml(p.correlation)}</div>`, false);
  }

  if (p.categorical_summary && Object.keys(p.categorical_summary).length) {
    const cats = Object.keys(p.categorical_summary).slice(0, 6);
    const body = cats.map((c) => {
      const s = p.categorical_summary[c];
      return `<div class="ml-cat-row"><strong>${mlEsc(c)}</strong> <em>(${(s.unique || 0)} unique)</em>: ` +
        (s.values || []).slice(0, 5).map((t) => `${mlEsc(String(t.value))} (${t.count})`).join(', ') + `</div>`;
    }).join('');
    h += mlExploreSection('Categorical summaries', 'top values', body, false);
  }

  if (p.target_distribution) {
    h += mlExploreSection('Target distribution', mlEsc(p.target_distribution.column),
      `<canvas id="ml-target-${cell.id}" height="110"></canvas>`, false);
  }

  h += `</div>`;
  setTimeout(() => mlRenderExploreCharts(cell), 0);
  return h;
}

// Redraw explorer charts when a section is opened (closed canvases have no size yet).
document.addEventListener('toggle', (e) => {
  const el = e.target;
  if (!el || !el.matches || !el.matches('details.ml-ex-sec')) return;
  if (!el.open) return;
  const root = el.closest('[data-ml-cell]');
  if (!root) return;
  const id = root.getAttribute('data-ml-cell');
  setTimeout(() => {
    const cell = mlFindCell(id);
    if (cell) mlRenderExploreCharts(cell);
  }, 0);
}, true);

function mlNum(v) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return '—';
  const n = Number(v);
  return Math.abs(n) >= 1000 ? n.toFixed(1) : (Math.abs(n) >= 1 ? n.toFixed(3) : n.toFixed(5));
}

function mlBoxHtml(p) {
  const cols = Object.keys(p.boxplot || {}).slice(0, 12);
  return cols.map((c) => {
    const b = p.boxplot[c];
    const span = (b.max - b.min) || 1;
    const pct = (v) => Math.max(0, Math.min(100, ((v - b.min) / span) * 100));
    return `<div class="ml-boxrow"><span class="ml-boxlabel">${mlEsc(c)}</span>` +
      `<span class="ml-boxtrack"><span class="ml-boxwhisk" style="left:${pct(b.min)}%;width:${pct(b.max) - pct(b.min)}%"></span>` +
      `<span class="ml-boxbox" style="left:${pct(b.q1)}%;width:${Math.max(1, pct(b.q3) - pct(b.q1))}%"></span>` +
      `<span class="ml-boxmed" style="left:${pct(b.median)}%"></span></span>` +
      `<span class="ml-boxnums">${mlNum(b.min)} / ${mlNum(b.median)} / ${mlNum(b.max)}</span></div>`;
  }).join('') || '<em>No numeric columns.</em>';
}

function mlCorrHtml(corr) {
  const cols = corr.columns;
  let h = `<table class="ml-table ml-corr"><thead><tr><th></th>` +
    cols.map((c) => `<th>${mlEsc(String(c).slice(0, 12))}</th>`).join('') + `</tr></thead><tbody>`;
  corr.matrix.forEach((row, i) => {
    h += `<tr><th>${mlEsc(String(cols[i]).slice(0, 12))}</th>` + row.map((v) => {
      if (v === null) return `<td>—</td>`;
      const a = Math.min(0.38, Math.abs(v) * 0.38);
      const bg = v >= 0 ? `rgba(0,95,184,${a})` : `rgba(198,40,40,${a})`;
      return `<td style="background:${bg}">${v.toFixed(2)}</td>`;
    }).join('') + `</tr>`;
  });
  return h + `</tbody></table>`;
}

function mlChart(canvasId, cfg) {
  const el = document.getElementById(canvasId);
  if (!el) return;
  if (typeof Chart === 'undefined') {
    el.outerHTML = `<div class="ml-hint">Charts need Chart.js.</div>`;
    return;
  }
  try {
    if (el._mlChart) el._mlChart.destroy();
    el._mlChart = new Chart(el, cfg);
  } catch (e) {
    el.outerHTML = `<div class="ml-hint">Chart error: ${mlEsc(e.message)}</div>`;
  }
}

function mlRenderExploreCharts(cell) {
  try {
    const p = cell.ml.profile;
    if (!p) return;
    if (p.target_distribution) {
      const t = p.target_distribution.values || [];
      mlChart(`ml-target-${cell.id}`, {
        type: 'bar',
        data: { labels: t.map((v) => String(v.value)), datasets: [{ data: t.map((v) => v.count), backgroundColor: '#005FB8' }] },
        options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } },
      });
    }
    if (p.scatter && p.scatter.points) {
      mlChart(`ml-scatter-${cell.id}`, {
        type: 'scatter',
        data: { datasets: [{ data: p.scatter.points.map((pt) => ({ x: pt[0], y: pt[1] })), backgroundColor: '#6E8F3A' }] },
        options: { plugins: { legend: { display: false } } },
      });
    }
    mlDrawHistogram(cell.id, true);
  } catch (_) {}
}

function mlDrawHistogram(cellId, silent) {
  const cell = mlFindCell(cellId);
  if (!cell || !cell.ml.profile) return;
  const p = cell.ml.profile;
  const sel = document.querySelector(`#cell-${cellId} [data-ml-field="hist_col_${cellId}"]`);
  const col = (sel && sel.value) || Object.keys(p.numeric_summary || {})[0];
  const s = col && p.numeric_summary[col];
  if (!s) { if (!silent) alert('No numeric column available.'); return; }
  const labels = s.histogram.bins.slice(0, -1).map((b, i) =>
    `${mlNum(b)}–${mlNum(s.histogram.bins[i + 1])}`);
  mlChart(`ml-hist-${cellId}`, {
    type: 'bar',
    data: { labels, datasets: [{ data: s.histogram.counts, backgroundColor: '#005FB8' }] },
    options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } },
  });
}

// ── Split cell ──
function mlDatasetOptions(selectedId) {
  const cells = mlDatasetCells();
  const opts = [['', '(choose dataset cell)']].concat(cells.map((c) => {
    const prof = (c.ml.profile && `${c.ml.profile.row_count} rows`) || 'not loaded';
    return [String(c.id), `Cell ${c.id} — ${prof}`];
  }));
  return mlSelect('dataset_cell_id', opts, selectedId || '');
}

function mlOnSplitStrategyChange(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const el = document.getElementById(`cell-${cellId}`);
  const strategyEl = el && el.querySelector('[data-ml-field="strategy"]');
  const strategy = strategyEl ? strategyEl.value : cell.ml.strategy;
  const train = el && el.querySelector('[data-ml-field="train_frac"]');
  const val = el && el.querySelector('[data-ml-field="val_frac"]');
  const test = el && el.querySelector('[data-ml-field="test_frac"]');
  if (strategy === 'train_test') {
    if (train) train.value = '80';
    if (test) test.value = '20';
    if (val) val.value = '0';
  } else if (strategy === 'train_val_test' || strategy === 'time' || strategy === 'official') {
    const t = Number(train && train.value) || 0;
    const v = Number(val && val.value) || 0;
    const te = Number(test && test.value) || 0;
    if (v === 0 || Math.abs(t + v + te - 100) > 0.001) {
      if (train) train.value = '70';
      if (val) val.value = '15';
      if (test) test.value = '15';
    }
  }
  mlSaveSplitConfig(cellId);
}

function mlSplitBody(cell) {
  const m = cell.ml;
  const ds = m.dataset_cell_id ? mlFindCell(m.dataset_cell_id) : null;
  const isTVT = m.strategy === 'train_val_test';
  const prop = (label, id, val) =>
    `<div class="ml-prop"><span>${label}</span><input class="ml-input" data-ml-field="${id}" value="${mlEsc(val === undefined || val === null ? '' : val)}" style="width:70px"><span>%</span></div>`;

  let previewHtml = '';
  if (m.preview) {
    const c = m.preview.counts || {};
    previewHtml = `<div class="ml-preview"><div class="ml-preview-head"><strong>Split preview</strong><span>${mlEsc(m.preview.notes && m.preview.notes.length ? m.preview.notes.join('; ') : 'row counts by split')}</span></div>` +
      `<div class="ml-summary">train <strong>${c.train || 0}</strong> · ` +
      (c.validation !== undefined ? `validation <strong>${c.validation}</strong> · ` : '') +
      `test <strong>${c.test || 0}</strong></div>`;
    if (m.preview.classes && Object.keys(m.preview.classes).length) {
      const parts = Object.keys(m.preview.classes);
      const labels = [...new Set(parts.flatMap((p2) => (m.preview.classes[p2] || []).map((r) => r.value)))];
      previewHtml += `<div class="ml-table-wrap"><table class="ml-table"><thead><tr><th>class</th>` +
        parts.map((p2) => `<th>${mlEsc(p2)}</th>`).join('') + `</tr></thead><tbody>` +
        labels.map((lab) => `<tr><td>${mlEsc(lab)}</td>` + parts.map((p2) => {
          const row = (m.preview.classes[p2] || []).find((r) => r.value === lab);
          return `<td>${row ? row.count : 0}</td>`;
        }).join('') + `</tr>`).join('') + `</tbody></table></div>`;
    }
    previewHtml += `</div>`;
  }

  let h = `<div class="ml-section">
    <div class="ml-section-label">Split data<span class="ml-help-tooltip" data-tooltip="Create train, validation and test subsets. Train fits the model, validation tunes settings, and test gives a final score. Cells are independent — you can change the strategy or split any time.">?</span></div>
    <div class="ml-row"><label>Dataset ${mlDatasetOptions(m.dataset_cell_id)}</label><label>Strategy <select class="ml-input" data-ml-field="strategy" onchange="mlOnSplitStrategyChange(${cell.id})">${[['train_val_test', 'train / validation / test'], ['train_test', 'train / test'], ['official', 'official splits'], ['time', 'time-based']].map((o) => `<option value="${o[0]}"${String(o[0]) === String(m.strategy) ? ' selected' : ''}>${mlEsc(o[1])}</option>`).join('')}</select></label></div>
    <div class="ml-split-proportions">
      ${prop('Train', 'train_frac', m.train_frac)}
      <div class="ml-prop${isTVT ? '' : ' is-inactive'}"${isTVT ? '' : ' hidden'}>${prop('Validation', 'val_frac', m.val_frac)}</div>
      ${prop('Test', 'test_frac', m.test_frac)}
    </div>
    <div class="ml-hint"><strong>Train</strong> fits the model. <strong>Validation</strong> tunes settings. <strong>Test</strong> gives the final score and is never used for tuning.${isTVT ? '' : ' Validation applies to train/validation/test splits.'}</div>
    <div class="ml-row"><button class="cell-btn" onclick="mlSaveSplitConfig(${cell.id})">Save</button><button class="cell-btn run" onclick="mlPreviewSplit(${cell.id})">Preview split</button></div>
    ${!ds ? `<div class="ml-next"><i data-lucide="git-branch"></i><div><strong>Choose a Dataset Cell</strong><span>A split needs a loaded dataset. Select one above, then save and preview row counts and class balance.</span></div></div>` : (!ds.ml.workspace_id ? `<div class="ml-warn"><i data-lucide="triangle-alert"></i><span>This dataset cell has no profile yet — load it before previewing a split.</span></div>` : '')}
    ${previewHtml || `<div class="ml-hint">Save, then Preview split to see row counts and class balance. The test split is never used for tuning.</div>`}
  </div>
  <details class="ml-advanced">
    <summary>Advanced: columns, shuffling &amp; seed</summary>
    <div class="ml-advanced-panel">
      <div class="ml-row">
        <label>Group column ${mlTextInput('group_column', m.group_column, '(optional)', '140px')}</label>
        <label>Time column ${mlTextInput('time_column', m.time_column, 'e.g. date', '160px')}</label>
        <label>Split column ${mlTextInput('split_column', m.split_column, 'e.g. split', '160px')}</label>
      </div>
      <div class="ml-row">
        ${mlCheckbox('shuffle', m.shuffle, 'Shuffle rows')}
        ${mlCheckbox('stratify', m.stratify, 'Stratify (classification)')}
        <label>Seed ${mlTextInput('seed', m.seed, '', '90px')}</label>
      </div>
      <div class="ml-hint">Split column is used by official splits; time column by time-based splits. Group/time columns keep related rows together. Shuffle and stratification control row order and class balance; the seed makes splits reproducible.</div>
    </div>
  </details>`;
  return h;
}

function mlSaveSplitConfig(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const f = mlReadForm(cellId);
  Object.assign(cell.ml, {
    dataset_cell_id: String(f.dataset_cell_id || ''),
    strategy: f.strategy || 'train_val_test',
    train_frac: Number(f.train_frac) || 0,
    val_frac: Number(f.val_frac) || 0,
    test_frac: Number(f.test_frac) || 0,
    seed: f.seed === '' ? 42 : Number(f.seed),
    shuffle: !!f.shuffle,
    stratify: !!f.stratify,
    group_column: String(f.group_column || ''),
    time_column: String(f.time_column || ''),
    split_column: String(f.split_column || ''),
  });
  mlSaveAndRender();
}

function mlSplitPayload(cell) {
  const m = cell.ml;
  const pct = (v, d) => (v === '' || v == null ? d : Number(v) / 100);
  return {
    strategy: m.strategy,
    train_frac: pct(m.train_frac, 0.7),
    val_frac: m.strategy === 'train_val_test' || m.strategy === 'time' ? pct(m.val_frac, 0.15) : 0,
    test_frac: pct(m.test_frac, m.strategy === 'train_test' ? 0.2 : 0.15),
    seed: m.seed === '' || m.seed == null ? 42 : Number(m.seed),
    shuffle: !!m.shuffle,
    stratify: !!m.stratify,
    group_column: m.group_column || null,
    time_column: m.time_column || null,
    split_column: m.split_column || null,
    split_values: m.split_values,
  };
}

async function mlPreviewSplit(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  mlSaveSplitConfig(cellId);
  const ds = mlFindCell(cell.ml.dataset_cell_id);
  if (!ds || !ds.ml.workspace_id) { mlSetStatus(cell, 'error', 'Choose a loaded Dataset Cell first.'); return; }
  mlSetStatus(cell, 'working', '');
  try {
    const prev = await mlApi('/api/ml/split/preview', {
      method: 'POST',
      body: { workspace_id: ds.ml.workspace_id, split: mlSplitPayload(cell),
        dataset_view: ds.ml.view || {}, target_column: ds.ml.target_column || null,
        task: mlGuessTask(ds) },
    });
    cell.ml.preview = prev;
    mlSetStatus(cell, 'ready', '');
  } catch (e) {
    mlSetStatus(cell, 'error', e.message);
  }
}

function mlGuessTask(dsCell) {
  if (!dsCell || !dsCell.ml.profile || !dsCell.ml.target_column) return 'classification';
  const t = dsCell.ml.target_column;
  const meta = (dsCell.ml.profile.column_metadata || []).find((m) => m.name === t);
  if (!meta) return 'classification';
  if (meta.kind === 'numeric' && (meta.unique || 0) > 20) return 'regression';
  return 'classification';
}

// ── Preprocess cell ──
function mlPreprocessBody(cell) {
  const m = cell.ml;
  const ds = mlFindCell(m.dataset_cell_id);
  const prof = ds && ds.ml.profile;
  const nums = prof ? prof.numeric_columns || [] : [];
  const cats = prof ? prof.categorical_columns || [] : [];
  const colChecks = (cols, field, selected) =>
    cols.length ? cols.map((c) => `<label class="ml-check"><input type="checkbox" data-ml-coll="${field}" value="${mlEsc(c)}"${(!selected.length || selected.includes(c)) ? ' checked' : ''}> ${mlEsc(c)}</label>`).join('')
      : '<em class="ml-hint">none</em>';
  let h = `<div class="ml-section">
    <div class="ml-section-label">Preprocess data<span class="ml-help-tooltip" data-tooltip="Impute missing values, scale numeric columns, encode categorical columns and choose which features to keep. Scalers and encoders are fit on training data only, never the test set.">?</span></div>
    <div class="ml-row"><label>Dataset ${mlDatasetOptions(m.dataset_cell_id)}</label><button class="cell-btn" onclick="mlSavePreprocessConfig(${cell.id})">Save</button></div>`;
  if (!prof) {
    h += `<div class="ml-next"><i data-lucide="brush"></i><div><strong>Choose a loaded Dataset Cell</strong><span>Pick the dataset whose columns you want to impute, scale, encode or select.</span></div></div>`;
    return h + `</div>`;
  }
  h += `<div class="ml-col-groups">
    <div class="ml-col-group">
      <div class="ml-col-group-head"><strong>Numeric</strong><span class="ml-hint">${nums.length} columns</span></div>
      <div class="ml-row">
        <label>Impute ${mlSelect('num_impute', [['median', 'median'], ['mean', 'mean'], ['most_frequent', 'most frequent'], ['constant', 'constant 0']], m.numeric.impute)}</label>
        <label>Scaler ${mlSelect('num_scaler', [['standard', 'StandardScaler'], ['minmax', 'MinMaxScaler'], ['none', 'none']], m.numeric.scaler)}</label>
      </div>
      <div class="ml-cols">${colChecks(nums, 'num', m.numeric_columns)}</div>
      <div class="ml-sub">Log transform: ${nums.length ? nums.map((c) => `<label class="ml-check"><input type="checkbox" data-ml-coll="log" value="${mlEsc(c)}"${(m.numeric.log_columns || []).includes(c) ? ' checked' : ''}> log(${mlEsc(c)})</label>`).join('') : '<em class="ml-hint">none</em>'}</div>
      <div class="ml-field-hint">Impute fills missing values (median/mean/most frequent/constant). Scaler rescales numeric columns; log transform reduces skew for positive values. Feature selection is the checkbox list — uncheck columns to drop them.</div>
    </div>
    <div class="ml-col-group">
      <div class="ml-col-group-head"><strong>Categorical</strong><span class="ml-hint">${cats.length} columns</span></div>
      <div class="ml-row">
        <label>Impute ${mlSelect('cat_impute', [['most_frequent', 'most frequent'], ['constant', '"missing"']], m.categorical.impute)}</label>
        <label>Encoder ${mlSelect('cat_encoder', [['onehot', 'OneHotEncoder'], ['ordinal', 'OrdinalEncoder']], m.categorical.encoder)}</label>
      </div>
      <div class="ml-cols">${colChecks(cats, 'cat', m.categorical_columns)}</div>
      <div class="ml-field-hint">Most frequent fills missing categories; constant uses the literal "missing". OneHot creates a column per category; Ordinal assigns ordered integers. Feature selection is the checkbox list.</div>
    </div>
  </div>
  <div class="ml-summary">${mlEsc(mlPipelineSummary(cell))}</div>
  <div class="ml-hint">Scalers and encoders fit on training data only — never on the test set.</div>`;
  return h + `</div>`;
}

function mlReadColl(cellId, field) {
  const el = document.getElementById(`cell-${cellId}`);
  const out = [];
  if (el) el.querySelectorAll(`[data-ml-coll="${field}"]`).forEach((box) => {
    if (box.checked) out.push(box.value);
  });
  return out;
}

function mlSavePreprocessConfig(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const f = mlReadForm(cellId);
  cell.ml.dataset_cell_id = String(f.dataset_cell_id || '');
  cell.ml.numeric_columns = mlReadColl(cellId, 'num');
  cell.ml.categorical_columns = mlReadColl(cellId, 'cat');
  cell.ml.numeric = {
    impute: f.num_impute || 'median', impute_value: 0,
    scaler: f.num_scaler || 'standard',
    log_columns: mlReadColl(cellId, 'log'),
  };
  cell.ml.categorical = {
    impute: f.cat_impute || 'most_frequent', impute_value: 'missing',
    encoder: f.cat_encoder || 'onehot',
  };
  mlSaveAndRender();
}

function mlPipelineSummary(cell) {
  const m = cell.ml;
  const parts = [];
  if ((m.numeric_columns || []).length) {
    parts.push(`numeric [${m.numeric_columns.join(', ')}]: impute=${m.numeric.impute}, scaler=${m.numeric.scaler}` +
      ((m.numeric.log_columns || []).length ? `, log(${(m.numeric.log_columns || []).join(', ')})` : ''));
  }
  if ((m.categorical_columns || []).length) {
    parts.push(`categorical [${m.categorical_columns.join(', ')}]: impute=${m.categorical.impute}, encoder=${m.categorical.encoder}`);
  }
  return parts.length ? parts.join('; ') : 'passthrough (all columns, no transformations)';
}

function mlPreprocessPayload(cell) {
  const m = cell.ml;
  return {
    numeric_columns: m.numeric_columns || [], categorical_columns: m.categorical_columns || [],
    numeric: m.numeric, categorical: m.categorical,
  };
}

// ── Predictor cell ──
function mlPredictorBody(cell) {
  const m = cell.ml;
  const ds = mlFindCell(m.dataset_cell_id);
  const task = m.task === 'auto' ? mlGuessTask(ds) : m.task;
  const fams = task === 'regression' ? ML_REGRESSION_MODELS : ML_CLASSIFICATION_MODELS;
  if (m.model_family && !fams.includes(m.model_family)) m.model_family = '';
  const family = m.model_family || fams[0];
  const schema = ML_PARAM_SCHEMAS[family] || [];
  const splitCell = m.split_cell_id ? mlFindCell(m.split_cell_id) : null;
  const preCell = m.preprocess_cell_id ? mlFindCell(m.preprocess_cell_id) : null;
  const datasetReady = !!(ds && ds.ml.workspace_id && ds.ml.target_column);
  const missing = [];
  if (!ds) missing.push('Select a Dataset Cell.');
  else if (!ds.ml.workspace_id) missing.push('Load the dataset in the Dataset Cell.');
  if (ds && ds.ml.workspace_id && !ds.ml.target_column) missing.push('Choose a target column in the Dataset Cell.');
  const checklist = `<div class="ml-checklist" aria-label="Training readiness">
    <span class="ml-check-item${datasetReady ? ' is-ready' : ''}"><i data-lucide="database"></i>Dataset${ds ? ` — ${mlEsc(ds.ml.profile ? `${ds.ml.profile.row_count} rows` : 'not loaded')}` : ''}</span>
    <span class="ml-check-item"><i data-lucide="git-branch"></i>Split — ${mlEsc(splitCell ? splitCell.ml.strategy || 'custom' : 'default 70/15/15')}</span>
    <span class="ml-check-item"><i data-lucide="brush"></i>Preprocess — ${mlEsc(preCell ? 'custom pipeline' : 'default pipeline')}</span>
    <span class="ml-check-item is-ready"><i data-lucide="git-fork"></i>Model — ${mlEsc(task)} / ${mlEsc(family)}</span>
  </div>`;
  const guidance = missing.length
    ? `<div class="ml-warn"><i data-lucide="triangle-alert"></i><div><strong>Almost ready</strong><span>${mlEsc(missing.join(' '))} Fix the highlighted dependency, then Save and Train.</span></div></div>`
    : (m.experiment_id
      ? `<div class="ml-next"><i data-lucide="check"></i><div><strong>Experiment ready</strong><span>The latest run finished. Use Evaluate to report its metrics, or open it in Experiments.</span></div></div>`
      : `<div class="ml-next"><i data-lucide="check"></i><div><strong>Ready to train</strong><span>Dataset, split and preprocessing are wired. Save, then Train to fit the model.</span></div></div>`);
  let h = `<div class="ml-section">
    <div class="ml-section-label">Model<span class="ml-help-tooltip" data-tooltip="Choose the dataset, split and preprocessing for this model, the task and the algorithm. Advanced sections hold hyperparameters, cross-validation and hyperparameter search. Train fits the model; evaluate measures it on held-out data.">?</span></div>
    <div class="ml-row">
      <label>Dataset ${mlDatasetOptions(m.dataset_cell_id)}</label>
      <label>Split ${mlSelect('split_cell_id', [['', '(default 70/15/15)']].concat(mlSplitCells()), m.split_cell_id)}</label>
      <label>Preprocess ${mlSelect('preprocess_cell_id', [['', '(default pipeline)']].concat(mlPreprocessCells()), m.preprocess_cell_id)}</label>
    </div>
    <div class="ml-row">
      <label>Task ${mlSelect('task', [['auto', `auto (${task})`], ['classification', 'classification'], ['regression', 'regression']], m.task)}</label>
      <label>Model ${mlSelect('model_family', fams.map((f) => [f, f]), family)}</label>
      <label>Seed ${mlTextInput('seed', m.seed, '', '90px')}</label>
      <button class="cell-btn" onclick="mlSavePredictorConfig(${cell.id})">Save</button>
    </div>
    <div class="ml-model-help">${mlEsc(ML_MODEL_HELP[family] || '')} <span class="ml-hint">${mlEsc(task)} task</span></div>
    <div class="ml-deps"><span>Split: ${mlEsc(splitCell ? splitCell.ml.strategy || 'custom' : 'default 70/15/15')}</span><span>Preprocess: ${mlEsc(preCell ? 'custom pipeline' : 'default pipeline')}</span></div>
    ${checklist}
    ${guidance}
    <div class="ml-mode-legend" aria-label="Training modes">
      <span><strong>Train</strong> fit once</span>
      <span><strong>CV</strong> score across folds</span>
      <span><strong>Search</strong> try combinations</span>
    </div>
    <details class="ml-advanced">
      <summary>Advanced: model parameters</summary>
      <div class="ml-advanced-panel">
        <div class="ml-params">${(schema.length ? schema.map((p) => {
          const cur = (m.model_params || {})[p.name] !== undefined ? (m.model_params || {})[p.name] : p.def;
          if (p.type === 'choice') return `<label>${mlEsc(p.label)} ${mlSelect('param_' + p.name, p.options.map((o) => [o === null ? '' : String(o), o === null ? '(none)' : String(o)]), cur === null ? '' : String(cur))}</label>`;
          return `<label>${mlEsc(p.label)} ${mlTextInput('param_' + p.name, cur, '', '110px')}</label>`;
        }).join('') : '<em class="ml-hint">No hyperparameters.</em>')}</div>
        <div class="ml-field-hint">These are scikit-learn constructor arguments. Defaults are shown; change only when you have a reason.</div>
      </div>
    </details>
    <details class="ml-advanced">
      <summary>Advanced: cross-validation</summary>
      <div class="ml-advanced-panel">
        <div class="ml-row">
          <label>Method ${mlSelect('cv_method', [['auto', 'auto'], ['none', 'off'], ['kfold', 'K-Fold'], ['stratified', 'Stratified K-Fold'], ['group', 'GroupKFold'], ['time', 'TimeSeriesSplit']], (m.cv || {}).method || 'auto')}</label>
          <label>Folds ${mlTextInput('cv_folds', (m.cv || {}).folds == null ? 5 : m.cv.folds, '', '70px')}</label>
          <label>Scoring ${mlSelect('cv_scoring', [['', '(default)']].concat((ML_SCORING[task] || []).map((s) => [s, s])), (m.cv || {}).scoring || '')}</label>
        </div>
        <div class="ml-field-hint">Cross-validation scores the model across folds of the training data to estimate generalization. Off uses a single train/test split. It informs settings; the final test score stays held out.</div>
      </div>
    </details>
    <details class="ml-advanced">
      <summary>Advanced: hyperparameter search</summary>
      <div class="ml-advanced-panel">
        <div class="ml-row">
          <label>Method ${mlSelect('search_method', [['none', 'off'], ['grid', 'Grid Search'], ['random', 'Randomized Search']], (m.search || {}).method || 'none')}</label>
          <label>Trials ${mlTextInput('search_trials', (m.search || {}).trials == null ? 10 : m.search.trials, '', '70px')}</label>
          <label>Seed ${mlTextInput('search_seed', (m.search || {}).seed == null ? 42 : m.search.seed, '', '90px')}</label>
        </div>
        <div class="ml-hint">Grids, one per line — <code>name: v1, v2</code> or <code>name: low-high:steps</code> (add <code>:int</code> for integers).</div>
        <textarea class="ml-textarea" data-ml-field="search_params_text" rows="3" placeholder="n_estimators: 50, 100, 200&#10;max_depth: 3-8:6:int">${mlEsc((m.search || {}).params_text || '')}</textarea>
        <div class="ml-field-hint">Ordinary training fits once with the parameters above. Cross-validation scores across folds. Search tries many combinations, keeps the best, then refits. Off is ordinary training with the current parameters.</div>
      </div>
    </details>
    ${m.experiment_id ? `<div class="ml-summary">Experiment <strong>${mlEsc(m.experiment_id)}</strong> · status <strong>${mlEsc(m.status)}</strong>` +
      (m.last_metrics ? ` · ${mlEsc(mlMetricLine(task, m.last_metrics))}` : '') +
      ` <button class="cell-btn" onclick="mlOpenExperiment('${mlEsc(m.experiment_id)}')">Open</button></div>`
      : `<div class="ml-hint">Save, then Train. CPU-only sklearn — no GPU needed.</div>`}
  </div>`;
  return h;
}

function mlSplitCells() {
  const nb = mlActiveNotebook();
  if (!nb) return [];
  return (nb.cells || []).filter((c) => c.ml && c.ml.kind === 'split').map((c) => [String(c.id), `Cell ${c.id} (${c.ml.strategy || 'split'})`]);
}

function mlPreprocessCells() {
  const nb = mlActiveNotebook();
  if (!nb) return [];
  return (nb.cells || []).filter((c) => c.ml && c.ml.kind === 'preprocess').map((c) => [String(c.id), `Cell ${c.id} (preprocess)`]);
}

function mlMetricLine(task, metrics) {
  if (!metrics) return 'no metrics';
  const part = mlPrimaryPart(metrics);
  if (!part) return 'no metrics';
  const m = metrics[part];
  const suffix = part === 'test' ? '' : ' (test unavailable)';
  if (task === 'classification') {
    const acc = m.accuracy != null ? Number(m.accuracy).toFixed(3) : 'n/a';
    const f1 = m.f1_macro != null ? Number(m.f1_macro).toFixed(3) : 'n/a';
    return `${mlSplitLabel(part)} acc ${acc} · f1 ${f1}${suffix}`;
  }
  const r2 = m.r2 != null ? Number(m.r2).toFixed(3) : 'n/a';
  return `${mlSplitLabel(part)} R² ${r2}${suffix}`;
}

function mlParseSearchText(text) {
  const params = {};
  String(text || '').split('\n').forEach((line) => {
    const t = line.trim();
    if (!t || t.startsWith('#')) return;
    const i = t.indexOf(':');
    if (i === -1) throw new Error(`Bad search line (need "name: values"): ${t}`);
    const name = t.slice(0, i).trim();
    const rest = t.slice(i + 1).trim();
    if (/^(-?[\d.]+)-(-?[\d.]+):(\d+)(:int)?$/.test(rest)) {
      const mm = rest.match(/^(-?[\d.]+)-(-?[\d.]+):(\d+)(:int)?$/);
      const lo = parseFloat(mm[1]); const hi = parseFloat(mm[2]);
      const steps = Math.max(2, parseInt(mm[3], 10));
      const vals = [];
      for (let k = 0; k < steps; k++) vals.push(lo + ((hi - lo) * k) / (steps - 1));
      params[name] = mm[4] ? [...new Set(vals.map((v) => Math.round(v)))] : vals;
    } else {
      params[name] = rest.split(',').map((s) => {
        const v = s.trim();
        if (/^-?\d+$/.test(v)) return parseInt(v, 10);
        if (/^-?\d*\.\d+$/.test(v)) return parseFloat(v);
        if (v.toLowerCase() === 'none' || v.toLowerCase() === 'null') return null;
        return v;
      });
    }
  });
  return params;
}

function mlCoerceParams(family, raw) {
  const schema = ML_PARAM_SCHEMAS[family] || [];
  const out = {};
  schema.forEach((p) => {
    const key = 'param_' + p.name;
    if (raw[key] === undefined || raw[key] === '') return;
    if (p.type === 'int') {
      const n = parseInt(raw[key], 10);
      if (!Number.isFinite(n)) throw new Error(`Parameter ${p.name} must be an integer.`);
      out[p.name] = n;
    } else if (p.type === 'float') {
      const n = parseFloat(raw[key]);
      if (!Number.isFinite(n)) throw new Error(`Parameter ${p.name} must be a number.`);
      out[p.name] = n;
    } else if (p.type === 'choice') {
      out[p.name] = raw[key] === '' ? null : raw[key];
    }
  });
  return out;
}

function mlSavePredictorConfig(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return null;
  const f = mlReadForm(cellId);
  const ds = mlFindCell(f.dataset_cell_id);
  const task = f.task === 'auto' ? mlGuessTask(ds) : f.task;
  const fams = task === 'regression' ? ML_REGRESSION_MODELS : ML_CLASSIFICATION_MODELS;
  const family = fams.includes(f.model_family) ? f.model_family : fams[0];
  cell.ml.dataset_cell_id = String(f.dataset_cell_id || '');
  cell.ml.split_cell_id = String(f.split_cell_id || '');
  cell.ml.preprocess_cell_id = String(f.preprocess_cell_id || '');
  cell.ml.task = f.task || 'auto';
  cell.ml.model_family = family;
  cell.ml.model_params = mlCoerceParams(family, f);
  cell.ml.seed = f.seed === '' ? 42 : Number(f.seed);
  cell.ml.cv = {
    method: f.cv_method || 'auto',
    folds: f.cv_folds === '' ? 5 : Number(f.cv_folds),
    scoring: f.cv_scoring || null,
  };
  cell.ml.search = {
    method: f.search_method || 'none',
    params_text: f.search_params_text || '',
    trials: f.search_trials === '' ? 10 : Number(f.search_trials),
    seed: f.search_seed === '' ? 42 : Number(f.search_seed),
    cv_folds: 3,
    scoring: null,
  };
  mlSaveAndRender();
  return cell;
}

function mlBuildExperimentConfig(cell) {
  const ds = mlFindCell(cell.ml.dataset_cell_id);
  if (!ds || !ds.ml.workspace_id) throw new Error('Choose a loaded Dataset Cell first.');
  if (!ds.ml.target_column) throw new Error('Choose a target column in the Dataset Cell.');
  const splitCell = cell.ml.split_cell_id ? mlFindCell(cell.ml.split_cell_id) : null;
  const preCell = cell.ml.preprocess_cell_id ? mlFindCell(cell.ml.preprocess_cell_id) : null;
  const task = cell.ml.task === 'auto' ? mlGuessTask(ds) : cell.ml.task;
  const feats = ds.ml.feature_columns && ds.ml.feature_columns.length
    ? ds.ml.feature_columns.filter((c) => c !== ds.ml.target_column) : null;
  let search = null;
  if ((cell.ml.search || {}).method && cell.ml.search.method !== 'none') {
    search = {
      method: cell.ml.search.method,
      params: mlParseSearchText(cell.ml.search.params_text),
      trials: cell.ml.search.trials, seed: cell.ml.search.seed,
      cv_folds: cell.ml.search.cv_folds || 3, scoring: cell.ml.search.scoring || null,
    };
  }
  return {
    workspace_id: ds.ml.workspace_id,
    task,
    target_column: ds.ml.target_column,
    feature_columns: feats,
    dataset_view: ds.ml.view || {},
    split: splitCell ? mlSplitPayload(splitCell) : {
      strategy: 'train_val_test', train_frac: 0.7, val_frac: 0.15, test_frac: 0.15,
      seed: cell.ml.seed || 42, shuffle: true, stratify: task === 'classification',
      group_column: null },
    preprocessing: preCell ? mlPreprocessPayload(preCell) : {},
    model: { family: cell.ml.model_family, params: cell.ml.model_params || {} },
    seed: cell.ml.seed || 42,
    cv: (!cell.ml.cv || cell.ml.cv.method === 'none') ? null : {
      method: cell.ml.cv.method, folds: cell.ml.cv.folds || 5,
      scoring: cell.ml.cv.scoring || null, seed: cell.ml.seed || 42 },
    search,
    name: `Predictor cell ${cell.id}`,
  };
}

async function mlTrainPredictor(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  if (cell.ml.status === 'working') return;
  try {
    mlSavePredictorConfig(cellId);
    const config = mlBuildExperimentConfig(cell);
    mlSetStatus(cell, 'working', '');
    const data = await mlApi('/api/ml/experiments', { method: 'POST', body: config });
    cell.ml.experiment_id = data.experiment_id;
    mlSaveAndRender();
    await mlPollExperiment(cellId, data.experiment_id);
  } catch (e) {
    mlSetStatus(cell, 'error', e.message);
  }
}

async function mlPollExperiment(cellId, expId, tries) {
  tries = tries === undefined ? 180 : tries;
  const cell = mlFindCell(cellId);
  for (let i = 0; i < tries; i++) {
    await new Promise((r) => setTimeout(r, 2000));
    const cur = mlFindCell(cellId);
    if (!cur) return;
    let rec;
    try {
      rec = await mlApi(`/api/ml/experiments/${expId}`);
    } catch (e) {
      if (i === tries - 1 && cur) mlSetStatus(cur, 'error', e.message);
      return;
    }
    if (rec.status === 'finished') {
      cur.ml.status = 'ready';
      cur.ml.last_metrics = rec.metrics;
      cur.ml.error = '';
      mlSaveAndRender();
      return;
    }
    if (rec.status === 'failed') {
      cur.ml.status = 'error';
      cur.ml.error = rec.error || 'Experiment failed.';
      mlSaveAndRender();
      return;
    }
  }
  const cur = mlFindCell(cellId);
  if (cur && cur.ml.status === 'working') {
    cur.ml.error = 'Still running — check Experiments for status.';
    mlSaveAndRender();
  }
}

// ── Evaluate cell ──
function mlEvaluateBody(cell) {
  const m = cell.ml;
  const predictors = mlPredictorCells(true);
  const pc = m.predictor_cell_id ? mlFindCell(m.predictor_cell_id) : null;
  const trained = !!(pc && pc.ml.experiment_id);
  const options = [['', '(choose predictor cell)']].concat(predictors.map((c) =>
    [String(c.id), `Cell ${c.id} — ${c.ml.model_family || '?'} (${c.ml.experiment_id || 'no run'})`]));
  let h = `<div class="ml-section">
    <div class="ml-section-label">Evaluate<span class="ml-help-tooltip" data-tooltip="Reuses a finished Predictor run and reports its train/validation/test metrics. Evaluate does not retrain; test metrics are never used for tuning.">?</span></div>
    <div class="ml-row"><label>Predictor ${mlSelect('predictor_cell_id', options, m.predictor_cell_id)}</label>
      <button class="cell-btn" onclick="mlSaveEvaluateConfig(${cell.id})">Save</button>
      <button class="cell-btn run" onclick="mlRunEvaluate(${cell.id})">Evaluate</button></div>`;
  if (!trained) {
    h += `<div class="ml-next"><i data-lucide="bar-chart-3"></i><div><strong>Train a Predictor Cell first</strong><span>Select a predictor with a finished run, then Evaluate. Only predictors with a run are listed.</span></div></div>`;
  } else {
    h += `<div class="ml-hint">Using ${mlEsc(pc.ml.model_family || 'model')} · experiment ${mlEsc(pc.ml.experiment_id)}. Test metrics are reported — never used for tuning.</div>`;
  }
  if (m.result) h += mlMetricsHtml(m.result, cell.id);
  return h + `</div>`;
}

function mlSaveEvaluateConfig(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  cell.ml.predictor_cell_id = String(mlReadForm(cellId).predictor_cell_id || '');
  mlSaveAndRender();
}

async function mlRunEvaluate(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  mlSaveEvaluateConfig(cellId);
  const pc = mlFindCell(cell.ml.predictor_cell_id);
  if (!pc || !pc.ml.experiment_id) { mlSetStatus(cell, 'error', 'Choose a trained Predictor Cell.'); return; }
  mlSetStatus(cell, 'working', '');
  try {
    const rec = await mlApi(`/api/ml/experiments/${pc.ml.experiment_id}`);
    if (rec.status !== 'finished') throw new Error(`Experiment is ${rec.status}, not finished.`);
    cell.ml.result = { task: rec.task, metrics: rec.metrics, experiment_id: rec.experiment_id,
      model_family: rec.model_family };
    mlSetStatus(cell, 'ready', '');
    mlRenderEvaluateCharts(cell);
  } catch (e) {
    mlSetStatus(cell, 'error', e.message);
  }
}

function mlCssVar(name, fallback) {
  try {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  } catch (_) { return fallback; }
}

function mlTaskFromMetrics(metrics, part) {
  if (metrics && metrics.task) return metrics.task;
  const m = (part && metrics && metrics[part]) || {};
  if (m.mae !== undefined || m.rmse !== undefined || m.r2 !== undefined) return 'regression';
  return 'classification';
}

function mlPrimaryPart(metrics) {
  if (!metrics) return '';
  if (metrics.test) return 'test';
  if (metrics.validation) return 'validation';
  if (metrics.train) return 'train';
  return '';
}

function mlSplitLabel(part) {
  if (part === 'test') return 'Test';
  if (part === 'validation') return 'Validation';
  if (part === 'train') return 'Train';
  return '';
}

function mlMetricDefs(task) {
  if (task === 'classification') {
    return [
      { key: 'accuracy', label: 'Accuracy', primary: true, help: 'Share of predictions whose label matches the true label.' },
      { key: 'balanced_accuracy', label: 'Balanced accuracy', primary: true, help: 'Average recall across classes, weighting each class equally; useful when classes are unbalanced.' },
      { key: 'f1_macro', label: 'F1 (macro)', primary: true, help: 'Mean of per-class F1 scores, weighting every class equally.' },
      { key: 'f1_weighted', label: 'F1 (weighted)', primary: false, help: 'Mean of per-class F1 scores weighted by class support; follows the class distribution.' },
      { key: 'roc_auc', label: 'ROC-AUC', primary: false, help: 'Ranking quality across thresholds. Requires predicted probabilities and at least two classes in the split.' },
      { key: 'pr_auc', label: 'PR-AUC', primary: false, help: 'Precision-recall summary; useful for imbalanced classification. Requires predicted probabilities.' },
      { key: 'log_loss', label: 'Log loss', primary: false, help: 'Penalty for confident wrong probabilities; lower is better. Requires predicted probabilities.' },
    ];
  }
  return [
    { key: 'mae', label: 'MAE', primary: true, help: 'Mean absolute error: average error magnitude in the target unit.' },
    { key: 'mse', label: 'MSE', primary: false, help: 'Mean squared error, in squared target units; penalizes large errors more than MAE.' },
    { key: 'rmse', label: 'RMSE', primary: true, help: 'Root mean squared error; penalizes large errors more than MAE.' },
    { key: 'r2', label: 'R²', primary: true, help: 'Share of target variance explained by the model. 1 is perfect, 0 means no better than the mean, and negative values are possible.' },
  ];
}

function mlMetricValue(m, key) {
  if (!m) return null;
  const v = m[key];
  if (v === null || v === undefined) return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function mlMetricNum(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '—';
  if (n !== 0 && Math.abs(n) < 0.001) return n.toFixed(6);
  if (Math.abs(n) < 1000) return n.toFixed(3);
  return n.toFixed(1);
}

function mlMetricCell(m, key) {
  const v = mlMetricValue(m, key);
  return v === null ? 'n/a' : mlMetricNum(v);
}

function mlPrimarySummary(task, m, label) {
  const vals = [];
  if (task === 'classification') {
    const a = mlMetricValue(m, 'accuracy');
    const b = mlMetricValue(m, 'balanced_accuracy');
    const f = mlMetricValue(m, 'f1_macro');
    if (a !== null) vals.push(`accuracy ${mlMetricNum(a)}`);
    if (b !== null) vals.push(`balanced accuracy ${mlMetricNum(b)}`);
    if (f !== null) vals.push(`macro F1 ${mlMetricNum(f)}`);
  } else {
    const a = mlMetricValue(m, 'mae');
    const r = mlMetricValue(m, 'rmse');
    const r2 = mlMetricValue(m, 'r2');
    if (a !== null) vals.push(`MAE ${mlMetricNum(a)}`);
    if (r !== null) vals.push(`RMSE ${mlMetricNum(r)}`);
    if (r2 !== null) vals.push(`R² ${mlMetricNum(r2)}`);
  }
  return vals.length ? `${label} ${vals.join(', ')}.` : `No numeric metrics are available for the ${label.toLowerCase()} split.`;
}

function mlObservations(task, m, metrics, part) {
  const out = [];
  if (task === 'classification') {
    const acc = mlMetricValue(m, 'accuracy');
    const bal = mlMetricValue(m, 'balanced_accuracy');
    if (acc !== null && bal !== null) {
      const gap = Math.abs(acc - bal);
      out.push(gap < 0.0005
        ? `Accuracy and balanced accuracy are both ${mlMetricNum(acc)} in this run.`
        : `Accuracy ${mlMetricNum(acc)} and balanced accuracy ${mlMetricNum(bal)} differ by ${mlMetricNum(gap)}; balanced accuracy weights each class equally, so this gap reflects uneven per-class performance.`);
    }
    const mf = mlMetricValue(m, 'f1_macro');
    const wf = mlMetricValue(m, 'f1_weighted');
    if (mf !== null && wf !== null) {
      const gap = Math.abs(mf - wf);
      out.push(gap < 0.0005
        ? `Macro F1 and weighted F1 are both ${mlMetricNum(mf)} in this run.`
        : `Macro F1 (${mlMetricNum(mf)}) and weighted F1 (${mlMetricNum(wf)}) differ by ${mlMetricNum(gap)}; macro F1 weights classes equally while weighted F1 follows class support.`);
    }
    if (Array.isArray(m.per_class) && m.per_class.length) {
      const lowest = m.per_class.slice().sort((a, b) => (a.recall == null ? 0 : a.recall) - (b.recall == null ? 0 : b.recall))[0];
      if (lowest) out.push(`Lowest recall is class ${mlEsc(lowest.label)} at ${mlMetricNum(lowest.recall)} with support ${lowest.support}.`);
      if (Array.isArray(m.labels) && Array.isArray(m.confusion_matrix) && m.confusion_matrix.length === m.labels.length) {
        let best = null;
        for (let i = 0; i < m.labels.length; i++) {
          for (let j = 0; j < m.labels.length; j++) {
            if (i === j) continue;
            const v = m.confusion_matrix[i][j] || 0;
            if (!best || v > best.v) best = { i, j, v };
          }
        }
        if (best && best.v > 0) out.push(`The largest confusion is ${mlEsc(m.labels[best.i])} actual → ${mlEsc(m.labels[best.j])} predicted (${best.v}).`);
        else out.push('The test confusion matrix has no off-diagonal errors.');
      }
    }
    if (mlMetricValue(m, 'roc_auc') === null || mlMetricValue(m, 'pr_auc') === null || mlMetricValue(m, 'log_loss') === null) {
      out.push('ROC-AUC, PR-AUC and/or log loss are unavailable because this run did not provide predicted probabilities or the metric could not be computed.');
    }
  } else {
    const mae = mlMetricValue(m, 'mae');
    const rmse = mlMetricValue(m, 'rmse');
    const r2 = mlMetricValue(m, 'r2');
    if (mae !== null && rmse !== null) {
      out.push(`RMSE (${mlMetricNum(rmse)}) is ${rmse >= mae ? 'higher' : 'lower'} than MAE (${mlMetricNum(mae)}) by ${mlMetricNum(Math.abs(rmse - mae))}; RMSE squares errors before averaging, so large errors carry more weight.`);
    }
    if (r2 !== null) {
      out.push(`R² is ${mlMetricNum(r2)}; it describes the share of target variance explained on this split (1 is perfect, 0 means no better than the mean, and negative values are possible).`);
    } else {
      out.push('R² is unavailable because it could not be computed for this split.');
    }
  }
  const cv = metrics && metrics.cv;
  if (cv && cv.mean !== null && cv.mean !== undefined) {
    const key = task === 'classification' ? 'accuracy' : 'r2';
    const keyLabel = task === 'classification' ? 'accuracy' : 'R²';
    const pv = mlMetricValue(m, key);
    if (pv !== null) {
      out.push(`Cross-validation mean ${mlMetricNum(cv.mean)} ± ${mlMetricNum(cv.std)} across ${cv.folds} folds differs from the ${mlSplitLabel(part)} ${keyLabel} by ${mlMetricNum(Math.abs(cv.mean - pv))}.`);
    } else {
      out.push(`Cross-validation mean ${mlMetricNum(cv.mean)} ± ${mlMetricNum(cv.std)} across ${cv.folds} folds.`);
    }
  }
  return out;
}

function mlOverviewHtml(result, part, m) {
  const task = result.task;
  const defs = mlMetricDefs(task);
  const primary = defs.filter((d) => d.primary);
  const secondary = defs.filter((d) => !d.primary);
  const kpi = primary.map((d) => `<div class="ml-kpi"><span class="ml-kpi-label">${mlEsc(d.label)}</span><span class="ml-kpi-value">${mlMetricCell(m, d.key)}</span></div>`).join('');
  const sec = secondary.map((d) => `<span class="ml-sec-metric"><span>${mlEsc(d.label)}</span><strong>${mlMetricCell(m, d.key)}</strong></span>`).join('');
  const obs = mlObservations(task, m, result.metrics, part);
  return `<div class="ml-overview">
    <div class="ml-overview-head"><h5>Overview</h5><span class="ml-hint">Primary metrics · ${mlSplitLabel(part)} split</span></div>
    <p class="ml-overview-text">${mlPrimarySummary(task, m, mlSplitLabel(part))}</p>
    <div class="ml-kpi-row">${kpi}</div>
    ${sec ? `<div class="ml-secondary"><span class="ml-secondary-label">Also reported</span>${sec}</div>` : ''}
    ${obs.length ? `<ul class="ml-observations">${obs.map((o) => `<li>${o}</li>`).join('')}</ul>` : ''}
  </div>`;
}

function mlSplitPerformanceHtml(metrics, primaryPart) {
  const task = mlTaskFromMetrics(metrics, primaryPart);
  const defs = mlMetricDefs(task);
  const parts = ['train', 'validation', 'test'].filter((p) => metrics[p]);
  if (!parts.length) return '';
  const head = parts.map((p) => `<th class="${p === primaryPart ? 'is-primary' : ''}">${mlSplitLabel(p)}${p === primaryPart ? ' <em>primary</em>' : ''}</th>`).join('');
  const body = defs.map((d) => `<tr><th>${mlEsc(d.label)}</th>${parts.map((p) => `<td class="${p === primaryPart ? 'is-primary' : ''}">${mlMetricCell(metrics[p], d.key)}</td>`).join('')}</tr>`).join('');
  return `<details class="ml-results-sec" open>
    <summary><span>Split performance</span><span class="ml-results-hint">Train / validation / test</span></summary>
    <div class="ml-results-body">
      <div class="ml-table-wrap"><table class="ml-table ml-split-table"><thead><tr><th>Metric</th>${head}</tr></thead><tbody>${body}</tbody></table></div>
      <div class="ml-hint">Test is preferred for the summary. Training and validation are shown for comparison; <strong>n/a</strong> means the metric was not computed for that split.</div>
    </div>
  </details>`;
}

function mlClassificationDiagnosticsHtml(m, label) {
  const hasCm = Array.isArray(m.confusion_matrix) && Array.isArray(m.labels) &&
    m.confusion_matrix.length === m.labels.length && m.labels.length > 0;
  const hasPc = Array.isArray(m.per_class) && m.per_class.length > 0;
  let h = `<div class="ml-diag-grid">`;
  h += `<div class="ml-diag-card"><h5>Confusion matrix <span class="ml-hint">${mlEsc(label)}</span></h5>`;
  if (hasCm) {
    h += `<div class="ml-table-wrap"><table class="ml-table ml-cm"><thead><tr><th>Actual / Predicted</th>` +
      m.labels.map((l) => `<th>${mlEsc(l)}</th>`).join('') + `</tr></thead><tbody>` +
      m.confusion_matrix.map((row, i) => `<tr><th>${mlEsc(m.labels[i])}</th>` +
        row.map((v) => `<td>${String(v)}</td>`).join('') + `</tr>`).join('') + `</tbody></table></div>` +
      `<div class="ml-help-inline">Rows are actual labels and columns are predicted labels; the diagonal is correct.</div>`;
  } else {
    h += `<div class="ml-hint">Confusion matrix not available for this run.</div>`;
  }
  h += `</div>`;
  h += `<div class="ml-diag-card"><h5>Per-class metrics <span class="ml-hint">${mlEsc(label)}</span></h5>`;
  if (hasPc) {
    h += `<div class="ml-table-wrap"><table class="ml-table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>` +
      m.per_class.map((r) => `<tr><td>${mlEsc(r.label)}</td><td>${mlMetricCell(r, 'precision')}</td><td>${mlMetricCell(r, 'recall')}</td><td>${mlMetricCell(r, 'f1')}</td><td>${String(r.support)}</td></tr>`).join('') +
      `</tbody></table></div>` +
      `<div class="ml-help-inline">Precision: of predicted positives, how many are correct. Recall: of actual positives, how many were found. F1 balances the two; support is the actual count.</div>`;
  } else {
    h += `<div class="ml-hint">Per-class metrics not available for this run.</div>`;
  }
  h += `</div></div>`;
  return h;
}

function mlRegressionDiagnosticsHtml(m, label) {
  const defs = mlMetricDefs('regression');
  const rows = defs.map((d) => `<tr><th>${mlEsc(d.label)}</th><td>${mlMetricCell(m, d.key)}</td><td>${mlEsc(d.help)}</td></tr>`).join('');
  const mae = mlMetricValue(m, 'mae');
  const rmse = mlMetricValue(m, 'rmse');
  let viz = '';
  if (mae !== null && rmse !== null) {
    const max = Math.max(mae, rmse) || 1;
    const pct = (v) => `${Math.max(0, Math.min(100, (v / max) * 100))}%`;
    viz = `<div class="ml-regression-visual">
      <div class="ml-bar-row"><span>MAE</span><span class="ml-bar-track"><span class="ml-bar-fill" style="width:${pct(mae)}"></span></span><strong>${mlMetricNum(mae)}</strong></div>
      <div class="ml-bar-row"><span>RMSE</span><span class="ml-bar-track"><span class="ml-bar-fill" style="width:${pct(rmse)}"></span></span><strong>${mlMetricNum(rmse)}</strong></div>
    </div>
    <div class="ml-hint">MAE and RMSE share the target unit; the bars compare their relative size. RMSE is greater than or equal to MAE when large errors are present.</div>`;
  }
  return `<div class="ml-diag-card"><h5>Regression metrics <span class="ml-hint">${mlEsc(label)}</span></h5>` +
    `<div class="ml-table-wrap"><table class="ml-table"><thead><tr><th>Metric</th><th>Value</th><th>What it means</th></tr></thead><tbody>${rows}</tbody></table></div>` +
    viz + `</div>`;
}

function mlCurvesHtml(m, metrics, cid) {
  const imp = metrics.importance;
  const hasCurves = !!(m.roc_curve || m.pr_curve);
  const hasImp = !!(imp && imp.features && imp.features.length);
  if (!hasCurves && !hasImp) return `<div class="ml-hint">ROC/PR curves and feature importance are not available for this run.</div>`;
  let h = `<div class="ml-curves-grid">`;
  if (m.roc_curve) h += `<div class="ml-curve-block"><h5>ROC curve</h5><div class="ml-hint">True positive rate vs false positive rate across thresholds; the diagonal is random guessing.</div><canvas id="ml-roc-${cid}" height="150"></canvas></div>`;
  if (m.pr_curve) h += `<div class="ml-curve-block"><h5>Precision-recall curve</h5><div class="ml-hint">Precision vs recall across thresholds; useful when classes are imbalanced.</div><canvas id="ml-pr-${cid}" height="150"></canvas></div>`;
  if (hasImp) h += `<div class="ml-curve-block"><h5>Feature importance <span class="ml-hint">${mlEsc(imp.method || '')}</span></h5><div class="ml-hint">Relative contribution of each feature to the model. Only the top features are shown.</div><canvas id="ml-imp-${cid}" height="160"></canvas></div>`;
  h += `</div>`;
  return h;
}

function mlCvHtml(cv) {
  if (!cv) return `<div class="ml-hint">This run did not use cross-validation.</div>`;
  const scores = Array.isArray(cv.scores) ? cv.scores : [];
  return `<div class="ml-cv-box">
      <div><strong>${mlEsc(cv.method || 'auto')}</strong> · ${cv.folds != null ? `${cv.folds}-fold` : 'fold'} · ${mlEsc(cv.scoring || 'default scoring')}</div>
      <div>Mean <strong>${mlMetricNum(cv.mean)}</strong> ± ${mlMetricNum(cv.std)}</div>
    </div>
    ${scores.length ? `<div class="ml-table-wrap"><table class="ml-table"><thead><tr><th>Fold</th><th>Score</th></tr></thead><tbody>${scores.map((s, i) => `<tr><td>${i + 1}</td><td>${mlMetricNum(s)}</td></tr>`).join('')}</tbody></table></div>` : `<div class="ml-hint">Individual fold scores are not available in this summary. Mean and standard deviation are shown above.</div>`}
  `;
}

function mlMetricsHtml(result, cellId) {
  const task = result.task;
  const metrics = result.metrics || {};
  const part = mlPrimaryPart(metrics);
  const m = part ? metrics[part] : null;
  const taskName = mlTaskFromMetrics(metrics, part);
  const label = mlSplitLabel(part);
  const cid = cellId == null ? 'SEL' : cellId;
  let h = `<div class="ml-results">
    <div class="ml-results-head">
      <div class="ml-results-title"><h4>Evaluation results</h4><em>${mlEsc(result.model_family || 'Model')}${taskName ? ' · ' + mlEsc(taskName) : ''}${result.experiment_id ? ' · ' + mlEsc(result.experiment_id) : ''}</em></div>
      <div class="ml-results-split"><span class="ml-badge${part === 'test' ? ' is-test' : ''}">${label || 'No metrics'}</span>${part === 'test' ? '<span class="ml-hint">Primary summary</span>' : '<span class="ml-hint">Test metrics unavailable</span>'}</div>
    </div>
    ${!part ? `<div class="ml-warn"><i data-lucide="circle-alert"></i><div><strong>No metrics available</strong><span>This experiment has no metric results to report.</span></div></div>` : ''}
    ${part && part !== 'test' ? `<div class="ml-notice">Test metrics are not available for this run. This summary uses ${label} metrics; other splits are not substituted silently.</div>` : ''}
    ${mlOverviewHtml(result, part, m)}
    ${mlSplitPerformanceHtml(metrics, part)}
    <details class="ml-results-sec">
      <summary><span>${taskName === 'classification' ? 'Classification diagnostics' : 'Regression diagnostics'}</span><span class="ml-results-hint">${label} split</span></summary>
      <div class="ml-results-body">${taskName === 'classification' ? mlClassificationDiagnosticsHtml(m, label) : mlRegressionDiagnosticsHtml(m, label)}</div>
    </details>
    <details class="ml-results-sec">
      <summary><span>Curves and visualizations</span><span class="ml-results-hint">ROC / PR / importance</span></summary>
      <div class="ml-results-body">${mlCurvesHtml(m, metrics, cid)}</div>
    </details>
    <details class="ml-results-sec">
      <summary><span>Cross-validation</span><span class="ml-results-hint">${metrics.cv ? `${metrics.cv.folds != null ? metrics.cv.folds : '?'}-fold` : 'not run'}</span></summary>
      <div class="ml-results-body">${mlCvHtml(metrics.cv)}</div>
    </details>
  </div>`;
  return h;
}

function mlRenderEvaluateCharts(cell) {
  try {
    const result = cell.ml.result;
    const metrics = result && result.metrics;
    const part = mlPrimaryPart(metrics);
    const m = part ? metrics[part] : null;
    if (!m) return;
    const id = cell.id;
    const blue = mlCssVar('--signal', '#005FB8');
    const green = mlCssVar('--teal', '#2E7D32');
    const muted = mlCssVar('--text-muted', '#6B7280');
    const grid = mlCssVar('--rule', '#E5E7EB');
    const tick = mlCssVar('--text-muted', '#6B7280');
    if (m.roc_curve) {
      mlChart(`ml-roc-${id}`, { type: 'line',
        data: { labels: m.roc_curve.fpr, datasets: [
          { label: 'ROC', data: m.roc_curve.fpr.map((x, i) => ({ x, y: m.roc_curve.tpr[i] })), borderColor: blue, pointRadius: 0, borderWidth: 2 },
          { label: 'chance', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: muted, borderDash: [4, 4], pointRadius: 0, borderWidth: 1 },
        ] },
        options: { plugins: { legend: { labels: { color: tick } } }, scales: { x: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } }, y: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } } } } });
    }
    if (m.pr_curve) {
      mlChart(`ml-pr-${id}`, { type: 'line',
        data: { labels: m.pr_curve.recall, datasets: [{ label: 'PR', data: m.pr_curve.recall.map((x, i) => ({ x, y: m.pr_curve.precision[i] })), borderColor: green, pointRadius: 0, borderWidth: 2 }] },
        options: { plugins: { legend: { labels: { color: tick } } }, scales: { x: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } }, y: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } } } } });
    }
    const imp = metrics.importance;
    if (imp && imp.features) {
      const top = imp.features.slice(0, 12);
      mlChart(`ml-imp-${id}`, { type: 'bar',
        data: { labels: top.map((r) => r.feature), datasets: [{ data: top.map((r) => r.value), backgroundColor: blue, borderRadius: 2 }] },
        options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: grid }, ticks: { color: tick } }, y: { grid: { display: false }, ticks: { color: tick } } } } });
    }
  } catch (_) {}
}

// ── Predict cell ──
function mlPredictBody(cell) {
  const m = cell.ml;
  const pc = m.predictor_cell_id ? mlFindCell(m.predictor_cell_id) : null;
  const trained = !!(pc && pc.ml.experiment_id);
  const options = [['', '(choose predictor cell)']].concat(mlPredictorCells(true).map((c) =>
    [String(c.id), `Cell ${c.id} — ${c.ml.model_family || '?'} (${c.ml.experiment_id || 'no run'})`]));
  let h = `<div class="ml-section">
    <div class="ml-section-label">Predict<span class="ml-help-tooltip" data-tooltip="Run a fitted predictor on dataset rows, pasted CSV or an uploaded CSV. Predictions use the exact stored pipeline, so no manual preprocessing is needed.">?</span></div>
    <div class="ml-row"><label>Predictor ${mlSelect('predictor_cell_id', options, m.predictor_cell_id)}</label>
      <label>Input ${mlSelect('mode', [['rows', 'dataset rows'], ['csv', 'paste CSV'], ['upload', 'upload CSV']], m.mode)}</label>
      <button class="cell-btn" onclick="mlSavePredictConfig(${cell.id})">Save</button>
      <button class="cell-btn run" onclick="mlRunPredict(${cell.id})">Predict</button></div>`;
  if (!trained) {
    h += `<div class="ml-next"><i data-lucide="scan-search"></i><div><strong>Train a Predictor Cell first</strong><span>Select a predictor with a finished run, then choose an input mode and run predictions.</span></div></div>`;
  } else {
    h += `<div class="ml-hint">Using ${mlEsc(pc.ml.model_family || 'model')} · experiment ${mlEsc(pc.ml.experiment_id)}. Predictions use the exact fitted pipeline stored with the model — no manual preprocessing.</div>`;
  }
  if (m.mode === 'csv') {
    h += `<div class="ml-field-hint">Paste a CSV with the same feature columns the model expects, including a header row.</div>`;
    h += `<textarea class="ml-textarea" data-ml-field="csv_text" rows="5" placeholder="col_a,col_b&#10;1,2&#10;3,4">${mlEsc(m.csv_text || '')}</textarea>`;
  } else if (m.mode === 'upload') {
    h += `<div class="ml-field-hint">Upload a CSV with the same feature columns the model expects.</div>`;
    h += `<div class="ml-row"><input type="file" data-ml-file="${cell.id}" accept=".csv"></div>`;
  } else {
    h += `<div class="ml-row"><label>Max rows ${mlTextInput('max_rows', m.max_rows, '', '90px')}</label>` +
      `<span class="ml-hint">Uses the predictor's dataset, first N rows.</span></div>`;
  }
  if (m.result && m.result.rows) {
    const rows = m.result.rows.slice(0, 50);
    const cols = rows.length ? Object.keys(rows[0]) : [];
    h += `<div class="ml-summary">${m.result.count} predictions</div>` +
      `<div class="ml-table-wrap"><table class="ml-table"><thead><tr>` +
      cols.map((c) => `<th>${mlEsc(c)}</th>`).join('') + `</tr></thead><tbody>` +
      rows.map((r) => `<tr>` + cols.map((c) => {
        const v = r[c];
        const t = (v !== null && typeof v === 'object') ? JSON.stringify(v) : String(v == null ? '' : v);
        return `<td>${mlEsc(t.slice(0, 60))}</td>`;
      }).join('') + `</tr>`).join('') + `</tbody></table></div>` +
      (m.result.count > 50 ? `<div class="ml-hint">Showing first 50 of ${m.result.count}. Export for all.</div>` : '') +
      `<div class="ml-row"><button class="cell-btn" onclick="mlExportPredictions(${cell.id})">Export CSV</button></div>`;
  } else if (!m.result && trained) {
    h += `<div class="ml-hint">Choose an input mode, then Predict. Results include the prediction column(s) and any model metadata.</div>`;
  }
  return h + `</div>`;
}

function mlSavePredictConfig(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const f = mlReadForm(cellId);
  cell.ml.predictor_cell_id = String(f.predictor_cell_id || '');
  cell.ml.mode = f.mode || 'rows';
  cell.ml.csv_text = f.csv_text || cell.ml.csv_text || '';
  cell.ml.max_rows = f.max_rows === '' ? 500 : Number(f.max_rows) || 500;
  mlSaveAndRender();
}

async function mlRunPredict(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  mlSavePredictConfig(cellId);
  const pc = mlFindCell(cell.ml.predictor_cell_id);
  if (!pc || !pc.ml.experiment_id) { mlSetStatus(cell, 'error', 'Choose a trained Predictor Cell.'); return; }
  mlSetStatus(cell, 'working', '');
  try {
    let body = { experiment_id: pc.ml.experiment_id };
    if (cell.ml.mode === 'csv') {
      const f = mlReadForm(cellId);
      body.csv = (f.csv_text !== undefined ? f.csv_text : cell.ml.csv_text) || '';
    } else if (cell.ml.mode === 'upload') {
      const input = document.querySelector(`#cell-${cellId} [data-ml-file]`);
      const file = input && input.files && input.files[0];
      if (!file) throw new Error('Choose a CSV file first.');
      body.csv = await file.text();
    } else {
      const ds = mlFindCell(pc.ml.dataset_cell_id);
      if (!ds || !ds.ml.workspace_id) throw new Error('Predictor dataset is unavailable.');
      body.workspace_id = ds.ml.workspace_id;
      body.row_filter = [];
      body.max_rows = cell.ml.max_rows || 500;
    }
    const data = await mlApi('/api/ml/predict', { method: 'POST', body });
    cell.ml.result = data;
    mlSetStatus(cell, 'ready', '');
  } catch (e) {
    mlSetStatus(cell, 'error', e.message);
  }
}

function mlExportPredictions(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell || !cell.ml.result || !cell.ml.result.rows) return;
  const rows = cell.ml.result.rows;
  const cols = Object.keys(rows[0] || {});
  const q = (v) => {
    if (v !== null && typeof v === 'object') v = JSON.stringify(v);
    const s = String(v == null ? '' : v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const csv = cols.map(q).join(',') + '\n' + rows.map((r) => cols.map((c) => q(r[c])).join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `predictions_${cell.ml.predictor_cell_id || 'exp'}.csv`;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}

// ── Cell registry + run dispatch ──
const ML_CELL_BUILDERS = {
  dataset: (cell) => mlDatasetBody(cell),
  split: (cell) => mlSplitBody(cell),
  preprocess: (cell) => mlPreprocessBody(cell),
  predictor: (cell) => mlPredictorBody(cell),
  evaluate: (cell) => mlEvaluateBody(cell),
  predict: (cell) => mlPredictBody(cell),
};

function buildMlCellElement(cell) {
  const div = document.createElement('div');
  div.className = 'notebook-cell ml-cell cell--ml';
  div.classList.add('cell--' + ((cell.ml && cell.ml.kind) || 'dataset'));
  div.id = `cell-${cell.id}`;
  const label = ML_CELL_LABELS[(cell.ml || {}).kind] || 'ML Cell';
  const runLabel = cell.ml.kind === 'predictor' ? '<i data-lucide="play"></i> Train' :
    (cell.ml.kind === 'preprocess' ? '<i data-lucide="play"></i> Apply' : '<i data-lucide="play"></i> Run');
  const header = document.createElement('div');
  header.className = 'cell-header';
  header.innerHTML = `<span class="cell-type">${label}</span>${mlPipelineHtml(cell.ml.kind)}` +
    `<div class="cell-controls">${mlStatusChip(cell)}` +
    `<button class="cell-btn run" onclick="mlRunCell(${cell.id})">${runLabel}</button>` +
    `<button class="cell-btn delete" onclick="deleteCell(${cell.id})">Delete</button></div>`;
  div.appendChild(header);
  const body = document.createElement('div');
  body.className = 'cell-input ml-cell-body';
  try {
    body.innerHTML = (ML_CELL_BUILDERS[cell.ml.kind] || (() => '<div class="ml-hint">Unknown ML cell.</div>'))(cell);
  } catch (e) {
    body.innerHTML = `<div class="ml-error">Render error: ${mlEsc(e.message)}</div>`;
  }
  div.appendChild(body);
  const err = document.createElement('div');
  err.innerHTML = mlErrorHtml(cell);
  div.appendChild(err);
  return div;
}

async function mlRunCell(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell || !cell.ml) return;
  if (cell.ml.status === 'working') return;
  const kind = cell.ml.kind;
  try {
    if (kind === 'dataset') {
      // Re-run = re-apply view + refresh (upload/HF already stored).
      if (!cell.ml.workspace_id) { mlSetStatus(cell, 'error', 'Load a dataset first.'); return; }
      mlSetStatus(cell, 'working', '');
      const data = await mlApi(`/api/ml/datasets/${cell.ml.workspace_id}`);
      cell.ml.profile = data.profile;
      mlSetStatus(cell, 'ready', '');
    } else if (kind === 'split') {
      await mlPreviewSplit(cellId);
    } else if (kind === 'preprocess') {
      mlSavePreprocessConfig(cellId);
      mlSetStatus(mlFindCell(cellId), 'ready', '');
    } else if (kind === 'predictor') {
      await mlTrainPredictor(cellId);
    } else if (kind === 'evaluate') {
      await mlRunEvaluate(cellId);
    } else if (kind === 'predict') {
      await mlRunPredict(cellId);
    }
  } catch (e) {
    const c = mlFindCell(cellId);
    if (c) mlSetStatus(c, 'error', e.message);
  }
}

// ── Experiment tracking panel ──
let mlPanelSelected = [];
let mlPanelDetail = null;
let mlPanelTrigger = null;

function mlEnsurePanel() {
  let panel = document.getElementById('ml-experiments-panel');
  if (panel) return panel;
  panel = document.createElement('div');
  panel.id = 'ml-experiments-panel';
  panel.setAttribute('role', 'dialog');
  panel.setAttribute('aria-label', 'Experiments');
  panel.style.display = 'none';
  document.body.appendChild(panel);
  return panel;
}

function toggleMlExperiments(trigger) {
  const panel = mlEnsurePanel();
  const open = panel.style.display === 'none';
  panel.style.display = open ? '' : 'none';
  if (open) {
    mlPanelTrigger = trigger || null;
    mlRefreshExperiments();
    const closeBtn = panel.querySelector('.ml-panel-head button');
    if (closeBtn) closeBtn.focus();
  } else if (mlPanelTrigger && mlPanelTrigger.isConnected && mlPanelTrigger.getClientRects().length) {
    mlPanelTrigger.focus();
  } else {
    const nav = document.getElementById('nav-experiments');
    if (nav && nav.getClientRects().length) nav.focus();
  }
}

function mlCloseExperiments() {
  const panel = document.getElementById('ml-experiments-panel');
  if (panel) panel.style.display = 'none';
  if (mlPanelTrigger && mlPanelTrigger.isConnected && mlPanelTrigger.getClientRects().length) {
    mlPanelTrigger.focus();
    return;
  }
  const toolbar = document.getElementById('experiments-toggle');
  const nav = document.getElementById('nav-experiments');
  const target = (toolbar && toolbar.getClientRects().length)
    ? toolbar
    : (nav && nav.getClientRects().length ? nav : null);
  if (target) target.focus();
}

async function mlRefreshExperiments() {
  const panel = mlEnsurePanel();
  panel.innerHTML = `<div class="ml-panel-head"><strong>Experiments</strong>` +
    `<button class="cell-btn" onclick="mlCloseExperiments()">Close</button></div>` +
    `<div class="ml-hint">Classical sklearn runs on this machine (CPU).</div>` +
    `<div id="ml-exp-list"><em>Loading…</em></div><div id="ml-exp-detail"></div>`;
  try {
    const data = await mlApi('/api/ml/experiments');
    mlRenderExperimentList(data.experiments || []);
    if (mlPanelDetail) mlOpenExperiment(mlPanelDetail, true);
  } catch (e) {
    const list = document.getElementById('ml-exp-list');
    if (list) list.innerHTML = `<div class="ml-error">${mlEsc(e.message)}</div>`;
  }
}

const mlExpDetailCache = Object.create(null);

function mlExpStatusText(status) {
  const s = String(status || '');
  return ({ queued: 'Queued', running: 'Running', finished: 'Finished', failed: 'Failed' }[s] || s || 'Unknown');
}

async function mlEnrichExperimentRows(exps) {
  const list = document.getElementById('ml-exp-list');
  if (!list) return;
  const pending = (exps || []).slice(0, 24);
  await Promise.all(pending.map(async (e) => {
    try {
      let rec = mlExpDetailCache[e.experiment_id];
      if (!rec) {
        rec = await mlApi(`/api/ml/experiments/${e.experiment_id}`);
        mlExpDetailCache[e.experiment_id] = rec;
      }
      const row = list.querySelector(`[data-exp-id="${e.experiment_id}"]`);
      if (!row) return;
      const el = row.querySelector('[data-ml-dataset]');
      if (!el) return;
      const dsId = rec.config && rec.config.workspace_id;
      const target = rec.target_column || e.target_column || '—';
      const feats = Array.isArray(rec.feature_columns) ? rec.feature_columns : (e.feature_columns || []);
      el.textContent = dsId
        ? `Dataset ${dsId} · Target ${target} · ${feats.length} feature${feats.length === 1 ? '' : 's'}`
        : `Target ${target} · ${feats.length} features`;
    } catch (_) {}
  }));
}

function mlRenderExperimentList(exps) {
  const list = document.getElementById('ml-exp-list');
  if (!list) return;
  if (!exps.length) {
    list.innerHTML = `<div class="ml-hint">No experiments yet — train a Predictor Cell, then review runs here.</div>`;
    return;
  }
  list.innerHTML = `<div class="ml-exp-list">` +
    exps.map((e) => {
      const metric = mlMetricLine(e.task, e.metrics);
      const checked = mlPanelSelected.includes(e.experiment_id) ? ' checked' : '';
      const status = mlEsc(e.status || '');
      const id = mlEsc(e.experiment_id);
      const name = mlEsc(e.name || e.experiment_id.slice(0, 12));
      const model = mlEsc(e.model_family || '—');
      const task = mlEsc(e.task || '—');
      const runtime = e.runtime_sec == null ? '—' : `${e.runtime_sec}s`;
      const target = e.target_column || '—';
      const feats = Array.isArray(e.feature_columns) ? e.feature_columns.length : 0;
      const dataset = `Target ${target} · ${feats} feature${feats === 1 ? '' : 's'}`;
      return `<div class="ml-exp-row" data-status="${status}" data-exp-id="${id}">
        <input class="ml-exp-check" type="checkbox" data-ml-compare="${id}" aria-label="Compare ${name}"${checked}>
        <div class="ml-exp-main">
          <div class="ml-exp-title"><strong>${name}</strong><span class="ml-exp-id">${id}</span></div>
          <div class="ml-exp-sub">${model} · ${task}</div>
          <div class="ml-exp-dataset" data-ml-dataset>${dataset}</div>
          <div class="ml-exp-metrics">${metric}</div>
        </div>
        <div class="ml-exp-side">
          <span class="ml-exp-status" data-status="${status}">${mlExpStatusText(e.status)}</span>
          <button class="cell-btn" onclick="mlOpenExperiment('${id}')">Open</button>
          <span class="ml-exp-runtime">${runtime}</span>
        </div>
      </div>`;
    }).join('') + `</div>` +
    `<div class="ml-row"><button class="cell-btn run" onclick="mlCompareSelected()">Compare selected</button></div>` +
    `<div id="ml-compare"></div>`;
  list.querySelectorAll('[data-ml-compare]').forEach((box) => {
    box.addEventListener('change', () => {
      const id = box.getAttribute('data-ml-compare');
      if (box.checked && !mlPanelSelected.includes(id)) mlPanelSelected.push(id);
      if (!box.checked) mlPanelSelected = mlPanelSelected.filter((x) => x !== id);
    });
  });
  mlEnrichExperimentRows(exps);
}

let mlPanelRecord = null;

async function mlOpenExperiment(expId, keep) {
  mlPanelDetail = expId;
  const detail = document.getElementById('ml-exp-detail');
  if (!detail) return;
  detail.innerHTML = `<em>Loading…</em>`;
  try {
    const rec = await mlApi(`/api/ml/experiments/${expId}`);
    mlPanelRecord = rec;
    detail.innerHTML = mlExperimentReportHtml(rec);
    if (rec.metrics) mlRenderPanelCharts(rec);
  } catch (e) {
    detail.innerHTML = `<div class="ml-error">${mlEsc(e.message)}</div>`;
  }
  void keep;
}

function mlExperimentReportHtml(rec) {
  const cfg = rec.config || {};
  const metrics = rec.metrics || {};
  const task = rec.task || cfg.task || '';
  const model = (cfg.model && cfg.model.family) || rec.model_family || '—';
  const dsId = cfg.workspace_id || '';
  const target = cfg.target_column || rec.target_column || '—';
  const feats = Array.isArray(cfg.feature_columns) ? cfg.feature_columns : (rec.feature_columns || []);
  const runtime = rec.runtime_sec == null ? '—' : `${rec.runtime_sec}s`;
  const status = mlEsc(rec.status || '');
  const name = mlEsc(rec.name || rec.experiment_id);
  const parent = rec.parent_id || rec.rerun_of || '';
  return `<div class="ml-exp-report">
    <div class="ml-exp-report-head">
      <div class="ml-exp-report-title">
        <strong>${name}</strong>
        <span class="ml-exp-id">${mlEsc(rec.experiment_id)}</span>
        <span class="ml-exp-status" data-status="${status}">${mlExpStatusText(rec.status)}</span>
      </div>
      <div class="ml-exp-facts">
        <span><span>Model</span>${mlEsc(model)}</span>
        <span><span>Task</span>${mlEsc(task || '—')}</span>
        <span><span>Dataset</span>${mlEsc(dsId || '—')}</span>
        <span><span>Target</span>${mlEsc(target)}</span>
        <span><span>Features</span>${feats.length ? String(feats.length) : '—'}</span>
        <span><span>Runtime</span>${mlEsc(runtime)}</span>
        ${parent ? `<span><span>Rerun of</span>${mlEsc(parent)}</span>` : ''}
      </div>
      <div class="ml-exp-actions">
        <button class="cell-btn" onclick="mlRerunExperiment('${mlEsc(rec.experiment_id)}')">Rerun</button>
        <button class="cell-btn" onclick="mlCloneExperiment('${mlEsc(rec.experiment_id)}')">Clone</button>
        <button class="cell-btn" onclick="mlRenameExperiment('${mlEsc(rec.experiment_id)}')">Rename</button>
        <button class="cell-btn delete" onclick="mlDeleteExperiment('${mlEsc(rec.experiment_id)}')">Delete</button>
      </div>
    </div>
    ${rec.error ? `<div class="ml-error"><i data-lucide="triangle-alert"></i> ${mlEsc(rec.error)}</div>` : ''}
    ${metrics && Object.keys(metrics).length ? mlMetricsHtml({ task, metrics, experiment_id: rec.experiment_id, model_family: model }, 'panel') : `<div class="ml-warn"><i data-lucide="circle-alert"></i><div><strong>No metrics available</strong><span>This experiment has no metric results to report.</span></div></div>`}
    <details class="ml-exp-config">
      <summary><span>Configuration &amp; technical details</span><span class="ml-results-hint">Secondary to results</span></summary>
      <div class="ml-exp-config-body">${mlRenderConfigReport(cfg, rec)}</div>
    </details>
  </div>`;
}

function mlRenderConfigReport(cfg, rec) {
  const model = cfg.model || {};
  const feats = Array.isArray(cfg.feature_columns) ? cfg.feature_columns : (rec.feature_columns || []);
  const split = cfg.split || {};
  const pre = cfg.preprocessing || {};
  const cv = cfg.cv || null;
  const search = cfg.search || null;
  const featText = feats.length
    ? `${feats.length} feature${feats.length === 1 ? '' : 's'}${feats.length > 8 ? ` (e.g. ${feats.slice(0, 8).join(', ')}…)` : ` (${feats.join(', ')})`}`
    : 'All non-target columns';
  return `<div class="ml-config-grid">
    <div class="ml-config-block"><h5>Dataset &amp; target</h5>
      <div class="ml-config-row"><span>Dataset workspace</span><code>${mlEsc(cfg.workspace_id || '—')}</code></div>
      <div class="ml-config-row"><span>Target</span><code>${mlEsc(cfg.target_column || rec.target_column || '—')}</code></div>
      <div class="ml-config-row"><span>Features</span><code>${mlEsc(featText)}</code></div>
      ${feats.length > 8 ? `<details class="ml-config-sub"><summary>All ${feats.length} features</summary><div class="ml-config-value">${feats.map((f) => `<span>${mlEsc(f)}</span>`).join('')}</div></details>` : ''}
      ${cfg.dataset_view && Object.keys(cfg.dataset_view).length ? `<div class="ml-config-row"><span>Dataset view</span><div class="ml-config-value">${mlConfigValue(cfg.dataset_view)}</div></div>` : ''}
    </div>
    <div class="ml-config-block"><h5>Split</h5><div class="ml-config-value">${mlConfigValue(split)}</div></div>
    <div class="ml-config-block"><h5>Preprocessing</h5><div class="ml-config-value">${mlConfigValue(pre)}</div></div>
    <div class="ml-config-block"><h5>Model</h5>
      <div class="ml-config-row"><span>Family</span><code>${mlEsc(model.family || '—')}</code></div>
      ${model.params && Object.keys(model.params).length
        ? `<div class="ml-config-row"><span>Hyperparameters</span><div class="ml-config-value">${mlConfigValue(model.params)}</div></div>`
        : `<div class="ml-hint">No hyperparameters overridden.</div>`}
    </div>
    <div class="ml-config-block"><h5>Run</h5>
      <div class="ml-config-row"><span>Seed</span><code>${mlEsc(cfg.seed == null ? '—' : cfg.seed)}</code></div>
      ${cv ? `<div class="ml-config-row"><span>Cross-validation</span><div class="ml-config-value">${mlConfigValue(cv)}</div></div>` : ''}
      ${search ? `<div class="ml-config-row"><span>Hyperparameter search</span><div class="ml-config-value">${mlConfigValue(search)}</div></div>` : ''}
      ${(rec.parent_id || rec.rerun_of) ? `<div class="ml-config-row"><span>Rerun of</span><code>${mlEsc(rec.parent_id || rec.rerun_of)}</code></div>` : ''}
    </div>
    <details class="ml-raw-json"><summary>Raw configuration JSON</summary><pre>${mlEsc(JSON.stringify(cfg, null, 2))}</pre></details>
  </div>`;
}

function mlConfigValue(v) {
  if (v === null || v === undefined) return '<span class="ml-config-nil">—</span>';
  if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') {
    return `<code class="ml-config-scalar">${mlEsc(String(v))}</code>`;
  }
  if (Array.isArray(v)) {
    if (!v.length) return '<span class="ml-config-nil">empty</span>';
    return `<div class="ml-config-array">${v.map((item, i) =>
      `<div class="ml-config-row"><span>[${i}]</span><div class="ml-config-value">${mlConfigValue(item)}</div></div>`).join('')}</div>`;
  }
  if (typeof v === 'object') {
    const entries = Object.entries(v);
    if (!entries.length) return '<span class="ml-config-nil">empty</span>';
    return `<div class="ml-config-object">${entries.map(([k, val]) =>
      `<div class="ml-config-row"><span>${mlEsc(k)}</span><div class="ml-config-value">${mlConfigValue(val)}</div></div>`).join('')}</div>`;
  }
  return `<code>${mlEsc(String(v))}</code>`;
}

function mlRenderPanelCharts(rec) {
  try {
    const metrics = rec.metrics || {};
    const part = mlPrimaryPart(metrics);
    const m = part ? metrics[part] : null;
    if (!m) return;
    const blue = mlCssVar('--signal', '#005FB8');
    const green = mlCssVar('--teal', '#2E7D32');
    const muted = mlCssVar('--text-muted', '#6B7280');
    const grid = mlCssVar('--rule', '#E5E7EB');
    const tick = mlCssVar('--text-muted', '#6B7280');
    if (m.roc_curve) {
      mlChart('ml-roc-panel', { type: 'line',
        data: { labels: m.roc_curve.fpr, datasets: [
          { label: 'ROC', data: m.roc_curve.fpr.map((x, i) => ({ x, y: m.roc_curve.tpr[i] })), borderColor: blue, pointRadius: 0, borderWidth: 2 },
          { label: 'chance', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: muted, borderDash: [4, 4], pointRadius: 0, borderWidth: 1 },
        ] },
        options: { plugins: { legend: { labels: { color: tick } } }, scales: { x: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } }, y: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } } } } });
    }
    if (m.pr_curve) {
      mlChart('ml-pr-panel', { type: 'line',
        data: { labels: m.pr_curve.recall, datasets: [{ label: 'PR', data: m.pr_curve.recall.map((x, i) => ({ x, y: m.pr_curve.precision[i] })), borderColor: green, pointRadius: 0, borderWidth: 2 }] },
        options: { plugins: { legend: { labels: { color: tick } } }, scales: { x: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } }, y: { min: 0, max: 1, grid: { color: grid }, ticks: { color: tick } } } } });
    }
    const imp = metrics.importance;
    if (imp && imp.features) {
      const top = imp.features.slice(0, 12);
      mlChart('ml-imp-panel', { type: 'bar',
        data: { labels: top.map((r) => r.feature), datasets: [{ data: top.map((r) => r.value), backgroundColor: blue, borderRadius: 2 }] },
        options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: grid }, ticks: { color: tick } }, y: { grid: { display: false }, ticks: { color: tick } } } } });
    }
  } catch (_) {}
}

document.addEventListener('toggle', (e) => {
  const el = e.target;
  if (!el || !el.matches || !el.matches('details.ml-results-sec')) return;
  if (!el.open) return;
  setTimeout(() => {
    if (el.closest('#ml-exp-detail') && mlPanelRecord) { mlRenderPanelCharts(mlPanelRecord); return; }
    const cellEl = el.closest('.ml-cell');
    if (!cellEl) return;
    const id = cellEl.id && cellEl.id.startsWith('cell-') ? cellEl.id.slice(5) : null;
    const cell = id ? mlFindCell(id) : null;
    if (cell) mlRenderEvaluateCharts(cell);
  }, 0);
}, true);

async function mlRerunExperiment(expId) {
  try {
    const data = await mlApi(`/api/ml/experiments/${expId}/rerun`, { method: 'POST', body: {} });
    mlPanelDetail = data.experiment_id;
    await mlRefreshExperiments();
  } catch (e) {
    alert(`Rerun failed: ${e.message}`);
  }
}

async function mlCloneExperiment(expId) {
  try {
    const rec = await mlApi(`/api/ml/experiments/${expId}`);
    const nb = mlActiveNotebook();
    if (!nb) { alert('Open a notebook first.'); return; }
    if (typeof addCell !== 'function') return;
    addCell('predictor');
    const cell = nb.cells[nb.cells.length - 1];
    const cfg = rec.config || {};
    cell.ml.task = cfg.task || 'auto';
    cell.ml.model_family = (cfg.model || {}).family || '';
    cell.ml.model_params = { ...((cfg.model || {}).params || {}) };
    cell.ml.seed = cfg.seed == null ? 42 : cfg.seed;
    if (typeof renderNotebookEditor === 'function') renderNotebookEditor();
    if (typeof scrollToCell === 'function') scrollToCell(cell.id);
    mlCloseExperiments();
  } catch (e) {
    alert(`Clone failed: ${e.message}`);
  }
}

async function mlRenameExperiment(expId) {
  const name = typeof prompt === 'function' ? prompt('Experiment name:', '') : '';
  if (name == null) return;
  try {
    await mlApi(`/api/ml/experiments/${expId}`, { method: 'PATCH', body: { name: String(name).slice(0, 120) } });
    await mlRefreshExperiments();
  } catch (e) {
    alert(`Rename failed: ${e.message}`);
  }
}

async function mlDeleteExperiment(expId) {
  if (typeof confirm === 'function' && !confirm(`Delete experiment ${expId}? Artifacts are removed.`)) return;
  try {
    await mlApi(`/api/ml/experiments/${expId}`, { method: 'DELETE' });
    mlPanelSelected = mlPanelSelected.filter((x) => x !== expId);
    if (mlPanelDetail === expId) mlPanelDetail = null;
    await mlRefreshExperiments();
  } catch (e) {
    alert(`Delete failed: ${e.message}`);
  }
}

function mlStableString(v) {
  if (v === null || v === undefined) return '';
  if (typeof v !== 'object') return JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(mlStableString).join(',') + ']';
  return '{' + Object.keys(v).sort().map((k) => `${JSON.stringify(k)}:${mlStableString(v[k])}`).join(',') + '}';
}

function mlSplitSignature(split) {
  const s = split || {};
  return [s.strategy, s.train_frac, s.val_frac, s.test_frac, s.shuffle, s.stratify,
    s.group_column || '', s.time_column || '', s.split_column || '']
    .map((v) => mlStableString(v)).join('|');
}

function mlCompareAnalysis(rows) {
  const reasons = [];
  if (new Set(rows.map((r) => r.task || '')).size > 1) reasons.push('different tasks');
  if (new Set(rows.map((r) => r.dataset || '')).size > 1) reasons.push('different datasets');
  if (new Set(rows.map((r) => r.target_column || '')).size > 1) reasons.push('different targets');
  if (new Set(rows.map((r) => mlStableString((r.feature_columns || []).slice().sort()))).size > 1) reasons.push('different feature sets');
  if (new Set(rows.map((r) => mlSplitSignature(r.split))).size > 1) reasons.push('different split configurations');
  if (new Set(rows.map((r) => mlStableString(r.preprocessing))).size > 1) reasons.push('different preprocessing');
  return { comparable: reasons.length === 0, reasons };
}

function mlSplitSummary(split) {
  const s = split || {};
  const parts = [s.train_frac, s.val_frac, s.test_frac].map((v) => v == null ? '—' : `${Math.round(Number(v) * 100)}%`);
  const bits = [`${s.strategy || '—'}`, parts.join('/')];
  if (s.group_column) bits.push(`group ${s.group_column}`);
  if (s.time_column) bits.push(`time ${s.time_column}`);
  if (s.split_column) bits.push(`split ${s.split_column}`);
  return bits.join(' · ');
}

function mlCvSettingsSummary(cv) {
  if (!cv) return 'off';
  return `${cv.method || 'auto'} · ${cv.folds != null ? cv.folds + '-fold' : 'fold'} · ${cv.scoring || 'default'}`;
}

function mlPreprocessingSummary(pre) {
  pre = pre || {};
  const n = pre.numeric || {}, c = pre.categorical || {};
  const nc = (pre.numeric_columns || []).length, cc = (pre.categorical_columns || []).length;
  return `Numeric ${nc} · impute ${n.impute || 'default'} · scaler ${n.scaler || 'none'}; Categorical ${cc} · impute ${c.impute || 'default'} · encoder ${c.encoder || 'default'}`;
}

function mlPreprocessingValue(pre, label) {
  pre = pre || {};
  const n = pre.numeric || {}, c = pre.categorical || {};
  switch (label) {
    case 'Numeric columns': return String((pre.numeric_columns || []).length);
    case 'Numeric impute': return n.impute || 'default';
    case 'Numeric scaler': return n.scaler || 'none';
    case 'Categorical columns': return String((pre.categorical_columns || []).length);
    case 'Categorical impute': return c.impute || 'default';
    case 'Categorical encoder': return c.encoder || 'default';
    default: return '—';
  }
}

function mlPreprocessingRows() {
  return [
    ['Numeric columns', 'Numeric columns'],
    ['Numeric impute', 'Numeric impute'],
    ['Numeric scaler', 'Numeric scaler'],
    ['Categorical columns', 'Categorical columns'],
    ['Categorical impute', 'Categorical impute'],
    ['Categorical encoder', 'Categorical encoder'],
  ];
}

function mlCompareTestMetric(r) {
  const m = r.metrics && r.metrics.test;
  if (!m) return 'n/a (no test metrics)';
  if (r.task === 'classification') {
    const acc = m.accuracy != null ? Number(m.accuracy).toFixed(3) : 'n/a';
    const f1 = m.f1_macro != null ? Number(m.f1_macro).toFixed(3) : 'n/a';
    return `acc ${acc} · f1 ${f1}`;
  }
  const r2 = m.r2 != null ? Number(m.r2).toFixed(3) : 'n/a';
  const rmse = m.rmse != null ? Number(m.rmse).toFixed(3) : 'n/a';
  return `R² ${r2} · RMSE ${rmse}`;
}

function mlCompareCvText(r) {
  const cv = r.metrics && r.metrics.cv;
  if (!cv) return 'no CV';
  return `${mlMetricNum(cv.mean)} ± ${mlMetricNum(cv.std)} (${cv.folds != null ? cv.folds : '?'}-fold)`;
}

function mlCompareSetupRows() {
  return [
    ['Status', (r) => mlExpStatusText(r.status)],
    ['Model', (r) => r.model_family || '—'],
    ['Dataset', (r) => r.dataset || '—'],
    ['Target', (r) => r.target_column || '—'],
    ['Task', (r) => r.task || '—'],
    ['Features', (r) => { const f = r.feature_columns || []; return f.length ? `${f.length} feature${f.length === 1 ? '' : 's'}` : 'All non-target'; }],
    ['Split', (r) => mlSplitSummary(r.split)],
    ['Preprocessing', (r) => mlPreprocessingSummary(r.preprocessing)],
    ['CV settings', (r) => mlCvSettingsSummary(r.cv)],
    ['Seed', (r) => String(r.seed == null ? '—' : r.seed)],
    ['Runtime', (r) => r.runtime_sec == null ? '—' : `${r.runtime_sec}s`],
    ['Test metric', mlCompareTestMetric],
    ['CV result', mlCompareCvText],
  ];
}

function mlCompareTable(rows, rowDefs, highlightDiff) {
  const head = `<tr><th>Field</th>${rows.map((r) =>
    `<th>${mlEsc(r.name || r.experiment_id.slice(0, 12))}<span class="ml-exp-id">${mlEsc(r.experiment_id)}</span></th>`).join('')}</tr>`;
  const body = rowDefs.map(([label, fn]) => {
    const vals = rows.map((r) => String(fn(r) == null ? '—' : fn(r)));
    const diff = highlightDiff && new Set(vals).size > 1;
    return `<tr><th>${mlEsc(label)}</th>${vals.map((v) =>
      `<td class="${diff ? 'ml-diff' : ''}">${mlEsc(v.slice(0, 400))}</td>`).join('')}</tr>`;
  }).join('');
  return `<div class="ml-table-wrap"><table class="ml-table ml-compare-table"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}

function mlCompareMetricsHtml(rows) {
  const groups = new Map();
  rows.forEach((r) => {
    const t = r.task || 'classification';
    if (!groups.has(t)) groups.set(t, []);
    groups.get(t).push(r);
  });
  let h = '';
  for (const [task, group] of groups) {
    const defs = mlMetricDefs(task);
    h += `<div class="ml-compare-metric-group"><h5>${mlEsc(task)} metrics</h5><div class="ml-table-wrap"><table class="ml-table"><thead><tr><th>Metric</th>` +
      group.map((r) => `<th>${mlEsc(r.name || r.experiment_id.slice(0, 12))}</th>`).join('') + `</tr></thead><tbody>`;
    for (const d of defs) {
      h += `<tr><th>${mlEsc(d.label)}</th>${group.map((r) => `<td>${mlMetricCell(r.metrics && r.metrics.test, d.key)}</td>`).join('')}</tr>`;
    }
    h += `<tr class="ml-cv-row"><th>CV mean ± std</th>${group.map((r) => `<td>${mlCompareCvText(r)}</td>`).join('')}</tr>`;
    h += `</tbody></table></div></div>`;
  }
  return h;
}

function mlCompareCvTable(rows) {
  const cvs = rows.map((r) => ({ r, cv: r.metrics && r.metrics.cv }));
  const maxFolds = cvs.reduce((mx, x) => Math.max(mx, x.cv && Array.isArray(x.cv.scores) ? x.cv.scores.length : 0), 0);
  const head = `<tr><th>Fold</th>${rows.map((r) => `<th>${mlEsc(r.name || r.experiment_id.slice(0, 12))}</th>`).join('')}</tr>`;
  if (!maxFolds) {
    return `<div class="ml-table-wrap"><table class="ml-table"><thead>${head}</thead><tbody>` +
      `<tr><th>Mean ± std</th>${cvs.map((x) => `<td>${x.cv ? `${mlMetricNum(x.cv.mean)} ± ${mlMetricNum(x.cv.std)}` : 'no CV'}</td>`).join('')}</tr>` +
      `</tbody></table></div><div class="ml-hint">Individual fold scores are not available in these summaries.</div>`;
  }
  const foldRows = Array.from({ length: maxFolds }, (_, i) => `<tr><th>${i + 1}</th>${rows.map((r) => {
    const s = r.metrics && r.metrics.cv && Array.isArray(r.metrics.cv.scores) ? r.metrics.cv.scores[i] : null;
    return `<td>${s == null ? '—' : mlMetricNum(s)}</td>`;
  }).join('')}</tr>`).join('');
  const summaryRows = `<tr><th>Mean</th>${rows.map((r) => `<td>${r.metrics && r.metrics.cv ? mlMetricNum(r.metrics.cv.mean) : '—'}</td>`).join('')}</tr>` +
    `<tr><th>Std</th>${rows.map((r) => `<td>${r.metrics && r.metrics.cv ? mlMetricNum(r.metrics.cv.std) : '—'}</td>`).join('')}</tr>`;
  return `<div class="ml-table-wrap"><table class="ml-table"><thead>${head}</thead><tbody>${foldRows}${summaryRows}</tbody></table></div>` +
    `<div class="ml-hint">Cross-validation scores are from training folds; mean and standard deviation summarize them.</div>`;
}

function mlCompareHyperparametersTable(rows) {
  const keys = new Set();
  rows.forEach((r) => Object.keys(r.model_params || {}).forEach((k) => keys.add(k)));
  if (!keys.size) return `<div class="ml-hint">No overridden hyperparameters.</div>`;
  const ks = [...keys].sort();
  const head = `<tr><th>Parameter</th>${rows.map((r) => `<th>${mlEsc(r.name || r.experiment_id.slice(0, 12))}</th>`).join('')}</tr>`;
  const body = ks.map((k) => {
    const vals = rows.map((r) => {
      const v = r.model_params && r.model_params[k];
      return v == null ? '—' : (typeof v === 'object' ? mlStableString(v) : String(v));
    });
    const diff = new Set(vals).size > 1;
    return `<tr><th>${mlEsc(k)}</th>${vals.map((v) => `<td class="${diff ? 'ml-diff' : ''}">${mlEsc(v.slice(0, 200))}</td>`).join('')}</tr>`;
  }).join('');
  return `<div class="ml-table-wrap"><table class="ml-table"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}

function mlComparePreprocessingTable(rows) {
  const defs = mlPreprocessingRows().map(([label, key]) => [label, (r) => mlPreprocessingValue(r.preprocessing, key)]);
  return mlCompareTable(rows, defs, true);
}

function mlCompareConfigDetails(rows) {
  return `<div class="ml-compare-exps">` + rows.map((r) => {
    const pre = r.preprocessing || {};
    const split = r.split || {};
    const cv = r.cv || null;
    return `<details class="ml-compare-exp"><summary>${mlEsc(r.name || r.experiment_id.slice(0, 12))} · ${mlEsc(r.model_family || '—')}</summary>
      <div class="ml-config-block"><h5>Setup</h5>
        <div class="ml-config-row"><span>Dataset</span><code>${mlEsc(r.dataset || '—')}</code></div>
        <div class="ml-config-row"><span>Target</span><code>${mlEsc(r.target_column || '—')}</code></div>
        <div class="ml-config-row"><span>Features</span><code>${mlEsc((r.feature_columns || []).length ? `${(r.feature_columns || []).length} features` : 'All non-target')}</code></div>
        <div class="ml-config-row"><span>Seed</span><code>${mlEsc(r.seed == null ? '—' : r.seed)}</code></div>
        <div class="ml-config-row"><span>Runtime</span><code>${mlEsc(r.runtime_sec == null ? '—' : `${r.runtime_sec}s`)}</code></div>
      </div>
      <div class="ml-config-block"><h5>Split</h5><div class="ml-config-value">${mlConfigValue(split)}</div></div>
      <div class="ml-config-block"><h5>Preprocessing</h5><div class="ml-config-value">${mlConfigValue(pre)}</div></div>
      <div class="ml-config-block"><h5>Model &amp; hyperparameters</h5>
        <div class="ml-config-row"><span>Family</span><code>${mlEsc(r.model_family || '—')}</code></div>
        <div class="ml-config-value">${mlConfigValue(r.model_params || {})}</div>
      </div>
      <div class="ml-config-block"><h5>Cross-validation</h5><div class="ml-config-value">${cv ? mlConfigValue(cv) : '<span class="ml-config-nil">Off</span>'}</div></div>
    </details>`;
  }).join('') + `</div>`;
}

function mlCompareHtml(rows) {
  const analysis = mlCompareAnalysis(rows);
  const note = analysis.comparable
    ? `<div class="ml-note ml-note-info">Same dataset, target, task, split and preprocessing. Differences reflect model, hyperparameters, seed and/or CV settings.</div>`
    : `<div class="ml-warn"><i data-lucide="triangle-alert"></i><div><strong>Not directly comparable</strong><span>These experiments differ in ${mlEsc(analysis.reasons.join(', '))}. Metrics are shown side-by-side for reference; do not rank these runs.</span></div></div>`;
  return `<div class="ml-compare">
    <div class="ml-compare-head"><div><h4>Experiment comparison</h4><span class="ml-hint">${rows.length} experiments · no ranking — factual side-by-side only</span></div></div>
    ${note}
    <div class="ml-compare-section"><h5>At a glance</h5>${mlCompareTable(rows, mlCompareSetupRows(), true)}</div>
    <div class="ml-compare-section"><h5>Test metrics</h5>${mlCompareMetricsHtml(rows)}</div>
    <div class="ml-compare-section"><h5>Cross-validation</h5>${mlCompareCvTable(rows)}</div>
    <details class="ml-compare-details"><summary>Configuration details</summary>
      <div class="ml-compare-section"><h5>Hyperparameters</h5>${mlCompareHyperparametersTable(rows)}</div>
      <div class="ml-compare-section"><h5>Preprocessing differences</h5>${mlComparePreprocessingTable(rows)}</div>
      <div class="ml-compare-section"><h5>Per-experiment configuration</h5>${mlCompareConfigDetails(rows)}</div>
      <details class="ml-compare-raw"><summary>Raw compare data</summary>${rows.map((r) =>
        `<div class="ml-raw-experiment"><strong>${mlEsc(r.name || r.experiment_id.slice(0, 12))}</strong><pre>${mlEsc(JSON.stringify(r, null, 2))}</pre></div>`).join('')}</details>
    </details>
  </div>`;
}

async function mlCompareSelected() {
  const box = document.getElementById('ml-compare');
  if (!box) return;
  if (mlPanelSelected.length < 2) {
    box.innerHTML = `<div class="ml-hint">Select at least two experiments to compare (no ranking — factual side-by-side only).</div>`;
    return;
  }
  box.innerHTML = `<em>Loading…</em>`;
  try {
    const data = await mlApi(`/api/ml/experiments/compare?ids=${mlPanelSelected.map(encodeURIComponent).join(',')}`);
    const rows = data.experiments || [];
    if (rows.length < 2) {
      box.innerHTML = `<div class="ml-hint">At least two experiments are required for comparison.</div>`;
      return;
    }
    box.innerHTML = mlCompareHtml(rows);
  } catch (e) {
    box.innerHTML = `<div class="ml-error">${mlEsc(e.message)}</div>`;
  }
}