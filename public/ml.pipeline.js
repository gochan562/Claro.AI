/* Module 3 · Pipeline configuration — split, preprocessing, predictor configuration,
   training/polling and evaluation orchestration.
   Loaded after ml.dataset.js; globals are shared with the other classic scripts. */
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
function mlPreprocessTarget(cell) {
  const ds = cell && cell.ml ? mlFindCell(cell.ml.dataset_cell_id) : null;
  return ds && ds.ml.target_column ? String(ds.ml.target_column) : '';
}

function mlFilterPreprocessColumns(cell, cols) {
  const t = mlPreprocessTarget(cell);
  return (cols || []).filter((c) => c !== t);
}

// Remove old/new target columns from every preprocess cell bound to this
// dataset so a stale target can never remain selected as a feature.
function mlRefreshPreprocessTargets(datasetCellId, oldTarget, newTarget) {
  if (!datasetCellId) return false;
  const nb = mlActiveNotebook();
  if (!nb || !Array.isArray(nb.cells)) return false;
  const drop = new Set([oldTarget, newTarget].map((t) => String(t || '')).filter(Boolean));
  let changed = false;
  for (const cell of nb.cells) {
    if (!cell.ml || cell.ml.kind !== 'preprocess' ||
        String(cell.ml.dataset_cell_id) !== String(datasetCellId)) continue;
    const nBefore = cell.ml.numeric_columns || [];
    const cBefore = cell.ml.categorical_columns || [];
    const lBefore = (cell.ml.numeric && cell.ml.numeric.log_columns) || [];
    const nAfter = nBefore.filter((c) => !drop.has(String(c)));
    const cAfter = cBefore.filter((c) => !drop.has(String(c)));
    const lAfter = lBefore.filter((c) => !drop.has(String(c)));
    if (nAfter.join('\u0000') !== nBefore.join('\u0000') ||
        cAfter.join('\u0000') !== cBefore.join('\u0000') ||
        lAfter.join('\u0000') !== lBefore.join('\u0000')) {
      cell.ml.numeric_columns = nAfter;
      cell.ml.categorical_columns = cAfter;
      cell.ml.numeric = Object.assign({}, cell.ml.numeric, { log_columns: lAfter });
      changed = true;
    }
  }
  if (changed) mlSaveAndRender();
  return changed;
}

function mlPreprocessBody(cell) {
  const m = cell.ml;
  const ds = mlFindCell(m.dataset_cell_id);
  const prof = ds && ds.ml.profile;
  const target = ds && ds.ml.target_column ? String(ds.ml.target_column) : '';
  const numsAll = prof ? prof.numeric_columns || [] : [];
  const catsAll = prof ? prof.categorical_columns || [] : [];
  const nums = target ? numsAll.filter((c) => c !== target) : numsAll;
  const cats = target ? catsAll.filter((c) => c !== target) : catsAll;
  const logCols = (m.numeric.log_columns || []).filter((c) => c !== target);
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
      <div class="ml-col-group-head"><strong>Numeric</strong><span class="ml-hint">${nums.length} columns${target ? ' (target excluded)' : ''}</span></div>
      <div class="ml-row">
        <label>Impute ${mlSelect('num_impute', [['median', 'median'], ['mean', 'mean'], ['most_frequent', 'most frequent'], ['constant', 'constant 0']], m.numeric.impute)}</label>
        <label>Scaler ${mlSelect('num_scaler', [['standard', 'StandardScaler'], ['minmax', 'MinMaxScaler'], ['none', 'none']], m.numeric.scaler)}</label>
      </div>
      <div class="ml-cols">${colChecks(nums, 'num', m.numeric_columns)}</div>
      <div class="ml-sub">Log transform: ${nums.length ? nums.map((c) => `<label class="ml-check"><input type="checkbox" data-ml-coll="log" value="${mlEsc(c)}"${(logCols.includes(c)) ? ' checked' : ''}> log(${mlEsc(c)})</label>`).join('') : '<em class="ml-hint">none</em>'}</div>
      <div class="ml-field-hint">Impute fills missing values (median/mean/most frequent/constant). Scaler rescales numeric columns; log transform reduces skew for positive values. Feature selection is the checkbox list — uncheck columns to drop them.</div>
    </div>
    <div class="ml-col-group">
      <div class="ml-col-group-head"><strong>Categorical</strong><span class="ml-hint">${cats.length} columns${target ? ' (target excluded)' : ''}</span></div>
      <div class="ml-row">
        <label>Impute ${mlSelect('cat_impute', [['most_frequent', 'most frequent'], ['constant', '"missing"']], m.categorical.impute)}</label>
        <label>Encoder ${mlSelect('cat_encoder', [['onehot', 'OneHotEncoder'], ['ordinal', 'OrdinalEncoder']], m.categorical.encoder)}</label>
      </div>
      <div class="ml-cols">${colChecks(cats, 'cat', m.categorical_columns)}</div>
      <div class="ml-field-hint">Most frequent fills missing categories; constant uses the literal "missing". OneHot creates a column per category; Ordinal assigns ordered integers. Feature selection is the checkbox list.</div>
    </div>
  </div>
  ${target ? `<div class="ml-field-hint">Target <strong>${mlEsc(target)}</strong> is excluded from Numeric/Categorical selection and log transforms; it is used only as the estimator's y.</div>` : ''}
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
  cell.ml.numeric_columns = mlFilterPreprocessColumns(cell, mlReadColl(cellId, 'num'));
  cell.ml.categorical_columns = mlFilterPreprocessColumns(cell, mlReadColl(cellId, 'cat'));
  cell.ml.numeric = {
    impute: f.num_impute || 'median', impute_value: 0,
    scaler: f.num_scaler || 'standard',
    log_columns: mlFilterPreprocessColumns(cell, mlReadColl(cellId, 'log')),
  };
  cell.ml.categorical = {
    impute: f.cat_impute || 'most_frequent', impute_value: 'missing',
    encoder: f.cat_encoder || 'onehot',
  };
  mlSaveAndRender();
}

function mlPipelineSummary(cell) {
  const m = cell.ml;
  const target = mlPreprocessTarget(cell);
  const keep = (cols) => (cols || []).filter((c) => c !== target);
  const nums = keep(m.numeric_columns);
  const cats = keep(m.categorical_columns);
  const logs = keep(m.numeric.log_columns);
  const parts = [];
  if (nums.length) {
    parts.push(`numeric [${nums.join(', ')}]: impute=${m.numeric.impute}, scaler=${m.numeric.scaler}` +
      (logs.length ? `, log(${logs.join(', ')})` : ''));
  }
  if (cats.length) {
    parts.push(`categorical [${cats.join(', ')}]: impute=${m.categorical.impute}, encoder=${m.categorical.encoder}`);
  }
  return parts.length ? parts.join('; ') : 'passthrough (no transformations)';
}

function mlPreprocessPayload(cell) {
  const m = cell.ml;
  return {
    numeric_columns: mlFilterPreprocessColumns(cell, m.numeric_columns),
    categorical_columns: mlFilterPreprocessColumns(cell, m.categorical_columns),
    numeric: Object.assign({}, m.numeric,
      { log_columns: mlFilterPreprocessColumns(cell, m.numeric.log_columns) }),
    categorical: m.categorical,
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
    ${m.last_progress ? `<div class="ml-hint">Last progress: ${mlEsc(m.last_progress)}</div>` : ''}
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
    if (data.max_runtime_ms) cell.ml.max_runtime_ms = data.max_runtime_ms;
    cell.ml.last_progress = '';
    cell.ml.poll_resumable = false;
    mlSaveAndRender();
    await mlPollExperiment(cellId, data.experiment_id, {
      maxRuntimeMs: data.max_runtime_ms || cell.ml.max_runtime_ms || undefined,
    });
  } catch (e) {
    mlSetStatus(cell, 'error', e.message);
  }
}

const ML_POLL_INTERVAL_MS = 2000;
const ML_POLL_DEFAULT_MAX_MS = 15 * 60 * 1000;

function mlCancelPolling(cellId) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  cell.ml.poll_token = null;
}

function mlStopPolling(cellId, message) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  mlCancelPolling(cellId);
  cell.ml.poll_resumable = false;
  cell.ml.status = 'working';
  cell.ml.error = message || 'Polling stopped by user. The experiment may still be running; check Experiments or resume polling.';
  mlSaveAndRender();
}

function mlResumePolling(cellId, opts) {
  const cell = mlFindCell(cellId);
  if (!cell) return;
  const expId = cell.ml.experiment_id;
  if (!expId) { mlSetStatus(cell, 'error', 'No experiment to resume.'); return; }
  mlCancelPolling(cellId);
  cell.ml.poll_resumable = false;
  cell.ml.error = '';
  cell.ml.status = 'working';
  return mlPollExperiment(cellId, expId, Object.assign({
    maxRuntimeMs: cell.ml.max_runtime_ms || ML_POLL_DEFAULT_MAX_MS,
    firstDelayMs: 0,
  }, opts || {}));
}

// Async poll loop. Polls until a terminal state or the backend runtime
// deadline; on deadline/repeated network errors it does NOT mark the
// experiment failed — it offers explicit resume and leaves the backend status
// untouched.
async function mlPollExperiment(cellId, expId, opts) {
  opts = opts || {};
  const api = opts.api || mlApi;
  const sleep = opts.sleep || ((ms) => new Promise((r) => setTimeout(r, ms)));
  const now = opts.now || Date.now;
  const intervalMs = opts.intervalMs || ML_POLL_INTERVAL_MS;
  const maxBackoffMs = opts.maxBackoffMs || 10000;
  const cell = mlFindCell(cellId);
  if (!cell) return;
  mlCancelPolling(cellId);
  const token = { cellId, expId };
  cell.ml.poll_token = token;
  const maxMs = opts.maxRuntimeMs || cell.ml.max_runtime_ms || ML_POLL_DEFAULT_MAX_MS;
  const deadline = opts.deadline || (now() + maxMs);
  let lastProgress = cell.ml.last_progress || '';
  let errors = 0;
  let stopped = false;
  const isCurrent = () => !stopped && cell.ml.poll_token === token;
  const stop = (msg) => {
    if (stopped) return;
    stopped = true;
    cell.ml.poll_token = null;
    if (msg) { cell.ml.error = msg; mlSaveAndRender(); }
  };

  if (opts.firstDelayMs) await sleep(opts.firstDelayMs);
  while (isCurrent()) {
    const cur = mlFindCell(cellId);
    if (!cur) { stop(); return; } // left the workflow
    if (cur.ml.status !== 'working') { stop(); return; } // terminal/user-cancelled
    if (now() >= deadline) {
      cur.ml.poll_resumable = true;
      cur.ml.error = `Still running (last progress: ${lastProgress || 'n/a'}). ` +
        'The polling window ended; the experiment may still finish. Use Resume polling or check Experiments.';
      mlSaveAndRender();
      return;
    }
    await sleep(intervalMs);
    if (!isCurrent()) return;
    const cur2 = mlFindCell(cellId);
    if (!cur2 || cur2.ml.status !== 'working') { stop(); return; }
    try {
      const rec = await api(`/api/ml/experiments/${expId}`);
      errors = 0;
      const prevProgress = lastProgress;
      lastProgress = rec.last_progress || lastProgress;
      cur2.ml.last_progress = lastProgress;
      if (rec.status === 'finished') {
        cur2.ml.status = 'ready';
        cur2.ml.last_metrics = rec.metrics;
        cur2.ml.error = '';
        cur2.ml.poll_resumable = false;
        mlSaveAndRender();
        return;
      }
      if (rec.status === 'failed') {
        cur2.ml.status = 'error';
        cur2.ml.error = rec.error || 'Experiment failed.';
        cur2.ml.poll_resumable = false;
        mlSaveAndRender();
        return;
      }
      cur2.ml.status = 'working';
      cur2.ml.error = '';
      if (lastProgress && lastProgress !== prevProgress) mlSaveAndRender();
    } catch (e) {
      errors += 1;
      cur2.ml.last_poll_error = e.message;
      if (errors >= 3) {
        cur2.ml.poll_resumable = true;
        cur2.ml.error = `Could not reach the server while polling (${e.message}). ` +
          'The experiment status is unchanged. Use Resume polling or check Experiments.';
        mlSaveAndRender();
        return;
      }
      await sleep(Math.min(maxBackoffMs, 1000 * errors));
      if (!isCurrent()) return;
    }
  }
}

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