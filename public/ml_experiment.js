/* Compatibility entry + integration layer — cell registry, buildMlCellElement and
   mlRunCell dispatch. Implementation lives in ml.shared.js, ml.dataset.js,
   ml.pipeline.js, ml.results.js and ml.experiments.js. Loaded last, before
   dashboard-app.js; all entry points remain globals for inline onclick handlers. */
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
  const actionsHtml = mlPollActionsHtml(cell);
  if (actionsHtml) {
    const actions = document.createElement('div');
    actions.className = 'ml-cell-actions-slot';
    actions.innerHTML = actionsHtml;
    div.appendChild(actions);
  }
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
