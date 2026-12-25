/* Module 2 · Dataset — uploads, Hugging Face selection, profiling and data exploration.
   Loaded after ml.shared.js; globals are shared with the other classic scripts. */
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
    const oldTarget = cell.ml.target_column ? String(cell.ml.target_column) : '';
  const newTarget = data.profile.columns[0] || '';
  Object.assign(cell.ml, {
    filename: file.name, workspace_id: data.workspace_id,
    profile: data.profile,
    target_column: newTarget,
    feature_columns: null,
    view: { drop_columns: [], filters: [], sample: {} },
  });
  if (oldTarget !== newTarget && typeof mlRefreshPreprocessTargets === 'function') {
    mlRefreshPreprocessTargets(cellId, oldTarget, newTarget);
  }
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
    const oldTarget = cell.ml.target_column ? String(cell.ml.target_column) : '';
  const newTarget = data.profile.columns[0] || '';
  Object.assign(cell.ml, {
    dataset_id, hf_config: cfgSel || cell.ml.hf_config || '',
    hf_split: splitSel || cell.ml.hf_split || '',
    hf_title: (info && (info.title || info.name)) || cell.ml.hf_title || '',
    workspace_id: data.workspace_id, profile: data.profile,
    target_column: newTarget,
    feature_columns: null,
    view: { drop_columns: [], filters: [], sample: {} },
  });
  if (oldTarget !== newTarget && typeof mlRefreshPreprocessTargets === 'function') {
    mlRefreshPreprocessTargets(cellId, oldTarget, newTarget);
  }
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
  const oldTarget = cell.ml.target_column ? String(cell.ml.target_column) : '';
  const newTarget = f.target_column || '';
  cell.ml.target_column = newTarget;
  cell.ml.feature_columns = explicit;
  if (oldTarget !== newTarget && typeof mlRefreshPreprocessTargets === 'function') {
    mlRefreshPreprocessTargets(cellId, oldTarget, newTarget);
  }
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