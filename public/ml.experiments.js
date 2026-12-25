/* Module 5 · Experiment management — history, detail views, reruns, cloning,
   renaming, deletion and comparisons. */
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
  const seed = rec.seed != null ? rec.seed : (cfg.seed != null ? cfg.seed : null);
  const sha = rec.dataset && rec.dataset.sha256;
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
        ${seed != null ? `<span><span>Seed</span>${mlEsc(seed)}</span>` : ''}
        ${sha ? `<span><span>Fingerprint</span>${mlEsc(mlShortSha(sha))}</span>` : ''}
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

function mlFmtBytes(n) {
  if (!Number.isFinite(n)) return '';
  if (n < 1024) return n + ' B';
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
  return (n / 1024 / 1024).toFixed(1) + ' MB';
}

function mlShortSha(s) {
  const t = String(s || '');
  return t.length > 19 ? t.slice(0, 12) + '…' + t.slice(-8) : t;
}

// Renders only metadata that the Python runner recorded and the backend
// verified on disk. Older records without these fields show explicit
// "not recorded" fallbacks rather than inventing values.
function mlReproBlock(rec, cfg) {
  const ds = (rec && rec.dataset) || {};
  const split = (rec && rec.split) || {};
  const counts = split.counts || {};
  const countText = Object.keys(counts).length
    ? Object.entries(counts).map(([k, v]) => `${mlEsc(k)} ${v}`).join(' · ')
    : '<span class="ml-config-nil">not recorded</span>';
  const notes = Array.isArray(split.notes) && split.notes.length
    ? `<div class="ml-config-row"><span>Split notes</span><div class="ml-config-value">${mlEsc(split.notes.join(' · '))}</div></div>`
    : '';
  const arts = (rec && rec.available_artifacts) || (rec && rec.artifacts) || [];
  const artHtml = Array.isArray(arts) && arts.length
    ? `<div class="ml-config-value">${arts.map((a) => {
        const name = typeof a === 'string' ? a : a.name;
        const size = typeof a === 'object' && a.bytes != null ? ` (${mlFmtBytes(a.bytes)})` : '';
        return `<div class="ml-config-row"><span>Artifact</span><code>${mlEsc(name)}${size}</code></div>`;
      }).join('')}</div>`
    : `<div class="ml-hint">No artifacts recorded.</div>`;
  const sw = (rec && rec.software) || {};
  const swText = Object.keys(sw).length
    ? Object.entries(sw).map(([k, v]) => `${mlEsc(k)} ${mlEsc(v)}`).join(' · ')
    : '<span class="ml-config-nil">not recorded</span>';
  const usedParams = (rec && rec.model_params) || (cfg.model && cfg.model.params) || {};
  return `<div class="ml-config-block"><h5>Reproducibility &amp; artifacts</h5>
    <div class="ml-config-row"><span>Dataset fingerprint</span><code>${mlEsc(ds.sha256 ? mlShortSha(ds.sha256) + (ds.sha256.length > 19 ? ' (full in raw JSON)' : '') : 'not recorded')}</code></div>
    <div class="ml-config-row"><span>Dataset source</span><code>${mlEsc(ds.source || ds.source_name || '—')}</code></div>
    <div class="ml-config-row"><span>Dataset dimensions</span><code>${ds.rows != null ? `${ds.rows} rows` : 'rows not recorded'} · ${Array.isArray(ds.columns) ? ds.columns.length : '—'} columns</code></div>
    <div class="ml-config-row"><span>Split counts</span><div class="ml-config-value">${countText}</div></div>
    ${notes}
    <div class="ml-config-row"><span>Preprocessing summary</span><div class="ml-config-value">${mlEsc((rec && rec.preprocessing_summary) || 'not recorded')}</div></div>
    <div class="ml-config-row"><span>Used model parameters</span><div class="ml-config-value">${mlConfigValue(usedParams)}</div></div>
    <div class="ml-config-row"><span>Cross-validation result</span><div class="ml-config-value">${rec && rec.cv ? mlConfigValue({ method: rec.cv.method, folds: rec.cv.folds, scoring: rec.cv.scoring, mean: rec.cv.mean, std: rec.cv.std }) : '<span class="ml-config-nil">not recorded / off</span>'}</div></div>
    <div class="ml-config-row"><span>Search result</span><div class="ml-config-value">${rec && rec.search && rec.search.best_params ? mlConfigValue({ method: rec.search.method, best_params: rec.search.best_params, trials: (rec.search.trials || []).length }) : '<span class="ml-config-nil">not recorded / off</span>'}</div></div>
    <div class="ml-config-row"><span>Runtime</span><code>${rec && rec.runtime_sec != null ? mlEsc(rec.runtime_sec + 's') : 'not recorded'}</code></div>
    <div class="ml-config-row"><span>Software</span><div class="ml-config-value">${swText}</div></div>
    <div class="ml-config-row"><span>Artifacts</span>${artHtml}</div>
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
  return `${mlReproBlock(rec, cfg)}<div class="ml-config-grid">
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
    ['Dataset fingerprint', (r) => r.dataset_sha256 ? `${mlShortSha(r.dataset_sha256)}${r.dataset_rows != null ? ` · ${r.dataset_rows} rows` : ''}` : 'not recorded'],
    ['Target', (r) => r.target_column || '—'],
    ['Task', (r) => r.task || '—'],
    ['Features', (r) => { const f = r.feature_columns || []; return f.length ? `${f.length} feature${f.length === 1 ? '' : 's'}` : 'All non-target'; }],
    ['Split', (r) => mlSplitSummary(r.split)],
    ['Preprocessing', (r) => r.preprocessing_summary || mlPreprocessingSummary(r.preprocessing)],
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
        <div class="ml-config-row"><span>Fingerprint / rows</span><code>${mlEsc(r.dataset_sha256 ? `${mlShortSha(r.dataset_sha256)} · ${r.dataset_rows != null ? r.dataset_rows + ' rows' : 'rows n/a'}` : 'not recorded')}</code></div>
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