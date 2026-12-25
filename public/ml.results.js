/* Module 4 · Results — evaluation, prediction, metric formatting and chart rendering.
   Loaded after ml.pipeline.js; globals are shared with the other classic scripts. */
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
