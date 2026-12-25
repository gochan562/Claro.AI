'use strict';

/**
 * Classical-ML experiment backend for Claro.AI (local tabular workflows).
 *
 * Separate from training_backend.js (Hugging Face fine-tuning) on purpose:
 * different engine (local sklearn via ml/experiment_runner.py), different
 * store (ml_experiments/), different lifecycle. Single-user, no auth —
 * same architecture as the rest of the app.
 *
 * CPU only. Structured configs only — never arbitrary code. All child
 * processes run the repo's own ml/* scripts with validated JSON args.
 */

const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const childProcess = require('child_process');
const { promisify } = require('util');

const execFileAsync = promisify(childProcess.execFile);

// ── Resource limits (env overrides) ──
const ML_MAX_DATASET_BYTES = parseInt(process.env.ML_MAX_DATASET_BYTES || String(10 * 1024 * 1024), 10);
const ML_MAX_DATASET_ROWS = parseInt(process.env.ML_MAX_DATASET_ROWS || '50000', 10);
const ML_MAX_FEATURES = parseInt(process.env.ML_MAX_FEATURES || '200', 10);
const ML_MAX_TRAIN_TIME_SEC = parseInt(process.env.ML_MAX_TRAIN_TIME_SEC || '600', 10);
const ML_TRAIN_TIMEOUT_GRACE_SEC = parseInt(process.env.ML_TRAIN_TIMEOUT_GRACE_SEC || '60', 10);
const ML_MAX_CV_FOLDS = parseInt(process.env.ML_MAX_CV_FOLDS || '10', 10);
const ML_MAX_SEARCH_TRIALS = parseInt(process.env.ML_MAX_SEARCH_TRIALS || '30', 10);
const ML_MAX_PREDICT_ROWS = parseInt(process.env.ML_MAX_PREDICT_ROWS || '5000', 10);
const ML_MAX_ARTIFACT_BYTES = parseInt(process.env.ML_MAX_ARTIFACT_BYTES || String(200 * 1024 * 1024), 10);
// Concurrent long-running experiment jobs (train/rerun). Single-user default:
// one training process at a time. Raise via env if the host has capacity; 0/negative
// clamp to 1. Predictions are short-lived execFile calls and are not held here.
const ML_MAX_CONCURRENT_EXPERIMENTS = Math.max(1, parseInt(process.env.ML_MAX_CONCURRENT_EXPERIMENTS || '1', 10) || 1);
// Opt-in retention (days) for finished/failed experiments. 0 (default) = disabled:
// no automatic deletion. Deletion only happens via an explicit retention request.
const ML_EXPERIMENT_RETENTION_DAYS = (() => {
  const raw = parseFloat(process.env.ML_EXPERIMENT_RETENTION_DAYS || '0');
  return Number.isFinite(raw) && raw > 0 ? raw : 0;
})();

const CLASSIFICATION_MODELS = ['LogisticRegression', 'DecisionTreeClassifier',
  'RandomForestClassifier', 'GradientBoostingClassifier', 'HistGradientBoostingClassifier',
  'SVC', 'KNeighborsClassifier', 'GaussianNB'];
const REGRESSION_MODELS = ['LinearRegression', 'Ridge', 'Lasso',
  'DecisionTreeRegressor', 'RandomForestRegressor', 'GradientBoostingRegressor',
  'HistGradientBoostingRegressor', 'SVR', 'KNeighborsRegressor'];
const TASKS = ['classification', 'regression'];
const SPLIT_STRATEGIES = ['train_test', 'train_val_test', 'official', 'time'];
const CV_METHODS = ['auto', 'kfold', 'stratified', 'group', 'time', 'none'];
const SEARCH_METHODS = ['none', 'grid', 'random'];

// ── Job / experiment store (in-memory; durable copy in experiment.json) ──
const experiments = new Map(); // exp_id -> record
const activeExperimentRuns = new Set(); // slots held by live training processes

function _now() { return Date.now(); }
function _genWsId() { return 'mlw_' + crypto.randomBytes(6).toString('hex'); }
function _genExpId() { return 'exp_' + crypto.randomBytes(6).toString('hex'); }

function _err(message, code, status) {
  return Object.assign(new Error(message), { code, status: status || 400 });
}

function _isValidId(v, prefix) {
  return typeof v === 'string' && new RegExp(`^${prefix}_[a-f0-9]{12}$`).test(v);
}

// Derived server-side from ids only — never from client paths.
function _safeMlDir(kind, id) {
  const base = kind === 'ws' ? 'ml_workspaces' : 'ml_experiments';
  const prefix = kind === 'ws' ? 'mlw' : 'exp';
  if (!_isValidId(id, prefix)) throw _err(`Invalid id: ${id}`, 'bad_request', 400);
  const dir = path.resolve(path.join(__dirname, base, id));
  const root = path.resolve(path.join(__dirname, base));
  if (dir !== root && !dir.startsWith(root + path.sep)) {
    throw _err('Invalid artifact path', 'bad_request', 400);
  }
  return dir;
}

function _pythonBin() { return process.env.PYTHON_BIN || 'python3'; }

async function _runPython(args, { timeoutMs = 60000, maxBuffer = 8 * 1024 * 1024 } = {}) {
  // Always resolves with full process telemetry — never rejects on non-zero
  // exit. Only a spawn failure itself (missing binary, EACCES) rejects.
  // Callers MUST parse the structured JSON line themselves so Python-side
  // _fail() payloads (type/error/code) survive instead of becoming opaque
  // exec errors.
  try {
    const { stdout, stderr } = await execFileAsync(_pythonBin(), args,
      { cwd: __dirname, timeout: timeoutMs, maxBuffer });
    return { stdout: String(stdout || ''), stderr: String(stderr || ''),
             code: 0, signal: null, timedOut: false };
  } catch (err) {
    if (err && (err.code === 'ENOENT' || err.code === 'EACCES')) throw err;
    const message = String((err && err.message) || '');
    return {
      stdout: String((err && err.stdout) || ''),
      stderr: String((err && err.stderr) || ''),
      code: typeof (err && err.code) === 'number' ? err.code : null,
      signal: (err && err.signal) || null,
      timedOut: !!(err && (err.killed || err.code === 'ETIMEDOUT' || /timed out|ETIMEDOUT/i.test(message))),
    };
  }
}

function _mlStatusFor(code) {
  switch (code) {
    case 'bad_request': case 'hf_config_not_found': case 'hf_split_not_found':
    case 'dataset_too_large':
      return 400;
    case 'not_found': case 'hf_dataset_not_found':
      return 404;
    case 'hf_auth_error':
      return 401;
    case 'rate_limited': case 'hf_rate_limited':
      return 429;
    case 'hf_dependency_error': case 'hf_conversion_error':
      return 500;
    case 'hf_timeout':
      return 504;
    case 'hf_streaming_unsupported':
      return 400;
    case 'missing_artifact':
      return 404;
    default:
      return 502;
  }
}

// Parse a completed Python run into its result payload, or throw a mapped
// error. Structured {type:'error', error, code} payloads keep their code;
// crashes without JSON keep prior behavior (generic prefix + 502) while
// the tail of stderr goes to the server log only (never the UI).
function _throwPythonResult(run, { prefix, defaultCode = 'ingest_error' } = {}) {
  const payload = _lastJsonLine(run.stdout);
  if (payload && payload.type === 'result') return payload;
  const mkError = (message, code) => {
    const err = _err(message, code, _mlStatusFor(code));
    const pub = _publicDiagnostics(payload && payload.diagnostics);
    if (pub) {
      err.diagnostics = pub;
    } else {
      // Python crashed before reporting (or non-JSON output): synthesize
      // minimal diagnostics from run telemetry + local free space so the
      // failure is never fully opaque. Raw stderr never reaches the client
      // here — only a bare exception TYPE NAME if the crash's last stderr
      // line is exactly one (e.g. 'MemoryError'); full stderr stays in the
      // server log.
      const stderrLines = String(run.stderr || '').trim().split('\n').filter(Boolean);
      const lastLine = stderrLines[stderrLines.length - 1] || '';
      const typeMatch = lastLine.match(/^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt|Exit))\s*:?\s*$/);
      err.diagnostics = _publicDiagnostics({
        error_type: run.timedOut ? 'SubprocessTimeout' : 'SubprocessCrash',
        error_message: run.timedOut ? 'python subprocess timed out'
          : `python exit=${run.code} signal=${run.signal}`,
        root_cause_type: run.timedOut ? 'timeout'
          : (typeMatch ? typeMatch[1] : (payload ? 'no_json_result' : 'python_crash')),
        root_cause_message: run.timedOut ? 'subprocess timeout'
          : (typeMatch ? typeMatch[1] : ''),
        failing_operation: 'python_subprocess',
        paths: [path.join(__dirname, 'ml_workspaces')],
        disk: _localDiskDiagnostics([path.join(__dirname, 'ml_workspaces')]),
      });
    }
    // Full (unsanitized) diagnostics + stderr belong in the server log only.
    if (payload && payload.diagnostics) {
      console.error(`[ML-DIAG] ${JSON.stringify(payload.diagnostics)}`);
    }
    return err;
  };
  if (payload && payload.type === 'error') {
    const code = payload.code || defaultCode;
    throw mkError(`${prefix}: ${payload.error}`, code);
  }
  if (run.timedOut) {
    throw mkError(`${prefix}: Python process timed out.`, defaultCode);
  }
  console.error(`[ML-HF] python exit=${run.code} signal=${run.signal} stderr=${String(run.stderr).slice(-2000)}`);
  const suffix = run.code !== 0 && run.code !== null ? ` (exit ${run.code})` : '';
  throw mkError(`${prefix}: no result${suffix}`, defaultCode);
}

function _lastJsonLine(stdout) {
  const lines = String(stdout || '').trim().split('\n');
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    if (line.startsWith('{') && line.endsWith('}')) {
      try { return JSON.parse(line); } catch (_) { /* keep scanning */ }
    }
  }
  return null;
}

// ── Structured ingestion diagnostics ─────────────────────────────────────
// Python emits an ALLOWLIST-built `diagnostics` object in structured error
// payloads (types, messages, relevant paths, statvfs free space, failing
// operation). The browser receives only fields that survive this sanitizer:
// no environment variables, no tokens, no raw stderr, no tracebacks. Full
// detail stays in the server log via console (the server's logger).

function _scrubSecrets(s) {
  // Redact anything token-shaped before it can leave the process.
  return String(s)
    .replace(/Bearer\s+\S+/gi, 'Bearer (redacted)')
    .replace(/hf_[A-Za-z0-9]{16,}/g, 'hf_***(redacted)')
    .replace(/github_pat_[A-Za-z0-9_]{16,}/g, 'github_pat_***(redacted)')
    .replace(/gh[pousr]_[A-Za-z0-9]{16,}/g, 'gh_***(redacted)')
    .replace(/sk-[A-Za-z0-9_-]{16,}/g, 'sk-***(redacted)');
}

function _scrubText(v) { return _scrubSecrets(String(v)).slice(0, 400); }

function _publicDiagnostics(d) {
  if (!d || typeof d !== 'object') return undefined;
  const ALLOW = ['error_type', 'error_message', 'root_cause_type',
    'root_cause_message', 'failing_operation', 'errno', 'os_error'];
  const out = {};
  for (const k of ALLOW) {
    if (d[k] === undefined || d[k] === null) continue;
    out[k] = typeof d[k] === 'number' ? d[k] : _scrubText(d[k]);
  }
  for (const k of ['paths', 'disk']) {
    if (!Array.isArray(d[k])) continue;
    out[k] = d[k].slice(0, 8).map(v => typeof v === 'string'
      ? _scrubText(v) : (v && typeof v === 'object' ? v : String(v)));
  }
  return Object.keys(out).length ? out : undefined;
}

// Free-space snapshot (Node's statfs — the statvfs equivalent) for paths
// Node owns, used when Python crashed before it could report diagnostics.
function _localDiskDiagnostics(paths) {
  const disk = [];
  for (const p of paths.slice(0, 4)) {
    try {
      const st = fs.statfsSync(p);
      disk.push({ path: p, free_bytes: Number(st.bavail) * Number(st.bsize),
                  total_bytes: Number(st.blocks) * Number(st.bsize) });
    } catch (_) {
      disk.push({ path: p, statvfs_error: 'unavailable' });
    }
  }
  return disk;
}

// ── Validation (structural; Python re-validates semantics) ──
function _nonEmptyString(v, name) {
  const s = String(v == null ? '' : v).trim();
  if (!s) throw _err(`${name} is required.`, 'bad_request', 400);
  return s;
}

function _optInt(v, name, lo, hi, def) {
  if (v === '' || v == null) return def;
  const n = Number(v);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < lo || n > hi) {
    throw _err(`${name} must be an integer ${lo}..${hi}.`, 'bad_request', 400);
  }
  return n;
}

function _optFloat(v, name, lo, hi, def) {
  if (v === '' || v == null) return def;
  const n = Number(v);
  if (!Number.isFinite(n) || n < lo || n > hi) {
    throw _err(`${name} must be a number ${lo}..${hi}.`, 'bad_request', 400);
  }
  return n;
}

function validateDatasetUpload(body) {
  if (!body || typeof body !== 'object') throw _err('Request body must be an object.', 'bad_request', 400);
  const filename = _nonEmptyString(body.filename, 'filename').slice(0, 200);
  if (!/\.(csv|tsv|tab|json)$/i.test(filename)) {
    throw _err('Only .csv, .tsv and .json uploads are supported.', 'bad_request', 400);
  }
  const content = body.content == null ? '' : String(body.content);
  const nbytes = Buffer.byteLength(content, 'utf8');
  if (nbytes === 0) throw _err('Uploaded file is empty.', 'bad_request', 400);
  if (nbytes > ML_MAX_DATASET_BYTES) {
    throw _err(`Dataset too large: ${nbytes} bytes (limit ${ML_MAX_DATASET_BYTES}).`, 'bad_request', 400);
  }
  return { filename, content };
}

function validateHfDataset(body) {
  if (!body || typeof body !== 'object') throw _err('Request body must be an object.', 'bad_request', 400);
  const dataset_id = _nonEmptyString(body.dataset_id || body.datasetId, 'dataset_id');
  if (!/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(dataset_id)) {
    throw _err(`Invalid dataset_id: ${dataset_id}. Use owner/name.`, 'bad_request', 400);
  }
  const split = body.split == null || body.split === '' ? null : String(body.split).slice(0, 64);
  const config = body.config == null || body.config === '' ? null : String(body.config).slice(0, 200);
  return { dataset_id, split, config };
}

// ── Hugging Face Hub dataset discovery (metadata only, never contents) ──
// Fixed upstream bases only — the client sends structured params, never URLs.
const HF_HUB_API = 'https://huggingface.co/api/datasets';
const HF_SPLITS_API = 'https://datasets-server.huggingface.co/splits';
const HF_SEARCH_TTL_MS = 60000;
const HF_SEARCH_CACHE_MAX = 100;
const _hfSearchCache = new Map(); // key -> { at, data }
const HF_SORTS = ['downloads', 'likes', 'lastModified'];
const HF_TASKS = ['text-classification', 'token-classification', 'question-answering',
  'summarization', 'translation', 'text-generation', 'image-classification',
  'object-detection', 'tabular-classification', 'tabular-regression',
  'tabular-to-tabular', 'audio-classification', 'reinforcement-learning'];

function _hfAuthHeaders() {
  const token = process.env.HF_TOKEN || process.env.HUGGING_FACE_HUB_TOKEN || '';
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function _hfCacheGet(key) {
  const hit = _hfSearchCache.get(key);
  if (!hit) return null;
  if (Date.now() - hit.at > HF_SEARCH_TTL_MS) {
    _hfSearchCache.delete(key);
    return null;
  }
  return hit.data;
}

function _hfCacheSet(key, data) {
  if (_hfSearchCache.size >= HF_SEARCH_CACHE_MAX) {
    const oldest = _hfSearchCache.keys().next().value;
    _hfSearchCache.delete(oldest);
  }
  _hfSearchCache.set(key, { at: Date.now(), data });
}

function _hfFriendlyError(status, context) {
  if (status === 401 || status === 403) {
    return _err('That dataset is gated and requires access.' +
      (process.env.HF_TOKEN ? '' : ' Set HF_TOKEN on the server to access gated datasets.'),
      'gated_dataset', status);
  }
  if (status === 404) {
    return _err(`Dataset could not be found${context ? ` (${context})` : ''}.`, 'not_found', 404);
  }
  if (status === 429) {
    return _err('Hugging Face is rate-limiting requests. Try again shortly.', 'rate_limited', 429);
  }
  return _err('Hugging Face is temporarily unavailable. Try again.', 'hf_unavailable', 502);
}

function validateHfSearch(query) {
  query = query || {};
  const q = query.q == null ? '' : String(query.q).slice(0, 100);
  const task = query.task == null || query.task === '' ? null : String(query.task).slice(0, 64);
  if (task && !HF_TASKS.includes(task)) throw _err(`Unknown task filter: ${task}.`, 'bad_request', 400);
  const language = query.language == null || query.language === '' ? null : String(query.language).slice(0, 10);
  if (language && !/^[a-z]{2,3}(-[A-Za-z]{2,4})?$/.test(language)) {
    throw _err(`Invalid language filter: ${language}.`, 'bad_request', 400);
  }
  const sort = query.sort == null || query.sort === '' ? 'downloads' : String(query.sort);
  if (!HF_SORTS.includes(sort)) throw _err(`Unknown sort: ${sort}.`, 'bad_request', 400);
  let limit = query.limit == null || query.limit === '' ? 20 : Number(query.limit);
  if (!Number.isFinite(limit) || !Number.isInteger(limit) || limit < 1) {
    throw _err('limit must be an integer >= 1.', 'bad_request', 400);
  }
  limit = Math.min(limit, 50);
  const cursor = query.cursor == null || query.cursor === '' ? null : String(query.cursor).slice(0, 500);
  return { q, task, language, sort, limit, cursor };
}

function _pickTags(tags, prefix) {
  const out = [];
  for (const t of tags || []) {
    if (typeof t === 'string' && t.startsWith(prefix)) out.push(t.slice(prefix.length));
  }
  return out.slice(0, 12);
}

function _mapHubDataset(d) {
  const id = String(d.id || '');
  const card = (d.cardData && typeof d.cardData === 'object') ? d.cardData : {};
  return {
    id,
    name: id.includes('/') ? id.split('/').slice(1).join('/') : id,
    author: id.includes('/') ? id.split('/')[0] : '',
    description: String(card.description || '').slice(0, 500),
    downloads: Number(d.downloads) || 0,
    likes: Number(d.likes) || 0,
    last_modified: d.lastModified || d.last_modified || null,
    tasks: _pickTags(d.tags, 'task_categories:'),
    languages: _pickTags(d.tags, 'language:'),
  };
}

function _nextCursorFromLink(link) {
  if (!link) return null;
  const m = String(link).match(/<([^>]*[?&]cursor=([^>&]+))>;\s*rel="next"/);
  return m ? decodeURIComponent(m[2]) : null;
}

async function searchHfDatasets(params) {
  const key = JSON.stringify(params);
  const cached = _hfCacheGet(key);
  if (cached) return cached;
  const qs = new URLSearchParams({
    sort: params.sort, direction: '-1', limit: String(params.limit),
  });
  if (params.q) qs.set('search', params.q);
  // NOTE: Hub `filter` accepts a single comma-joined value; task+language combine here.
  const filters = [];
  if (params.task) filters.push(`task_categories:${params.task}`);
  if (params.language) filters.push(`language:${params.language}`);
  if (filters.length) qs.set('filter', filters.join(','));
  if (params.cursor) qs.set('cursor', params.cursor);
  let res;
  try {
    res = await fetch(`${HF_HUB_API}?${qs.toString()}`, { headers: _hfAuthHeaders() });
  } catch (e) {
    throw _err('Hugging Face is temporarily unavailable. Try again.', 'hf_unavailable', 502);
  }
  if (!res.ok) throw _hfFriendlyError(res.status);
  let list;
  try {
    list = await res.json();
  } catch (_) {
    throw _err('Hugging Face is temporarily unavailable. Try again.', 'hf_unavailable', 502);
  }
  if (!Array.isArray(list)) throw _err('Hugging Face is temporarily unavailable. Try again.', 'hf_unavailable', 502);
  const data = {
    datasets: list.map(_mapHubDataset).filter((d) => d.id.includes('/')),
    next_cursor: _nextCursorFromLink(res.headers.get('link')),
  };
  _hfCacheSet(key, data);
  return data;
}

async function getHfDatasetInfo(dataset_id) {
  const id = _nonEmptyString(dataset_id, 'dataset_id');
  if (!/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(id)) {
    throw _err(`Invalid dataset_id: ${id}. Use owner/name.`, 'bad_request', 400);
  }
  let meta;
  try {
    const res = await fetch(`${HF_HUB_API}/${id}`, { headers: _hfAuthHeaders() });
    if (!res.ok) throw _hfFriendlyError(res.status, id);
    meta = await res.json();
  } catch (e) {
    if (e && e.code) throw e;
    throw _err('Hugging Face is temporarily unavailable. Try again.', 'hf_unavailable', 502);
  }
  const mapped = _mapHubDataset(meta || {});
  mapped.id = id;
  if (!mapped.author && id.includes('/')) mapped.author = id.split('/')[0];
  let configs = [];
  let splits = {};
  try {
    const res = await fetch(`${HF_SPLITS_API}?dataset=${encodeURIComponent(id)}`, { headers: _hfAuthHeaders() });
    if (res.ok) {
      const body = await res.json();
      const rows = Array.isArray(body && body.splits) ? body.splits : [];
      const byConfig = {};
      for (const r of rows) {
        const c = String((r && r.config) || 'default');
        const s = String((r && r.split) || '');
        if (!s) continue;
        if (!byConfig[c]) byConfig[c] = [];
        if (!byConfig[c].includes(s)) byConfig[c].push(s);
      }
      configs = Object.keys(byConfig);
      splits = byConfig;
    }
  } catch (_) {
    // Split metadata is best-effort; the loader still tries the split.
  }
  return { ...mapped, configs, splits };
}

function validateView(view) {
  view = view || {};
  const out = {};
  if (view.drop_columns !== undefined) {
    if (!Array.isArray(view.drop_columns) || view.drop_columns.some((c) => typeof c !== 'string')) {
      throw _err('drop_columns must be a list of column names.', 'bad_request', 400);
    }
    out.drop_columns = view.drop_columns.map((c) => c.slice(0, 200));
  }
  if (view.filters !== undefined) {
    if (!Array.isArray(view.filters)) throw _err('filters must be a list.', 'bad_request', 400);
    out.filters = view.filters.map((f) => {
      if (!f || typeof f.column !== 'string' || typeof f.op !== 'string') {
        throw _err('Each filter needs {column, op, value}.', 'bad_request', 400);
      }
      if (!['==', '!=', '>', '>=', '<', '<=', 'contains', 'not_null', 'is_null'].includes(f.op)) {
        throw _err(`Unknown filter op: ${f.op}.`, 'bad_request', 400);
      }
      return { column: f.column.slice(0, 200), op: f.op, value: f.value == null ? null : String(f.value).slice(0, 500) };
    });
  }
  if (view.sample !== undefined && view.sample !== null) {
    if (typeof view.sample !== 'object' || Array.isArray(view.sample)) {
      throw _err('sample must be an object with n or frac.', 'bad_request', 400);
    }
    const s = view.sample;
    // Only a PRESENT, non-blank n or frac constitutes a sampling request.
    // {} and seed-only objects ({seed: 42}) mean "no sampling" — the seed
    // is a sampling modifier, not a request — so users never need sampling
    // parameters just to split a dataset. Blank values (null / '') count as
    // absent, matching _optInt/_optFloat semantics; invalid supplied values
    // still throw.
    const hasN = !(s.n == null || s.n === '');
    const hasFrac = !(s.frac == null || s.frac === '');
    if (hasN || hasFrac) {
      out.sample = {
        n: hasN ? _optInt(s.n, 'sample.n', 1, ML_MAX_DATASET_ROWS, null) : null,
        frac: hasFrac ? _optFloat(s.frac, 'sample.frac', 0, 1, null) : null,
        seed: _optInt(s.seed, 'sample.seed', 0, 2 ** 31 - 1, 42),
      };
      // Python samples only for 0 < frac < 1; frac at or outside the bounds
      // would be a silently ignored no-op, so reject it up front.
      if (out.sample.frac != null && !(out.sample.frac > 0 && out.sample.frac < 1)) {
        throw _err('sample.frac must be between 0 and 1 (exclusive).', 'bad_request', 400);
      }
    }
    // else: no sampling request ({} / {seed: 42} / blank fields) → no
    // `sample` key emitted; Python (view.get('sample') or {}) treats the
    // view as unsampled.
  }
  return out;
}

function validateSplitConfig(cfg) {
  cfg = cfg || {};
  const strategy = String(cfg.strategy || 'train_val_test');
  if (!SPLIT_STRATEGIES.includes(strategy)) throw _err(`Unknown split strategy: ${strategy}.`, 'bad_request', 400);
  if (strategy === 'official') {
    return { strategy, split_column: _nonEmptyString(cfg.split_column, 'split_column').slice(0, 200),
             split_values: cfg.split_values || { train: 'train', validation: 'validation', test: 'test' } };
  }
  if (strategy === 'time') {
    return { strategy, time_column: _nonEmptyString(cfg.time_column, 'time_column').slice(0, 200),
             train_frac: _optFloat(cfg.train_frac, 'train_frac', 0.01, 0.99, 0.7),
             val_frac: _optFloat(cfg.val_frac, 'val_frac', 0, 0.99, 0.15),
             test_frac: _optFloat(cfg.test_frac, 'test_frac', 0.01, 0.99, 0.15) };
  }
  const out = {
    strategy,
    train_frac: _optFloat(cfg.train_frac, 'train_frac', 0.01, 0.99, strategy === 'train_test' ? 0.8 : 0.7),
    val_frac: _optFloat(cfg.val_frac, 'val_frac', 0, 0.99, strategy === 'train_test' ? 0 : 0.15),
    test_frac: _optFloat(cfg.test_frac, 'test_frac', 0.01, 0.99, strategy === 'train_test' ? 0.2 : 0.15),
    seed: _optInt(cfg.seed, 'seed', 0, 2 ** 31 - 1, 42),
    shuffle: cfg.shuffle === undefined ? true : !!cfg.shuffle,
    stratify: !!cfg.stratify,
    group_column: cfg.group_column ? String(cfg.group_column).slice(0, 200) : null,
  };
  const total = out.train_frac + out.val_frac + out.test_frac;
  if (Math.abs(total - 1) > 1e-6) {
    throw _err(`Fractions must sum to 1 (got ${total}).`, 'bad_request', 400);
  }
  return out;
}

function validatePreprocessingConfig(cfg) {
  cfg = cfg || {};
  const num = cfg.numeric || {};
  const cat = cfg.categorical || {};
  const out = {
    numeric_columns: Array.isArray(cfg.numeric_columns) ? cfg.numeric_columns.map(String) : [],
    categorical_columns: Array.isArray(cfg.categorical_columns) ? cfg.categorical_columns.map(String) : [],
    numeric: {
      impute: ['median', 'mean', 'most_frequent', 'constant'].includes(num.impute) ? num.impute : 'median',
      impute_value: num.impute_value === undefined ? 0 : num.impute_value,
      scaler: ['none', 'standard', 'minmax'].includes(num.scaler) ? num.scaler : 'standard',
      log_columns: Array.isArray(num.log_columns) ? num.log_columns.map(String) : [],
    },
    categorical: {
      impute: ['most_frequent', 'constant'].includes(cat.impute) ? cat.impute : 'most_frequent',
      impute_value: cat.impute_value === undefined ? 'missing' : String(cat.impute_value),
      encoder: ['onehot', 'ordinal'].includes(cat.encoder) ? cat.encoder : 'onehot',
    },
  };
  if (out.numeric_columns.length + out.categorical_columns.length > ML_MAX_FEATURES) {
    throw _err(`Too many feature columns (limit ${ML_MAX_FEATURES}).`, 'bad_request', 400);
  }
  return out;
}

function validateModelConfig(cfg, task) {
  cfg = cfg || {};
  const family = _nonEmptyString(cfg.family, 'model family');
  const pool = task === 'regression' ? REGRESSION_MODELS : CLASSIFICATION_MODELS;
  if (!pool.includes(family)) {
    throw _err(`Model ${family} is not available for ${task}.`, 'bad_request', 400);
  }
  const params = cfg.params && typeof cfg.params === 'object' ? cfg.params : {};
  for (const [k, v] of Object.entries(params)) {
    if (typeof v !== 'number' && typeof v !== 'string' && v !== null) {
      throw _err(`Parameter ${k} must be a number, string or null.`, 'bad_request', 400);
    }
  }
  return { family, params };
}

function validateCvConfig(cfg) {
  if (!cfg) return null;
  const method = String(cfg.method || 'auto');
  if (!CV_METHODS.includes(method)) throw _err(`Unknown CV method: ${method}.`, 'bad_request', 400);
  if (method === 'none') return null;
  return {
    method,
    folds: _optInt(cfg.folds, 'cv.folds', 2, ML_MAX_CV_FOLDS, 5),
    scoring: cfg.scoring ? String(cfg.scoring).slice(0, 64) : null,
    seed: _optInt(cfg.seed, 'cv.seed', 0, 2 ** 31 - 1, 42),
  };
}

function validateSearchConfig(cfg) {
  if (!cfg) return null;
  const method = String(cfg.method || 'none');
  if (!SEARCH_METHODS.includes(method)) throw _err(`Unknown search method: ${method}.`, 'bad_request', 400);
  if (method === 'none') return null;
  const params = cfg.params && typeof cfg.params === 'object' ? cfg.params : null;
  if (!params || !Object.keys(params).length) throw _err('Search needs at least one parameter.', 'bad_request', 400);
  if (Object.keys(params).length > 8) throw _err('Too many search parameters (limit 8).', 'bad_request', 400);
  return {
    method,
    params,
    trials: _optInt(cfg.trials, 'search.trials', 1, ML_MAX_SEARCH_TRIALS, 10),
    scoring: cfg.scoring ? String(cfg.scoring).slice(0, 64) : null,
    cv_folds: _optInt(cfg.cv_folds, 'search.cv_folds', 2, Math.min(5, ML_MAX_CV_FOLDS), 3),
    seed: _optInt(cfg.seed, 'search.seed', 0, 2 ** 31 - 1, 42),
  };
}

function validateExperimentConfig(body) {
  if (!body || typeof body !== 'object') throw _err('Request body must be an object.', 'bad_request', 400);
  const workspace_id = _nonEmptyString(body.workspace_id || body.workspaceId, 'workspace_id');
  if (!_isValidId(workspace_id, 'mlw')) throw _err(`Invalid workspace_id: ${workspace_id}.`, 'bad_request', 400);
  const task = String(body.task || 'classification');
  if (!TASKS.includes(task)) throw _err(`task must be classification or regression.`, 'bad_request', 400);
  const target_column = _nonEmptyString(body.target_column || body.targetColumn, 'target_column').slice(0, 200);
  const cardinality_safety = body.cardinality_safety;
  if (cardinality_safety !== undefined && cardinality_safety !== null &&
      (typeof cardinality_safety !== 'object' || Array.isArray(cardinality_safety))) {
    throw _err('cardinality_safety must be an object.', 'bad_request', 400);
  }
  const feature_columns = body.feature_columns || body.featureColumns || null;
  if (feature_columns !== null) {
    if (!Array.isArray(feature_columns) || !feature_columns.length) {
      throw _err('feature_columns must be a non-empty list or null (all columns).', 'bad_request', 400);
    }
    if (feature_columns.length > ML_MAX_FEATURES) throw _err(`Too many features (limit ${ML_MAX_FEATURES}).`, 'bad_request', 400);
  }
  return {
    workspace_id,
    task,
    target_column,
    feature_columns: feature_columns ? feature_columns.map(String) : null,
    dataset_view: validateView(body.dataset_view || body.datasetView),
    split: validateSplitConfig(body.split),
    preprocessing: validatePreprocessingConfig(body.preprocessing),
    model: validateModelConfig(body.model, task),
    seed: _optInt(body.seed, 'seed', 0, 2 ** 31 - 1, 42),
    cv: validateCvConfig(body.cv),
    search: validateSearchConfig(body.search),
    cardinality_safety: cardinality_safety || null,
    name: body.name ? String(body.name).slice(0, 120) : '',
    notes: body.notes ? String(body.notes).slice(0, 2000) : '',
  };
}

function validatePredictRequest(body) {
  if (!body || typeof body !== 'object') throw _err('Request body must be an object.', 'bad_request', 400);
  const experiment_id = _nonEmptyString(body.experiment_id || body.experimentId, 'experiment_id');
  if (!_isValidId(experiment_id, 'exp')) throw _err(`Invalid experiment_id.`, 'bad_request', 400);
  const out = { experiment_id };
  if (body.rows !== undefined) {
    if (!Array.isArray(body.rows) || !body.rows.length) throw _err('rows must be a non-empty list.', 'bad_request', 400);
    if (body.rows.length > ML_MAX_PREDICT_ROWS) throw _err(`Too many rows (limit ${ML_MAX_PREDICT_ROWS}).`, 'bad_request', 400);
    out.rows = body.rows;
  } else if (body.csv !== undefined) {
    const csv = String(body.csv);
    if (!csv.trim()) throw _err('csv is empty.', 'bad_request', 400);
    if (Buffer.byteLength(csv, 'utf8') > ML_MAX_DATASET_BYTES) throw _err('Prediction CSV too large.', 'bad_request', 400);
    out.csv = csv;
  } else if (body.workspace_id && body.row_filter !== undefined) {
    if (!_isValidId(String(body.workspace_id), 'mlw')) throw _err('Invalid workspace_id.', 'bad_request', 400);
    out.workspace_id = String(body.workspace_id);
    out.row_filter = validateView({ filters: body.row_filter }).filters || [];
    out.max_rows = Math.min(_optInt(body.max_rows, 'max_rows', 1, ML_MAX_PREDICT_ROWS, 500), ML_MAX_PREDICT_ROWS);
  } else {
    throw _err('Provide rows, csv, or workspace_id + row_filter.', 'bad_request', 400);
  }
  return out;
}

// ── Dataset workspaces ──
function _wsPaths(ws_id) {
  const root = _safeMlDir('ws', ws_id);
  return { root, data: path.join(root, 'data.csv'), profile: path.join(root, 'profile.json'), manifest: path.join(root, 'manifest.json') };
}

function _readJson(p) { return JSON.parse(fs.readFileSync(p, 'utf8')); }

async function ingestUpload({ filename, content }) {
  const ws_id = _genWsId();
  const p = _wsPaths(ws_id);
  fs.mkdirSync(p.root, { recursive: true });
  // Write raw text to a temp file for the profiler (avoids argv limits).
  const tmp = path.join(os.tmpdir(), `mlup_${ws_id}.txt`);
  fs.writeFileSync(tmp, content, 'utf8');
  try {
    const run = await _runPython(
      ['ml/experiment_runner.py', 'dataset-ingest',
        '--ws', ws_id, '--workspace-base', path.join(__dirname),
        '--filename', filename, '--input', tmp,
        '--max-bytes', String(ML_MAX_DATASET_BYTES),
        '--max-rows', String(ML_MAX_DATASET_ROWS)],
      { timeoutMs: 120000 });
    const payload = _throwPythonResult(run, { prefix: 'Dataset ingestion failed' });
    return { workspace_id: ws_id, manifest: payload.manifest, profile: payload.profile };
  } finally {
    try { fs.unlinkSync(tmp); } catch (_) {}
  }
}

// In-flight HF ingestion tracking: the datasets library cache is shared
// with any running ingest subprocess, so the Storage Manager must treat it
// as protected while one runs.
let _activeIngests = 0;
function hasActiveIngest() { return _activeIngests > 0; }

async function ingestHf({ dataset_id, split, config }) {
  _activeIngests += 1;
  try {
    return await _ingestHfInner({ dataset_id, split, config });
  } finally {
    _activeIngests = Math.max(0, _activeIngests - 1);
  }
}

// Configurable ingestion safety-net timeout. Streaming bounds the amount of
// data read; this only caps pathological hangs/network stalls. The default is
// deliberately modest and overridable via HF_INGEST_TIMEOUT_MS.
function _hfIngestTimeoutMs() {
  const raw = parseInt(process.env.HF_INGEST_TIMEOUT_MS || '', 10);
  return Number.isFinite(raw) && raw >= 1000 ? raw : 600000;
}

function _removeWorkspace(ws_id) {
  if (!/^[A-Za-z0-9_]+$/.test(String(ws_id || ''))) return;
  try {
    fs.rmSync(path.join(__dirname, 'ml_workspaces', ws_id), { recursive: true, force: true });
  } catch (_) {}
}

// The runner emits stage progress as {"type":"progress","stage":...} JSON lines
// on stdout. Log them server-side; the final result line is still what the
// caller parses.
function _logHfProgress(stdout) {
  for (const line of String(stdout || '').split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let msg;
    try { msg = JSON.parse(trimmed); } catch (_) { continue; }
    if (msg && msg.type === 'progress') {
      const detail = msg.detail ? ` — ${msg.detail}` : '';
      console.error(`[ML-HF] ${msg.stage || 'progress'}${detail}`);
    }
  }
}

async function _ingestHfInner({ dataset_id, split, config }) {
  const ws_id = _genWsId();
  const args = ['ml/experiment_runner.py', 'dataset-ingest-hf',
      '--ws', ws_id, '--workspace-base', path.join(__dirname),
      '--dataset-id', dataset_id, '--split', split || '',
      '--max-rows', String(ML_MAX_DATASET_ROWS)];
  if (config) args.push('--config', config);
  const timeoutMs = _hfIngestTimeoutMs();
  // Concise operational log (no secrets: ids/configs/splits only).
  console.error(`[ML-HF] ingest start dataset=${dataset_id} config=${config || '(auto)'} split=${split || '(auto)'} timeoutMs=${timeoutMs}`);
  let run = null;
  try {
    run = await _runPython(args,
      { timeoutMs, maxBuffer: 32 * 1024 * 1024 });
    _logHfProgress(run.stdout);
    if (run.timedOut) {
      const err = _err(
        `Hugging Face ingestion timed out after ${timeoutMs} ms for ${dataset_id}. ` +
        'Streaming should bound the download; check HF_INGEST_TIMEOUT_MS or the dataset source.',
        'hf_timeout', 504);
      err.diagnostics = _publicDiagnostics({
        error_type: 'SubprocessTimeout',
        error_message: `Hugging Face ingestion timed out after ${timeoutMs} ms`,
        root_cause_type: 'timeout',
        root_cause_message: 'subprocess timed out',
        failing_operation: 'dataset-ingest-hf',
        paths: [path.join(__dirname, 'ml_workspaces', ws_id)],
        disk: _localDiskDiagnostics([path.join(__dirname, 'ml_workspaces', ws_id)]),
      });
      throw err;
    }
    console.error(`[ML-HF] python exit=${run.code} stdout-json=${_lastJsonLine(run.stdout) ? _lastJsonLine(run.stdout).type : 'none'}`);
    const payload = _throwPythonResult(run, { prefix: 'Hugging Face dataset load failed' });
    const mode = payload.manifest && payload.manifest.ingestion
      ? payload.manifest.ingestion.mode : '?';
    console.error(`[ML-HF] ingest ok rows=${payload.manifest && payload.manifest.row_count} mode=${mode}`);
    return { workspace_id: ws_id, manifest: payload.manifest, profile: payload.profile };
  } catch (err) {
    // Remove the per-ingest workspace on any failure (including timeout/kill)
    // so partial data.csv/manifest.json cannot accumulate.
    _removeWorkspace(ws_id);
    console.error(`[ML-HF] ingest FAILED dataset=${dataset_id} config=${config || '(auto)'} split=${split || '(auto)'} exit=${run ? run.code : 'n/a'} signal=${run ? run.signal : 'n/a'} timedOut=${!!(run && run.timedOut)}`);
    const stderrTail = String((run && run.stderr) || '').trim().split('\n').slice(-25).join('\n');
    if (stderrTail) console.error(`[ML-HF] python stderr (tail):\n${stderrTail}`);
    if (err.diagnostics) console.error(`[ML-DIAG] ${JSON.stringify(err.diagnostics)}`);
    throw err;
  }
}

function getWorkspace(ws_id) {
  const p = _wsPaths(ws_id);
  if (!fs.existsSync(p.manifest)) throw _err(`Unknown dataset workspace: ${ws_id}.`, 'not_found', 404);
  return { workspace_id: ws_id, manifest: _readJson(p.manifest), profile: _readJson(p.profile) };
}

async function splitPreview(workspace_id, split, view, target, task) {
  const run = await _runPython(
    ['ml/experiment_runner.py', 'split-preview',
      '--workspace', path.join(__dirname), '--ws', workspace_id,
      '--split-json', JSON.stringify(split),
      '--view-json', JSON.stringify(view || {}),
      '--target', target || '', '--task', task || 'classification'],
    { timeoutMs: 120000 });
  const payload = _throwPythonResult(run, { prefix: 'Split preview failed', defaultCode: 'split_error' });
  return payload.split;
}

// ── Experiments ──
function _expDir(exp_id) { return _safeMlDir('exp', exp_id); }

function _readRecord(exp_id) {
  const dir = _expDir(exp_id);
  const fp = path.join(dir, 'experiment.json');
  if (!fs.existsSync(fp)) throw _err(`Unknown experiment: ${exp_id}.`, 'not_found', 404);
  return _readJson(fp);
}

function _writeRecord(exp_id, record) {
  const dir = _expDir(exp_id);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'experiment.json'), JSON.stringify(record, null, 2));
}

function _publicRecord(rec) {
  return {
    experiment_id: rec.experiment_id,
    name: rec.name || '',
    status: rec.status,
    task: rec.task,
    created_at: rec.created_at,
    updated_at: rec.updated_at || rec.created_at,
    target_column: rec.target_column,
    feature_columns: rec.feature_columns,
    model_family: rec.model_family,
    metrics: rec.metrics || null,
    runtime_sec: rec.runtime_sec,
    error: rec.error || null,
    parent_id: rec.parent_id || null,
  };
}

function createExperimentRecord(config, extra) {
  const exp_id = _genExpId();
  const now = new Date().toISOString();
  const rec = {
    experiment_id: exp_id,
    name: config.name || '',
    notes: config.notes || '',
    status: 'queued',
    task: config.task,
    created_at: now,
    updated_at: now,
    config,
    metrics: null,
    runtime_sec: null,
    error: null,
    ...(extra || {}),
  };
  experiments.set(exp_id, rec);
  _writeRecord(exp_id, rec);
  return rec;
}

function _stripForDisk(rec) {
  const { _proc, ...rest } = rec;
  return rest;
}

// ── Experiment metadata contract ───────────────────────────────────────────
// The Python runner is authoritative for run metadata (dataset fingerprint,
// split counts, preprocessing, used model params, seed, CV/search results,
// metrics, runtime, software, artifact list). The Node record is authoritative
// for lifecycle/config fields (experiment_id, name, notes, config, parent,
// status transitions, error). On a successful run only the whitelisted,
// shape-validated Python fields below are copied into the stored record;
// lifecycle and configuration fields are never overwritten. Unknown or
// malformed Python output is ignored field-by-field so a partial result cannot
// damage an existing experiment.
const _HEX64 = /^[a-f0-9]{64}$/i;

function _isPlainObject(v) {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}

function _mergePythonMetadata(rec, r) {
  if (!r || typeof r !== 'object' || Array.isArray(r)) return {};
  const patch = {};

  if (_isPlainObject(r.dataset)) {
    const ds = Object.assign({}, _isPlainObject(rec.dataset) ? rec.dataset : {});
    if (typeof r.dataset.workspace_id === 'string') ds.workspace_id = r.dataset.workspace_id;
    if (typeof r.dataset.source === 'string') ds.source = r.dataset.source;
    if (typeof r.dataset.source_name === 'string') ds.source_name = r.dataset.source_name;
    if (typeof r.dataset.sha256 === 'string' && _HEX64.test(r.dataset.sha256)) ds.sha256 = r.dataset.sha256;
    if (Number.isFinite(r.dataset.rows)) ds.rows = r.dataset.rows;
    if (Array.isArray(r.dataset.columns)) ds.columns = r.dataset.columns.map(String).slice(0, 5000);
    if (Object.keys(ds).length) patch.dataset = ds;
  }
  if (typeof r.target_column === 'string') patch.target_column = r.target_column;
  if (Array.isArray(r.feature_columns)) patch.feature_columns = r.feature_columns.map(String).slice(0, 5000);
  if (_isPlainObject(r.split)) patch.split = r.split;
  if (_isPlainObject(r.preprocessing)) patch.preprocessing = r.preprocessing;
  if (r.preprocessing_summary !== undefined) patch.preprocessing_summary = r.preprocessing_summary;
  if (typeof r.model_family === 'string') patch.model_family = r.model_family;
  if (_isPlainObject(r.model_params)) patch.model_params = r.model_params;
  if (Number.isFinite(r.seed)) patch.seed = r.seed;
  // cv/search hold the Python run results (or null when disabled); a rerun
  // without a component legitimately clears it.
  if (Object.prototype.hasOwnProperty.call(r, 'cv')) patch.cv = r.cv;
  if (Object.prototype.hasOwnProperty.call(r, 'search')) patch.search = r.search;
  if (Array.isArray(r.children)) patch.children = r.children.slice(0, 5000);
  if (_isPlainObject(r.metrics)) patch.metrics = r.metrics;
  if (Number.isFinite(r.runtime_sec)) patch.runtime_sec = r.runtime_sec;
  if (Array.isArray(r.artifacts)) patch.artifacts = r.artifacts.filter((a) => typeof a === 'string').slice(0, 100);
  if (_isPlainObject(r.software)) {
    const sw = {};
    for (const [k, v] of Object.entries(r.software)) {
      if (typeof v === 'string' && v.length <= 100) sw[k] = v;
    }
    if (Object.keys(sw).length) patch.software = sw;
  }
  return patch;
}

function _availableArtifacts(exp_id) {
  const dir = _expDir(exp_id);
  const out = [];
  const add = (name, p) => {
    try { out.push({ name, bytes: fs.statSync(p).size }); } catch (_) {}
  };
  let entries = [];
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch (_) { return out; }
  for (const e of entries) {
    if (!e.isFile()) continue;
    add(e.name, path.join(dir, e.name));
  }
  add('children/search.json', path.join(dir, 'children', 'search.json'));
  out.sort((a, b) => a.name.localeCompare(b.name));
  return out;
}

function _updateRecord(exp_id, patch) {
  const rec = experiments.get(exp_id) || _readRecord(exp_id);
  Object.assign(rec, patch, { updated_at: new Date().toISOString() });
  experiments.set(exp_id, rec);
  _writeRecord(exp_id, _stripForDisk(rec));
  return rec;
}

function _experimentTimeoutMs() {
  return (ML_MAX_TRAIN_TIME_SEC + Math.max(0, ML_TRAIN_TIMEOUT_GRACE_SEC)) * 1000;
}

// Last non-empty stderr line, collapsed/truncated: a sanitized summary for the
// experiment record. Full tracebacks stay server-side; no env/secrets here.
function _sanitizeStderrSummary(stderr, max = 500) {
  const lines = String(stderr || '').split('\n').map((l) => l.trim()).filter(Boolean);
  if (!lines.length) return '';
  const last = lines[lines.length - 1] || '';
  return last.replace(/\s+/g, ' ').slice(-max);
}

// Classify a non-successful child-process exit. A signal/null code is never
// reported as OOM without stderr evidence; OOM is listed as a possible cause.
function _classifyProcessFailure({ code, signal, timedOut, result, stderr }) {
  const telemetry = {
    exit_code: code ?? null,
    termination_signal: signal || null,
    timed_out: !!timedOut,
    stderr_summary: _sanitizeStderrSummary(stderr),
  };
  if (result && result.type === 'result' && result.status === 'failed') {
    return {
      failure_kind: result.code ? 'structured_error' : 'python_error',
      error: String(result.error || 'Experiment failed.'),
      error_code: result.code || null,
      error_details: result.details || null,
      possible_causes: null,
      ...telemetry,
    };
  }
  if (timedOut) {
    return {
      failure_kind: 'timeout',
      error: `Training exceeded the ${ML_MAX_TRAIN_TIME_SEC}s limit.`,
      possible_causes: ['backend-enforced timeout'],
      ...telemetry,
    };
  }
  if (signal) {
    const oomEvidence = /MemoryError|Cannot allocate memory|out of memory|std::bad_alloc|\bOOM\b/i.test(String(stderr || ''));
    return {
      failure_kind: oomEvidence ? 'memory_error' : 'signal',
      error: oomEvidence
        ? `Python process terminated by ${signal} with an out-of-memory indication in stderr.`
        : `Python process terminated by ${signal}. Possible causes include out-of-memory, a manual kill, or an external supervisor; OOM is not confirmed.`,
      possible_causes: oomEvidence
        ? ['out-of-memory (stderr evidence)']
        : ['out-of-memory (not confirmed)', 'manual kill', 'external supervisor/launcher'],
      ...telemetry,
    };
  }
  if (code && code !== 0) {
    const last = _sanitizeStderrSummary(stderr);
    return {
      failure_kind: 'unexpected_exit',
      error: `Python process exited unexpectedly with code ${code}.${last ? ' Last output: ' + last : ''}`,
      possible_causes: ['non-zero Python exception', 'external kill/launch failure'],
      ...telemetry,
    };
  }
  return {
    failure_kind: 'unexpected_exit',
    error: 'Python process exited without a result.',
    possible_causes: ['unexpected process exit', 'missing result payload'],
    ...telemetry,
  };
}

function runExperiment(config, opts) {
  opts = opts || {};
  if (activeExperimentRuns.size >= ML_MAX_CONCURRENT_EXPERIMENTS) {
    throw _err(
      `Too many concurrent experiments (${activeExperimentRuns.size}/${ML_MAX_CONCURRENT_EXPERIMENTS}). ` +
      `Wait for the current run to finish or raise ML_MAX_CONCURRENT_EXPERIMENTS.`,
      'experiment_limit_reached', 429);
  }
  const slot = {};
  activeExperimentRuns.add(slot);
  let released = false;
  const releaseSlot = () => {
    if (released) return;
    released = true;
    activeExperimentRuns.delete(slot);
  };

  let rec = null;
  try {
    rec = createExperimentRecord(config, {
      parent_id: opts.parent_id || null,
      rerun_of: opts.rerun_of || null,
    });
    const dir = _expDir(rec.experiment_id);
    const cfgPath = path.join(dir, 'config.json');
    const fullConfig = {
      ...config,
      experiment_id: rec.experiment_id,
      workspace_base: path.join(__dirname),
      limits: {
        max_trials: ML_MAX_SEARCH_TRIALS,
        max_time_sec: ML_MAX_TRAIN_TIME_SEC,
      },
    };
    fs.writeFileSync(cfgPath, JSON.stringify(fullConfig, null, 2));
    const timeoutMs = _experimentTimeoutMs();
    _updateRecord(rec.experiment_id, {
      status: 'running',
      max_train_time_sec: ML_MAX_TRAIN_TIME_SEC,
      max_runtime_ms: timeoutMs,
    });

    const proc = childProcess.spawn(_pythonBin(),
      ['ml/experiment_runner.py', 'run', '--workdir', dir, '--config', cfgPath],
      { cwd: __dirname, env: process.env });
    rec._proc = proc;

    let timer = null;
    let settled = false;
    const timeoutFired = { value: false };
    let lineBuf = '';
    let fullOut = '';
    let lastProgress = '';
    let stderrBuf = '';
    const teardown = () => { if (timer) clearTimeout(timer); releaseSlot(); };
    const finalize = (patch) => {
      if (settled) return null;
      settled = true;
      teardown();
      const cur = experiments.get(rec.experiment_id);
      if (!cur) return null;
      _updateRecord(rec.experiment_id, { ...patch, updated_at: new Date().toISOString() });
      return experiments.get(rec.experiment_id);
    };

    timer = setTimeout(() => {
      timeoutFired.value = true;
      try { proc.kill('SIGKILL'); } catch (_) {}
      finalize({
        status: 'failed',
        error: `Training exceeded the ${ML_MAX_TRAIN_TIME_SEC}s limit.`,
        failure_kind: 'timeout',
        exit_code: null,
        termination_signal: null,
        timed_out: true,
        last_progress: lastProgress || null,
        stderr_summary: _sanitizeStderrSummary(stderrBuf),
        possible_causes: ['backend-enforced timeout'],
      });
    }, timeoutMs);
    if (timer.unref) timer.unref();

    proc.stdout.on('data', (chunk) => {
      const text = chunk.toString('utf8');
      fullOut += text;
      if (fullOut.length > 2 * 1024 * 1024) fullOut = fullOut.slice(-2 * 1024 * 1024);
      lineBuf += text;
      if (lineBuf.length > 512 * 1024) lineBuf = lineBuf.slice(-512 * 1024);
      const lines = lineBuf.split('\n');
      lineBuf = lines.pop();
      for (const line of lines) {
        const t = line.trim();
        if (!t.startsWith('{')) continue;
        try {
          const msg = JSON.parse(t);
          if (msg && msg.type === 'progress' && msg.message) lastProgress = String(msg.message);
        } catch (_) {}
      }
      const cur = experiments.get(rec.experiment_id);
      if (cur && cur.status === 'running' && lastProgress) {
        cur.last_progress = lastProgress;
      }
    });
    proc.stderr.on('data', (chunk) => {
      stderrBuf += chunk.toString('utf8');
      if (stderrBuf.length > 64 * 1024) stderrBuf = stderrBuf.slice(-64 * 1024);
    });
    proc.on('close', (code, signal) => {
      if (settled) {
        // If the backend timeout already finalized, capture the final exit
        // code/signal without changing the failure kind.
        if (timeoutFired.value) {
          const cur = experiments.get(rec.experiment_id);
          if (cur && cur.failure_kind === 'timeout') {
            _updateRecord(rec.experiment_id, {
              exit_code: code ?? null,
              termination_signal: signal || null,
              timed_out: true,
              stderr_summary: _sanitizeStderrSummary(stderrBuf),
            });
          }
        }
        return;
      }
      const cur = experiments.get(rec.experiment_id);
      if (!cur) { teardown(); return; }
      const result = _lastJsonLine(fullOut + '\n' + lineBuf);
      if (result && result.type === 'result' && result.status === 'finished' && result.record) {
        const patch = _mergePythonMetadata(cur, result.record);
        patch.status = 'finished';
        patch.error = null;
        patch.failure_kind = 'completed';
        patch.exit_code = code ?? null;
        patch.termination_signal = signal || null;
        patch.timed_out = false;
        patch.last_progress = lastProgress || null;
        patch.stderr_summary = _sanitizeStderrSummary(stderrBuf);
        finalize(patch);
      } else {
        const failure = _classifyProcessFailure({
          code, signal, timedOut: timeoutFired.value, result, stderr: stderrBuf,
        });
        finalize({
          status: 'failed',
          error: failure.error,
          failure_kind: failure.failure_kind,
          error_code: failure.error_code || null,
          error_details: failure.error_details || null,
          possible_causes: failure.possible_causes || null,
          exit_code: failure.exit_code,
          termination_signal: failure.termination_signal,
          timed_out: failure.timed_out,
          last_progress: lastProgress || null,
          stderr_summary: failure.stderr_summary,
        });
      }
    });
    proc.on('error', (err) => {
      finalize({
        status: 'failed',
        error: `Failed to start Python: ${err.message}`,
        failure_kind: 'spawn_error',
        exit_code: null,
        termination_signal: null,
        timed_out: false,
        last_progress: lastProgress || null,
        stderr_summary: _sanitizeStderrSummary(stderrBuf),
        possible_causes: ['python executable not found or spawn failure'],
      });
    });
    return experiments.get(rec.experiment_id) || rec;
  } catch (e) {
    releaseSlot();
    // If setup failed after creating the record, don't leave a queued/running
    // ghost with no process.
    try {
      if (rec && experiments.get(rec.experiment_id)) {
        const cur = experiments.get(rec.experiment_id);
        if ((cur.status === 'queued' || cur.status === 'running') && !cur._proc) {
          _updateRecord(cur.experiment_id, { status: 'failed', error: `Failed to start experiment: ${e.message}` });
        }
      }
    } catch (_) {}
    throw e;
  }
}

function getExperiment(exp_id) {
  if (!_isValidId(exp_id, 'exp')) throw _err(`Invalid experiment_id.`, 'bad_request', 400);
  let rec;
  if (experiments.has(exp_id)) {
    const { _proc, ...rest } = experiments.get(exp_id);
    rec = rest;
  } else {
    rec = _readRecord(exp_id);
  }
  return { ...rec, available_artifacts: _availableArtifacts(exp_id) };
}

function listExperiments() {
  const base = path.resolve(path.join(__dirname, 'ml_experiments'));
  let ids = [...experiments.keys()];
  try {
    if (fs.existsSync(base)) {
      for (const name of fs.readdirSync(base)) {
        if (_isValidId(name, 'exp') && !experiments.has(name)) ids.push(name);
      }
    }
  } catch (_) {}
  const out = [];
  for (const id of ids) {
    try { out.push(_publicRecord(getExperiment(id))); } catch (_) {}
  }
  out.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
  return out;
}

function renameExperiment(exp_id, name) {
  const rec = getExperiment(exp_id);
  _updateRecord(exp_id, { name: String(name || '').slice(0, 120) });
  return getExperiment(exp_id);
}

function deleteExperiment(exp_id) {
  getExperiment(exp_id);
  const cur = experiments.get(exp_id);
  if (cur && cur._proc && cur.status === 'running') {
    try { cur._proc.kill('SIGKILL'); } catch (_) {}
  }
  experiments.delete(exp_id);
  const dir = _expDir(exp_id);
  try { fs.rmSync(dir, { recursive: true, force: true }); } catch (_) {}
  return { experiment_id: exp_id, deleted: true };
}

function _iterExperimentRecords() {
  const ids = new Set(experiments.keys());
  const base = path.resolve(path.join(__dirname, 'ml_experiments'));
  try {
    if (fs.existsSync(base)) {
      for (const name of fs.readdirSync(base)) {
        if (_isValidId(name, 'exp')) ids.add(name);
      }
    }
  } catch (_) {}
  const out = [];
  for (const id of ids) {
    let rec = experiments.get(id);
    if (!rec) {
      try { rec = _readRecord(id); } catch (_) { continue; }
    }
    out.push(rec);
  }
  return out;
}

function _dirSizeBytes(dir) {
  let total = 0;
  try {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, entry.name);
      if (entry.isDirectory()) total += _dirSizeBytes(p);
      else if (entry.isFile()) { try { total += fs.statSync(p).size; } catch (_) {} }
    }
  } catch (_) {}
  return total;
}

// Explicit, opt-in retention. Deletes old finished experiments (and failed
// experiments only when ML_EXPERIMENT_RETENTION_INCLUDE_FAILED=1) older than
// ML_EXPERIMENT_RETENTION_DAYS (0/disabled by default). Never touches
// running/queued jobs (including live child processes), experiments referenced
// by another experiment (rerun_of/parent_id), or ml_workspaces/ (user
// datasets). Dry-run reports without deleting. Deletion only happens when the
// caller explicitly invokes this (HTTP retention endpoint) AND the retention
// policy is configured.
function pruneExperiments({
  dryRun = false,
  retentionDays = ML_EXPERIMENT_RETENTION_DAYS,
  now = Date.now(),
  includeFailed = process.env.ML_EXPERIMENT_RETENTION_INCLUDE_FAILED === '1',
} = {}) {
  const days = Number(retentionDays);
  const enabled = Number.isFinite(days) && days > 0;
  const result = {
    enabled,
    retentionDays: enabled ? days : 0,
    dryRun: !!dryRun,
    deleted: [],
    retained: [],
    errors: [],
  };
  const records = _iterExperimentRecords();
  if (!enabled) {
    for (const r of records) {
      result.retained.push({
        experiment_id: r.experiment_id,
        status: r.status,
        updated_at: r.updated_at || r.created_at,
        reason: 'retention_disabled',
      });
    }
    return result;
  }
  const cutoff = now - days * 86400000;
  const referenced = new Set();
  for (const r of records) {
    if (r.rerun_of) referenced.add(r.rerun_of);
    if (r.parent_id) referenced.add(r.parent_id);
  }
  for (const r of records) {
    const id = r.experiment_id;
    const updated = r.updated_at || r.created_at;
    const updatedMs = Date.parse(updated);
    const base = { experiment_id: id, status: r.status, updated_at: updated };
    if (r.status === 'running' || r.status === 'queued' || r._proc) {
      result.retained.push({ ...base, reason: 'active' });
      continue;
    }
    if (referenced.has(id)) {
      result.retained.push({ ...base, reason: 'referenced' });
      continue;
    }
    if (r.status !== 'finished' && !(includeFailed && r.status === 'failed')) {
      result.retained.push({ ...base, reason: r.status === 'failed' ? 'failed_retained' : `status_${r.status}` });
      continue;
    }
    if (!Number.isFinite(updatedMs) || updatedMs >= cutoff) {
      result.retained.push({ ...base, reason: 'within_retention' });
      continue;
    }
    if (dryRun) {
      result.deleted.push({ ...base, would_delete: true, bytes: _dirSizeBytes(_expDir(id)) });
      continue;
    }
    try {
      const bytes = _dirSizeBytes(_expDir(id));
      fs.rmSync(_expDir(id), { recursive: true, force: true });
      experiments.delete(id);
      result.deleted.push({ ...base, bytes });
    } catch (e) {
      result.errors.push({ experiment_id: id, error: e.message });
    }
  }
  result.deleted.sort((a, b) => String(a.experiment_id).localeCompare(String(b.experiment_id)));
  result.retained.sort((a, b) => String(a.experiment_id).localeCompare(String(b.experiment_id)));
  return result;
}

function getActiveExperimentCount() { return activeExperimentRuns.size; }

function rerunExperiment(exp_id) {
  const rec = getExperiment(exp_id);
  if (!rec.config) throw _err('Experiment has no stored config to rerun.', 'bad_request', 400);
  return runExperiment(rec.config, { rerun_of: exp_id });
}

function compareExperiments(ids) {
  if (!Array.isArray(ids) || ids.length < 2) {
    throw _err('Select at least two experiments to compare.', 'bad_request', 400);
  }
  if (ids.length > 8) throw _err('Compare at most 8 experiments.', 'bad_request', 400);
  return ids.map((id) => {
    const rec = getExperiment(String(id));
    if (!rec.config) throw _err(`Experiment ${id} has no stored config.`, 'bad_request', 400);
    return {
      experiment_id: rec.experiment_id,
      name: rec.name || '',
      status: rec.status,
      task: rec.task,
      created_at: rec.created_at,
      runtime_sec: rec.runtime_sec,
      dataset: rec.config.workspace_id,
      target_column: rec.config.target_column,
      feature_columns: rec.config.feature_columns,
      split: rec.config.split,
      preprocessing: rec.preprocessing || rec.config.preprocessing,
      preprocessing_summary: rec.preprocessing_summary || null,
      dataset_sha256: (rec.dataset && rec.dataset.sha256) || null,
      dataset_rows: (rec.dataset && rec.dataset.rows) || null,
      model_family: rec.config.model.family,
      model_params: rec.model_params || rec.config.model.params,
      seed: rec.seed != null ? rec.seed : rec.config.seed,
      cv: rec.config.cv,
      metrics: rec.metrics || null,
      artifacts: Array.isArray(rec.artifacts) ? rec.artifacts : [],
      software: rec.software || null,
      error: rec.error || null,
    };
  });
}

async function predictWithExperiment(exp_id, input) {
  const rec = getExperiment(exp_id);
  if (rec.status !== 'finished') {
    throw _err(`Experiment is not finished (status=${rec.status}).`, 'bad_request', 400);
  }
  const dir = _expDir(exp_id);
  const modelPath = path.join(dir, 'model.joblib');
  if (!fs.existsSync(modelPath)) throw _err('Model artifact missing for experiment.', 'missing_artifact', 404);
  const args = ['ml/experiment_runner.py', 'predict', '--model', modelPath];
  let tmpCsv = null;
  if (input.rows) {
    args.push('--rows-json', JSON.stringify(input.rows));
  } else if (input.csv) {
    tmpCsv = path.join(os.tmpdir(), `mlpred_${exp_id}.csv`);
    fs.writeFileSync(tmpCsv, input.csv, 'utf8');
    args.push('--csv', tmpCsv);
  } else if (input.workspace_id) {
    const frame = await _workspaceRowsForPredict(input.workspace_id, input.row_filter, input.max_rows);
    args.push('--rows-json', JSON.stringify(frame));
  }
  const outPath = path.join(dir, 'predictions.csv');
  args.push('--out', outPath);
  try {
    const run = await _runPython(args, { timeoutMs: 120000 });
    const payload = _throwPythonResult(run, { prefix: 'Prediction failed', defaultCode: 'predict_error' });
    return { experiment_id: exp_id, rows: payload.rows, count: payload.count, output: 'predictions.csv' };
  } finally {
    if (tmpCsv) { try { fs.unlinkSync(tmpCsv); } catch (_) {} }
  }
}

async function _workspaceRowsForPredict(workspace_id, filters, max_rows) {
  const p = _wsPaths(workspace_id);
  if (!fs.existsSync(p.data)) throw _err(`Unknown dataset workspace.`, 'not_found', 404);
  const run = await _runPython(
    ['ml/experiment_runner.py', 'predict-rows',
      '--workspace', path.join(__dirname), '--ws', workspace_id,
      '--filters-json', JSON.stringify(filters || []),
      '--max-rows', String(max_rows || 500)],
    { timeoutMs: 60000 });
  const payload = _throwPythonResult(run, { prefix: 'Could not read dataset rows', defaultCode: 'predict_error' });
  return payload.rows;
}

function getModelCatalog() {
  return {
    classification: CLASSIFICATION_MODELS.map((f) => ({ family: f })),
    regression: REGRESSION_MODELS.map((f) => ({ family: f })),
  };
}

module.exports = {
  experiments,
  validateDatasetUpload,
  validateHfDataset,
  searchHfDatasets,
  getHfDatasetInfo,
  validateHfSearch,
  validateView,
  validateSplitConfig,
  validatePreprocessingConfig,
  validateModelConfig,
  validateCvConfig,
  validateSearchConfig,
  validateExperimentConfig,
  validatePredictRequest,
  ingestUpload,
  ingestHf,
  hasActiveIngest,
  getWorkspace,
  splitPreview,
  createExperimentRecord,
  runExperiment,
  getExperiment,
  listExperiments,
  renameExperiment,
  deleteExperiment,
  rerunExperiment,
  pruneExperiments,
  getActiveExperimentCount,
  compareExperiments,
  predictWithExperiment,
  getModelCatalog,
  _mergePythonMetadata,
  ML_MAX_DATASET_BYTES,
  ML_MAX_DATASET_ROWS,
  ML_MAX_FEATURES,
  ML_MAX_TRAIN_TIME_SEC,
  ML_MAX_CV_FOLDS,
  ML_MAX_SEARCH_TRIALS,
  ML_MAX_PREDICT_ROWS,
  ML_MAX_ARTIFACT_BYTES,
  ML_MAX_CONCURRENT_EXPERIMENTS,
  ML_EXPERIMENT_RETENTION_DAYS,
  CLASSIFICATION_MODELS,
  REGRESSION_MODELS,
};
