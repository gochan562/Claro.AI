'use strict';

// GPU provider abstraction for Claro.AI.
//
//   GPUBackend (interface)
//   ├── ZeroGPUBackend (default)   → Hugging Face ZeroGPU Space Gradio API
//   └── ModalBackend              → existing Modal endpoints (unchanged)
//
// The frontend notebook currently builds a combined Python cell (loader +
// inference) and sends it to POST /api/run-cell (or to the SSE
// /api/stream-logs).  Modal expects arbitrary Python (`{ code }`) because it
// runs the notebook verbatim on a remote A10G.
//
// The ZeroGPU Space, by contrast, only exposes a narrow Gradio endpoint:
//
//   POST   {space}/gradio_api/call/v2/generate        {"prompt": str, "max_new_tokens": int}
//   GET    {space}/gradio_api/call/generate/<event_id>   → SSE stream ending in
//                                                         event: complete
//                                                         data: ["<output str>"]
//
// So for ZeroGPU we do NOT forward arbitrary notebook Python.  Instead we
// accept a structured request { model_id, task, inputs } and map it to the
// Space's { prompt, max_new_tokens } surface.  The model itself is loaded and
// executes inside the Space (Gochan562/claro_ai_gpu hard-codes
// HuggingFaceTB/SmolLM3-3B today).  The local client only communicates with
// the Space; it never imports torch/transformers.
//
// Configuration (env vars):
//   GPU_PROVIDER   = "zerogpu" (default) | "modal"
//   ZEROGPU_SPACE  = "Gochan562/claro_ai_gpu"
//   ZEROGPU_API    = full base URL override
//                     (default: https://{owner}-{repo-underscores}.hf.space)
//   ZEROGPU_TIMEOUT_MS = per-call timeout, default 120000
//
//   MODAL_RUN_URL / MODAL_STREAM_URL / MODAL_AUTH_SECRET (existing, unchanged)

const { Readable } = require('stream');

// ────────────────────────────────────────────────────────────────────────────
// Shared errors
// ────────────────────────────────────────────────────────────────────────────
class GpuError extends Error {
  constructor(message, code, status = 502, cause) {
    super(message);
    this.name = 'GpuError';
    this.code = code;       // machine-readable: 'space_unavailable' | 'zerogpu_quota' | ...
    this.status = status;
    if (cause) this.cause = cause;
  }
}

// ZeroGPU GPU-availability failures are infrastructure conditions, not model
// errors. The Space surfaces torch's "RuntimeError: No CUDA GPUs are
// available" (and equivalent worker GPU-allocation messages) either inside a
// [CLARO:<code>] complete frame or as a bare SSE error frame. Detect by
// message content ONLY — never by exception type name alone — and report a
// dedicated code with a user-facing message. Raw diagnostics stay in the
// server logs (every frame is logged before classification).
const GPU_UNAVAILABLE_RE = /No CUDA GPUs? are available|GPU unavailable|cannot provide a GPU|No GPU device/i;
const GPU_UNAVAILABLE_MESSAGE = 'GPU unavailable right now. Please try again later.';

// ── Reliability: transient-failure classification and bounded retry ─────────
// Only infrastructure conditions that have NOT consumed GPU work are retried:
//   * Space sleeping / restarting (HTTP 502/503 on the first contact)
//   * network-level failure reaching the Space (504)
//   * ZeroGPU capacity wait ("No GPU was available after Ns" — the queue
//     returned without ever allocating a GPU, so nothing was billed)
// Model errors, worker crashes, malformed responses, quota/billing denials,
// auth failures and user cancellation are NEVER retried.
const ZEROGPU_RETRY_ATTEMPTS = Math.max(0, Number(process.env.ZEROGPU_RETRY_ATTEMPTS ?? 2));
const ZEROGPU_RETRY_BACKOFF_MS = Math.max(0, Number(process.env.ZEROGPU_RETRY_BACKOFF_MS ?? 1000));
// No SSE bytes for this long (Gradio sends heartbeats every ~15s) means the
// Space stalled: abort the read instead of hanging forever.
const ZEROGPU_STREAM_IDLE_MS = Math.max(100, Number(process.env.ZEROGPU_STREAM_IDLE_MS ?? 45000));
const ZEROGPU_CAPACITY_RE = /No GPU was available after \d|No GPU available after \d/i;

function isTransientGpuError(err) {
  return Boolean(err && err.transient);
}

function abortableSleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal && signal.aborted) return reject(Object.assign(new Error('cancelled'), { name: 'AbortError' }));
    const t = setTimeout(resolve, ms);
    if (signal) {
      const onAbort = () => {
        clearTimeout(t);
        reject(Object.assign(new Error('cancelled'), { name: 'AbortError' }));
      };
      signal.addEventListener('abort', onAbort, { once: true });
    }
  });
}

// Opaque Gradio-wrapped worker RuntimeError: the worker died carrying only
// the bare type name (observed when no GPU is allocated — the real "No CUDA
// GPUs are available" detail is replaced by the wrapper), e.g.
//   "unexpected error: 'RuntimeError'"
//   "gradio.exceptions.Error: 'RuntimeError'"
// A RuntimeError WITH detail (e.g. 'RuntimeError: mat1 …') is a genuine
// model error and must NOT match: the closing quote must be followed only
// by line end.
const OPAQUE_WORKER_RUNTIME_ERROR_RE = /['"]RuntimeError['"]\s*($|\n)/m;

function isGpuUnavailableMessage(message) {
  return GPU_UNAVAILABLE_RE.test(String(message || ''));
}

// Maps a Space [CLARO:<code>] complete-frame payload to a GpuError,
// reclassifying GPU-availability failures to gpu_unavailable. Codes the
// Space already pinned to a scheduler/GPU-state verdict (quota, timeout,
// oom, unavailable) are authoritative and never overridden — detection by
// message applies only to the remaining codes. All other codes pass through
// with the same status table as before.
const GPU_SCHEDULER_CODES = new Set(['zerogpu_quota', 'zerogpu_timeout', 'gpu_oom', 'gpu_unavailable']);

function throwClaroModelError(code, message) {
  if (!GPU_SCHEDULER_CODES.has(code) && isGpuUnavailableMessage(message)) {
    throw new GpuError(`ZeroGPU model error: ${GPU_UNAVAILABLE_MESSAGE}`, 'gpu_unavailable', 502);
  }
  // Opaque wrapper form of the same condition: code model_runtime carrying a
  // bare quoted 'RuntimeError' (Gradio wrapper signature) with no specific
  // detail. Detailed RuntimeErrors stay model_runtime.
  if (code === 'model_runtime' && OPAQUE_WORKER_RUNTIME_ERROR_RE.test(String(message || ''))) {
    throw new GpuError(`ZeroGPU model error: ${GPU_UNAVAILABLE_MESSAGE}`, 'gpu_unavailable', 502);
  }
  // Scheduler/auth phrases carry their own verdict even when a stale Space
  // wraps them in a generic code.
  if (code === 'model_runtime') {
    const msg = String(message || '').toLowerCase();
    if (msg.includes('runs limit') || msg.includes('zero gpu quota') ||
        msg.includes('zerogpu quota')) {
      throw new GpuError(
        'ZeroGPU quota exceeded: ' + String(message || '').trim(),
        'zerogpu_quota_exceeded', 429);
    }
    if (msg.includes('authenticate with a hugging face token')) {
      throw new GpuError(
        'Hugging Face authentication required for ZeroGPU quota: ' +
        String(message || '').trim(), 'huggingface_auth_required', 403);
    }
    if (msg.includes('is not a valid key-word argument') ||
        msg.includes('not a valid keyword argument')) {
      throw new GpuError(
        'Space API mismatch: the deployed Space does not accept this request ' +
        'shape (task_inputs may be missing — redeploy the Space). ' +
        String(message || '').trim(), 'space_api_mismatch', 502);
    }
  }
  const status =
    code === 'invalid_model_id'   ? 400 :
    code === 'bad_request'         ? 400 :
    code === 'invalid_input'       ? 400 :
    code === 'task_model_mismatch'  ? 422 :
    code === 'task_not_exposed'     ? 422 :
    code === 'task_not_supported'   ? 422 :
    code === 'space_api_mismatch'   ? 502 :
    code === 'huggingface_auth_required' ? 403 :
    code === 'zerogpu_quota_exceeded' ? 429 :
    code === 'model_load_error'     ? 502 :
    code === 'gguf_multiple_files'  ? 422 :
    code === 'gpu_oom'              ? 502 :
    code === 'zerogpu_quota'        ? 502 :
    code === 'gpu_unavailable'      ? 502 :
    502;
  throw new GpuError(`ZeroGPU model error: ${message}`, code, status);
}

// ────────────────────────────────────────────────────────────────────────────
// Helpers
// ────────────────────────────────────────────────────────────────────────────

// `Gochan562/claro_ai_gpu` → `https://gochan562-claro-ai-gpu.hf.space`
function defaultSpaceUrl(spaceId) {
  if (!spaceId || !/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(spaceId)) {
    throw new GpuError(
      `Invalid ZEROGPU_SPACE id: ${JSON.stringify(spaceId)}`,
      'space_unavailable',
      500
    );
  }
  const [owner, repo] = spaceId.split('/');
  const slug = `${owner.toLowerCase()}-${repo.replace(/[._]/g, '-').toLowerCase()}`;
  return `https://${slug}.hf.space`;
}

function safeReadSpaceResolvedUrl(env) {
  const space = env.ZEROGPU_SPACE || 'Gochan562/claro_ai_gpu';
  const base = env.ZEROGPU_API ? env.ZEROGPU_API.replace(/\/+$/, '') : defaultSpaceUrl(space);
  return { spaceId: space, base };
}

// Hard limit for max_new_tokens (matches Space side)
const MAX_NEW_TOKENS_LIMIT = 2048;

// Request deduplication cache (in-flight requests)
const _inflightRequests = new Map();

// Test hook: clears the dedup cache so suites can isolate requests from one
// another (the cache intentionally outlives a single run() by ~1s). No
// production caller; exported for test determinism only.
function __clearInflightRequestsForTests() {
  _inflightRequests.clear();
}

// Validate the structured request.  Returns a normalized object or throws.
function normalizeStructuredRequest(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    throw new GpuError('Malformed request body (expected an object)', 'bad_request', 400);
  }
  const modelId = String(body.model_id || '').trim();
  const task = String(body.task || 'text-generation').toLowerCase().trim();
  const inputs = body.inputs && typeof body.inputs === 'object' ? body.inputs : {};

  const _isLocalPath = modelId.startsWith('training_outputs/') || modelId.startsWith('./training_outputs/');
  if (!_isLocalPath && !/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(modelId)) {
    throw new GpuError(
      `Invalid model_id: ${modelId || '(empty)'}`,
      'invalid_model_id',
      400
    );
  }
  if (!task) {
    throw new GpuError('Invalid task: (empty)', 'bad_request', 400);
  }

  // The Space exposes one text-generation surface today.  We accept a
  // permissive `inputs` shape and coerce it to { prompt, max_new_tokens }.
  // Task-specific structured inputs (task-aware routing). Only known keys
  // pass; values must be strings/numbers — no nested objects on the wire.
  const TASK_INPUT_KEYS = ['question', 'context', 'text1', 'text2', 'document',
    'input_text', 'target_language', 'source_language', 'max_length',
    'min_length', 'top_k', 'instruction'];
  let taskInputs = {};
  const rawTaskInputs = inputs.task_inputs ?? body.task_inputs;
  if (rawTaskInputs !== undefined && rawTaskInputs !== null) {
    if (typeof rawTaskInputs !== 'object' || Array.isArray(rawTaskInputs)) {
      throw new GpuError('inputs.task_inputs must be an object of task-specific fields', 'bad_request', 400);
    }
    for (const [k, v] of Object.entries(rawTaskInputs)) {
      if (!TASK_INPUT_KEYS.includes(k)) {
        throw new GpuError(`Unknown task_inputs field: ${k}`, 'bad_request', 400);
      }
    }
    taskInputs = rawTaskInputs;
  }
  for (const k of TASK_INPUT_KEYS) {
    const v = inputs[k] ?? body[k];
    if (v !== undefined && v !== null && v !== '' && taskInputs[k] === undefined) {
      taskInputs[k] = v;
    }
  }
  for (const [k, v] of Object.entries(taskInputs)) {
    if (typeof v !== 'string' && typeof v !== 'number') {
      throw new GpuError(`task_inputs.${k} must be a string or number`, 'bad_request', 400);
    }
  }
  if (taskInputs.max_length !== undefined || taskInputs.min_length !== undefined) {
    for (const k of ['max_length', 'min_length']) {
      if (taskInputs[k] !== undefined) {
        const n = Number(taskInputs[k]);
        if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1) {
          throw new GpuError(`task_inputs.${k} must be a positive integer`, 'bad_request', 400);
        }
        taskInputs[k] = n;
      }
    }
  }
  if (taskInputs.top_k !== undefined) {
    const n = Number(taskInputs.top_k);
    if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1 || n > 20) {
      throw new GpuError('task_inputs.top_k must be an integer 1..20', 'bad_request', 400);
    }
    taskInputs.top_k = n;
  }
  const hasTaskInputs = Object.keys(taskInputs).length > 0;

  let prompt;
  if (typeof inputs.prompt === 'string') {
    prompt = inputs.prompt;
  } else if (typeof inputs.text === 'string') {
    prompt = inputs.text;
  } else if (Array.isArray(inputs.prompts) && inputs.prompts.length) {
    prompt = String(inputs.prompts[0]);
  } else if (Array.isArray(inputs.messages)) {
    // Render a tiny chat→prompt mapping so the chat/conversational task can
    // reuse the same Space.  No model-specific templating is assumed.
    prompt = inputs.messages
      .map((m) => {
        const role = String(m.role || 'user').toLowerCase();
        const content = typeof m.content === 'string' ? m.content : JSON.stringify(m.content ?? '');
        return `${role}: ${content}`;
      })
      .join('\n');
  } else if (Object.keys(taskInputs || {}).length) {
    // Task inputs (e.g. sentence-similarity text1/text2) can carry the whole
    // payload — prompt is optional for those tasks; the Space validates its
    // own required fields.
    prompt = '';
  } else {
    throw new GpuError(
      'inputs.prompt (or inputs.text/messages) is required for the ZeroGPU backend',
      'bad_request',
      400
    );
  }

  let maxNewTokens = 100;
  const raw = inputs.max_new_tokens ?? inputs.maxTokens ?? inputs.max_tokens;
  if (raw !== undefined && raw !== null) {
    const n = Number(raw);
    if (!Number.isFinite(n) || !Number.isInteger(n)) {
      throw new GpuError('inputs.max_new_tokens must be an integer', 'bad_request', 400);
    }
    maxNewTokens = n;
  }
  // Hard limit - reject instead of silent clamp
  if (maxNewTokens < 1) {
    throw new GpuError('inputs.max_new_tokens must be >= 1', 'bad_request', 400);
  }
  if (maxNewTokens > MAX_NEW_TOKENS_LIMIT) {
    throw new GpuError(
      `inputs.max_new_tokens exceeds hard limit of ${MAX_NEW_TOKENS_LIMIT}`,
      'bad_request',
      400
    );
  }


  // prompt_format: auto (default) | chat | raw. 'chat' applies the model's
  // own chat template Space-side (required by instruct models like
  // MuyaoYuan/LoCo-7B); 'raw' preserves historical verbatim tokenization.
  let prompt_format = inputs.prompt_format ?? body.prompt_format ?? 'auto';
  prompt_format = String(prompt_format).toLowerCase().trim();
  if (!['auto', 'chat', 'raw'].includes(prompt_format)) {
    throw new GpuError(
      'inputs.prompt_format must be one of auto/chat/raw',
      'bad_request',
      400
    );
  }

  // Optional parameters
  const temperature = inputs.temperature !== undefined ? Number(inputs.temperature) : 0.7;
  const top_p = inputs.top_p !== undefined ? Number(inputs.top_p) : 0.9;
  const gguf_file = inputs.gguf_file || null;
  const revision = inputs.revision || null;
  // LoRA adapter: may be HF id or local training_outputs path — validated server-side from job_id
  let adapter_path = body.adapter_path || body.adapter_dir || inputs.adapter_path || inputs.adapter_dir || null;
  if (adapter_path) {
    adapter_path = String(adapter_path).trim();
    if (adapter_path.includes('..') || adapter_path.startsWith('/') || adapter_path.startsWith('\\')) {
      throw new GpuError('Invalid adapter_path (traversal)', 'bad_request', 400);
    }
    // For HF adapter ids, must be owner/name; for local, must be under training_outputs
    if (adapter_path.includes('/') && !adapter_path.startsWith('training_outputs/')) {
      if (!/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(adapter_path)) {
        throw new GpuError('Invalid adapter_path', 'bad_request', 400);
      }
    } else if (!adapter_path.includes('/') && adapter_path) {
      throw new GpuError('Invalid adapter_path', 'bad_request', 400);
    }
  } else {
    adapter_path = null;
  }

  // Allow local training output paths for full fine-tuned models (e.g. training_outputs/train_xxx)
  // These are not HF ids but local dirs validated server-side via job_id
  const isLocalPath = modelId.startsWith('training_outputs/') || modelId.startsWith('./training_outputs/');
  if (!isLocalPath && !/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(modelId)) {
    throw new GpuError(
      `Invalid model_id: ${modelId || '(empty)'}`,
      'invalid_model_id',
      400
    );
  }

  return { modelId, task, prompt, max_new_tokens: maxNewTokens, temperature, top_p, gguf_file, revision, adapter_path, prompt_format, taskInputs: hasTaskInputs ? taskInputs : null };
}

// Generate a deduplication key for a request
function _dedupKey(modelId, task, prompt, maxNewTokens, temperature, top_p, prompt_format, taskInputs) {
  const crypto = require('crypto');
  const hash = crypto.createHash('sha256');
  const ti = taskInputs ? JSON.stringify(taskInputs) : '';
  hash.update(`${modelId}|${task}|${prompt}|${maxNewTokens}|${temperature}|${top_p}|${prompt_format || 'auto'}|${ti}`);
  return hash.digest('hex').slice(0, 16);
}

// ────────────────────────────────────────────────────────────────────────────
// ZeroGPUBackend
// ────────────────────────────────────────────────────────────────────────────
class ZeroGPUBackend {
  constructor(env) {
    const { spaceId, base } = safeReadSpaceResolvedUrl(env);
    this.spaceId = spaceId;
    this.base = base;
    // Server-side Hugging Face token for ZeroGPU scheduling. Without it,
    // every visitor shares the Space's ANONYMOUS ZeroGPU quota ("exceeded
    // your ZeroGPU runs limit. Authenticate with a Hugging Face token").
    // The token lives ONLY in server env — never sent to the frontend and
    // never logged. A per-request caller token (Authorization header)
    // overrides it; the frontend sends none today.
    this.serverHfToken =
      env.HF_TOKEN || env.ZEROGPU_TOKEN || env.HUGGING_FACE_HUB_TOKEN || null;
    this.timeoutMs = Number(env.ZEROGPU_TIMEOUT_MS || 120000);
    // Reliability config (env defaults, per-instance for tests/embedders)
    this.retryAttempts = Math.max(0, Number(env.ZEROGPU_RETRY_ATTEMPTS ?? 2));
    this.retryBackoffMs = Math.max(0, Number(env.ZEROGPU_RETRY_BACKOFF_MS ?? 1000));
    this.streamIdleMs = Math.max(100, Number(env.ZEROGPU_STREAM_IDLE_MS ?? 45000));
  }

  get kind() { return 'zerogpu'; }

  async status() {
    // Lightweight reachability probe.  We hit the Gradio API info endpoint,
    // which is cheap and does not queue a GPU call.  Some Spaces do not
    // expose /gradio_api/config but always expose /gradio_api/info.
    const probePaths = ['/gradio_api/info', '/gradio_api/config'];
    let lastErr;
    for (const p of probePaths) {
      try {
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 6000);
        const r = await fetch(`${this.base}${p}`, { signal: ctrl.signal });
        clearTimeout(timer);
        if (r.ok) {
          return {
            state: 'connected',
            provider: 'zerogpu',
            space: this.spaceId,
            base: this.base,
            endpoint: p,
            httpStatus: r.status,
          };
        }
        lastErr = new Error(`HTTP ${r.status} on ${p}`);
      } catch (err) {
        lastErr = err.name === 'AbortError' ? new Error('timeout') : err;
      }
    }
    return {
      state: 'disconnected',
      provider: 'zerogpu',
      space: this.spaceId,
      base: this.base,
      error: lastErr ? lastErr.message : 'unknown',
    };
  }

  // POST → returns {event_id}.  Pure JSON, never SSE here.
  // The Space's `/generate(prompt, max_new_tokens, model_id, task)` is the
  // generic backend endpoint: it uses `model_id` + `task` to load and run any
  // supported repo (Transformers / Diffusers / GGUF) instead of hard-coding
  // a single model.  We forward the validated model_id/task alongside the
  // prompt so the Space actually does the requested work.
  async _postGenerate(prompt, maxNewTokens, signal, modelId, task, authToken, temperature, top_p, gguf_file, revision, adapter_path, prompt_format, taskInputs) {
    const url = `${this.base}/gradio_api/call/v2/generate`;
    const body = { prompt, max_new_tokens: maxNewTokens };
    if (modelId) body.model_id = modelId;
    if (task) body.task = task;
    // Only send temperature/top_p if they differ from defaults (backward compat)
    if (temperature !== undefined && temperature !== 0.7) body.temperature = temperature;
    if (top_p !== undefined && top_p !== 0.9) body.top_p = top_p;
    if (gguf_file) body.gguf_file = gguf_file;
    if (revision) body.revision = revision;
    if (adapter_path) body.adapter_path = adapter_path;
    // prompt_format: omit 'auto' (the Space default) so older Spaces without
    // the parameter never see an unknown kwarg; send explicit chat/raw.
    if (prompt_format && prompt_format !== 'auto') body.prompt_format = prompt_format;
    // Task-specific structured inputs as a JSON string (Gradio textbox param).
    // Omitted entirely when empty so older Spaces are unaffected.
    if (taskInputs && Object.keys(taskInputs).length) {
      body.task_inputs = JSON.stringify(taskInputs);
    }
    const headers = { 'Content-Type': 'application/json' };
    const hfToken = authToken || this.serverHfToken;
    if (hfToken) headers['Authorization'] = `Bearer ${hfToken}`;
    const res = await fetch(url, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal,
    });
    if (res.status === 404) {
      // Schema mismatch: the /v2/generate endpoint is absent (old Gradio
      // version, renamed API, or not a Gradio Space at all).
      throw new GpuError(
        `ZeroGPU Space endpoint not found at ${url}. The Space may be misconfigured or the /generate API renamed — redeploy or update the Space.`,
        'space_api_mismatch',
        502
      );
    }
    if (res.status === 401 || res.status === 403) {
      // Hugging Face rejected the configured token (invalid/expired/no access).
      const detail = await res.text().catch(() => '');
      throw new GpuError(
        `Hugging Face rejected the ZeroGPU credentials (HTTP ${res.status}). ` +
        'Check the HF_TOKEN configured on the server (invalid, expired, or ' +
        `lacks access to this Space).${detail ? ' Detail: ' + detail.slice(0, 160) : ''}`,
        'huggingface_auth_required',
        401
      );
    }
    if (res.status === 502 || res.status === 503 || res.status === 429) {
      // HF Spaces Sleeping/Error state or rate-limited — transient: a retry
      // after a short wait usually reaches a live Space. No GPU work was
      // started (the POST never returned an event_id), so retrying is safe.
      const detail = await res.text().catch(() => '');
      const sleepMsg = /sleeping|paused|building|loading/i.test(detail);
      const err = new GpuError(
        sleepMsg
          ? `ZeroGPU Space is unavailable (HTTP ${res.status}). It may be sleeping or building — retrying may wake it.`
          : `ZeroGPU Space rejected the request (HTTP ${res.status}): ${detail.slice(0, 200)}`,
        'space_unavailable',
        res.status
      );
      err.transient = true;
      throw err;
    }
    if (!res.ok) {
      const detail = await res.text().catch(() => '');
      throw new GpuError(
        `ZeroGPU Space call failed (HTTP ${res.status}): ${detail.slice(0, 200)}`,
        'space_unavailable',
        res.status
      );
    }
    const ctype = res.headers?.get('content-type') || 'unknown';
    const raw = await res.text();
    console.error('[ZeroGPU POST] status:', res.status, 'content-type:', ctype, 'body:', raw.slice(0, 1000));
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch (err) {
      throw new GpuError(`ZeroGPU returned non-JSON response: ${err.message}`, 'malformed_response', 502);
    }
    const eventId = payload && payload.event_id;
    if (!eventId || typeof eventId !== 'string') {
      throw new GpuError(`ZeroGPU did not return an event_id: ${JSON.stringify(payload).slice(0, 200)}`, 'malformed_response', 502);
    }
    return eventId;
  }

  // GET the SSE stream for an event_id and return the final `complete` payload.
  // `onLine` is optional and receives every raw SSE line (for live terminal).
  async _streamResult(eventId, signal, onLine, authToken) {
    const url = `${this.base}/gradio_api/call/generate/${encodeURIComponent(eventId)}`;
    const headers = {};
    const hfToken = authToken || this.serverHfToken;
    if (hfToken) headers['Authorization'] = `Bearer ${hfToken}`;
    const res = await fetch(url, { signal, headers });
    if (res.status === 404) {
      throw new GpuError('ZeroGPU event was not found (event expired or Space restarted).', 'space_unavailable', 502);
    }
    if (!res.ok || !res.body) {
      const detail = await res.text().catch(() => '');
      throw new GpuError(`ZeroGPU stream open failed (HTTP ${res.status}): ${detail.slice(0, 200)}`, 'space_unavailable', res.status || 502);
    }
    const streamCtype = res.headers?.get('content-type') || 'unknown';
    console.error('[ZeroGPU STREAM] status:', res.status, 'content-type:', streamCtype);

    const nodeStream = Readable.fromWeb(res.body);
    // Inactivity watchdog: if no bytes arrive (the Space froze, heartbeats
    // stopped), abort the read instead of hanging forever.
    let lastActivity = Date.now();
    const pollMs = Math.max(50, Math.min(1000, this.streamIdleMs / 2));
    const idleTimer = setInterval(() => {
      if (Date.now() - lastActivity > this.streamIdleMs) {
        const err = new Error(`ZeroGPU stream stalled (no data for ${Math.round(this.streamIdleMs / 1000)}s)`);
        err.name = 'AbortError';
        err.stall = true;
        nodeStream.destroy(err);
      }
    }, pollMs);
    const clearIdle = () => clearInterval(idleTimer);

    let buffer = '';
    let eventType = '';
    let dataBuf = '';
    let resolved = false;
    let hadError = false;
    let errMsg = '';

    try {
    for await (const chunk of nodeStream) {   // may throw on stall (see catch)
      lastActivity = Date.now();
      buffer += chunk.toString('utf8');
      let idx;
      while ((idx = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, idx).replace(/\r$/, '');
        buffer = buffer.slice(idx + 1);
        // Parse SSE framing fields (no multi-line data folding expected here).
        if (line === '' || line === '\r') {
          // frame boundary
          if (eventType && dataBuf !== '' && onLine) {
            // Emit the parsed line so the UI can mirror what the GPU produced.
            onLine(`event: ${eventType}\ndata: ${dataBuf}`);
          }
          if (eventType) {
            if (eventType === 'complete') {
              resolved = true;
              console.error('[ZeroGPU STREAM] complete frame:', dataBuf.slice(0, 3000));
              try {
                const parsed = JSON.parse(dataBuf);
                // Gradio returns an array: ["<generated text>"]
                const text = Array.isArray(parsed) ? parsed[0] : parsed;
                const out = typeof text === 'string' ? text : JSON.stringify(text);
                // The Space now returns structured error strings of the form
                // "[CLARO:<code>] <message>" when a model fails to load (or the
                // task is incompatible).  Detect them so the local provider can
                // surface typed error codes instead of presenting an error as
                // though it were generated text.
                const m = typeof out === 'string' ? out.match(/^\[CLARO:([a-z_]+)\]\s*(.*)$/s) : null;
                if (m) {
                  throwClaroModelError(m[1], m[2]);
                }
                return out;
              } catch (err) {
                if (err && err instanceof GpuError) throw err;
                throw new GpuError(`ZeroGPU returned malformed complete frame: ${dataBuf.slice(0, 200)}`, 'malformed_response', 502);
              }
            }
            if (eventType === 'error') {
              hadError = true;
              errMsg = dataBuf;
              console.error('[ZeroGPU STREAM] error frame:', dataBuf.slice(0, 3000));
            }
          }
          eventType = '';
          dataBuf = '';
          continue;
        }
        if (line.startsWith('event:')) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataBuf = line.slice(5).trim();
        } else if (line.endsWith(': heartbeat')) {
          // Gradio Keep-alive — intentionally ignored.
        }
      }
    }

    // Flush any pending frame if the stream ended without a trailing blank line
    if (eventType && dataBuf !== '') {
      if (eventType === 'complete') {
        resolved = true;
        try {
          const parsed = JSON.parse(dataBuf);
          const text = Array.isArray(parsed) ? parsed[0] : parsed;
          const out = typeof text === 'string' ? text : JSON.stringify(text);
          const m = typeof out === 'string' ? out.match(/^\[CLARO:([a-z_]+)\]\s*(.*)$/s) : null;
          if (m) {
            throwClaroModelError(m[1], m[2]);
          }
          return out;
        } catch (err) {
          if (err && err instanceof GpuError) throw err;
          throw new GpuError(`ZeroGPU returned malformed complete frame: ${dataBuf.slice(0, 200)}`, 'malformed_response', 502);
        }
      }
      if (eventType === 'error') {
        hadError = true;
        errMsg = dataBuf;
        console.error('[ZeroGPU STREAM] error frame (flush):', dataBuf.slice(0, 3000));
      }
    }

    } catch (err) {
      clearIdle();
      if (err && err.stall) {
        // Space froze mid-stream: typed, transient (the queue may succeed on
        // a fresh attempt — no completed GPU work is re-billed blindly, and
        // the retry budget below is bounded)
        const e = new GpuError(
          `ZeroGPU stream stalled (no data for ${Math.round(this.streamIdleMs / 1000)}s). The worker may have crashed — retrying once may help, or try again later.`,
          'zerogpu_timeout', 504);
        e.transient = true;
        throw e;
      }
      throw err;
    } finally { clearIdle(); }
    if (hadError) {
      // Gradio error frames come in two shapes:
      //   {"error": "...", "title": "ZeroGPU worker error"}
      //   "404: Not Found"
      let message = errMsg;
      let code = 'zerogpu_runtime';
      let status = 502;
      let transientCapacity = false;
      try {
        const parsed = JSON.parse(errMsg);
        if (parsed && typeof parsed === 'object' && parsed.error) message = parsed.error;
        if (parsed && parsed.title === 'ZeroGPU queue timeout') code = 'zerogpu_timeout';
        // A worker crash ("ZeroGPU worker error") is only a QUOTA problem
        // when the message says so — otherwise it is a runtime crash and
        // must not be misreported as a billing issue.
        if (parsed && parsed.title === 'ZeroGPU worker error'
            && code === 'zerogpu_runtime'
            && !/quota|runs.?limit|credits|exceed/i.test(String(message))) {
          code = 'zerogpu_runtime';
          message = `ZeroGPU worker crashed: ${message}`;
        } else if (parsed && parsed.title === 'ZeroGPU worker error') {
          code = 'zerogpu_quota';
        }
      } catch {
        // already a string
      }
      if (/No GPU available|quota|runs.?limit|credits|exceed|GHA seconds|GPU is not available/i.test(message)) code = 'zerogpu_quota';
      // GPU-availability detection only refines the default code: verdicts the
      // classifier already reached above (quota, timeout, oom, …) are kept.
      if (code === 'zerogpu_runtime' && isGpuUnavailableMessage(message)) code = 'gpu_unavailable';
      if (/No GPU was available after \d|No GPU available after \d/i.test(message)) {
        code = 'zerogpu_timeout';
        transientCapacity = true;   // no GPU was ever allocated: retry is safe
      }
      if (/Not Found/i.test(message)) code = 'space_unavailable';
      if (/Unrecognized|does not have|model_type|from_pretrained/i.test(message)) code = 'invalid_model_id';
      if (/out of memory/i.test(message)) code = 'gpu_oom';
      let displayMessage = message;
      if (code === 'zerogpu_timeout') {
        displayMessage = 'ZeroGPU timeout: this model took too long to initialize or execute within ZeroGPU\'s execution limit. Try a smaller/quantized model or switch GPU provider.';
      }
      if (code === 'gpu_oom') {
        displayMessage = 'GPU out of memory: this model does not fit on the available ZeroGPU. Try a smaller/quantized model or switch GPU provider.';
      }
      if (code === 'zerogpu_quota') {
        displayMessage = 'ZeroGPU cannot provide a GPU right now (quota exhausted, runs limit, or no capacity). Check the Space owner\u2019s ZeroGPU quota/billing and retry later. The model itself was not the problem.';
      }
      if (code === 'gpu_unavailable') {
        displayMessage = 'GPU unavailable right now. Please try again later.';
      }
      const err = new GpuError(`ZeroGPU error: ${displayMessage}`, code, status);
      if (transientCapacity) err.transient = true;
      throw err;
    }
    if (!resolved) {
      throw new GpuError('ZeroGPU stream closed without a complete frame.', 'malformed_response', 502);
    }
    return '';
  }

  // run(body, signal, onLine, authToken): { output, stderr }
  async run(body, signal, onLine, authToken) {
    const { modelId, task, prompt, max_new_tokens, temperature, top_p, gguf_file, revision, prompt_format, taskInputs } = normalizeStructuredRequest(body);

    // Request deduplication: check if identical request is already in-flight
    const dedupKey = _dedupKey(modelId, task, prompt, max_new_tokens, temperature, top_p, prompt_format, taskInputs);
    if (_inflightRequests.has(dedupKey)) {
      console.log('[ZeroGPU] Deduplicating request:', dedupKey);
      if (onLine) onLine(`↗ ZeroGPU (dedup) → ${this.spaceId}  model=${modelId} task=${task} max_new_tokens=${max_new_tokens}`);
      // Wait for the existing request to complete
      try {
        const result = await _inflightRequests.get(dedupKey);
        // Clean up after a short delay to allow rapid re-requests
        setTimeout(() => _inflightRequests.delete(dedupKey), 1000);
        return result;
      } catch (err) {
        _inflightRequests.delete(dedupKey);
        throw err;
      }
    }

    if (onLine) onLine(`↗ ZeroGPU → ${this.spaceId}  model=${modelId} task=${task} max_new_tokens=${max_new_tokens} temp=${temperature} top_p=${top_p}` + (prompt_format && prompt_format !== 'auto' ? ` prompt_format=${prompt_format}` : ''));

    // Create the promise and store it for deduplication
    const runPromise = this._runWithRetry(
      () => this._runInternal(prompt, max_new_tokens, signal, modelId, task, authToken, temperature, top_p, gguf_file, revision, onLine, prompt_format, taskInputs),
      signal, onLine);
    _inflightRequests.set(dedupKey, runPromise);

    try {
      const result = await runPromise;
      // Keep a *successful* result briefly so rapid-fire re-requests (double
      // clicks, component re-renders) reuse it instead of consuming quota.
      setTimeout(() => _inflightRequests.delete(dedupKey), 1000);
      return result;
    } catch (err) {
      // Failures are dropped immediately — never replay an error to a later
      // caller, and let a genuine retry make a real call.
      _inflightRequests.delete(dedupKey);
      throw err;
    }
  }

  async _runInternal(prompt, max_new_tokens, signal, modelId, task, authToken, temperature, top_p, gguf_file, revision, onLine, prompt_format, taskInputs) {
    let eventId;
    try {
      eventId = await this._postGenerate(prompt, max_new_tokens, signal, modelId, task, authToken, temperature, top_p, gguf_file, revision, undefined, prompt_format, taskInputs);
    } catch (err) {
      if (err.name === 'AbortError') throw new GpuError('ZeroGPU call was cancelled.', 'cancelled', 499);
      if (err.name === 'TypeError') {
        // fetch() throws TypeError on DNS/network failure — transient.
        const e = new GpuError(`Could not reach ZeroGPU Space ${this.spaceId}: ${err.message}`, 'space_unavailable', 504);
        e.transient = true;
        throw e;
      }
      throw err;
    }
    let text = '';
    try {
      text = await this._streamResult(eventId, signal, onLine, authToken);
    } catch (err) {
      if (err.name === 'AbortError') throw new GpuError('ZeroGPU stream was cancelled.', 'cancelled', 499);
      if (err.name === 'TypeError') {
        const e = new GpuError(`Lost connection to ZeroGPU stream: ${err.message}`, 'space_unavailable', 504);
        e.transient = true;
        throw e;
      }
      throw err;
    }
    return {
      output: `=== ZeroGPU output (${modelId}, task=${task}) ===\n${text}`,
      stderr: '',
    };
  }

  // Bounded retry for TAGGED-TRANSIENT failures only (Space sleeping /
  // restarting, network blips, ZeroGPU capacity wait). Model errors, worker
  // crashes, malformed responses, quota/billing denials, auth failures and
  // user cancellation are never retried. Backoff is bounded (env-tunable)
  // and every wait honours the caller's cancellation signal.
  async _runWithRetry(fn, signal, onLine) {
    const maxRetries = this.retryAttempts;
    let attempt = 0;
    for (;;) {
      try {
        return await fn();
      } catch (err) {
        const transient = isTransientGpuError(err);
        if (signal && signal.aborted) {
          // the user cancelled (possibly during the backoff or the failing
          // call itself): surface cancellation, not the underlying error
          throw new GpuError('ZeroGPU call was cancelled.', 'cancelled', 499);
        }
        if (!transient || attempt >= maxRetries) {
          throw err;
        }
        attempt += 1;
        const delay = this.retryBackoffMs * Math.pow(2, attempt - 1);
        if (onLine) {
          onLine(`⚠ ZeroGPU transient failure (${err.code}) — retry ${attempt}/${maxRetries} in ${Math.round(delay / 100) / 10}s…`, 'yellow');
        }
        await abortableSleep(delay, signal);
      }
    }
  }
}

// ────────────────────────────────────────────────────────────────────────────
// ModalBackend — wraps the existing Modal forwarding behaviour unchanged.
// ────────────────────────────────────────────────────────────────────────────
class ModalBackend {
  constructor(env) {
    this.env = env;
    this.runUrl = env.MODAL_RUN_URL || '';
    this.streamUrl = env.MODAL_STREAM_URL || '';
    this.authSecret = env.MODAL_AUTH_SECRET || '';
  }

  get kind() { return 'modal'; }
  get state() { return this.runUrl ? 'configured' : 'not-configured'; }

  async status() {
    if (!this.runUrl) {
      return { state: 'not-configured', provider: 'modal', gpuType: this.env.GPU_TYPE || 'A10G' };
    }
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 6000);
      const modalRes = await fetch(this.runUrl, { method: 'GET', signal: controller.signal });
      clearTimeout(timer);
      return {
        state: 'connected',
        provider: 'modal',
        gpuType: this.env.GPU_TYPE || 'A10G',
        httpStatus: modalRes.status,
      };
    } catch (err) {
      return {
        state: 'disconnected',
        provider: 'modal',
        gpuType: this.env.GPU_TYPE || 'A10G',
        error: err.name === 'AbortError' ? 'timeout' : err.message,
      };
    }
  }

  async callModal(url, body) {
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${this.authSecret || ''}`,
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); }
    catch { data = { error: text.slice(0, 500) }; }
    return { status: res.status, data };
  }

  // Modal expects arbitrary Python code in `{ code }` and runs the notebook
  // verbatim on an A10G.  This is intentionally unchanged from the original
  // behaviour so existing model-cell generation keeps working.
  async run(body, signal) {
    if (!this.runUrl) {
      throw new GpuError('MODAL_RUN_URL is not configured. Deploy trainer.py to Modal then set the env var.', 'modal_unconfigured', 500);
    }
    const code = typeof body === 'string' ? body : (body && body.code);
    if (!code || !String(code).trim()) {
      throw new GpuError('No code provided.', 'bad_request', 400);
    }
    const { status, data } = await this.callModal(this.runUrl, { code });
    if (data && data.error && status >= 500) throw new GpuError(data.error, 'modal_runtime', status);
    return { status, data };
  }

  async streamRun(code, signal, onLine) {
    const streamUrl = this.streamUrl || this.runUrl?.replace('-run-code.modal.run', '-run-code-stream.modal.run') || null;
    if (!streamUrl) {
      throw new GpuError('MODAL_STREAM_URL is not configured.', 'modal_unconfigured', 500);
    }
    const url = `${streamUrl}?code=${encodeURIComponent(code)}`;
    const modalRes = await fetch(url, {
      method: 'GET',
      headers: { Authorization: `Bearer ${this.authSecret || ''}` },
      signal,
    });
    if (!modalRes.ok || !modalRes.body) {
      const text = await modalRes.text().catch(() => '');
      throw new GpuError(`Modal error (${modalRes.status}): ${text.slice(0, 400)}`, 'modal_runtime', modalRes.status);
    }
    const nodeStream = Readable.fromWeb(modalRes.body);
    let buffer = '';
    for await (const chunk of nodeStream) {
      buffer += chunk.toString('utf8');
      let idx;
      while ((idx = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 1);
        if (onLine) onLine(line);
      }
    }
    if (buffer && onLine) onLine(buffer);
  }
}

// ────────────────────────────────────────────────────────────────────────────
// Resolver
// ────────────────────────────────────────────────────────────────────────────
function resolveBackend(env) {
  const provider = String(env.GPU_PROVIDER || 'zerogpu').toLowerCase().trim();
  if (provider === 'modal') return new ModalBackend(env);
  if (provider === 'zerogpu') return new ZeroGPUBackend(env);
  // Unknown provider → explicit error so misconfiguration is visible.
  throw new GpuError(
    `Unknown GPU_PROVIDER "${env.GPU_PROVIDER}". Use "zerogpu" or "modal".`,
    'bad_config',
    500
  );
}

module.exports = {
  GpuError,
  ZeroGPUBackend,
  ModalBackend,
  resolveBackend,
  normalizeStructuredRequest,
  defaultSpaceUrl,
  __clearInflightRequestsForTests,
  MAX_NEW_TOKENS_LIMIT,
};