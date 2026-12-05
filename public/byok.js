// ── Claro.AI BYOK: Bring Your Own GPU ────────────────────────────────────────
//
// Lets users connect their own paid inference providers and execute supported
// model-cell workloads through them, without depending on Claro.AI's ZeroGPU
// capacity. Two initial provider types:
//
//   • runpod  — RunPod Serverless endpoints (queue-based; /run + /status poll)
//   • openai  — any OpenAI-compatible chat-completions endpoint
//
// SECURITY MODEL (see docs/BYOK.md):
//   • Credentials live ONLY in this module's in-memory Map for the lifetime
//     of the browser tab. Nothing is written to localStorage/sessionStorage,
//     cookies, or notebook serialization. Reloading the page disconnects
//     every provider; users reconnect in one click.
//   • Requests go DIRECTLY from the browser to the chosen provider. Provider
//     keys never reach the Claro.AI server, Hugging Face Spaces, or any other
//     service.
//   • Keys never appear in logs, exceptions, or error messages (an explicit
//     redaction pass scrubs the configured secret out of provider text).
//   • Notebook serialization stores only the provider *selection id* on model
//     cells — never credentials.
//
// All network calls go through injected fetch (window.fetch), are abortable
// via AbortSignal, and normalize errors to
//   { code, message, status? }  with codes:
//     byok_auth_failed, byok_endpoint_not_found, byok_rate_limited,
//     byok_billing, byok_timeout, byok_unreachable, byok_cancelled,
//     byok_malformed, byok_invalid_config, byok_provider_error
//
// NOTE: passing mocked tests proves request/response handling, NOT that a
// specific user worker or endpoint supports a given model. RunPod workers
// must implement the documented JSON contract (docs/BYOK.md).
(function () {
  'use strict';

  // ── session-only credential store ─────────────────────────────────────────
  // provider records: { id, type, name, config: {endpointId|baseUrl, model,
  // headers?}, secret } — `secret` never leaves this Map.
  const providers = new Map();

  // Collision-resistant provider id. The id is PERSISTED in notebook cells
  // (modelInfo.providerId), so it must never be reused: a predictable
  // counter (byok_1, byok_2, …) would silently re-bind an old selection to a
  // NEW provider after a page reload + reconnect.
  function randomId() {
    const c = (typeof crypto !== 'undefined') ? crypto : null;
    if (c && typeof c.randomUUID === 'function') return 'byok_' + c.randomUUID();
    if (c && typeof c.getRandomValues === 'function') {
      const b = c.getRandomValues(new Uint8Array(16));
      return 'byok_' + Array.from(b).map((x) => x.toString(16).padStart(2, '0')).join('');
    }
    return 'byok_' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 12) + '-' + Math.random().toString(36).slice(2, 12);
  }

  const RUNPOD_API = 'https://api.runpod.ai/v2'; // RunPod Serverless API host (docs.runpod.io)
  const DEFAULT_TIMEOUT_MS = 120000;
  const POLL_INTERVAL_MS = 1000;
  const MAX_POLLS = 240; // with a 1s interval this also bounds wall time

  // Capability matrix — which *tasks* a provider type can execute at all.
  // These describe the request format Claro.AI can produce, not a guarantee
  // that a specific worker/endpoint supports a specific model (see docs).
  const CAPABILITIES = {
    runpod: new Set([
      'text-generation', 'text2text-generation', 'summarization', 'translation',
      'question-answering', 'text-classification', 'embeddings',
      'feature-extraction', 'sentence-similarity',
    ]),
    openai: new Set([
      'text-generation', 'text2text-generation', 'summarization', 'translation',
      'question-answering', 'text-classification', 'conversational', 'embeddings',
      'feature-extraction', 'sentence-similarity', // single + pairwise embeddings
    ]),
  };

  class ByokError extends Error {
    constructor(code, message, status) {
      super(message);
      this.name = 'ByokError';
      this.code = code;
      this.status = status;
    }
  }

  function redact(text, secret) {
    let out = String(text ?? '');
    if (secret && secret.length >= 6) {
      out = out.split(secret).join('[redacted]');
    }
    return out;
  }

  function maskKey(secret) {
    const s = String(secret || '');
    return s.length >= 8 ? `••••${s.slice(-4)}` : '••••';
  }

  function sleep(ms, signal) {
    return new Promise((resolve, reject) => {
      if (signal && signal.aborted) return reject(abortError(signal));
      const t = setTimeout(resolve, ms);
      if (signal) {
        signal.addEventListener('abort', () => {
          clearTimeout(t);
          reject(abortError(signal));
        }, { once: true });
      }
    });
  }

  function abortError(signal) {
    const e = new Error('The operation was aborted');
    e.name = 'AbortError';
    e.signalReason = signal && signal.reason;
    return e;
  }

  // Every HTTP request gets a real timeout: the caller's AbortSignal and a
  // per-request timer are combined into one internal AbortController, so a
  // hung connection can never stall a run past its deadline (e.g. a RunPod
  // /status poll that never answers).
  let PER_REQUEST_TIMEOUT_MS = 30000;

  function linkedFetch(url, init, perRequestTimeoutMs) {
    const outer = init.signal;
    const ctrl = new AbortController();
    let timedOut = false;
    const onOuterAbort = () => ctrl.abort();
    if (outer) {
      if (outer.aborted) return Promise.reject(abortError(outer));
      outer.addEventListener('abort', onOuterAbort, { once: true });
    }
    const timer = perRequestTimeoutMs
      ? setTimeout(() => { timedOut = true; ctrl.abort(); }, perRequestTimeoutMs)
      : null;
    const done = (ok, val) => {
      if (timer) clearTimeout(timer);
      if (outer) outer.removeEventListener('abort', onOuterAbort);
      return ok ? Promise.resolve(val) : Promise.reject(val);
    };
    return fetch(url, { ...init, signal: ctrl.signal })
      .then((res) => done(true, res))
      .catch((err) => {
        if (timedOut) {
          return done(false, new ByokError('byok_timeout',
            `No response from ${new URL(url).host} within ${Math.round(perRequestTimeoutMs / 1000)}s (per-request timeout).`));
        }
        if (err && err.name === 'AbortError') return done(false, err);
        return done(false, err);
      });
  }

  async function fetchJson(url, init, secret) {
    let res;
    try {
      res = await linkedFetch(url, init, PER_REQUEST_TIMEOUT_MS);
    } catch (err) {
      if (err instanceof ByokError) throw err;
      if (err && err.name === 'AbortError') throw err;
      // TypeError on network/CORS failure — surfaces as unreachable with a
      // CORS hint (direct browser execution; see docs/BYOK.md).
      throw new ByokError('byok_unreachable',
        `Could not reach ${new URL(url).host}: ${redact(err && err.message, secret)}. ` +
        'If this endpoint runs locally or does not send CORS headers, the browser blocks direct calls. ' +
        'A strict server CSP blocks it too: the Claro.AI operator must allowlist the origin via ' +
        'BYOK_ALLOWED_ENDPOINT_ORIGINS (api.runpod.ai is always allowed).', undefined);
    }
    const raw = await res.text().catch(() => '');
    if (res.status === 401 || res.status === 403) {
      throw new ByokError('byok_auth_failed',
        `Provider rejected the credentials (HTTP ${res.status}).${raw ? ' ' + redact(raw.slice(0, 200), secret) : ''}`, res.status);
    }
    if (res.status === 402) {
      throw new ByokError('byok_billing',
        `Provider reports insufficient credits or a billing problem (HTTP 402).${raw ? ' ' + redact(raw.slice(0, 200), secret) : ''}`, 402);
    }
    if (res.status === 429) {
      throw new ByokError('byok_rate_limited',
        `Provider rate limit reached (HTTP 429).${raw ? ' ' + redact(raw.slice(0, 200), secret) : ''}`, 429);
    }
    return { res, raw };
  }

  // ── config validation ─────────────────────────────────────────────────────
  function validateConfig(type, cfg) {
    const errors = {};
    const name = String(cfg.name || '').trim();
    if (!name) errors.name = 'Display name is required.';
    const secret = String(cfg.apiKey || '').trim();
    if (!secret) errors.apiKey = 'API key is required.';
    if (type === 'runpod') {
      const endpointId = String(cfg.endpointId || '').trim();
      if (!/^[A-Za-z0-9_-]+$/.test(endpointId)) {
        errors.endpointId = 'RunPod endpoint ID looks invalid (expected the ID from your RunPod Serverless endpoint).';
      }
    } else if (type === 'openai') {
      let base = String(cfg.baseUrl || '').trim().replace(/\/+$/, '');
      if (!/^https?:\/\//i.test(base)) {
        errors.baseUrl = 'Base URL must start with http:// or https://.';
      } else if (/\s/.test(base)) {
        errors.baseUrl = 'Base URL must not contain whitespace.';
      }
    } else {
      errors.type = `Unknown provider type: ${type}`;
    }
    // Optional extra headers: only safe flat string→string pairs.
    if (cfg.headers !== undefined && cfg.headers !== null && cfg.headers !== '') {
      if (typeof cfg.headers !== 'object' || Array.isArray(cfg.headers)) {
        errors.headers = 'Additional headers must be a flat object of strings.';
      } else {
        for (const [k, v] of Object.entries(cfg.headers)) {
          if (typeof v !== 'string' || typeof k !== 'string' || !k.trim()) {
            errors.headers = 'Additional headers must be a flat object of strings.';
            break;
          }
        }
      }
    }
    return { valid: Object.keys(errors).length === 0, errors, secret };
  }

  function baseUrlOf(cfg) {
    return String(cfg.baseUrl || '').trim().replace(/\/+$/, '');
  }

  // Custom (user-supplied) headers must never override the headers Claro.AI
  // itself is responsible for — especially the auth credential — nor inject
  // forbidden hop-by-hop / sensitive headers.
  const RESERVED_HEADERS = new Set([
    'authorization', 'content-type', 'content-length', 'cookie', 'host',
    'origin', 'referer', 'user-agent',
  ]);

  function baseHeaders(provider) {
    const h = { 'Content-Type': 'application/json' };
    h.Authorization = `Bearer ${provider.secret}`;
    const extra = provider.config.headers;
    if (extra && typeof extra === 'object') {
      for (const [k, v] of Object.entries(extra)) {
        if (typeof v === 'string' && !RESERVED_HEADERS.has(String(k).toLowerCase())) {
          h[k] = v;
        }
      }
    }
    return h;
  }

  // Like fetchJson but returns the raw Response without reading the body on
  // success — required for genuine incremental SSE streaming. Failure paths
  // still classify (auth/billing/rate-limit) by reading the error body.
  async function fetchStreaming(url, init, secret) {
    let res;
    try {
      res = await linkedFetch(url, init, PER_REQUEST_TIMEOUT_MS);
    } catch (err) {
      if (err instanceof ByokError) throw err;
      if (err && err.name === 'AbortError') throw err;
      throw new ByokError('byok_unreachable',
        `Could not reach ${new URL(url).host}: ${redact(err && err.message, secret)}. ` +
        'If this endpoint runs locally or does not send CORS headers, the browser blocks direct calls. ' +
        'A strict server CSP blocks it too: the Claro.AI operator must allowlist the origin via ' +
        'BYOK_ALLOWED_ENDPOINT_ORIGINS (api.runpod.ai is always allowed).');
    }
    if (res.status === 401 || res.status === 403) {
      const raw = await res.text().catch(() => '');
      throw new ByokError('byok_auth_failed', `Provider rejected the credentials (HTTP ${res.status}).${raw ? ' ' + redact(raw.slice(0, 200), secret) : ''}`, res.status);
    }
    if (res.status === 402) {
      const raw = await res.text().catch(() => '');
      throw new ByokError('byok_billing', `Provider reports insufficient credits or a billing problem (HTTP 402).${raw ? ' ' + redact(raw.slice(0, 200), secret) : ''}`, 402);
    }
    if (res.status === 429) {
      const raw = await res.text().catch(() => '');
      throw new ByokError('byok_rate_limited', `Provider rate limit reached (HTTP 429).${raw ? ' ' + redact(raw.slice(0, 200), secret) : ''}`, 429);
    }
    return res;
  }

  // ── RunPod adapter ────────────────────────────────────────────────────────
  // Documented worker contract (docs/BYOK.md): the worker's handler receives
  // { input: { model_id, task, inputs } } and returns either a plain string,
  // { text }, { message } / { content }, or an OpenAI-shaped
  // { choices: [{ message: { content } }] }.
  function runpodBase(provider) {
    return `${RUNPOD_API}/${encodeURIComponent(provider.config.endpointId)}`;
  }

  function runpodNormalizeOutput(output) {
    if (typeof output === 'string') return output;
    if (output && typeof output === 'object') {
      if (typeof output.text === 'string') return output.text;
      if (typeof output.message === 'string') return output.message;
      if (typeof output.content === 'string') return output.content;
      if (output.choices && Array.isArray(output.choices) && output.choices[0]) {
        const m = output.choices[0].message || output.choices[0].delta || {};
        if (typeof m.content === 'string') return m.content;
      }
      if (Array.isArray(output.embeddings) || Array.isArray(output.embedding)) {
        const vec = output.embedding || output.embeddings[0];
        if (Array.isArray(vec)) {
          return `Embedding (dim=${vec.length}): [${vec.slice(0, 4).map((n) => Number(n).toFixed(4)).join(', ')}${vec.length > 4 ? ', …' : ''}]`;
        }
      }
      return JSON.stringify(output);
    }
    return output === undefined || output === null ? '' : String(output);
  }

  async function runpodExecute(provider, request, opts) {
    const { signal, onLine, timeoutMs = DEFAULT_TIMEOUT_MS } = opts;
    const base = runpodBase(provider);
    const headers = baseHeaders(provider);
    // Claro.AI → RunPod worker contract: the structured request rides inside
    // `input`; everything else is worker-specific.
    const payload = {
      input: {
        model_id: request.model_id,
        task: request.task,
        inputs: request.inputs || {},
      },
    };
    if (onLine) onLine(`↗ RunPod /run  endpoint=${provider.config.endpointId}  model=${request.model_id} task=${request.task}`, 'gray');
    const deadline = Date.now() + timeoutMs;

    // Submit + poll are wrapped together: a user abort at ANY point (during
    // submission or while polling) stops polling and sends a best-effort
    // /cancel for the job when its id is known.
    let job = null;
    try {
      const { res, raw } = await fetchJson(`${base}/run`, {
        method: 'POST', headers, body: JSON.stringify(payload), signal,
      }, provider.secret);
      if (!res.ok) {
        throw new ByokError('byok_provider_error',
          `RunPod rejected the job submission (HTTP ${res.status}): ${redact(raw.slice(0, 200), provider.secret)}`, res.status);
      }
      try { job = JSON.parse(raw); } catch (e) {
        throw new ByokError('byok_malformed', `RunPod /run returned non-JSON: ${redact(raw.slice(0, 200), provider.secret)}`, res.status);
      }
      if (!job || typeof job.id !== 'string') {
        throw new ByokError('byok_malformed', `RunPod /run response has no job id: ${redact(raw.slice(0, 200), provider.secret)}`);
      }

      // Poll /status/{jobId} — bounded by MAX_POLLS and the caller deadline.
      for (let i = 0; i < MAX_POLLS; i++) {
        if (Date.now() > deadline) {
          cancelRunpodJob(provider, job.id).catch(() => {});
          throw new ByokError('byok_timeout',
            `RunPod job ${job.id} did not finish within ${Math.round(timeoutMs / 1000)}s. It was sent a cancel request; check the RunPod dashboard for its final state.`);
        }
        await sleep(POLL_INTERVAL_MS, signal);
        const st = await fetchJson(`${base}/status/${encodeURIComponent(job.id)}`, {
          method: 'GET', headers, signal,
        }, provider.secret);
        if (!st.res.ok) {
          throw new ByokError('byok_provider_error',
            `RunPod status poll failed (HTTP ${st.res.status}): ${redact(st.raw.slice(0, 200), provider.secret)}`, st.res.status);
        }
        let statusBody;
        try { statusBody = JSON.parse(st.raw); } catch (e) {
          throw new ByokError('byok_malformed', `RunPod /status returned non-JSON: ${redact(st.raw.slice(0, 200), provider.secret)}`);
        }
        const state = String(statusBody.status || '').toUpperCase();
        if (onLine && (state === 'IN_QUEUE' || state === 'IN_PROGRESS')) {
          onLine(`   RunPod job ${job.id}: ${state}`, 'gray');
        }
        if (state === 'COMPLETED') {
          const text = runpodNormalizeOutput(statusBody.output);
          return { output: text };
        }
        if (state === 'FAILED') {
          const msg = typeof statusBody.error === 'string' ? statusBody.error
            : statusBody.error ? JSON.stringify(statusBody.error) : 'worker reported failure without a message';
          throw new ByokError('byok_provider_error', `RunPod job failed: ${redact(msg, provider.secret)}`);
        }
        if (state === 'CANCELLED') {
          throw new ByokError('byok_cancelled', `RunPod job ${job.id} was cancelled.`);
        }
        // IN_QUEUE / IN_PROGRESS / unknown-transient states keep polling.
      }
      cancelRunpodJob(provider, job.id).catch(() => {});
      throw new ByokError('byok_timeout', `RunPod job ${job.id} exceeded the polling limit (${MAX_POLLS} polls). A cancel was requested.`);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        if (job && typeof job.id === 'string') {
          cancelRunpodJob(provider, job.id).catch(() => {});
          throw new ByokError('byok_cancelled', 'RunPod execution was cancelled by the user; a cancel was sent for job ' + job.id + '.');
        }
        throw new ByokError('byok_cancelled', 'RunPod execution was cancelled by the user.');
      }
      throw err;
    }
  }

  async function cancelRunpodJob(provider, jobId) {
    const base = runpodBase(provider);
    await fetch(`${base}/cancel/${encodeURIComponent(jobId)}`, {
      method: 'POST', headers: baseHeaders(provider),
    }).catch(() => {}); // best-effort; the API may not support cancel
  }

  async function runpodTest(provider, signal) {
    const { res, raw } = await fetchJson(`${runpodBase(provider)}/health`, {
      method: 'GET', headers: baseHeaders(provider), signal,
    }, provider.secret);
    if (!res.ok) {
      if (res.status === 404) {
        throw new ByokError('byok_endpoint_not_found',
          `No RunPod endpoint "${provider.config.endpointId}" is reachable (HTTP 404). Create the Serverless endpoint in your RunPod dashboard first.`, 404);
      }
      throw new ByokError('byok_provider_error', `RunPod health check failed (HTTP ${res.status}): ${redact(raw.slice(0, 200), provider.secret)}`, res.status);
    }
    return { ok: true, detail: 'RunPod endpoint reachable and credentials accepted (health check).' };
  }

  // ── OpenAI-compatible adapter ─────────────────────────────────────────────
  function cosineSimilarity(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    if (na === 0 || nb === 0) return 0;
    return dot / (Math.sqrt(na) * Math.sqrt(nb));
  }

  function chatMessagesForTask(task, inputs) {
    const inp = inputs || {};
    const prompt = typeof inp.prompt === 'string' ? inp.prompt : '';
    switch (task) {
      case 'summarization':
        return [
          { role: 'system', content: 'You are a concise summarization assistant. Summarize the user text faithfully.' },
          { role: 'user', content: typeof inp.document === 'string' && inp.document ? inp.document : prompt },
        ];
      case 'question-answering':
        return [
          { role: 'user', content: `Context:\n${inp.context || ''}\n\nQuestion: ${inp.question || prompt}\nAnswer using only the context above.` },
        ];
      case 'translation':
        return [
          { role: 'user', content: `Translate the following text into ${inp.target_language || 'English'}:\n\n${prompt}` },
        ];
      case 'text-classification':
        return [
          { role: 'system', content: 'You are a text classification assistant. Reply with the single most likely label only.' },
          { role: 'user', content: prompt },
        ];
      case 'conversational':
        return Array.isArray(inp.messages) && inp.messages.length ? inp.messages : [{ role: 'user', content: prompt }];
      default: // text-generation, text2text-generation
        return [{ role: 'user', content: prompt }];
    }
  }

  async function openaiExecute(provider, request, opts) {
    try {
      return await openaiExecuteInner(provider, request, opts);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        throw new ByokError('byok_cancelled', 'Execution was cancelled by the user.');
      }
      throw err;
    }
  }

  async function openaiExecuteInner(provider, request, opts) {
    const { signal, onLine, timeoutMs = DEFAULT_TIMEOUT_MS, stream = false } = opts;
    const base = baseUrlOf(provider.config);
    const headers = baseHeaders(provider);
    const inp = request.inputs || {};
    const url = `${base}/chat/completions`;

    if (request.task === 'embeddings' || request.task === 'feature-extraction' || request.task === 'sentence-similarity') {
      const ti = (inp && typeof inp.task_inputs === 'object' && inp.task_inputs) || inp;
      const embed = async (text) => {
        const { res, raw } = await fetchJson(`${base}/embeddings`, {
          method: 'POST', headers, signal,
          body: JSON.stringify({ model: provider.config.model, input: text }),
        }, provider.secret);
        if (!res.ok) throw openaiHttpError(res, raw, provider.secret);
        let body;
        try { body = JSON.parse(raw); } catch (e) {
          throw new ByokError('byok_malformed', `Embeddings response was not valid JSON: ${redact(raw.slice(0, 200), provider.secret)}`);
        }
        const vec = body && body.data && body.data[0] && body.data[0].embedding;
        if (!Array.isArray(vec)) {
          throw new ByokError('byok_malformed', 'Embeddings response did not contain data[0].embedding.');
        }
        return vec;
      };
      if (request.task === 'sentence-similarity' && typeof ti.text2 === 'string' && ti.text2) {
        // GENUINE sentence similarity: embed both sentences, cosine similarity.
        const text1 = typeof ti.text1 === 'string' ? ti.text1 : (typeof inp.prompt === 'string' ? inp.prompt : '');
        const [v1, v2] = await Promise.all([embed(text1), embed(ti.text2)]);
        if (v1.length !== v2.length) {
          throw new ByokError('byok_malformed',
            `The endpoint returned embeddings of different dimensions (${v1.length} vs ${v2.length}); cannot compare.`);
        }
        const cos = cosineSimilarity(v1, v2);
        return { output: `Cosine similarity: ${cos.toFixed(4)} (dim=${v1.length})` };
      }
      const vec = await embed(typeof inp.prompt === 'string' ? inp.prompt : (typeof ti.text1 === 'string' ? ti.text1 : ''));
      return { output: `Embedding (dim=${vec.length}): [${vec.slice(0, 4).map((n) => Number(n).toFixed(4)).join(', ')}${vec.length > 4 ? ', …' : ''}]` };
    }

    const body = {
      model: provider.config.model,
      messages: chatMessagesForTask(request.task, inp),
    };
    if (typeof inp.max_new_tokens === 'number' && inp.max_new_tokens > 0) body.max_tokens = inp.max_new_tokens;
    if (typeof inp.temperature === 'number') body.temperature = inp.temperature;
    if (typeof inp.top_p === 'number') body.top_p = inp.top_p;
    const useStream = !!(stream && onLine);
    if (useStream) body.stream = true;

    if (onLine) onLine(`↗ ${base}/chat/completions  model=${provider.config.model} task=${request.task}${useStream ? ' (streaming)' : ''}`, 'gray');

    // The per-request timeout (30s) inside linkedFetch bounds a hung HTTP
    // request; the caller's AbortSignal bounds the whole run.
    const res = await fetchStreaming(url, {
      method: 'POST', headers, signal, body: JSON.stringify(body),
    }, provider.secret);
    if (!res.ok) {
      const raw = await res.text().catch(() => '');
      throw openaiHttpError(res, raw, provider.secret);
    }

    const ctype = String(res.headers && res.headers.get ? res.headers.get('content-type') || '' : '');
    if (useStream && ctype.includes('text/event-stream') && res.body && typeof res.body.getReader === 'function') {
      // GENUINE incremental SSE: each network chunk is parsed as it arrives
      // and its deltas are pushed to onLine immediately — the terminal shows
      // tokens while the request is still in flight.
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let acc = '';
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, idx).trim();
          buf = buf.slice(idx + 1);
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (data === '[DONE]') continue;
          try {
            const j = JSON.parse(data);
            const ch = j.choices && j.choices[0];
            const delta = ch && ((ch.delta && ch.delta.content) || (ch.message && ch.message.content));
            if (typeof delta === 'string' && delta) {
              acc += delta;
              if (onLine) onLine(delta); // live terminal feed
            }
          } catch (_) { /* keep-alive comments and partial frames are ignored */ }
        }
      }
      if (!acc.trim()) {
        throw new ByokError('byok_malformed', 'Streaming response contained no content deltas.');
      }
      return { output: acc };
    }

    // Non-streaming JSON (also covers servers that ignore the stream flag).
    const raw = await res.text();
    let out;
    try { out = JSON.parse(raw); } catch (e) {
      throw new ByokError('byok_malformed', `Chat completion response was not valid JSON: ${redact(raw.slice(0, 200), provider.secret)}`);
    }
    const content = out && out.choices && out.choices[0] && out.choices[0].message && out.choices[0].message.content;
    if (typeof content !== 'string') {
      throw new ByokError('byok_malformed',
        `Chat completion response had no choices[0].message.content: ${redact(JSON.stringify(out).slice(0, 200), provider.secret)}`);
    }
    return { output: content };
  }

  function openaiHttpError(res, raw, secret) {
    if (res.status === 404) {
      return new ByokError('byok_endpoint_not_found',
        `Endpoint path not found (HTTP 404). Check the Base URL — it should end at the API root, e.g. https://api.openai.com/v1. ${redact(raw.slice(0, 200), secret)}`, 404);
    }
    return new ByokError('byok_provider_error',
      `Endpoint returned HTTP ${res.status}: ${redact(raw.slice(0, 200), secret)}`, res.status);
  }

  async function openaiTest(provider, signal) {
    const base = baseUrlOf(provider.config);
    const { res, raw } = await fetchJson(`${base}/models`, {
      method: 'GET', headers: baseHeaders(provider), signal,
    }, provider.secret);
    if (res.ok) {
      let names = '';
      try {
        const j = JSON.parse(raw);
        if (j && Array.isArray(j.data)) names = j.data.map((m) => m && m.id).filter(Boolean).slice(0, 3).join(', ');
      } catch (_) { /* listing shape varies across compatible servers */ }
      return { ok: true, detail: `Reachable; credentials accepted.${names ? ` Models include: ${names}.` : ''}` };
    }
    if (res.status === 404) {
      // Reachable but no model listing — common on minimal compatible servers.
      return { ok: true, unverified: true,
        detail: 'Endpoint reachable, but /models is not supported (HTTP 404). The provider is saved as UNVERIFIED — run a model cell to confirm chat completions work.' };
    }
    throw new ByokError('byok_provider_error', `Endpoint test failed (HTTP ${res.status}): ${redact(raw.slice(0, 200), provider.secret)}`, res.status);
  }

  // ── public API ────────────────────────────────────────────────────────────
  function adapterFor(type) {
    if (type === 'runpod') return { execute: runpodExecute, test: runpodTest };
    if (type === 'openai') return { execute: openaiExecute, test: openaiTest };
    throw new ByokError('byok_invalid_config', `Unknown provider type: ${type}`);
  }

  async function connect(type, cfg) {
    const v = validateConfig(type, cfg);
    if (!v.valid) {
      const e = new ByokError('byok_invalid_config', Object.values(v.errors).join(' '));
      e.fields = v.errors;
      throw e;
    }
    const provider = {
      id: randomId(),
      type,
      name: String(cfg.name).trim(),
      config: {},
      secret: v.secret,
      verified: false,
    };
    if (type === 'runpod') provider.config.endpointId = String(cfg.endpointId).trim();
    if (type === 'openai') {
      provider.config.baseUrl = baseUrlOf(cfg);
      provider.config.model = String(cfg.model || '').trim();
      if (!provider.config.model) {
        const e = new ByokError('byok_invalid_config', 'Model name is required for an OpenAI-compatible endpoint.');
        e.fields = { model: 'Model name is required.' };
        throw e;
      }
      if (cfg.headers && typeof cfg.headers === 'object') provider.config.headers = cfg.headers;
    }
    // Validate the endpoint before saving: a successful test here proves
    // reachability + credentials, never model support.
    const test = await adapterFor(type).test(provider, undefined);
    provider.verified = !test.unverified;
    providers.set(provider.id, provider);
    return { id: provider.id, type, name: provider.name, verified: provider.verified, detail: test.detail };
  }

  function disconnect(id) {
    return providers.delete(id);
  }

  function list() {
    return [...providers.values()].map((p) => ({
      id: p.id,
      type: p.type,
      name: p.name,
      verified: p.verified,
      detail: p.type === 'runpod'
        ? `RunPod endpoint ${p.config.endpointId} · key ${maskKey(p.secret)}`
        : `${p.config.model} @ ${p.config.baseUrl} · key ${maskKey(p.secret)}`,
    }));
  }

  function get(id) {
    const p = providers.get(id);
    if (!p) return null;
    // Deliberately NO secret and NO custom header values (those may carry
    // additional credentials like X-API-Key). Custom headers are only ever
    // readable through the value `true` marker here.
    const cfg = {};
    if (p.config.endpointId !== undefined) cfg.endpointId = p.config.endpointId;
    if (p.config.baseUrl !== undefined) cfg.baseUrl = p.config.baseUrl;
    if (p.config.model !== undefined) cfg.model = p.config.model;
    if (p.config.headers !== undefined) cfg.hasCustomHeaders = true;
    return { id: p.id, type: p.type, name: p.name, verified: p.verified, config: cfg };
  }

  function capabilities(id) {
    const p = providers.get(id);
    return p ? [...CAPABILITIES[p.type]] : [];
  }

  function supportsTask(id, task) {
    const p = providers.get(id);
    if (!p) return false;
    return CAPABILITIES[p.type].has(String(task || '').toLowerCase());
  }

  function firstCapable(task) {
    for (const p of providers.values()) {
      if (CAPABILITIES[p.type].has(String(task || '').toLowerCase())) return p.id;
    }
    return null;
  }

  async function testProvider(id) {
    const p = providers.get(id);
    if (!p) throw new ByokError('byok_invalid_config', 'Provider is not connected.');
    const result = await adapterFor(p.type).test(p, undefined);
    p.verified = !result.unverified;
    return result;
  }

  async function execute(request, opts = {}) {
    const provider = providers.get(opts.providerId);
    if (!provider) {
      throw new ByokError('byok_invalid_config',
        'The selected GPU provider is not connected (it may have been removed, or the page was reloaded — session credentials are memory-only). Reconnect it in GPU settings.');
    }
    if (!supportsTask(provider.id, request.task)) {
      throw new ByokError('byok_invalid_config',
        `The selected provider (${provider.name}) cannot execute task "${request.task}". ` +
        `Supported: ${[...CAPABILITIES[provider.type]].join(', ')}. Choose a different provider.`);
    }
    try {
      return await adapterFor(provider.type).execute(provider, request, opts);
    } catch (err) {
      if (err instanceof ByokError) {
        if (err.name === 'AbortError') throw err;
        throw err;
      }
      if (err && err.name === 'AbortError') throw err;
      // Unexpected shapes (e.g. custom error classes) — normalize + redact.
      throw new ByokError('byok_provider_error', redact(err && err.message, provider.secret));
    }
  }

  window.Byok = {
    connect, disconnect, list, get, capabilities, supportsTask, firstCapable,
    testProvider, execute,
    // exported for tests / introspection — never exposes secrets
    _errorClass: ByokError,
    _internal: {
      redact, maskKey, validateConfig, chatMessagesForTask, runpodNormalizeOutput,
      baseUrlOf, cosineSimilarity, RESERVED_HEADERS,
      // test hooks (no production caller)
      setPerRequestTimeoutForTests: (ms) => { PER_REQUEST_TIMEOUT_MS = ms; },
    },
  };
})();
