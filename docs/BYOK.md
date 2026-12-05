# Bring Your Own GPU (BYOK)

Claro.AI can execute model-cell inference through **your own paid GPU
providers** when its own ZeroGPU capacity is unavailable — or whenever you
prefer your infrastructure. This page explains what BYOK does, which providers
are supported, how to connect them, and the security model for your
credentials.

## Execution options at a glance

| | What it is | Who pays | Where the request runs |
|---|---|---|---|
| **ZeroGPU** (default) | Claro.AI's shared Hugging Face ZeroGPU capacity | Claro.AI (quota-based) | Hugging Face Space |
| **BYOK provider** | A provider *you* connect (RunPod Serverless, or any OpenAI-compatible endpoint) | **You, directly, on your provider's bill** | Your provider, called directly from your browser |
| **Local (Pyodide)** | Ordinary Python code cells in your browser | Free | Your browser (no GPU) |

Every model cell has an execution selector in its header:
**⚡ Auto / ZeroGPU** (default) or one of your connected providers.
- **Auto** uses ZeroGPU first. If ZeroGPU is unavailable or out of quota, and
  you have a connected provider that supports the task, the request
  transparently falls back to it (announced in the GPU console). Set a
  specific provider on the cell to disable fallback.
- An **explicitly selected provider** is always used — Claro.AI never silently
  switches to another provider.
- Classical ML experiments (sklearn cells) and local Python cells never touch
  any GPU provider.
- Fine-tuning (Training Cells) is currently suspended and is not part of BYOK.

## Supported providers

### RunPod Serverless

Connect with: **display name**, **endpoint ID**, **RunPod API key**.

1. Create a Serverless endpoint in your [RunPod dashboard](https://docs.runpod.io/serverless/endpoints/overview)
   with a worker you control. **Claro.AI never creates endpoints in your
   account and never deploys workers.**
2. The endpoint's worker must implement this JSON contract — Claro.AI sends
   `POST https://api.runpod.ai/v2/<endpoint-id>/run` with:
   ```json
   {
     "input": {
       "model_id": "owner/model-name",
       "task": "text-generation",
       "inputs": { "prompt": "...", "max_new_tokens": 256 }
     }
   }
   ```
   `task` is one of Claro.AI's supported tasks (see the compatibility table
   below) and `inputs` carries the task-aware fields (same shape as the
   ZeroGPU request).
3. The worker returns its result as the job `output`. Claro.AI normalizes any
   of: a plain string, `{"text": "..."}`, `{"message": "..."}` /
   `{"content": "..."}`, an OpenAI-shaped
   `{"choices":[{"message":{"content":"..."}}]}`, or an
   `{"embedding": [...]}` vector. Anything else is shown as JSON.
4. Execution is queue-based: Claro.AI submits through `/run`, polls
   `/status/<jobId>` (1s interval, bounded), sends `/cancel/<jobId>` on
   timeout or when you cancel, and treats `FAILED` jobs as errors carrying the
   worker's message.
5. Test the connection with the **Test** button — it calls the endpoint's
   `/health`. That proves reachability + credentials, **not** that your worker
   supports a specific model or task.

### Custom OpenAI-compatible endpoint

Connect with: **display name**, **base URL** (http/https, ending at the API
root, e.g. `https://api.openai.com/v1`), **model name**, **API key**, optional
extra headers (flat JSON object).

- Chat/text workloads go to `POST <base>/chat/completions` with
  `Authorization: Bearer <key>`; `max_new_tokens` maps to `max_tokens`, and
  `temperature` / `top_p` pass through when present.
- **Embeddings** go to `POST <base>/embeddings` with `{model, input}`.
- **Streaming**: when a model cell runs with the GPU console open, the
  endpoint is asked for SSE streaming and deltas are displayed **live as they
  arrive** (chunks are parsed incrementally, not after the body completes). If
  the server ignores `stream` and returns JSON, that is handled too (one
  request, never double-billed).
- **Test & Connect** calls `GET <base>/models`:
  - `200` → verified (credentials accepted; the listed model names are shown).
  - `404` → reachable but no model listing; the provider is saved as
    **UNVERIFIED** (🟡) and you should run a real cell to confirm.
  - `401/403` → invalid credentials; the provider is not saved.
- Compatibility note: "OpenAI-compatible" servers differ. Claro.AI assumes
  chat completions (and optionally `/models` + `/embeddings`); it does not
  assume tool calls, vision inputs, log-probs, or other extensions.

## Task compatibility

What Claro.AI can *route* to each provider (a worker/endpoint must still
support the specific model):

| Workload | ZeroGPU | RunPod | Custom OpenAI endpoint |
|---|---|---|---|
| Chat / text generation | ✔ | ✔ (compatible worker) | ✔ |
| Summarization | ✔ | ✔ (compatible worker) | ✔ (prompt-based) |
| Translation | ✔ | ✔ (compatible worker) | ✔ (prompt-based) |
| Question answering | ✔ | ✔ (compatible worker) | ✔ (context prompt) |
| Classification | ✔ | ✔ (compatible worker) | ✔ (label-prompt) |
| Embeddings / similarity | ✔ | ✔ (worker returning `embedding`) | ✔ (`/embeddings`) |
| Image generation | only if exposed by the Space | only compatible worker | ✗ (not implemented) |
| Arbitrary Python | local Pyodide only | ✗ | ✗ |
| Fine-tuning | suspended | ✗ | ✗ |

Selecting a provider for an unsupported task is rejected with an explanation —
never silently routed elsewhere.

## CSP and custom endpoints (origin policy)

Claro.AI serves a strict Content-Security-Policy. The browser may call:
- `https://api.runpod.ai` (always allowed — fixed, well-known host), and
- **only** the custom endpoint origins the server operator explicitly
  allowlists via the `BYOK_ALLOWED_ENDPOINT_ORIGINS` environment variable,
  e.g. `BYOK_ALLOWED_ENDPOINT_ORIGINS=https://api.example.com,http://localhost:11434`.

There is deliberately **no wildcard**: a user-entered endpoint URL can never
silently widen the page's network permissions. If a custom endpoint is
unreachable (`byok_unreachable`), the cause is either missing CORS headers on
the endpoint or a missing CSP allowlist entry — add the origin to the env var
and restart the server. `GET /api/gpu-config` reports the configured list
(`byok.allowedEndpointOrigins`). This is an operator-level setting because
with browser-direct execution the operator and the user are typically the same
person running Claro.AI locally.

## Credentials: how they are handled

- **Session-only, in memory.** Keys live in the browser tab's memory for as
  long as the page is open. They are **never** written to localStorage,
  sessionStorage, cookies, or notebook files. Reloading disconnects your
  providers; reconnecting takes one click.
- **Direct browser → provider.** Requests go straight from your browser to
  the provider you configured. Claro.AI's server never sees, stores, or
  proxies your provider keys, and keys are never sent to Hugging Face Spaces
  or any other service.
- **Masked after entry.** Keys are shown once in the connect form (as a
  password field) and never again — lists show only `••••last4`. Optional
  custom header values (which may carry additional credentials) are never
  readable back at all; settings only expose a "has custom headers" marker.
  Custom headers also cannot override reserved headers (Authorization,
  Content-Type, Cookie, …).
- **Redacted from errors.** If a provider echoes your key in an error body,
  Claro.AI scrubs it before displaying anything.
- **No key in notebook data.** Notebook serialization stores only the
  provider *selection* on model cells. Exports are safe.

Why not a server-side credential vault? Claro.AI's execution endpoints are
deliberately unauthenticated (local-first tool). Proxying paid-provider
credentials through unauthenticated endpoints would let anyone who can reach
your Claro.AI server spend your GPU budget. Browser-direct execution avoids
introducing that attack surface. If persistent, server-side credential storage
is ever added, it requires a real authenticated storage design first.

### CORS (custom endpoints)

Because calls are browser-direct, the endpoint must send permissive CORS
headers, or the browser blocks the call. Claro.AI surfaces this as
`byok_unreachable` with a CORS hint. Local endpoints (Ollama, LM Studio,
vLLM on `http://localhost`) work from the Claro.AI app itself when it is
served over `http://` (the default at `localhost:5000`).

## Billing

You pay your provider directly for BYOK usage — Claro.AI never intermediates
payments, marks up costs, or sees your invoices. ZeroGPU usage continues to
consume Claro.AI's ZeroGPU quota as today.

## Known limitations

- RunPod workers must implement the documented contract; generic workers with
  different request/response shapes are not auto-adapted (v1 has no request
  templates). A successful connection test does not verify model support.
- Arbitrary custom endpoints require CORS headers on the endpoint **and** an
  explicit CSP allowlist entry (`BYOK_ALLOWED_ENDPOINT_ORIGINS`) on the
  Claro.AI server — see the origin-policy section above.
- Image generation through BYOK is not implemented.
- Streaming is display-only (live deltas in the GPU console); the complete
  text is what lands in the notebook cell.
- Credentials are session-only by design; multi-device sync or persistence is
  intentionally not implemented.
- Live provider behavior (real RunPod endpoints, real OpenAI-compatible
  services) has **not** been verified end-to-end — automated tests are fully
  mocked. See `docs/TESTING.md` for what the tests do and do not prove.

## Troubleshooting

| Symptom | Meaning | What to do |
|---|---|---|
| `byok_auth_failed` | Provider rejected the key (401/403) | Re-create the provider with a fresh key; check the key's scope |
| `byok_endpoint_not_found` (RunPod) | Endpoint ID wrong or endpoint deleted | Copy the ID from the RunPod dashboard; create the endpoint first |
| `byok_endpoint_not_found` (OpenAI) | Base URL wrong (should end at the API root, e.g. `/v1`) | Fix the base URL; check the server's route prefix |
| `byok_unreachable` | Network failure or missing CORS headers | For local endpoints, enable CORS on the server; verify the URL is reachable |
| `byok_rate_limited` | Provider-side 429 | Wait, or raise limits on your provider account |
| `byok_billing` | 402 from the provider | Add credits / fix billing on the provider side |
| `byok_timeout` (RunPod) | Job stuck in queue/progress past the deadline | Check the RunPod dashboard; a cancel was already requested |
| `byok_malformed` | Response didn't match the expected shape | Your worker/endpoint deviates from the contract — check docs above |
| "The selected GPU provider is not connected" | The page was reloaded (session credentials cleared) or the provider was removed | Reconnect under 🔑 Providers, or set the cell back to Auto / ZeroGPU |
| Provider runs but output looks wrong | The worker misinterpreted the contract | Log the `input` payload in your worker; compare with docs/BYOK.md |
