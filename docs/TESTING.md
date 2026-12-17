# Testing Claro.AI

This document describes the reproducible test baseline: how to install, which
commands exist, what each category covers, what is mocked versus real, and the
known limitations.

---

## 1. Environment prerequisites

| Requirement | Notes |
|---|---|
| Node.js ≥ 20 (CI uses 22) | Local development was verified on Node 26. |
| npm ≥ 10 | For `npm ci` (lockfile-backed install). |
| Python 3.9+ with `scikit-learn`, `pandas`, `datasets` | Only needed for `npm run test:python` (the classical ML pipeline tests). A CPU-only install is sufficient: `python3 -m pip install scikit-learn pandas datasets`. `datasets` backs the real-library conversion test and the HF cache-path diagnostics (no network needed for either); without it, that one test reports an explicit skip and the rest still run. |
| Network access | NOT required for `npm test`. Required only for the opt-in external suites (`test:external`) and `test:space`'s `test_embeddinggemma.py`, which may emit a Hugging Face rate-limit warning but works offline (it uses fake modules). |
| GPU / ZeroGPU / Modal / HF credentials | Never required by the automated suites. No secrets are read by any test. |

## 2. Installation

```bash
git clone <repo-url> claro-ai && cd claro-ai
npm ci                 # installs exactly what package-lock.json pins
python3 -m pip install scikit-learn pandas   # optional: enables npm run test:python
```

There is no browser build step; the frontend is served statically from
`public/`.

## 3. Test commands

| Command | What it runs | Needs network | Needs Python |
|---|---|---|---|
| `npm test` | **Standard automated suite** — every `test/*.test.js` that runs offline (see `test/run-all.js` for the explicit suite list and categories) | no | no |
| `npm run test:python` | `test/ml_pipeline.py` — 46 unittest cases for the classical ML experiment pipeline | no | yes (sklearn/pandas) |
| `npm run test:space` | 7 `space/test_*.py` suites for the ZeroGPU Space backend (fake torch/transformers — no GPU stack needed) | no* | yes |
| `npm run test:external` | Opt-in external suites only (`test/*.test.js` categorized as external in `test/run-all.js`) | **yes** | see suite |
| `npm run test:all` | Standard + external + python + space | yes (for the external part) | yes |

`npm test` exits non-zero when any suite fails. Skipped suites are listed with
their reason; they do not affect the exit code but are never silent.

\* `space/test_embeddinggemma.py` may print a Hugging Face rate-limit warning
from a library version check; the assertions themselves run against fake
modules and pass offline.

## 4. Test categories

### A. Standard local tests (`npm test`) — suitable for CI
Deterministic, offline, no credentials. The runner classifies suites
explicitly (`CATEGORY` map in `test/run-all.js`). Coverage by area:

- **Notebook workflow** — `notebook_cells.test.js` (insertion/scroll/focus),
  `notebook_robustness.test.js` (persistence round-trip, corrupt/shape-broken
  registries, garbage cells, failed-execution isolation),
  `ml_cells.test.js` (ML cell state + legacy compatibility),
  `notebook_cells`/`training_suspension` (cell creation and rendering).
- **Model discovery / Hugging Face** — `model_picker_filter.test.js`
  (eligibility rules, gating fail-closed, pagination, caching),
  `task_routing_frontend.test.js` (task-aware input building).
- **GPU / ZeroGPU behavior (mocked)** — `zerogpu_provider.test.js` (request
  shape, error mapping), `zerogpu_task_routing.test.js` (structured
  requests → typed errors), `gpu_request_contract.test.js` (deduplication,
  cache eviction, abort/cancel), `zerogpu_auth_schema.test.js` (token
  forwarding, quota/schema error classification), `zerogpu_prompt_format.test.js`,
  `zerogpu_terminal.test.js`, `zerogpu_training.test.js` (mock Space speaking
  the v2 training contract), `zerogpu_reliability.test.js` (failure-class
  regression: transient retry policy, cancellation, worker crashes,
  malformed SSE, HF auth, API mismatch, stream-stall watchdog, and the
  frontend error-message table).
- **BYOK providers (mocked)** — `byok_providers.test.js` (RunPod Serverless
  adapter: /run → /status polling, cancel, timeout, rate limits, malformed
  responses; OpenAI-compatible adapter: chat/embeddings payloads, streaming,
  credential errors, URL validation; capability matrix, unsupported-task
  rejection), `byok_security.test.js` (credentials never in serialization /
  localStorage / logs; masked display; no server-side credential endpoints;
  execution routing: explicit provider, disconnected-provider refusal,
  Auto fallback only on quota/availability). See `docs/BYOK.md`. Live
  provider behavior is NOT covered by automation.
- **Classical ML experiments** — `ml_experiment.test.js`,
  `ml_datasets.test.js`, `ml_hf_ingest.test.js` (hermetic parts),
  `ml_hf_diag_response.test.js`, `ml_split_preview_sample.test.js`,
  `ml_f1_api.test.js`, `ml_dataset_browser.test.js`.
- **Backend API / storage / security** — `server_security.test.js`
  (loopback binding, cross-site GET/POST rejection, same-origin + CLI access,
  POST-only stream routes, no form parser), `model_inspection_security.test.js`
  (HF model-config inspection never passes `trust_remote_code=True`), `csp.test.js`,
  `storage_manager.test.js`, `storage_manager_frontend.test.js`,
  `artifact_handoff.test.js`, `artifact_rehydrate.test.js`, `catalog.test.js`,
  `labels.test.js`.
- **Training (suspended feature)** — backend logic remains fully tested:
  `training_backend.test.js`, `maxsteps.test.js`,
  `train_error_visibility.test.js`, `training_inference.test.js`,
  `training_frontend_url.test.js`, `training_runner_datasets.py` (Python).
  UI suites for the suspended Training Cell (`test_model_playground.test.js`,
  `training_cell_frontend.test.js`) are **skipped with an explicit reason**
  while `TRAINING_SUSPENDED = true` in `public/dashboard-app.js`; their
  assertions are preserved and re-engage when the feature is restored. The
  suspension contract itself is pinned by `training_suspension.test.js`.

### B. External integration tests (`npm run test:external`) — opt-in
| Suite | Requirement | Cost |
|---|---|---|
| `hf_model_access_real.test.js` | Internet access to `huggingface.co` (free metadata API). No credentials. | Free; no GPU |
| `training_lora.test.js` | A Python interpreter (`PYTHON_BIN`) with `torch`, `transformers`, `peft`, `datasets`; downloads tiny models/datasets from the Hub; runs a real Trainer job (~minutes of CPU) | Free tier HF downloads; CPU compute. **No GPU is used.** |

These never run under plain `npm test`. `training_lora.test.js` self-skips
with an explicit reason when the interpreter lacks the ML stack.

### C. Manual validation (not automated)
- **Live ZeroGPU inference** against the deployed Space
  (`gochan562-claro-ai-gpu.hf.space`): deploy with
  `HF_TOKEN=... python3 space/push_to_hf.py`, then verify
  `POST /gradio_api/call/v2/generate` end-to-end and
  `ZEROGPU_SCHEMA_STRICT=1 node test/zerogpu_auth_schema.test.js`.
  Requires the Space owner's token; consumes the owner's ZeroGPU quota.
- **Live Modal execution** (`MODAL_RUN_URL` configured): run a Model Cell
  against a deployed Modal backend.
- **Browser smoke pass**: notebook create/edit/save, model picker against the
  real Hub, a real inference cell, storage-manager cleanup — all against
  `node server.js` on localhost.

## 5. Mocked versus real — what passing tests prove

- All standard Node suites stub `fetch`/`EventSource` or speak to local mock
  servers. They verify **request construction, classification, routing, and
  error handling**, not live GPU inference. Passing mocked GPU tests does
  **not** prove real ZeroGPU inference works.
- `space/test_*.py` run against fake torch/transformers/diffusers modules
  installed into `sys.modules`; they verify the Space's routing, dtype,
  pooling, and error-framing logic, not model downloads.
- `test/ml_pipeline.py` runs a real scikit-learn pipeline in-process (real
  fit/predict/metrics on synthetic CSVs).
- Only the opt-in suites in §4B touch real external services, and neither
  consumes paid resources.

## 6. Environment variables used by tests

| Variable | Meaning | Default in tests |
|---|---|---|
| `PYTHON_BIN` | Interpreter for training-runner tests | `python3`; capability-probed, suite skips if the ML stack is missing |
| `ZEROGPU_SCHEMA_STRICT` | `1` makes the deployed-schema check in `zerogpu_auth_schema.test.js` a hard failure gate | unset (warns) |
| `ZEROGPU_SPACE` | Space target used by GPU suites | `Gochan562/claro_ai_gpu` (stubbed in tests) |
| `ZEROGPU_TIMEOUT_MS` | Per-call timeout enforced by `server.js` (`/api/zerogpu-run`) | 120000 |
| `ZEROGPU_RETRY_ATTEMPTS` | Extra attempts for *tagged-transient* failures only (Space sleeping 503, network 504, capacity wait). Non-transient errors (quota, auth, 404, worker crashes, malformed SSE, invalid requests, cancellation) are never retried | 2 |
| `ZEROGPU_RETRY_BACKOFF_MS` | Base backoff between retry attempts (doubles each attempt: 1s, 2s, …); every wait honours the caller's abort signal | 1000 |
| `ZEROGPU_STREAM_IDLE_MS` | SSE inactivity watchdog: a stream with no bytes for this long is destroyed and surfaces as `zerogpu_timeout` ("stalled") instead of hanging forever | 45000 |

No test reads or requires `HF_TOKEN` or any secret. Do not set real tokens in
CI.

## 7. Troubleshooting

- **`npm ci` fails** — the lockfile must be in sync with `package.json`;
  run `npm install` to refresh both, then commit them together.
- **`npm run test:python` fails with `ModuleNotFoundError: sklearn`** —
  install the CPU stack: `python3 -m pip install scikit-learn pandas`.
- **A training suite skips** — expected unless `PYTHON_BIN` points at an
  interpreter with `torch/transformers/peft/datasets`. Skips are reported,
  never silent.
- **Suspension-related skips** (`test_model_playground`, `training_cell_frontend`)
  — expected while `TRAINING_SUSPENDED = true`. See the reason line; the
  assertions return automatically when the flag is cleared.
- **Suite hangs locally** — every suite has a runner-level wall-clock cap
  (5 min standard / 15 min external); a timeout is reported as FAIL with the
  output tail.
- **Test residue** — ML suites write under `ml_experiments/` and
  `ml_workspaces/`; both are safe to delete between runs.
- **Clean-environment verification** — the Python suites were verified in a
  fresh venv containing only the CI dependencies (`scikit-learn`, `pandas`,
  `datasets`): `npm run test:python` passes 46/46 with it installed and 45/46
  (1 honest skip) without it; all 7 `npm run test:space` suites pass with the
  standard library only.

## 8. Known limitations

- **Live GPU inference is unverified by automation.** Nothing in the
  automated suites executes a real model on a real GPU; deployment-time
  verification is manual (§4C).
- **`pyodide_local.test.js` requires `npm install pyodide --no-save`.** The
  Pyodide WASM runtime is a large optional dependency and is deliberately not
  pinned in `devDependencies`; the suite reports SKIP with the install step
  until then.
- **`training_lora.test.js` needs a prepared Python ML environment** and
  network downloads; it is an external-heavy suite (§4B).
- **The two suspended-UI suites** audit markup that moved from the old inline
  monolith into `public/dashboard-app.js`; during restoration their markup
  assertions should be re-pointed at `dashboard-app.js` (they currently read
  `public/dashboard.html`, which only contains the shell).
- **Coverage tooling is not wired.** The suites use custom harnesses (several
  spawn subprocesses), so a single-process coverage report would
  under-report. If needed, `c8` with `--all` + subprocess coverage can be
  added later; it was intentionally not added to keep the baseline
  dependency-light.
- **Server-level timeout wiring** (`ZEROGPU_TIMEOUT_MS` abort timer in
  `server.js`) is only exercised indirectly (the abort path is tested at the
  backend level in `gpu_request_contract.test.js`); a server-integration
  harness would be needed to assert the timer itself.
