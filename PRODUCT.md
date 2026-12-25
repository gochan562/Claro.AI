# Product

<!-- impeccable:product-schema 1 -->

> Inferred by a subagent from the repository and the delegated brief. No user
> interview was possible in this session; every fact below comes from README,
> source, or the brief, and inferences are marked **[inferred]**.

## Platform

web

## Users

Students, hobbyists, and curious developers who want to run Hugging Face models
and small ML experiments from a browser without wiring GPU services, Python
scripts, and inference code together themselves. **[inferred from README and
landing copy]**

## Product Purpose

A browser-based AI workbench: discover Hugging Face models and datasets, build a
notebook of code, markdown, model, parameter, and classical-ML cells, run
inference locally (Pyodide) or on a remote GPU, and keep the work in one
workspace. Success is a short, legible path from an idea to a working
experiment.

## Positioning

A single visual notebook that spans Hugging Face discovery, architecture-aware
model loading, classical-ML experiment cells, and bring-your-own-GPU routing
(ZeroGPU, RunPod Serverless, or an OpenAI-compatible endpoint), instead of
stitching model cards, scripts, and GPU services together by hand.

## Operating Context

- Local single-user Express server on loopback (`127.0.0.1:5000`), no login.
- Notebooks and the notebook registry persist in browser `localStorage`.
- Python code cells execute in the browser through Pyodide; GPU/model cells
  route through the server to ZeroGPU/Modal or browser-direct to BYOK providers.
- Fine-tuning (Training Cells) is temporarily suspended in the product surface;
  existing training cells stay in the notebook and render a notice.
- Primary screens: landing page (`/`), dashboard with Notebooks, Experiments,
  HF Updates, Datasets, Payment Plans, Settings, plus modal sheets for model
  picker, providers/BYOK, and storage manager.

## Capabilities and Constraints

- Plain HTML/CSS/JS frontend served statically by `server.js`; no frontend
  framework or build step. Existing libraries: CodeMirror 5, xterm.js,
  Chart.js, marked + DOMPurify, vendored Lucide.
- Cell types in the Add Cell menu: Code, Markdown, Model, Parameter, Dataset,
  Split, Preprocess, Predictor, Evaluate, Predict (classical-ML cells live in the
  classic scripts `public/ml.shared.js`, `ml.dataset.js`, `ml.pipeline.js`,
  `ml.results.js`, `ml.experiments.js`, with `ml_experiment.js` as the
  compatibility entry/integration layer).
- `public/design-tokens.css` is the token layer; `public/dashboard.html` also
  carries a large inline `<style>` block. `public/index.html` is fully inline.
- Light and dark themes both ship and are switched from the UI (`public/theme.js`, `data-theme-toggle`).
- Must keep working with existing inline `onclick` handlers and IDs/classes
  referenced by `dashboard-app.js`, the ML classic scripts
  (`ml.shared.js`, `ml.dataset.js`, `ml.pipeline.js`, `ml.results.js`,
  `ml.experiments.js`, `ml_experiment.js`), `training_ui.js`, `byok.js`, and
  `navigation.js`.

## Brand Commitments

- Keep the VSCode / Jupyter Lab workbench style (sidebar, toolbar, notebook
  cells, console), per the brief.
- Remove the generic "AI" look; the design should have character, per the brief.
- Preserve Lucide icons (`i[data-lucide]` placeholders, vendored
  `public/vendor/lucide.min.js`, `public/icons.js`). Per the brief.
- Product name: "Claro.AI". No logo asset exists beyond the text wordmark.

## Evidence on Hand

- `README.md`, `docs/BYOK.md`.
- `public/index.html`, `public/dashboard.html`, `public/design-tokens.css`.
- `public/dashboard-app.js`, `public/ml.shared.js`, `public/ml.dataset.js`,
  `public/ml.pipeline.js`, `public/ml.results.js`, `public/ml.experiments.js`,
  `public/ml_experiment.js`, `public/ml-experiment.css`,
  `public/training_ui.js`, `public/byok.js`, `public/navigation.js`,
  `public/storage_manager.js`.
- No customers, testimonials, benchmarks, or pricing exist; landing copy must
  not invent them.

## Product Principles

1. The notebook is the product: every capability should appear as something you
   can put in or run from the workspace.
2. Make the path visible: discovery → configure → run → experiment should read
   as one continuous surface.
3. Explain state plainly: GPU, queue, running, and error states are first-class
   interface content, not hidden logs.
4. Local-first and honest about limits: local browser execution, clear provider
   status, no pretend cloud.

## Accessibility & Inclusion

Existing implementation includes a skip link, ARIA labels, `aria-live` GPU
status, visible `:focus-visible` ring, modal focus trap and Escape handling, and
`prefers-reduced-motion` handling. These must be preserved.
