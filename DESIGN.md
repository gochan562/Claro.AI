---
name: Claro.AI
description: A neutral developer workbench for running Hugging Face models and classical ML in the browser.
colors:
  light:
    paper: "#f3f3f3"
    paper-raised: "#ffffff"
    paper-ink: "#ffffff"
    paper-tint: "#eaeaea"
    rule: "#d6d6d6"
    rule-strong: "#bcbcbc"
    ink: "#1f1f1f"
    ink-2: "#3b3b3b"
    ink-3: "#5c5c5c"
    text-muted: "#6a6a6a"
    cloth: "#252526"
    cloth-2: "#2f2f31"
    bone: "#f3f3f3"
    bone-muted: "#a3a3a3"
    signal: "#005fb8"
    signal-hover: "#0258a8"
    signal-active: "#024486"
    signal-text: "#005fb8"
    signal-soft: "#e3f0fb"
    signal-on-cloth: "#4daafc"
    signal-ink: "#ffffff"
    tab-code: "#005fb8"
    tab-markdown: "#6b7280"
    tab-model: "#4b5563"
    tab-param: "#0e7490"
    tab-ml: "#2e7d5b"
    success: "#2e7d32"
    warning: "#b26a00"
    danger: "#c62828"
    code-bg: "#1e1e1e"
    code-text: "#d4d4d4"
    console-bg: "#1e1e1e"
  dark:
    paper: "#1e1e1e"
    paper-raised: "#252526"
    paper-ink: "#252526"
    paper-tint: "#2d2d30"
    rule: "#3c3c3c"
    rule-strong: "#4d4d4d"
    ink: "#e7e7e7"
    ink-2: "#cccccc"
    ink-3: "#a0a0a0"
    text-muted: "#9a9a9a"
    cloth: "#252526"
    cloth-2: "#2f2f31"
    bone: "#e7e7e7"
    bone-muted: "#9a9a9a"
    signal: "#0e639c"
    signal-hover: "#1177bb"
    signal-active: "#0a4f7d"
    signal-text: "#4daafc"
    signal-soft: "rgba(14, 99, 156, 0.28)"
    signal-on-cloth: "#4daafc"
    signal-ink: "#ffffff"
    tab-code: "#0e639c"
    tab-markdown: "#6b7280"
    tab-model: "#4b5563"
    tab-param: "#0e7490"
    tab-ml: "#2e7d5b"
    success: "#2e7d32"
    warning: "#b26a00"
    danger: "#c62828"
    code-bg: "#1e1e1e"
    code-text: "#d4d4d4"
    console-bg: "#1e1e1e"
typography:
  display:
    fontFamily: "Public Sans, IBM Plex Sans, Segoe UI, sans-serif"
    fontSize: "clamp(2.25rem, 5vw, 3.75rem)"
    fontWeight: 700
    lineHeight: "1.06"
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "Public Sans, IBM Plex Sans, Segoe UI, sans-serif"
    fontSize: "clamp(1.375rem, 2.4vw, 1.875rem)"
    fontWeight: 700
    lineHeight: "1.1"
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Public Sans, IBM Plex Sans, Segoe UI, sans-serif"
    fontSize: "1rem"
    fontWeight: 600
    lineHeight: "1.35"
  body:
    fontFamily: "Public Sans, IBM Plex Sans, Segoe UI, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: "1.55"
  label:
    fontFamily: "JetBrains Mono, IBM Plex Mono, SF Mono, ui-monospace, Menlo, monospace"
    fontSize: "0.6875rem"
    fontWeight: 600
    lineHeight: "1.4"
    letterSpacing: "0.06em"
rounded:
  xs: "2px"
  sm: "3px"
  md: "4px"
  lg: "6px"
spacing:
  "1": "4px"
  "2": "8px"
  "3": "12px"
  "4": "16px"
  "5": "20px"
  "6": "24px"
components:
  button-primary:
    backgroundColor: "{light.signal}"
    textColor: "{light.signal-ink}"
    rounded: "{md}"
    padding: "8px 14px"
  cell-card:
    backgroundColor: "{light.paper-ink}"
    textColor: "{light.ink}"
    rounded: "{md}"
    padding: "0"
  code-slab:
    backgroundColor: "{light.code-bg}"
    textColor: "{light.code-text}"
    rounded: "{sm}"
    padding: "10px 12px"
  modal:
    backgroundColor: "{light.paper-ink}"
    textColor: "{light.ink-2}"
    rounded: "{lg}"
    padding: "16px 18px 20px"
  input:
    backgroundColor: "{light.paper-ink}"
    textColor: "{light.ink}"
    rounded: "{sm}"
    padding: "7px 10px"
  sidebar:
    backgroundColor: "{light.cloth}"
    textColor: "{light.bone}"
    padding: "18px 0"
---

# Design System: Claro.AI

## Overview

**Creative North Star: "The Quiet Developer Workbench"**

Claro.AI looks like a modern code editor (VSCode) crossed with a notebook
(JupyterLab): neutral grey surfaces, one blue accent, monospace for code and
data, and nothing decorative competing with the work. Both light and dark themes
ship; the sidebar and modal chrome stay neutral charcoal in both, like an IDE
rail.

**Key Characteristics:**
- Neutral grey scale (`#f3f3f3` / `#1e1e1e`) with a single blue accent.
- Flat surfaces: 1px rules, no graph-paper, no textures, no rotated paper, no
  colored rails.
- Colour only for state (running blue, error red, success green) and restrained
  cell-type accents.
- Public Sans (UI) + JetBrains Mono (code, labels, numbers). No display serif or
  characterful display face.

## Colors

Tokens live in `public/design-tokens.css`: `:root, [data-theme="light"]` for
light and `[data-theme="dark"]` for dark. `public/theme.js` applies a stored
`claro-theme` value or the system `prefers-color-scheme` and wires every
`[data-theme-toggle]` button.

- **Light:** workspace `#f3f3f3`, cards/inputs `#ffffff`, rules `#d6d6d6` /
  `#bcbcbc`, text `#1f1f1f` / `#3b3b3b` / `#6a6a6a`.
- **Dark:** workspace `#1e1e1e`, cards/inputs `#252526`, rules `#3c3c3c` /
  `#4d4d4d`, text `#e7e7e7` / `#cccccc` / `#9a9a9a`.
- **Rail chrome:** `#252526`, hover `#2f2f31`, bone text `#f3f3f3` (light) /
  `#e7e7e7` (dark), muted `#a3a3a3` / `#9a9a9a`. Same in both themes.
- **Blue accent:** light `#005fb8` (button), text `#005fb8`, on-rail `#4daafc`;
  dark button `#0e639c`, hover `#1177bb`, text `#4daafc`.
- **Semantics:** success `#2e7d32`, warning `#b26a00`, danger `#c62828`.
- **Cell-type tabs:** code blue, markdown grey, model slate, parameter cyan,
  ML green — used only on tiny type cues, not as large fills.
- **Code/console:** `#1e1e1e` with VSCode Dark+ syntax (keyword `#569cd6`,
  string `#ce9178`, number `#b5cea8`, function `#dcdcaa`, comment `#6a9955`).
  Canvas charts and xterm mirror these hex values literally.

## Typography

- **UI / Display:** `Public Sans` (self-hosted), fallback IBM Plex Sans / Segoe
  UI. Weights 600–700 for headings, 400–600 for controls.
- **Mono:** `JetBrains Mono` for code, cell numbers, metadata, badges, short
  labels. Mono is never body copy.
- Landing h1 is `clamp(36px, 5vw, 60px)` weight 700; section h2
  `clamp(22px, 2.4vw, 30px)`; body 13–16px; functional labels 11px+.

## Layout

- Workbench: fixed 248px charcoal sidebar, sticky mobile topbar, scrollable
  neutral workspace. Sidebar collapses into an off-canvas drawer under 1024px.
- Notebook: single column of bordered cells (number box, type label, run/delete
  controls), plain output block, terminal panel at the foot.
- Landing: top bar, split hero (copy + intake form left, notebook specimen
  right), two ruled sections (4-step list, 2-column feature list), compact
  footer. Everything is rectangular and axis-aligned.

## Elevation & Depth

Near-flat. Cards rest on 1px rules with `--shadow-paper` (barely-there 1–2px
shadow); only modals and the landing specimen lift with `--shadow-raised`.
No glows, textures, grids, or hard offset shadows.

## Shapes

2px (number chips), 3–4px (buttons, inputs, cells), 6px (modals, landing
cards). Borders always 1px solid rules. No rounded pills, no colored edge
stripes on cells.

## Components

- **Buttons:** 3–4px radius, 1px border, 12–14px UI weight 600, Lucide 13–14px.
  Primary = blue fill + white text; secondary = paper fill + rule border.
  Run buttons in cells are outline-blue, fill on hover.
- **Toolbar:** paper card with rule border; GPU state is a small bordered chip
  with a status dot, not a pill.
- **Cells:** paper card, 1px rule; header on `--paper` with a bordered boxed
  number and muted type icon/label. Running turns the border blue and pulses
  softly; error turns it red.
- **Code:** CodeMirror (material-darker base overridden in tokens) on `#1e1e1e`.
- **Output:** plain `--paper` block with 1px rule, monospace text; error uses
  `--danger-soft`.
- **Console:** `#1e1e1e` terminal with `#252526` header.
- **Sidebar:** charcoal rail, active nav = `--cloth-2` highlight with a 2px
  accent bar, theme toggle button in the footer.
- **Theme toggle:** `sun-moon` Lucide icon button, `data-theme-toggle`.

## Do's and Don'ts

- Do keep the neutral grey + one blue accent system in both themes; put dark
  overrides only in `[data-theme="dark"]` (and the landing inline token block).
- Do keep charts/xterm colors in sync with the literal hex values.
- Do use Lucide icons via `<i data-lucide="name">`, sized 12–18px.
- Do keep `:focus-visible`, `prefers-reduced-motion`, tabular numerals, and
  `aria-*` labels intact.
- Don't reintroduce textures, grid/graph-paper backgrounds, rotated cards,
  colored cell rails, dashed decorations, emoji, or extra accent hues.
- Don't add large radii or heavy shadows.
