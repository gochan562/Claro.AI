---
version: 1
slug: "public-dashboard-html"
primary_target: "public/dashboard.html"
related_targets: ["public/index.html"]
---

# Surface brief — Claro.AI workbench + landing

Mode: Operate (dashboard) with one linked Persuade surface (landing page).
Primary target: `public/dashboard.html`; related: `public/index.html`.
Stack: plain HTML/CSS/JS served by Express; no build step. Self-hosted fonts.

## Audience and job

Students, hobbyists, and curious developers running Hugging Face models and small
ML experiments in a browser notebook. They need to: discover a model/dataset, add
a cell, run it locally or on a GPU, read state (queued/running/error/finished),
and keep notebooks in one workspace. Landing visitor needs to understand the
product and open the dashboard or drop a model file.

## Grounded directions (ordered by resonance)

1. Green-bar line-printer listing — pale alternating bar paper, tractor margins,
   monospace lists. Resonates: outputs/logs are where work is judged. Looks:
   forest ink on pale green bars, orange signal.
2. Blueprint / cyanotype working drawing — Prussian ground, white ruled lines,
   red revision pencil. Resonates: architecture-aware model building. Looks:
   deep blue sheet, white linework.
3. Clothbound laboratory notebook — dark buckram cover around graph-ruled pages,
   numbered entries, adhesive index flags. Resonates: the notebook *is* the
   workspace. Looks: bottle-green cloth, pale green paper, gridded canvas,
   vermilion signal, ink-green code slabs.
4. Xeroxed problem-set packet — stapled white sheets, black body, red grading
   pen, cyan highlighter. Resonates: students learn by exercises.
5. Library index-card catalog — manila cards, typed headers, colored tabs.
   Resonates: model/dataset discovery.
6. Risograph lab zine — fluorescent spot inks, overprint, heavy display type.
   Resonates: student energy; harder for dense tool UI.
7. Field-station chalkboard — slate green board, chalk white, ochre notes.

## Direction contract

THESIS: Claro.AI is a physical lab notebook for the browser, not a glowing AI
console: a dark cloth-bound cover wraps pale graph-paper pages where every cell is
a numbered, tabbed entry. It refuses the near-black blue-glow dashboard and the
particle-sphere landing page.

OWN-WORLD: Bottle-green cloth rail (#0C2B22) with bone ink; cool green-tinted
graph paper (#EDF0E5) with a 24px rule; ink-green text (#13261E); signal
vermilion (#E4552A) only for primary action and running state; index tabs per
cell type (ink, vermilion, butter, teal); heavy ink-green code slabs; Bricolage
Grotesque display, Public Sans UI, JetBrains Mono data; flat 1px rules, 6–8px
corners, soft offset shadows.

STORY: The visitor sees a real notebook excerpt, understands discover → add a
cell → run → read the result in one viewport, and opens the dashboard to work in
a calm, organised notebook.

FIRST VIEWPORT: 232px cloth sidebar with a paper-tab active nav opening onto the
graph-paper sheet; toolbar with notebook title, Add Cell, vermilion Run All and a
GPU lamp; numbered cell rail with colored index tabs; ink-green code slab and
green-bar output; GPU console as an ink log sheet pinned at the bottom. Landing:
split hero — headline left, notebook specimen right, intake slip beneath; no
particles, no typewriter, no emoji.

FORM: grounded direction 3 of 7 (clothbound laboratory notebook); seed: seed:6c23debdf2173962.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.

## Challenger weighing (fused with Claro facts)

- Monochrome product marketing — declined: neutral restraint is a marketing
  world; loses audience identification and palette clarity on a workbench.
  Kept: prove, don't claim — hero copy paired with a real notebook excerpt.
- Jet-age ticket wallet — declined: coupon flow would costume the notebook; weak
  product clarity. Kept: states are stamped marks — running/queued/error/finished
  read as printed stamps on the rail and chips.
- Centre-rail reference setting — declined: essay world, not a workbench. Kept:
  one-pixel rules and a single moving margin rail; cells carry a tabbed index rail.
- Timetable slide rack — declined: single type size costs code hierarchy. Kept:
  rank by weight, case and reversal instead of extra accent colors.
- Crouwel grid specimen — declined (held as alternate): poster-scale letterforms
  costume a working screen. Kept: the 24px graph grid is the literal alignment
  armature for the rail and cell content.
- Split-flap concourse — declined: cascading flaps would add noise to state.
  Kept: fixed columns and tabular numerals; state lands as one crisp stamp.

## Unresolved

- No user interview was possible (subagent brief); PRODUCT.md assumptions are
  labelled. Light is now primary; dark tokens remain available under an explicit
  `[data-theme="dark"]` override but no theme switch is exposed.
