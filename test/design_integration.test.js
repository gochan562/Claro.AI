'use strict';
// Design-system integration: the dashboard must load the token layer and the
// Lucide runtime before app code, ship no emoji in the workbench UI, and use
// only icon names that exist in the vendored Lucide build.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const ROOT = path.join(__dirname, '..');
const { ML_FILES, readMLSources } = require('./helpers/ml-sources');
const UI_FILES = [
  'public/dashboard.html',
  'public/dashboard-app.js',
  ...ML_FILES,
  'public/training_ui.js',
  'training_ui.js',
  'public/navigation.js',
];
const EMOJI = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}\u{200D}]/gu;
const TEXT_SYMBOLS = /[\u25B6\u23F9\u2190\u25BE\u2197\u23F3]/g;

function read(rel) {
  return fs.readFileSync(path.join(ROOT, rel), 'utf8');
}

let passed = 0;
let failed = 0;
async function test(name, fn) {
  try {
    await fn();
    console.log(`✓ ${name}`);
    passed++;
  } catch (e) {
    console.log(`✗ ${name}: ${e.message}`);
    failed++;
  }
}

function lucideNames() {
  const names = new Set();
  for (const rel of ['public/dashboard.html', 'public/dashboard-app.js', ...ML_FILES]) {
    const src = read(rel);
    for (const m of src.matchAll(/data-lucide="([^"]+)"/g)) names.add(m[1]);
  }
  assert(names.size > 0, 'expected at least one data-lucide icon in the UI sources');
  return [...names];
}

(async () => {
  await test('design tokens load after the inline dashboard styles', () => {
    const html = read('public/dashboard.html');
    const styleEnd = html.indexOf('</style>');
    const link = html.indexOf('<link rel="stylesheet" href="design-tokens.css" />');
    assert.notStrictEqual(link, -1, 'design-tokens.css link missing');
    assert(link > styleEnd, 'design tokens must override the inline dashboard styles');
  });

  test('Lucide runtime and icon helper load before app scripts', () => {
    const html = read('public/dashboard.html');
    const lucide = html.indexOf('vendor/lucide.min.js');
    const icons = html.indexOf('src="icons.js"');
    const app = html.indexOf('src="dashboard-app.js"');
    assert.notStrictEqual(lucide, -1, 'vendored Lucide script missing');
    assert.notStrictEqual(icons, -1, 'icons.js helper missing');
    assert(app > icons, 'dashboard-app.js must load after the icon runtime');
    assert(icons > lucide, 'icons.js must load after vendored Lucide');
  });

  test('workbench UI files contain no emoji or text symbols', () => {
    for (const rel of UI_FILES) {
      const lines = read(rel).split('\n');
      const hits = lines
        .map((line, i) => ({ line, n: i + 1 }))
        .filter(({ line }) => EMOJI.test(line) || TEXT_SYMBOLS.test(line));
      assert.deepStrictEqual(hits, [], `${rel} still contains emoji/icons-as-text: ${hits.map((h) => h.n).join(', ')}`);
    }
  });

  test('every data-lucide name resolves in the vendored Lucide build', () => {
    const names = lucideNames();
    const dom = new JSDOM('<!doctype html><body></body>', { runScripts: 'dangerously' });
    const w = dom.window;
    const script = w.document.createElement('script');
    script.text = read('public/vendor/lucide.min.js');
    w.document.body.appendChild(script);
    for (const name of names) {
      const el = w.document.createElement('i');
      el.setAttribute('data-lucide', name);
      w.document.body.appendChild(el);
    }
    w.lucide.createIcons();
    const unresolved = [...w.document.querySelectorAll('i[data-lucide]')]
      .map((el) => el.getAttribute('data-lucide'));
    assert.deepStrictEqual(unresolved, [], `unresolved Lucide icons: ${unresolved.join(', ')}`);
    assert.strictEqual(w.document.querySelectorAll('svg.lucide').length, names.length);
  });

  test('icon sizing conventions exist for dynamic contexts', () => {
    const css = read('public/design-tokens.css');
  const mlCss = read('public/ml-experiment.css');
  for (const selector of [
    '.hfu-card-icon .lucide',
    '.hfu-card-title .lucide',
    '.hfu-card-meta .lucide',
    '#ds-list .model-card .lucide',
    '.model-item .lucide',
    '.cell-type .lucide',
  ]) {
    assert(css.includes(selector), `missing icon sizing rule: ${selector}`);
  }
  for (const selector of ['.ml-error .lucide', '.ml-hf-meta .lucide']) {
    assert(mlCss.includes(selector), `missing ML icon sizing rule: ${selector}`);
  }
  assert(!css.includes('.ml-error .lucide'), 'ML icon sizing leaked into design-tokens.css');
});

test('dark is default and light is an explicit override', () => {
  const css = read('public/design-tokens.css');
  assert(css.includes('color-scheme: dark'), 'dark color-scheme missing');
  assert(css.includes('[data-theme="light"]'), 'light theme override missing');
  assert(css.includes('color-scheme: light'), 'light color-scheme missing');
});

test('workbench typography and ledger structure are present', () => {
  const html = read('public/dashboard.html');
  const css = read('public/design-tokens.css');
  assert(html.includes('family=IBM+Plex+Sans'), 'IBM Plex Sans font link missing');
  assert(css.includes('--font-display'), 'display font token missing');
  assert(css.includes('counter-reset: cell'), 'notebook cell counter missing');
  assert(css.includes('.notebook-cell::before'), 'execution rail missing');
  assert(css.includes('.cell-header::before'), 'cell index missing');
  assert(!css.includes('#ml-experiments-panel'), 'experiments drawer rules leaked into design-tokens.css');
  assert(css.includes('.mobile-topbar'), 'mobile topbar missing');
  assert(css.includes('.sidebar-scrim'), 'mobile sidebar scrim missing');
  assert(css.includes('.gpu-console-header > .lucide'), 'console icon styling missing');
  assert(css.includes('.hfu-loading .lucide'), 'loading icon styling missing');
  assert(css.includes('.train-customize-toggle .lucide'), 'disclosure icon styling missing');
  const mlCss = read('public/ml-experiment.css');
  assert(mlCss.includes('#ml-experiments-panel'), 'experiments drawer missing from ml-experiment.css');
  assert(!css.includes('#ml-experiments-panel'), 'experiments drawer rules duplicated in design-tokens.css');
});

test('ML classic scripts load in dependency order before dashboard-app.js', () => {
  const html = read('public/dashboard.html');
  const order = [...html.matchAll(/<script src="([^"]+\.js)"><\/script>/g)].map((m) => m[1]);
  const expected = ['ml.shared.js', 'ml.dataset.js', 'ml.pipeline.js', 'ml.results.js', 'ml.experiments.js', 'ml_experiment.js'];
  const positions = expected.map((f) => order.indexOf(f));
  assert(positions.every((p) => p !== -1), `missing ML script: ${expected.filter((f, i) => positions[i] === -1).join(', ')}`);
  for (let i = 1; i < expected.length; i++) {
    assert(positions[i] > positions[i - 1], `${expected[i]} must load after ${expected[i - 1]}`);
  }
  const app = order.indexOf('dashboard-app.js');
  assert(app > positions[positions.length - 1], 'dashboard-app.js must load after the ML entry point');
});

test('ML component stylesheet is extracted, ordered after tokens, and non-duplicated', () => {
  const html = read('public/dashboard.html');
  const tokens = read('public/design-tokens.css');
  const ml = read('public/ml-experiment.css');
  const tokenLink = html.indexOf('<link rel="stylesheet" href="design-tokens.css" />');
  const mlLink = html.indexOf('<link rel="stylesheet" href="ml-experiment.css" />');
  assert.notStrictEqual(mlLink, -1, 'ml-experiment.css link missing');
  assert(mlLink > tokenLink, 'ml-experiment.css must load after design-tokens.css');
  // Every top-level ML rule lives in exactly one stylesheet.
  const selectors = (css) => new Set(
    css.split('\n')
      .map((l) => l.trim())
      .filter((l) => /^[.#][\w-]/.test(l) && l.endsWith('{'))
      .map((l) => l.slice(0, l.indexOf('{')).trim())
  );
  const mlSelectors = selectors(ml);
  assert(mlSelectors.size > 100, 'expected a substantial extracted ML stylesheet');
  for (const sel of mlSelectors) {
    assert(!selectors(tokens).has(sel), `duplicate ML selector in both sheets: ${sel}`);
  }
  // Theme support is preserved: ML rules consume tokens, not hardcoded colours.
  for (const token of ['var(--teal)', 'var(--ink)', 'var(--rule)']) {
    assert(ml.includes(token), `missing theme token usage: ${token}`);
  }
  assert(tokens.includes('[data-theme="light"]'), 'light theme override missing');
});

await test('accessibility semantics and skip link are present', () => {
  const html = read('public/dashboard.html');
  const app = read('public/dashboard-app.js');
  const ml = readMLSources();
  const icons = read('public/icons.js');
  const nav = read('public/navigation.js');
  const css = read('public/design-tokens.css');
  assert(html.includes('class="skip-link"'), 'skip link missing');
  assert(html.includes('id="main-content"'), 'main landmark target missing');
  assert(html.includes('<h1 class="sr-only">Claro.AI</h1>'), 'screen-reader h1 missing');
  assert.strictEqual((html.match(/class="nav-item"/g) || []).length, 6, 'sidebar nav buttons missing');
  assert(html.includes('aria-current="page"'), 'active nav state missing');
  assert.strictEqual((html.match(/role="dialog" aria-modal="true"/g) || []).length, 3, 'modal dialog roles missing');
  assert(html.includes('aria-label="Select Hugging Face Model"'), 'model modal label missing');
  assert(html.includes('aria-label="GPU Providers"'), 'provider modal label missing');
  assert(html.includes('aria-label="Storage Manager"'), 'storage modal label missing');
  assert.strictEqual((html.match(/class="close-modal"/g) || []).length, 3, 'modal close buttons missing');
  assert(html.includes('aria-label="Close dialog"'), 'modal close label missing');
  assert.strictEqual((html.match(/class="add-cell-menu-item"/g) || []).length, 4, 'static add-cell buttons missing');
  assert.strictEqual((app.match(/class="add-cell-menu-item"/g) || []).length, 10, 'dynamic add-cell buttons missing');
  assert(ml.includes('aria-label="Search datasets"'), 'ML search label missing');
  assert(icons.includes('aria-hidden') && icons.includes('focusable'), 'icon accessibility attributes missing');
  assert(nav.includes('main.inert'), 'drawer background inert state missing');
  assert(nav.includes('skipLink.inert'), 'drawer skip-link inert state missing');
  assert(nav.includes('closeButton.focus()'), 'drawer focus management missing');
  assert(app.includes('modalOpener') && app.includes('restoreModalFocus()'), 'modal focus return missing');
  assert(app.includes("event.key !== 'Tab'"), 'modal focus trap missing');
  assert(css.includes('.skip-link') && css.includes('.sr-only'), 'skip-link/sr-only styles missing');
  assert(css.includes('overscroll-behavior: contain'), 'drawer/modal overscroll missing');
  assert(css.includes('touch-action: manipulation'), 'touch-action missing');
  assert(css.includes('env(safe-area-inset-top)'), 'safe-area handling missing');
  assert(css.includes('text-wrap: balance'), 'heading balance missing');
  assert(css.includes('font-variant-numeric: tabular-nums'), 'tabular numerals missing');
});

await test('mobile navigation drawer toggles and closes', async () => {
  const dom = new JSDOM(`<!doctype html><body>
    <aside id="app-sidebar"></aside>
    <div id="sidebar-scrim"></div>
    <button id="sidebar-toggle" type="button"></button>
    <button id="sidebar-close" type="button"></button>
    <ul id="main-nav">
      <li data-tab="notebooks">Notebooks</li>
      <li id="nav-experiments">Experiments</li>
    </ul>
  </body>`, { runScripts: 'outside-only' });
  const w = dom.window;
  w.eval(read('public/navigation.js'));
  const sidebar = w.document.getElementById('app-sidebar');
  const toggle = w.document.getElementById('sidebar-toggle');
  toggle.dispatchEvent(new w.Event('click'));
  assert(sidebar.classList.contains('is-open'), 'drawer opens');
  assert(w.document.body.classList.contains('sidebar-open'), 'body locks scroll');
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
  w.document.getElementById('sidebar-close').dispatchEvent(new w.Event('click'));
  assert(!sidebar.classList.contains('is-open'), 'drawer closes');
  assert(!w.document.body.classList.contains('sidebar-open'), 'scroll unlock');
});

  await test('icons.js converts dynamically injected placeholders', async () => {
    const dom = new JSDOM('<!doctype html><body><div id="root"></div></body>', { runScripts: 'dangerously' });
    const w = dom.window;
    const load = (src) => {
      const s = w.document.createElement('script');
      s.text = src;
      w.document.body.appendChild(s);
    };
    load(read('public/vendor/lucide.min.js'));
    load(read('public/icons.js'));
    await new Promise((r) => setTimeout(r, 100));
    w.document.getElementById('root').innerHTML = '<i data-lucide="flame"></i>';
    await new Promise((r) => setTimeout(r, 200));
    assert.strictEqual(w.document.querySelectorAll('#root svg.lucide').length, 1);
    assert.strictEqual(w.document.querySelectorAll('#root i[data-lucide]').length, 0);
  });

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  if (failed) process.exit(1);
})();