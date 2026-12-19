/* Claro.AI icon runtime.
 * Vendored Lucide (ISC) is loaded before this file. This module turns
 * <i data-lucide="name"></i> placeholders into inline SVG icons and keeps
 * them in sync with dynamically rendered UI. */
(function () {
  'use strict';

  function refresh() {
    if (!window.lucide || typeof window.lucide.createIcons !== 'function') return;
    if (!document.querySelector('i[data-lucide]')) return;
    window.lucide.createIcons();
    document.querySelectorAll('svg[data-lucide]').forEach((svg) => {
      svg.setAttribute('aria-hidden', 'true');
      svg.setAttribute('focusable', 'false');
    });
  }

  function schedule() {
    if (window.__claroIconsScheduled) return;
    window.__claroIconsScheduled = true;
    var run = function () {
      window.__claroIconsScheduled = false;
      refresh();
    };
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(run);
    else setTimeout(run, 0);
  }

  function start() {
    refresh();
    if ('MutationObserver' in window) {
      var observer = new MutationObserver(schedule);
      observer.observe(document.documentElement, { childList: true, subtree: true });
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();