/* Mobile navigation drawer and the Experiments entry point. */
(function () {
  const sidebar = document.getElementById('app-sidebar');
  const toggle = document.getElementById('sidebar-toggle');
  const closeButtons = document.querySelectorAll('#sidebar-close');
  const scrim = document.getElementById('sidebar-scrim');
  const experimentsNav = document.getElementById('nav-experiments');
  const main = document.querySelector('.main-content');
  const skipLink = document.querySelector('.skip-link');

  function isOpen() {
    return Boolean(sidebar && sidebar.classList.contains('is-open'));
  }

  function updateToggle(open) {
    if (!toggle) return;
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    toggle.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
  }

  function focusToggleIfVisible() {
    if (toggle && toggle.getClientRects().length > 0) toggle.focus();
  }

  function open() {
    if (!sidebar) return;
    sidebar.classList.add('is-open');
    document.body.classList.add('sidebar-open');
    updateToggle(true);
    if (main) main.inert = true;
    if (skipLink) skipLink.inert = true;
    const closeButton = document.getElementById('sidebar-close');
    if (closeButton) closeButton.focus();
  }

  function close() {
    if (!sidebar) return;
    sidebar.classList.remove('is-open');
    document.body.classList.remove('sidebar-open');
    updateToggle(false);
    if (main) main.inert = false;
    if (skipLink) skipLink.inert = false;
    focusToggleIfVisible();
  }

  function toggleDrawer() {
    if (isOpen()) close();
    else open();
  }

  if (toggle) toggle.addEventListener('click', toggleDrawer);
  closeButtons.forEach((button) => button.addEventListener('click', close));
  if (scrim) scrim.addEventListener('click', close);

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && isOpen()) close();
  });

  window.addEventListener('resize', () => {
    if (window.innerWidth > 1024) close();
  });

  if (experimentsNav) {
    experimentsNav.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      close();
      if (typeof toggleMlExperiments === 'function') toggleMlExperiments(experimentsNav);
    });
  }

  // Close the drawer after a workspace choice. The data-tab handler in
  // dashboard-app.js runs first; this only affects the overlay state.
  document.addEventListener('click', (event) => {
    if (event.target.closest('#main-nav li') && !event.target.closest('#nav-experiments')) close();
  });
})();