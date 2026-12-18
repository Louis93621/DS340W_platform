'use strict';

// Runs before the first paint: a stored choice wins, otherwise follow the system setting.
(() => {
  const root = document.documentElement;
  let stored = null;
  try { stored = localStorage.getItem('atlas-theme'); } catch { /* Storage may be blocked. */ }
  const system = window.matchMedia ? matchMedia('(prefers-color-scheme: dark)') : null;
  const apply = () => {
    root.dataset.theme = stored === 'dark' || stored === 'light' ? stored : system && system.matches ? 'dark' : 'light';
  };
  apply();
  if (system && system.addEventListener) {
    system.addEventListener('change', () => {
      try { stored = localStorage.getItem('atlas-theme'); } catch { stored = null; }
      if (stored !== 'dark' && stored !== 'light') {
        apply();
        document.dispatchEvent(new Event('atlas-theme'));
      }
    });
  }
})();
