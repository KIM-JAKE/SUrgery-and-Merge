const explorer = document.querySelector('.method-explorer');
const tabs = [...document.querySelectorAll('.method-tab')];
const panels = [...document.querySelectorAll('[data-panel]')];
const modes = ['spatial', 'temporal', 'inference'];
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let activeIndex = 0;
let timer;

function setMode(mode, userInitiated = false) {
  activeIndex = Math.max(0, modes.indexOf(mode));
  explorer.dataset.mode = modes[activeIndex];
  tabs.forEach((tab) => {
    const active = tab.dataset.mode === modes[activeIndex];
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
  });
  panels.forEach((panel) => {
    panel.hidden = panel.dataset.panel !== modes[activeIndex];
  });
  if (userInitiated) restartCycle();
}

function restartCycle() {
  window.clearInterval(timer);
  if (!reducedMotion) {
    timer = window.setInterval(() => setMode(modes[(activeIndex + 1) % modes.length]), 4200);
  }
}

tabs.forEach((tab) => tab.addEventListener('click', () => setMode(tab.dataset.mode, true)));
explorer.addEventListener('mouseenter', () => window.clearInterval(timer));
explorer.addEventListener('mouseleave', restartCycle);
explorer.addEventListener('focusin', () => window.clearInterval(timer));
explorer.addEventListener('focusout', restartCycle);
restartCycle();

const observer = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) {
      entry.target.classList.add('visible');
      observer.unobserve(entry.target);
    }
  });
}, { threshold: 0.12 });

document.querySelectorAll('.reveal').forEach((el) => observer.observe(el));

const citationButton = document.querySelector('.copy-citation');
citationButton.addEventListener('click', async () => {
  const original = citationButton.querySelector('strong').textContent;
  try {
    await navigator.clipboard.writeText(citationButton.dataset.copy);
    citationButton.querySelector('strong').textContent = 'Copied ✓';
  } catch {
    citationButton.querySelector('strong').textContent = 'Select from GitHub';
  }
  window.setTimeout(() => { citationButton.querySelector('strong').textContent = original; }, 1800);
});

