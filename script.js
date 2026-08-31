const viewer = document.querySelector('.method-viewer');
const tabs = [...document.querySelectorAll('.module-tab')];
const panels = [...document.querySelectorAll('[data-panel]')];
const trackerSteps = [...document.querySelectorAll('.round-step')];
const phaseLabel = document.querySelector('#phase-label');
const highlightLabel = document.querySelector('.module-highlight span');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const moduleLabels = {
  spatial: 'Spatial SUM',
  temporal: 'Temporal SUM',
  inference: 'Inference-ready',
};

const lifecycle = [
  { mode: 'spatial', key: '1', label: 'Communication round 1 / 5' },
  { mode: 'spatial', key: '2', label: 'Communication round 2 / 5' },
  { mode: 'spatial', key: '3', label: 'Communication round 3 / 5' },
  { mode: 'spatial', key: '4', label: 'Communication round 4 / 5' },
  { mode: 'spatial', key: '5', label: 'Communication round 5 / 5' },
  { mode: 'temporal', key: 'task', label: 'Task boundary · Temporal surgery' },
  { mode: 'inference', key: 'ready', label: 'Task module ready for inference' },
];

let lifecycleIndex = 0;
let interval;
let resumeTimeout;

function setModule(mode) {
  viewer.dataset.mode = mode;
  highlightLabel.textContent = moduleLabels[mode];
  tabs.forEach((tab) => {
    const selected = tab.dataset.mode === mode;
    tab.classList.toggle('active', selected);
    tab.setAttribute('aria-selected', String(selected));
  });
  panels.forEach((panel) => { panel.hidden = panel.dataset.panel !== mode; });
}

function renderLifecycle(index) {
  const phase = lifecycle[index];
  phaseLabel.textContent = phase.label;
  setModule(phase.mode);
  trackerSteps.forEach((step, stepIndex) => {
    step.classList.toggle('active', step.dataset.round === phase.key);
    step.classList.toggle('done', stepIndex < index);
  });
}

function startLifecycle() {
  window.clearInterval(interval);
  if (reducedMotion) return;
  interval = window.setInterval(() => {
    lifecycleIndex = (lifecycleIndex + 1) % lifecycle.length;
    renderLifecycle(lifecycleIndex);
  }, 1150);
}

function selectManually(mode) {
  window.clearInterval(interval);
  window.clearTimeout(resumeTimeout);
  lifecycleIndex = mode === 'spatial' ? 0 : mode === 'temporal' ? 5 : 6;
  renderLifecycle(lifecycleIndex);
  resumeTimeout = window.setTimeout(startLifecycle, 6500);
}

tabs.forEach((tab) => tab.addEventListener('click', () => selectManually(tab.dataset.mode)));
renderLifecycle(0);
startLifecycle();

const copyButton = document.querySelector('.copy-citation');
copyButton.addEventListener('click', async () => {
  const bibtex = document.querySelector('#bibtex').textContent;
  try {
    await navigator.clipboard.writeText(bibtex);
    copyButton.textContent = 'Copied ✓';
  } catch {
    copyButton.textContent = 'Select text below';
  }
  window.setTimeout(() => { copyButton.textContent = 'Copy'; }, 1800);
});
