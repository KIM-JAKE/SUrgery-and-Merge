const viewer = document.querySelector('.method-viewer');
const tabs = [...document.querySelectorAll('.module-tab')];
const panels = [...document.querySelectorAll('[data-panel]')];
const trackerSteps = [...document.querySelectorAll('.journey-step')];
const taskLanes = [...document.querySelectorAll('.task-lane')];
const phaseLabel = document.querySelector('#phase-label');
const highlightLabel = document.querySelector('.module-highlight span');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const moduleLabels = {
  spatial: 'Spatial SUM',
  temporal: 'Temporal SUM',
  inference: 'Inference-ready',
};

const lifecycle = [
  { mode: 'spatial', key: 't1-r1', task: '1', label: 'Task 1 · communication round 1 / 5' },
  { mode: 'spatial', key: 't1-r2', task: '1', label: 'Task 1 · communication round 2 / 5' },
  { mode: 'spatial', key: 't1-r3', task: '1', label: 'Task 1 · communication round 3 / 5' },
  { mode: 'spatial', key: 't1-r4', task: '1', label: 'Task 1 · communication round 4 / 5' },
  { mode: 'spatial', key: 't1-r5', task: '1', label: 'Task 1 · communication round 5 / 5' },
  { mode: 'temporal', key: 't1-s', task: '1', label: 'Task 1 boundary · temporal surgery' },
  { mode: 'spatial', key: 't2-r1', task: '2', label: 'Task 2 · communication round 1 / 5' },
  { mode: 'spatial', key: 't2-r2', task: '2', label: 'Task 2 · communication round 2 / 5' },
  { mode: 'spatial', key: 't2-r3', task: '2', label: 'Task 2 · communication round 3 / 5' },
  { mode: 'spatial', key: 't2-r4', task: '2', label: 'Task 2 · communication round 4 / 5' },
  { mode: 'spatial', key: 't2-r5', task: '2', label: 'Task 2 · communication round 5 / 5' },
  { mode: 'temporal', key: 't2-s', task: '2', label: 'Task 2 boundary · temporal surgery' },
  { mode: 'inference', key: 'ready', task: null, label: 'Both task modules are inference-ready' },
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
    step.classList.toggle('active', step.dataset.step === phase.key);
    step.classList.toggle('done', stepIndex < index);
  });
  taskLanes.forEach((lane) => {
    const taskNumber = lane.dataset.task;
    lane.classList.toggle('active-lane', phase.task === taskNumber);
    lane.classList.toggle('complete-lane', taskNumber === '1' ? index > 5 : index > 11);
  });
}

function startLifecycle() {
  window.clearInterval(interval);
  if (reducedMotion) return;
  interval = window.setInterval(() => {
    lifecycleIndex = (lifecycleIndex + 1) % lifecycle.length;
    renderLifecycle(lifecycleIndex);
  }, 1000);
}

function selectManually(mode) {
  window.clearInterval(interval);
  window.clearTimeout(resumeTimeout);
  lifecycleIndex = mode === 'spatial' ? 0 : mode === 'temporal' ? 5 : 12;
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
