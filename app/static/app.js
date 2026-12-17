'use strict';

const EXAMPLES = [
  'Is zinger burger available right now?',
  'How much is cheese fries?',
  'Where is my order?',
  'I want to canvel my order',
  'if I purchase veggie pizza what will it set me back',
];
const MAX_CHARS = 500;
const THRESHOLD = 60; // percent; only draws the line on the bar, the server decides low_confidence
const OFFLINE = 'The server cannot be reached. Check that it is running, then try again.';

const $ = (id) => document.getElementById(id);
let models = [];

/** Build an element. Text always goes through textContent, so user input is never parsed as HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

async function api(path, body) {
  const options = body && {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error(OFFLINE);
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw new Error((data && data.detail) || 'Something went wrong on the server. Please try again.');
  }
  return data;
}

const percent = (value, digits = 2) => `${(value * 100).toFixed(digits)}%`;
/** Four decimals, but never show a score below 1 as a perfect 1.0000. */
const auc = (v) => (v < 1 && v.toFixed(4) === '1.0000' ? '> 0.9999' : v.toFixed(4));
const signed = (value, digits) => {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return (value < 0 ? '−' : '+') + text;
};
const modelName = (id) => (models.find((m) => m.id === id) || { name: id }).name;

/* ---------- tabs ---------- */

const TABS = ['live', 'benchmarks'];

function showTab(name) {
  for (const id of TABS) {
    const active = id === name;
    $(id).hidden = !active;
    $(`tab-${id}`).setAttribute('aria-selected', active);
    $(`tab-${id}`).tabIndex = active ? 0 : -1;
  }
  history.replaceState(null, '', `#${name}`);
  if (name === 'benchmarks') loadBenchmarks();
}

TABS.forEach((id, i) => {
  $(`tab-${id}`).addEventListener('click', () => showTab(id));
  $(`tab-${id}`).addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    const next = TABS[(i + 1) % TABS.length];
    showTab(next);
    $(`tab-${next}`).focus();
  });
});

/* ---------- live inference ---------- */

function fillModels() {
  const comparing = $('compare').checked;
  const select = $('model');
  const previous = select.value;
  const shown = comparing ? models.filter((m) => m.kind === 'baseline') : models;
  select.replaceChildren(...shown.map((m) => {
    const option = el('option', { value: m.id, text: m.available ? m.name : `${m.name} (unavailable)` });
    option.disabled = !m.available;
    return option;
  }));
  const usable = shown.filter((m) => m.available);
  if (usable.some((m) => m.id === previous)) select.value = previous;
  else if (usable.length) select.value = usable[0].id;
  $('model-label').textContent = comparing ? 'Baseline' : 'Model';
  $('submit').textContent = comparing ? 'Compare models' : 'Predict intent';
  select.disabled = $('submit').disabled = usable.length === 0;
  showModelNote();
}

function showModelNote() {
  const m = models.find((item) => item.id === $('model').value);
  $('model-note').textContent = m
    ? `${m.name}: ${m.params_m.toFixed(2)} M parameters, ${m.size_mb.toFixed(1)} MB, stored test macro-F1 ${percent(m.test_macro_f1)}.`
    : '';
}

function showAlert(message, box = $('alert')) {
  box.textContent = message;
  box.hidden = !message;
}

function clearResults() {
  $('results').replaceChildren();
  $('verdict').hidden = true;
  $('legend').hidden = true;
}

function updateCount() {
  const length = [...$('text').value].length; // counts an emoji once, like the server
  $('count').textContent = `${length} / ${MAX_CHARS}`;
  $('count').classList.toggle('over', length > MAX_CHARS);
}

function tokenList(tokens) {
  return el('div', { class: 'tokens' }, ...tokens.map((t) => {
    const strength = Math.sqrt(Math.min(1, Math.abs(t.score))); // square root keeps small effects visible
    const colour = t.score >= 0 ? 'var(--pos-rgb)' : 'var(--neg-rgb)';
    const points = signed(t.score * 100, 1);
    const word = el('span', {
      class: t.in_vocabulary ? 'word' : 'word oov',
      style: `background: rgba(${colour}, ${(strength * 0.6).toFixed(3)})`,
      text: t.token,
    });
    const title = `${points} points${t.in_vocabulary ? '' : ', not in the model vocabulary'}`;
    return el('span', { class: 'token', title }, word, el('span', { class: 'score num', text: points }));
  }));
}

function resultCard(r) {
  const info = models.find((m) => m.id === r.model);
  const strongest = Math.max(...r.explanation.tokens.map((t) => Math.abs(t.score)));
  const meter = el('div', {
    class: r.low_confidence ? 'meter low' : 'meter', role: 'meter', 'aria-label': 'Confidence',
    'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': (r.confidence * 100).toFixed(1),
  }, el('div', { class: 'fill', style: `width: ${r.confidence * 100}%` }),
  el('div', { class: 'mark', style: `left: ${THRESHOLD}%`, title: `Low-confidence limit: ${THRESHOLD}%` }));

  return el('article', { class: `card ${info.kind}` },
    el('div', { class: 'card-top' },
      el('h2', { text: info.name }),
      el('span', { class: 'quiet', text: info.kind === 'proposed' ? 'Proposed model' : 'Lab 3 baseline' })),
    el('p', { class: 'intent', text: r.prediction }),
    el('div', { class: 'figures' },
      el('span', {}, el('b', { class: 'num', text: percent(r.confidence, 1) }), ' confidence'),
      el('span', {}, el('b', { class: 'num', text: `${r.latency_ms.toFixed(1)} ms` }), ' latency')),
    meter,
    r.low_confidence ? el('p', { class: 'warning', text: '⚠ Low confidence — please rephrase' }) : null,
    ...r.notes.map((note) => el('p', { class: 'warning', text: `⚠ ${note}` })),
    r.response ? el('div', { class: 'answer' },
      el('span', { class: 'quiet', text: 'Answer from the demo database (not a live restaurant)' }),
      el('p', { text: r.response })) : null,
    el('h3', { text: 'Top 3 intents' }),
    el('ol', { class: 'top3' }, ...r.top3.map((t) => el('li', {},
      el('span', { text: t.intent }), el('span', { class: 'num', text: percent(t.probability, 1) })))),
    el('h3', { text: 'Why this prediction' }),
    tokenList(r.explanation.tokens),
    strongest < 0.05 ? el('p', { class: 'quiet', text: 'Hiding any single word barely changes this prediction.' }) : null);
}

function showResults(results) {
  $('results').replaceChildren(...results.map(resultCard));
  $('results').classList.toggle('pair', results.length > 1);
  $('legend').hidden = false;
  const verdict = $('verdict');
  verdict.hidden = results.length < 2;
  if (results.length < 2) return;
  const [a, b] = results;
  const [fast, slow] = a.latency_ms <= b.latency_ms ? [a, b] : [b, a];
  const agreement = a.prediction === b.prediction
    ? `Both models predict ${a.prediction}.`
    : `The models disagree: ${modelName(a.model)} predicts ${a.prediction}, ${modelName(b.model)} predicts ${b.prediction}.`;
  verdict.textContent = `${agreement} ${modelName(fast.model)} was faster on this run `
    + `(${fast.latency_ms.toFixed(1)} ms against ${slow.latency_ms.toFixed(1)} ms).`;
}

async function submit(event) {
  if (event) event.preventDefault();
  const button = $('submit');
  if (button.disabled) return;
  const text = $('text').value;
  const model = $('model').value;
  showAlert('');
  button.disabled = true;
  $('results').classList.add('busy');
  try {
    const results = $('compare').checked
      ? await api('/compare', { text, models: ['hybridnet', model] })
      : [await api('/predict', { text, model })];
    showResults(results);
  } catch (error) {
    clearResults();
    showAlert(error.message);
  } finally {
    button.disabled = false;
    $('results').classList.remove('busy');
  }
}

$('chips').append(...EXAMPLES.map((text) => {
  const chip = el('button', { type: 'button', class: 'chip', text });
  chip.addEventListener('click', () => {
    $('text').value = text;
    updateCount();
    submit();
  });
  return chip;
}));
$('form').addEventListener('submit', submit);
$('text').addEventListener('input', updateCount);
$('text').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) submit(event);
});
$('model').addEventListener('change', showModelNote);
$('compare').addEventListener('change', fillModels);

/* ---------- benchmarks ---------- */

const ROW_NAMES = {
  full: 'A. Full HybridNet', without_attention: 'B. Without attention', without_cnn: 'C. Without CNN',
  without_focal: 'D. Without focal loss', without_glove: 'E. Without GloVe',
};
const rowName = (id) => ROW_NAMES[id] || modelName(id);
const tick = (on) => (on ? 'Yes' : 'No');

/** columns: [heading, row => text, "text" for left-aligned columns] */
function table(rows, columns, isHighlighted = () => false) {
  const align = (c) => (c[2] ? { class: c[2] } : { class: 'num' });
  return el('div', { class: 'scroll', tabindex: 0 }, el('table', {},
    el('thead', {}, el('tr', {}, ...columns.map((c) => el('th', { ...align(c), scope: 'col', text: c[0] })))),
    el('tbody', {}, ...rows.map((row) => el('tr', isHighlighted(row) ? { class: 'own' } : {},
      ...columns.map((c) => el('td', { ...align(c), text: c[1](row) })))))));
}

function block(title, note, ...content) {
  return el('section', { class: 'block' }, el('h2', { text: title }), el('p', { class: 'note', text: note }), ...content);
}

function figures(available, list, className = 'plots') {
  return el('div', { class: className }, ...list
    .filter(([file]) => available.includes(`/plots/${file}`))
    .map(([file, caption]) => el('figure', {},
      el('a', { href: `/plots/${file}`, target: '_blank', rel: 'noopener' },
        el('img', { src: `/plots/${file}`, alt: caption, loading: 'lazy' })),
      el('figcaption', { text: caption }))));
}

function renderBenchmarks(b) {
  const device = b.master[0].device;
  const samples = b.master[0].test_samples.toLocaleString('en-US');
  const ms = (v) => `${v.toFixed(2)} ms`;
  $('bench').replaceChildren(
    block('Four baselines against HybridNet',
      `Same ${samples} test queries for every model. Latency is one forward pass on a ${device}, so it differs from the live CPU latency in the other tab.`,
      table(b.master, [
        ['Model', (r) => modelName(r.model), 'text'],
        ['Accuracy', (r) => percent(r.accuracy)],
        ['Macro-F1', (r) => percent(r.macro_f1)],
        ['ROC-AUC', (r) => auc(r.roc_auc_macro_ovr)],
        ['PR-AUC', (r) => auc(r.pr_auc_macro_ap)],
        ['Parameters', (r) => `${r.parameters_m.toFixed(2)} M`],
        ['Trainable', (r) => `${r.trainable_parameters_m.toFixed(2)} M`],
        ['Latency', (r) => ms(r.latency_ms)],
        ['Latency p95', (r) => ms(r.latency_p95_ms)],
        ['Size', (r) => `${r.size_mb.toFixed(1)} MB`],
      ], (r) => r.category === 'Proposed'),
      figures(b.plots, [['tradeoff.png', 'Quality against cost for all five models']])),
    block('Ablation study',
      'Each variant removes one component. Δ is the variant minus the full model, in macro-F1 percentage points: a negative Δ means the component helped. Only GloVe clearly helped; removing attention or the CNN raised the score on these short queries. One seed only.',
      table(b.ablation, [
        ['Variant', (r) => rowName(r.model), 'text'],
        ['CNN', (r) => tick(r.cnn), 'text'], ['Attention', (r) => tick(r.attention), 'text'],
        ['Focal loss', (r) => tick(r.focal), 'text'], ['GloVe', (r) => tick(r.glove), 'text'],
        ['Macro-F1', (r) => percent(r.macro_f1)],
        ['Δ macro-F1', (r) => (r.model === 'full' ? '—' : signed(r.delta_macro_f1_pp, 2))],
        ['Accuracy', (r) => percent(r.accuracy)],
        ['Validation macro-F1', (r) => percent(r.best_val_macro_f1)],
        ['Parameters', (r) => `${r.parameters_m.toFixed(2)} M`],
        ['Latency', (r) => ms(r.latency_ms)],
      ], (r) => r.model === 'full'),
      figures(b.plots, [['ablation_delta.png', 'Change in macro-F1 when one component is removed']])),
    block('Recall on the two custom intents',
      'These intents were added for this project. Their test queries come from templates that were never used in training.',
      table(b.custom_intent_recall, [
        ['Model', (r) => rowName(r.model), 'text'],
        ['check_item_availability', (r) => percent(r.check_item_availability_recall, 1)],
        ['Queries', (r) => r.check_item_availability_support],
        ['check_item_price', (r) => percent(r.check_item_price_recall, 1)],
        ['Queries', (r) => r.check_item_price_support],
      ], (r) => r.model === 'full')),
    block('Failure cases of HybridNet',
      'High-confidence mistakes from the test set. Scores are probability drops when a word is hidden.',
      table(b.failure_cases, [
        ['Query', (r) => r.query, 'text wide'],
        ['True intent', (r) => r.true_intent, 'text'],
        ['Predicted', (r) => r.predicted_intent, 'text'],
        ['Confidence', (r) => percent(r.confidence)],
        ['Most influential words', (r) => r.top_occlusion_tokens, 'text wide'],
        ['Possible cause', (r) => r.root_cause_hypothesis, 'text wide'],
      ])),
    block('HybridNet evaluation plots', 'Select a plot to open it at full size.',
      figures(b.plots, [
        ['architecture.png', 'HybridNet architecture and tensor shapes'],
        ['full_confusion.png', 'Confusion matrix of the full model'],
        ['roc_curves.png', 'Micro-averaged ROC curves, all models'],
        ['pr_curves.png', 'Micro-averaged precision-recall curves, all models'],
      ], 'plots grid')),
    block('Explanation examples', 'Stored word-occlusion examples from the Lab 4 error analysis.',
      figures(b.plots, [1, 2, 3].map((n) => [`xai_${n}.png`, `Explanation example ${n}`]), 'plots grid')),
  );
}

let benchmarksRequest = null;
function loadBenchmarks() {
  benchmarksRequest = benchmarksRequest || Promise.all([ready, api('/benchmarks')])
    .then(([, data]) => {
      showAlert('', $('bench-alert'));
      renderBenchmarks(data);
    })
    .catch((error) => {
      benchmarksRequest = null; // allow another try
      showAlert(error.message, $('bench-alert'));
    });
}

/* ---------- start ---------- */

const ready = api('/models').then((list) => {
  models = list;
  fillModels();
}).catch((error) => showAlert(error.message));

if (location.hash === '#benchmarks') showTab('benchmarks');
