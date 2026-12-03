// Uses the existing TypeScript compiler, React renderer, and Node test runner.
// Persisted-result fixtures below are read from the repository, never shipped to the UI.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const root = path.resolve(__dirname, '..');

function loader(overrides = {}) {
  const cache = new Map();
  return function load(filename) {
    filename = path.resolve(root, filename);
    if (cache.has(filename)) return cache.get(filename).exports;
    const module = { exports: {} };
    cache.set(filename, module);
    const source = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: {
      module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
      jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true,
    }}).outputText;
    function resolve(name) {
      if (name === 'react') return overrides.react ?? React;
      if (name.endsWith('/lib/api')) return { API: 'http://localhost:8897' };
      if (!name.startsWith('.')) return require(name);
      const base = path.resolve(path.dirname(filename), name);
      return load(['.tsx', '.ts'].map(ext => base + ext).find(fs.existsSync));
    }
    vm.runInNewContext(source, {
      require: resolve, module, exports: module.exports, console,
      fetch: overrides.fetch, window: overrides.window, AbortController, Error,
    }, { filename });
    return module.exports;
  };
}

function read(relative) { return JSON.parse(fs.readFileSync(path.join(root, '..', relative), 'utf8')); }
const benchmark = read('evaluation/benchmark/benchmark_v1.json');
const run = read('evaluation/results/run_20260913T144939.json');
const comparison = read('evaluation/results/comparison_20260913T151835.json');
function savedSummary() {
  return {
    benchmark: { ...benchmark, question_count: benchmark.questions.length },
    latest_run: { ...run.run, ...run.aggregates, file: 'run_20260913T144939.json', per_question: run.per_question },
    latest_comparison: { ...comparison.run, ...comparison.aggregates, file: 'comparison_20260913T151835.json',
      corpus_mismatch: comparison.corpus_state_check.mismatch, per_question: comparison.per_question },
    notes: [],
  };
}
const components = loader()('src/components/EvaluationPage.tsx');
function markup(Component, props) { return renderToStaticMarkup(React.createElement(Component, props)); }
function dashboard(data = savedSummary()) { return markup(components.EvaluationDashboard, { summary: data }); }
function metric(html, label) { return html.match(new RegExp(`<span>${label}</span><strong>(.*?)</strong>`))?.[1]; }
function row(html, label) { return html.split(`<th scope="row">${label}</th>`)[1]?.split('</tr>')[0]; }

test('dashboard renders actual persisted metrics, partial coverage and comparison differences', () => {
  const html = dashboard();
  assert.match(html, /Partial benchmark coverage/);
  assert.match(html, /1 questions/);
  assert.match(html, /25 questions per pipeline/);
  for (const [key, label] of [['recall_at_5', 'Recall@5'], ['recall_at_10', 'Recall@10'],
    ['mrr', 'MRR'], ['precision_at_5', 'Precision@5'], ['precision_at_10', 'Precision@10']]) {
    assert.equal(metric(html, label), run.aggregates.retrieval[key].toFixed(4));
    assert(row(html, label).includes(comparison.aggregates.baseline.retrieval[key].toFixed(4)));
    assert(row(html, label).includes(comparison.aggregates.improved.retrieval[key].toFixed(4)));
    assert(row(html, label).includes(comparison.aggregates.differences_improved_minus_baseline[key].toFixed(4)));
  }
  assert.match(html, /decrease/);
  assert.match(html, /increase/);
  assert.match(html, /deterministic-feature-hash/);
  assert.equal(metric(html, 'Correctness'), '—');
  assert.equal(metric(html, 'Groundedness'), '—');
  assert.equal(metric(html, 'Citation correctness'), '—');
  assert.match(html, /No successful judgments/);
  assert.match(html, /actual number returned within the first K/);
  for (const name of ['Context relevance', 'Context utilization', 'Answer relevance', 'Independent hallucination detection']) {
    assert(!html.includes(`<span>${name}</span>`));
  }
});

test('genuine zero scores are displayed and unavailable scores never become zero', () => {
  const data = savedSummary();
  data.latest_run.judge = { available: 1, total: 1, unavailable: 0,
    correctness_mean: 0, groundedness_mean: 0, citation_correctness_mean: 0 };
  assert.equal(metric(dashboard(data), 'Correctness'), '0.0000');
  data.latest_run.judge.available = 0;
  assert.equal(metric(dashboard(data), 'Correctness'), '—');
  data.latest_run.retrieval = { answerable_count: 0, recall_at_5: 0 };
  assert.equal(metric(dashboard(data), 'Recall@5'), '—');
});

test('missing, malformed and incomplete data do not imply improvements', () => {
  const data = savedSummary();
  data.latest_comparison.baseline.retrieval.recall_at_5 = null;
  data.latest_comparison.differences_improved_minus_baseline.recall_at_5 = 1;
  data.latest_comparison.corpus_mismatch = true;
  data.latest_comparison.corpus_warning = 'Corpus changed';
  data.latest_run.per_question = [];
  const html = dashboard(data);
  assert.equal(row(html, 'Recall@5').match(/<td>/g).length, 3);
  assert(!row(html, 'Recall@5').includes('increase'));
  assert.match(html, /mismatch detected/);
  assert.match(html, /Corpus changed/);
  assert.match(html, /Question details are incomplete/);
  assert.doesNotThrow(() => dashboard({ benchmark: null, latest_run: null, latest_comparison: null, notes: ['Missing files'] }));
  data.latest_run.retrieval.mrr = 'invalid';
  assert.equal(metric(dashboard(data), 'MRR'), '—');
});

test('question details preserve saved IDs, scores, verification and latency', () => {
  const question = run.per_question[0];
  const html = markup(components.QuestionDetails, { question });
  assert(html.includes(question.question_id));
  for (const id of [...question.expected_sources, ...question.retrieved_source_ids]) assert(html.includes(id));
  assert.equal(metric(html, 'Recall@5'), question.metrics.retrieval.recall_at_5.toFixed(4));
  assert.equal(metric(html, 'Correctness'), '—');
  assert(html.includes(`${question.latency_ms.total_ms.toFixed(1)} ms`));
  assert.match(html, /Internal heuristic verification/);
  assert.match(html, /heuristic score: 1.0000/);
  const errorHtml = markup(components.QuestionDetails, { question: { question_id: 'error', outcome: 'error', error: 'Embedding unavailable' } });
  assert.match(errorHtml, /Execution error: Embedding unavailable/);
  assert.equal(metric(errorHtml, 'Recall@5'), '—');
});

test('unanswerable questions have non-applicable retrieval metrics and recorded handling', () => {
  const question = comparison.per_question.improved.find(q => q.unanswerable);
  const html = markup(components.QuestionDetails, { question });
  assert.equal(metric(html, 'Recall@5'), '—');
  assert.match(html, /Excluded from answerable retrieval metrics/);
  assert.match(html, /Unanswerable handling:/);
});

// Handler tests exercise the actual components without adding a DOM/test library.
// React server-rendering above verifies the real rendered dashboard markup.
function harness(filename, exportName, initialProps, fetch) {
  const slots = [], effects = [], cleanups = [], timers = new Set();
  let cursor = 0, dirty = true, tree, props = initialProps;
  const changed = (a, b) => !a || b.some((value, i) => !Object.is(value, a[i]));
  const hooks = { ...React,
    useState(initial) {
      const i = cursor++;
      if (!(i in slots)) slots[i] = typeof initial === 'function' ? initial() : initial;
      return [slots[i], value => { slots[i] = typeof value === 'function' ? value(slots[i]) : value; dirty = true; }];
    },
    useRef(value) { const i = cursor++; return slots[i] ??= { current: value }; },
    useCallback(fn, deps) {
      const i = cursor++;
      if (changed(slots[i]?.deps, deps)) slots[i] = { fn, deps };
      return slots[i].fn;
    },
    useEffect(fn, deps) {
      const i = cursor++;
      if (changed(slots[i], deps)) effects.push(fn);
      slots[i] = deps;
    },
  };
  const window = { addEventListener() {}, removeEventListener() {}, confirm: () => true,
    setTimeout(fn, delay) { const id = setTimeout(fn, delay); id.unref(); timers.add(id); return id; },
    clearTimeout(id) { clearTimeout(id); timers.delete(id); },
  };
  const load = loader({ react: hooks, fetch, window });
  const Component = load(filename)[exportName];
  function render(nextProps) {
    if (nextProps) { props = nextProps; dirty = true; }
    for (let i = 0; dirty && i < 20; i++) {
      dirty = false; cursor = 0; tree = Component(props);
      while (effects.length) { const cleanup = effects.shift()(); if (cleanup) cleanups.push(cleanup); }
    }
    assert.equal(dirty, false, 'Component must settle without a render loop');
  }
  function nodes(value = tree, result = []) {
    if (!value || typeof value !== 'object') return result;
    if (Array.isArray(value)) { value.forEach(item => nodes(item, result)); return result; }
    result.push(value);
    if (value.props?.children !== undefined) nodes(value.props.children, result);
    return result;
  }
  function allText(value = tree) {
    if (value == null || typeof value === 'boolean') return '';
    if (typeof value !== 'object') return String(value);
    if (Array.isArray(value)) return value.map(allText).join('');
    return value.props?.children === undefined ? '' : allText(value.props.children);
  }
  render();
  return { render, nodes, text: allText, load, timers,
    async settle() { await new Promise(resolve => setTimeout(resolve, 10)); render(); },
    dispose() { cleanups.forEach(fn => fn()); timers.forEach(clearTimeout); },
  };
}

test('Evaluation navigation hides workspace and preserves Q&A and source selection', async () => {
  const space = { sources: [{ id: 'a', title: 'Alpha' }, { id: 'b', title: 'Beta' }], points: [], provider: 'test' };
  const asks = [];
  const h = harness('src/App.tsx', 'default', {}, async (url, options) => {
    if (url.endsWith('/ask')) asks.push(JSON.parse(options.body));
    return { ok: true, json: async () => url.endsWith('/space') ? space : { answer: 'Preserved answer', matches: [], space } };
  });
  await h.settle();
  const byLabel = label => h.nodes().find(node => node.props?.['aria-label'] === label);
  const source = () => h.nodes().find(node => node.type.name === 'SourceRow' && node.props.source.id === 'a');
  const nav = name => h.nodes().find(node => node.props?.role === 'tab' && node.props.children === name);
  byLabel('Question').props.onChange({ target: { value: 'Preserved question' } }); h.render();
  source().props.onToggle('a'); h.render();
  await h.nodes().find(node => node.props?.onClick?.name === 'askQuestion').props.onClick(); h.render();
  nav('Evaluation').props.onClick(); h.render();
  assert(h.nodes().find(node => node.type.name === 'EvaluationPage').props.active);
  assert(h.nodes().find(node => node.props?.className === 'workspace').props.hidden);
  assert(!h.nodes().some(node => node.type.name === 'EvaluationPanel'));
  for (const name of ['Workspace', 'Sources']) {
    nav(name).props.onClick(); h.render();
    assert.equal(h.nodes().find(node => node.props?.className === 'workspace').props.hidden, name !== 'Workspace');
    assert.equal(h.nodes().find(node => node.type.name === 'SourcesPage').props.active, name === 'Sources');
    assert.equal(byLabel('Question').props.value, 'Preserved question');
    assert.equal(source().props.isSelected, false);
    assert.equal(h.nodes().find(node => node.type.name === 'AnswerContent').props.answer, 'Preserved answer');
  }
  await h.nodes().find(node => node.props?.onClick?.name === 'askQuestion').props.onClick(); h.render();
  assert.deepEqual(asks.map(ask => ask.source_ids), [['b'], ['b']]);
  h.dispose();
});

test('evaluation loading, retry and refresh retain data independently of workspace', async () => {
  let calls = 0, reject = false, data = savedSummary();
  const children = summary => React.createElement('p', null, summary.latest_run?.file ?? 'empty');
  const h = harness('src/components/EvaluationPanel.tsx', 'EvaluationPanel', { active: false, children }, async () => {
    calls++;
    if (reject) throw new Error('Network unavailable');
    return { ok: true, json: async () => data };
  });
  assert.equal(calls, 0);
  h.render({ active: true, children });
  assert.match(h.text(), /Loading stored evaluation/);
  await h.settle();
  assert.equal(calls, 1); assert.match(h.text(), /run_20260913T144939.json/);
  h.render({ active: false, children }); h.render({ active: true, children });
  assert.equal(calls, 1);
  reject = true;
  await h.nodes().find(node => node.type === 'button').props.onClick(); h.render();
  assert.match(h.text(), /Network unavailable/); assert.match(h.text(), /Showing previously loaded/);
  reject = false; data = { benchmark: null, latest_run: null, latest_comparison: null, notes: [] };
  await h.nodes().find(node => node.type === 'button').props.onClick(); h.render();
  assert.match(h.text(), /No evaluation results yet/);
  assert.equal(h.timers.size, 0);
  h.dispose();
});

test('malformed endpoint payload and HTTP errors show retry without invented data', async () => {
  for (const response of [{ ok: true, json: async () => [] }, { ok: false, status: 503 }]) {
    const h = harness('src/components/EvaluationPanel.tsx', 'EvaluationPanel', { active: true, children: () => 'unexpected results' }, async () => response);
    await h.settle();
    assert.match(h.text(), /Retry/);
    assert(!h.text().includes('unexpected results'));
    assert.equal(h.timers.size, 0);
    h.dispose();
  }
});

test('question dataset and category controls inspect actual comparison records', () => {
  const summary = savedSummary();
  const h = harness('src/components/EvaluationPage.tsx', 'QuestionBrowser', { summary });
  const selects = () => h.nodes().filter(node => node.type === 'select');
  const records = () => h.nodes().filter(node => node.type.name === 'QuestionDetails');
  assert.equal(records().length, run.per_question.length);
  selects()[0].props.onChange({ target: { value: 'baseline' } }); h.render();
  assert.equal(records().length, comparison.per_question.baseline.length);
  selects()[1].props.onChange({ target: { value: 'unanswerable' } }); h.render();
  assert.deepEqual(records().map(node => node.props.question.question_id),
    comparison.per_question.baseline.filter(q => q.category === 'unanswerable').map(q => q.question_id));
  h.dispose();
});
