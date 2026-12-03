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
    const module = { exports: {} }; cache.set(filename, module);
    const source = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: {
      module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true,
    }}).outputText;
    const resolve = name => {
      if (name === 'react') return overrides.react ?? React;
      if (name.endsWith('/lib/api')) return { API: 'http://localhost:8897' };
      if (!name.startsWith('.')) return require(name);
      const base = path.resolve(path.dirname(filename), name);
      return load(['.tsx', '.ts'].map(ext => base + ext).find(fs.existsSync));
    };
    vm.runInNewContext(source, { require: resolve, module, exports: module.exports, console,
      fetch: overrides.fetch, window: overrides.window, Error }, { filename });
    return module.exports;
  };
}
const load = loader();
const { groupEvidence, pageLabel, evidenceAnchor } = load('src/lib/attribution.ts');
const { SourcesPage, ClaimAttribution } = load('src/components/SourcesPage.tsx');
const chunk = (id, source_id, relevance, similarity = .6) => ({ id, source_id, relevance, similarity,
  title: `Document ${source_id}`, modality: source_id === 'pdf' ? 'pdf' : 'text', text: `Original passage ${id}` });
function response() {
  const matches = [chunk('a::1', 'a', .75), chunk('a::2', 'a', .25), chunk('b::1', 'b', .5)];
  return { answer: 'Answer tied to this question', query: 'Submitted question', matches,
    generation_evidence: matches.slice(0, 2).map(match => ({ citation: match.id, source: match.title,
      evidence: match.text, modality: match.modality, similarity: match.similarity })),
    claims: [{ claim: 'Supported claim', supported: true, evidence_ids: ['a::1'] },
      { claim: 'Unsupported claim text', supported: false, evidence_ids: [] }] };
}
const html = (data, sources = null) => renderToStaticMarkup(React.createElement(SourcesPage, { active: true, response: data, sources }));

test('source grouping normalizes relevance weights rather than chunk frequency', () => {
  const groups = groupEvidence(response().matches);
  assert.equal(groups.length, 2); assert.equal(groups[0].matches.length, 2);
  assert(Math.abs(groups[0].share - 100 * 1 / 1.5) < 1e-10);
  assert(Math.abs(groups[1].share - 100 * .5 / 1.5) < 1e-10);
  const weighted = groupEvidence([chunk('1', 'a', .1), chunk('2', 'b', .9)]);
  assert.equal(weighted[0].share, 10); assert.equal(weighted[1].share, 90);
});

test('missing relevance uses similarity, real zero remains zero, invalid scores withhold shares', () => {
  const groups = groupEvidence([chunk('1', 'a', null, .75), chunk('2', 'b', 0, .9), chunk('3', 'b', undefined, .25)]);
  assert.equal(groups[0].share, 75); assert.equal(groups[1].share, 25);
  for (const invalid of [null, undefined, NaN, Infinity, '0.5', true]) {
    const input = chunk('2', 'b', null); input.similarity = invalid;
    assert(groupEvidence([chunk('1', 'a', .5), input]).every(group => group.share === null));
  }
  assert(groupEvidence([chunk('1', 'a', 0), chunk('2', 'b', null, -.2)]).every(group => group.share === null));
  assert.equal(groupEvidence([]).length, 0);
});

test('page displays original passages, metadata, scores, reasons and generation membership', () => {
  const data = response(); data.matches[0].metadata = { page_number: 7 }; data.matches[0].reason = 'Directly relevant';
  const rendered = html(data);
  for (const text of ['66.7%', '33.3%', 'Retrieval evidence share', 'not actual causal contribution',
    'Page 7', 'Page not recorded', '0.7500', 'Directly relevant', 'Original passage a::1',
    'Supplied to generation', 'Retrieval only', 'Source ID: a', 'Reranker reason: Not recorded']) assert(rendered.includes(text), text);
  assert.equal((rendered.match(/class="source-evidence"/g) ?? []).length, 3);
  assert.equal(pageLabel({ page_number: '7' }), 'Page not recorded');
  assert.equal(pageLabel({ page_number: -1 }), 'Page not recorded');
});

test('insufficient evidence keeps retrieval inspectable without suggesting support', () => {
  const data = response(); data.insufficient_evidence = true; data.generation_evidence = [];
  delete data.claims; data.verification_unavailable = 'No evidence to verify';
  const rendered = html(data);
  assert.match(rendered, /Retrieved chunks were withheld/);
  assert.match(rendered, /No evidence was supplied/);
  assert.match(rendered, /No evidence to verify/);
  assert(!rendered.includes('Supplied to generation'));
  assert(!rendered.includes('Supported by verifier'));
});

test('legacy response with no generation packet never infers generation or claim support', () => {
  const data = response(); delete data.generation_evidence;
  const rendered = html(data);
  assert.match(rendered, /Generation evidence was not recorded/);
  assert.match(rendered, /Generation evidence unknown/);
  assert.match(rendered, /Support unavailable/);
  assert(!rendered.includes('Inspect 1 supporting passage'));
});

test('claim links resolve only genuine generation IDs, open the target and focus it', () => {
  const data = response();
  const rendered = html(data);
  assert(rendered.includes(`href="#${evidenceAnchor('a::1')}"`));
  assert.match(rendered, /Original passage a::1/); assert.match(rendered, /Unsupported claim text/);
  const tree = ClaimAttribution({ response: data });
  const nodes = value => !value || typeof value !== 'object' ? [] : Array.isArray(value)
    ? value.flatMap(nodes) : [value, ...nodes(value.props?.children)];
  const link = nodes(tree).find(node => node.type === 'a');
  const calls = [];
  link.props.onClick({ currentTarget: { ownerDocument: { getElementById(id) {
    calls.push(id); return { setAttribute: (...args) => calls.push(args.join('=')), focus: () => calls.push('focus') };
  } } } });
  assert.deepEqual(calls, [evidenceAnchor('a::1'), 'open=', 'focus']);
  data.claims = [{ claim: 'Invalid link', supported: true, evidence_ids: ['b::1'] }];
  assert(!html(data).includes(`href="#${evidenceAnchor('b::1')}"`));
  assert.match(html(data), /Support unavailable/);
});

test('empty, pending, failed, verification-unavailable and deleted-source states are honest', () => {
  assert.match(html(null), /Ask a question to inspect/);
  assert.match(html({ ...response(), matches: [], generation_evidence: [], claims: [] }), /No final retrieved evidence/);
  assert.match(html(response(), []), /Source no longer indexed/);
  assert.match(html({ ...response(), verification_unavailable: 'Provider timeout' }), /Verification unavailable: Provider timeout/);
  assert.match(html({ ...response(), claims: [] }), /No claim records returned/);
  const render = props => renderToStaticMarkup(React.createElement(SourcesPage, { active: true, response: null, sources: null, ...props }));
  assert.match(render({ isAsking: true }), /Preparing answer evidence/);
  assert.match(render({ error: 'Retrieval failed' }), /Retrieval failed/);
});

test('legacy answers show unrecorded external retrieval without fabricated websites', () => {
  const rendered = html(response());
  assert.match(rendered, /External web sources/); assert.match(rendered, /Web-search execution was not recorded/);
  assert.match(rendered, /URLs added to the index are indexed documents/);
  assert(!rendered.includes('https://'));
});

// Exercise App handlers/state through the same hook technique as the existing tests.
test('three-page navigation, edits, deletion, pending requests and errors retain correct answer attribution', async () => {
  const slots = [], effects = []; let cursor = 0, tree;
  const hooks = { ...React,
    useState(initial) { const i = cursor++; if (!(i in slots)) slots[i] = initial;
      return [slots[i], value => { slots[i] = typeof value === 'function' ? value(slots[i]) : value; }]; },
    useRef(value) { const i = cursor++; return slots[i] ??= { current: value }; },
    useEffect(fn, deps) { const i = cursor++; if (!slots[i] || deps.some((value, j) => value !== slots[i][j])) effects.push(fn); slots[i] = deps; },
  };
  const data = response();
  let space = { sources: [{ id: 'a', title: 'Document a' }, { id: 'b', title: 'Document b' }], points: [], provider: 'test' };
  let askCount = 0, fail = false, resolveAsk;
  const asks = [];
  const App = loader({ react: hooks, window: { addEventListener() {}, removeEventListener() {}, confirm: () => true },
    fetch: async (url, options) => {
      if (options?.method === 'DELETE') space = { ...space, sources: space.sources.filter(source => source.id !== 'a') };
      if (url.endsWith('/ask')) {
        asks.push(JSON.parse(options.body)); askCount++;
        if (askCount > 1) await new Promise(resolve => { resolveAsk = resolve; });
        if (fail) throw new Error('Generation failed');
      }
      return { ok: true, json: async () => url.endsWith('/space') ? space : { ...data, space } };
    } })('src/App.tsx').default;
  const walk = value => !value || typeof value !== 'object' ? [] : Array.isArray(value)
    ? value.flatMap(walk) : [value, ...walk(value.props?.children)];
  const nodes = () => walk(tree);
  const render = () => { cursor = 0; tree = App(); while (effects.length) effects.shift()(); };
  const nav = name => { nodes().find(node => node.props?.role === 'tab' && node.props.children === name).props.onClick(); render(); };
  const page = () => nodes().find(node => node.type.name === 'SourcesPage');
  const question = () => nodes().find(node => node.props?.['aria-label'] === 'Question');
  const source = id => nodes().find(node => node.type.name === 'SourceRow' && node.props.source.id === id);
  const ask = () => nodes().find(node => node.props?.onClick?.name === 'askQuestion').props.onClick();
  render(); await new Promise(resolve => setImmediate(resolve)); render(); render();
  source('b').props.onToggle('b'); render();
  question().props.onChange({ target: { value: 'Submitted question' } }); render();
  await ask(); render();
  question().props.onChange({ target: { value: 'Edited draft' } }); render();
  for (const name of ['Sources', 'Evaluation', 'Workspace', 'Sources']) {
    nav(name);
    assert.equal(nodes().find(node => node.props?.className === 'workspace').props.hidden, name !== 'Workspace');
    assert.equal(page().props.active, name === 'Sources');
    assert.equal(page().props.response.query, 'Submitted question');
    assert.equal(page().props.response.answer, data.answer);
    assert.equal(question().props.value, 'Edited draft');
    assert.equal(source('b').props.isSelected, false);
  }
  await source('a').props.onRemove(space.sources[0]); render(); render();
  assert.equal(page().props.response.matches.length, 3, 'Answer evidence snapshot survives deletion');
  assert.equal(page().props.sources.length, 1);
  assert.equal(nodes().find(node => node.type.name === 'AnswerContent').props.answer, data.answer);
  const pending = ask(); render();
  assert.equal(page().props.response, null); assert.equal(page().props.isAsking, true);
  fail = true; resolveAsk(); await pending; render();
  assert.equal(page().props.response, null); assert.equal(page().props.error, 'Generation failed');
  assert.deepEqual(asks.map(request => request.source_ids), [['a'], []]);
});
