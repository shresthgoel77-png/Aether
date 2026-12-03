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
    vm.runInNewContext(source, { require: resolve, module, exports: module.exports, console, URL, Error,
      fetch: overrides.fetch, window: overrides.window }, { filename });
    return module.exports;
  };
}
const load = loader();
const { AnswerContent } = load('src/components/AnswerContent.tsx');
const { ExternalSources, WebSearchStatus } = load('src/components/ExternalSources.tsx');
const { SourcesPage } = load('src/components/SourcesPage.tsx');
const { PipelinePanel } = load('src/components/PipelinePanel.tsx');
const markup = (Component, props) => renderToStaticMarkup(React.createElement(Component, props));
const result = (id = 'W1', score = .9) => ({ id, title: `Web title ${id}`, url: `https://example.org/${id}`,
  content: `Original web passage ${id}`, score, retrieved_at: '2026-12-03T12:00:00+00:00', published_date: '2026-12-01' });
const evidence = item => ({ citation: item.id, source: item.title, url: item.url, evidence: item.content });
function response() {
  const web = result();
  return { answer: 'Indexed and web facts [W1].', query: 'Question with web enabled',
    matches: [{ id: 'indexed::1', source_id: 'indexed', title: 'Indexed source', modality: 'text', text: 'Indexed passage', relevance: .1 }],
    generation_evidence: [{ citation: 'indexed::1', source: 'Indexed source', evidence: 'Indexed passage' }],
    external_results: [web, result('W2', .1)], external_generation_evidence: [evidence(web)],
    indexed_insufficient_evidence: true, insufficient_evidence: false,
    web_search: { enabled: true, provider: 'tavily', status: 'executed', reason: 'One search executed' },
    verification_scope: 'indexed_only', grounded: false, score: 0,
    claims: [{ claim: 'Claim with web citation', supported: false, evidence_ids: [] }] };
}

test('only supplied, valid web IDs become answer links in paragraphs, lists and headings', () => {
  const data = response();
  for (const answer of ['Claim [W1], [W2], [W99]. xW1x', '- Claim [W1]\n- More facts', 'Web [W1]:\n- First\n- Second']) {
    const html = markup(AnswerContent, { answer, externalEvidence: data.external_generation_evidence });
    assert.equal((html.match(/class="external-citation"/g) ?? []).length, 1);
    assert(html.includes('href="https://example.org/W1"'));
    assert(!html.includes('href="https://example.org/W2"'));
    assert.match(html, /rel="noopener noreferrer"/);
  }
  const noEvidence = markup(AnswerContent, { answer: 'Legacy answer [W1]' });
  assert(!noEvidence.includes('<a'));
});

test('unsafe URLs never become clickable even if an API response claims they were supplied', () => {
  for (const url of ['javascript:alert(1)', 'data:text/html,evil', 'https://user:secret@example.org/', 'https://example.org/ bad']) {
    const web = { ...result(), url };
    assert(!markup(AnswerContent, { answer: 'Fact [W1]', externalEvidence: [evidence(web)] }).includes('<a'));
    assert.match(markup(ExternalSources, { response: { ...response(), external_results: [web] } }), /Invalid source URL/);
  }
});

test('external sources show real IDs, URLs, passages, metadata and generation membership separately', () => {
  const html = markup(ExternalSources, { response: response() });
  for (const text of ['External web · W1', 'Web title W1', 'https://example.org/W1', 'Original web passage W1',
    '0.9000', '2026-12-01', '2026-12-03T12:00:00+00:00', 'Supplied to generation', 'Returned by search only',
    'does not verify external claims']) assert(html.includes(text), text);
  assert(!html.includes('Retrieval evidence share'));
  const missing = response(); delete missing.external_results[0].score; delete missing.external_results[0].published_date;
  assert.match(markup(ExternalSources, { response: missing }), /Unavailable/);
  assert.match(markup(ExternalSources, { response: missing }), /Published: Not recorded/);
  delete missing.external_generation_evidence;
  assert.match(markup(ExternalSources, { response: missing }), /Generation evidence unknown/);
});

test('all search states and empty results have explicit nonfabricated explanations', () => {
  for (const status of ['skipped', 'executed', 'unavailable', 'failed']) {
    const data = { ...response(), web_search: { status, reason: `Reason ${status}` }, external_results: [], external_generation_evidence: [] };
    assert.match(markup(WebSearchStatus, { response: data }), new RegExp(`Web search: ${status}`));
    assert.match(markup(ExternalSources, { response: data }), /No external search results/);
    assert(!markup(ExternalSources, { response: data }).includes('https://'));
  }
  assert.match(markup(ExternalSources, { response: null }), /Ask a question with Web Search enabled/);
});

test('Sources preserves indexed percentages and claim semantics while adding separate web attribution', () => {
  const data = response();
  const html = markup(SourcesPage, { active: true, response: data, sources: null });
  assert.match(html, /100.0%/); // Only the one indexed match enters the original formula.
  assert.match(html, /Indexed evidence alone was insufficient/);
  assert.match(html, /Indexed-only verification/);
  assert.match(html, /do not validate external web sources/);
  assert.match(html, /Unsupported claim/);
  assert(!html.includes('Supported by verifier'));
  assert(!html.includes('No evidence was supplied to answer generation'));
  assert.match(html, /External web · W1/);
  data.matches = []; data.generation_evidence = [];
  const externalOnly = markup(SourcesPage, { active: true, response: data, sources: null });
  assert.match(externalOnly, /No final retrieved evidence/);
  assert(!externalOnly.includes('No evidence was supplied to answer generation'));
});

test('pipeline displays web latency and clearly scopes existing verification', () => {
  const html = markup(PipelinePanel, { hasAsked: true, strategy: 'STANDARD', subqueries: [],
    latencies: { web_search_latency: 12 }, verification: { unavailable: false, grounded: false, score: 0, claims: [] }, verificationScope: 'indexed_only' });
  assert.match(html, /Web search/); assert.match(html, /12/);
  assert.match(html, /External web support is not verified/);
});

test('Web Search preference, filtered source IDs and answer citations survive three-page navigation', async () => {
  const slots = [], effects = []; let cursor = 0, tree;
  const hooks = { ...React,
    useState(initial) { const i = cursor++; if (!(i in slots)) slots[i] = initial;
      return [slots[i], value => { slots[i] = typeof value === 'function' ? value(slots[i]) : value; }]; },
    useRef(value) { const i = cursor++; return slots[i] ??= { current: value }; },
    useEffect(fn, deps) { const i = cursor++; if (!slots[i] || deps.some((value, j) => value !== slots[i][j])) effects.push(fn); slots[i] = deps; },
  };
  const space = { sources: [{ id: 'a', title: 'A' }, { id: 'b', title: 'B' }], points: [], provider: 'test' };
  const asks = [], data = { ...response(), space };
  const App = loader({ react: hooks, window: { addEventListener() {}, removeEventListener() {} }, fetch: async (url, options) => {
    if (url.endsWith('/ask')) asks.push(JSON.parse(options.body));
    return { ok: true, json: async () => url.endsWith('/space') ? space : data };
  } })('src/App.tsx').default;
  const walk = value => !value || typeof value !== 'object' ? [] : Array.isArray(value) ? value.flatMap(walk) : [value, ...walk(value.props?.children)];
  const nodes = () => walk(tree);
  const render = () => { cursor = 0; tree = App(); while (effects.length) effects.shift()(); };
  const toggle = () => nodes().find(node => node.type === 'input' && node.props.type === 'checkbox');
  const ask = () => nodes().find(node => node.props?.onClick?.name === 'askQuestion').props.onClick();
  render(); await new Promise(resolve => setImmediate(resolve)); render(); render();
  assert.equal(toggle().props.checked, false);
  await ask(); render();
  assert.equal(asks[0].web_search, false);
  toggle().props.onChange({ target: { checked: true } }); render();
  nodes().find(node => node.type.name === 'SourceRow' && node.props.source.id === 'b').props.onToggle('b'); render();
  await ask(); render();
  for (const name of ['Sources', 'Evaluation', 'Workspace']) {
    nodes().find(node => node.props?.role === 'tab' && node.props.children === name).props.onClick(); render();
    assert.equal(toggle().props.checked, true);
    assert.equal(nodes().find(node => node.type.name === 'SourcesPage').props.response.answer, data.answer);
    assert.deepEqual(nodes().find(node => node.type.name === 'AnswerContent').props.externalEvidence, data.external_generation_evidence);
    assert.equal(nodes().find(node => node.type.name === 'SourceRow' && node.props.source.id === 'b').props.isSelected, false);
  }
  assert.deepEqual(asks[1].source_ids, ['a']); assert.equal(asks[1].web_search, true);
});
