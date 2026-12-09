'use strict';

/* Runs web/app.js against a minimal DOM and a scripted API, then prints what the
   client sent and rendered as JSON. Driven by tests/test_api.py. Every tab gets its
   own DOM, script context, and scripted server. Tabs built on the same `shared`
   object see one localStorage, as tabs of one browser do. */

const fs = require('fs');
const vm = require('vm');

const SOURCE = fs.readFileSync(process.argv[2], 'utf8');
const PROTOCOL = process.argv[3] || 'http:';
const EXPOSURE_KEY = 'course2skill.exposure.v2';
const EXPOSURE_TAB_PREFIX = 'course2skill.exposure.v3.tab.';

class TextNode {
  constructor(text) { this.nodeType = 3; this.text = String(text); }
  get textContent() { return this.text; }
}

function buttons(root, label) {
  const found = [];
  const walk = (node) => {
    if (node.nodeType !== 1) return;
    if (node.tagName === 'button' && node.textContent.includes(label)) found.push(node);
    node.children.forEach(walk);
  };
  walk(root);
  return found;
}

/* ---------------------------------------------------------------- shared browser state */

function createShared() {
  return {storage: new Map(), tabs: [], pending: [], writes: []};
}

/* A write queues a storage event for every other tab, as a browser does. Nothing is
   delivered until the scenario asks, so a test can tell what a tab learns from the
   event apart from what it learns by reading storage again. */
function deliverStorageEvents(shared) {
  while (shared.pending.length) {
    const {from, event} = shared.pending.shift();
    for (const tab of shared.tabs) if (tab !== from) tab.dispatch('storage', event);
  }
}

/* ---------------------------------------------------------------- scripted API */

const family = (edge) => ({
  edge_id: edge, concept_id: `${edge}_concept`, transfer_type: 'far', status: 'proposed',
  course_concept: {id: `${edge}_concept`, topic: `${edge} topic`, canonical_courses: ['X 1000']},
  industry_skill: {id: `${edge}_skill`, observable_task: 'task'},
  role_relevance: [{role_family: 'Role', seniority: 'Intern', domain: 'Domain'}],
  assumption_delta: [{textbook_assumption: 'a', production_violation: 'b', detection_method: 'c',
    consequence: 'd', justified_response: 'e'}],
  external_skill_gaps: [], evidence: [{source_uri: 'https://example.org', note: 'n'}],
  diagnostic_case_count: 1,
});
// As served: the graph and the catalog carry no pair ID and no case ID.
const FAMILIES = [family('fam_a'), family('fam_b')];
const PAIRS = [{pair_id: 'pair_a', skill_family: 'fam_a'}, {pair_id: 'pair_b', skill_family: 'fam_b'}];
// Case handles are minted per battery, shaped like the server's.
const handle = (battery, index) => `case_${(battery * 16 + index).toString(16).padStart(12, '0')}`;

const gapReply = (label, sources) => ({data: {
  provenance: 'observed_battery_gap', protocol_status: 'prospective_frozen_battery',
  N: 1, F: 0, Delta_transfer: 1, ci95: {N: [0, 1], F: [0, 1], Delta_transfer: [-1, 1]},
  pair_weights: {pair_a: 0.5, pair_b: 0.5}, calibration: 'c', interval_method: 'm',
  order_control: {check: 'passed', rule: 'rule'},
  far_observations: [{pair_id: 'pair_a', sources}, {pair_id: 'pair_b', sources: []}],
  far_exposure: {far_score_label: label, classification: label === 'uncued'
    ? 'no_exposure_recorded' : 'prior_exposure_recorded',
  exposed_observations: sources.length ? 1 : 0, far_observations: 2},
  pfa: {next_response: {}, context_isolation_check: 'passed'}}});

function scriptedServer() {
  const server = {offline: false, calls: [], batteries: 0, position: 0, handoffReply: null};
  const step = () => {
    const base = {battery_id: `battery_${server.batteries}`, total_items: 4,
      committed_items: server.position};
    if (server.position < 4) {
      const index = server.position % 2;
      const ctx = server.position < 2 ? 'F' : 'N';
      return {data: {stage: 'administer', ...base, item: {position: server.position, context: ctx,
        case_id: handle(server.batteries, index), prompt: `${ctx} prompt`}}};
    }
    return {data: {stage: 'rate', ...base, rating_scale: 'scale', cases: PAIRS.map((pair, index) => ({
      ...pair, case_id: handle(server.batteries, index), concept_id: `${pair.skill_family}_concept`,
      items: {F: 'f', N: 'n'},
      far_exposure: {classification: 'no_exposure_recorded', sources: []},
      assessor_guide: {concept_selection: 'g', assumption_diagnosis: 'g', method_adaptation: 'g',
        verification: 'g'},
      observation_checklist: null}))}};
  };
  server.routes = {
    '/api/graph': () => ({data: {skill_families: FAMILIES, role_relevance_note: 'note',
      sources: [{taxonomy_reference: 'ref'}]}}),
    '/api/diagnostic-pairs': () => ({data: {case_count: 2, items_per_case: 2, total_items: 4}}),
    '/api/comm/templates': () => ({data: {templates: [{template: 'stakeholder', title: 't', task: 'k'}]}}),
    '/api/comm/coach': () => ({data: {task: 't', opening: 'o', closing: 'c', follow_up: 'f',
      assessment_scope: 's', legal_notice: null}}),
    '/api/battery/start': () => { server.batteries += 1; server.position = 0; return step(); },
    '/api/battery/commit': () => { server.position += 1; return step(); },
    '/api/transfer/gap': () => gapReply('uncued', []),
    '/api/handoff/import': () => server.handoffReply,
  };
  return server;
}

/* ---------------------------------------------------------------- one browser tab */

function createTab(shared, protocol = 'http:') {
  const byId = new Map();
  const windowListeners = {};
  const server = scriptedServer();

  class El {
    constructor(tag) {
      this.nodeType = 1;
      this.tagName = tag;
      this.children = [];
      this.attrs = {};
      this.dataset = {};
      this.style = {};
      this.listeners = {};
      this.hidden = false;
      this.value = '';
      this.checked = false;
      this.className = '';
      const names = () => new Set(this.className.split(' ').filter(Boolean));
      this.classList = {
        toggle: (name, on) => {
          const set = names();
          if (on) set.add(name); else set.delete(name);
          this.className = [...set].join(' ');
        },
        contains: (name) => names().has(name),
      };
    }
    append(...nodes) {
      for (const node of nodes) this.children.push(typeof node === 'string' ? new TextNode(node) : node);
    }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
    setAttribute(key, value) {
      this.attrs[key] = String(value);
      if (key === 'id') byId.set(String(value), this);
    }
    removeAttribute(key) { delete this.attrs[key]; }
    addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
    click() { for (const handler of this.listeners.click || []) handler({target: this, preventDefault() {}}); }
    get textContent() { return this.children.map((child) => child.textContent).join(''); }
    set textContent(value) { this.children = [new TextNode(value)]; }
    querySelector() { return new El('button'); }
    querySelectorAll() { return []; }
    getBoundingClientRect() { return {width: 0, height: 0, left: 0, right: 0, top: 0, bottom: 0}; }
    focus() {}
    scrollIntoView() {}
  }

  const tab = {
    server,
    calls: server.calls,
    dispatch: (type, event) => { for (const handler of windowListeners[type] || []) handler(event); },
    listeners: (type) => (windowListeners[type] || []).length,
  };
  const getItem = (key) => (shared.storage.has(key) ? shared.storage.get(key) : null);
  const context = vm.createContext({
    console, URL, setTimeout,
    document: {
      body: new El('body'),
      activeElement: null,
      createElement: (tag) => new El(tag),
      createElementNS: (_, tag) => new El(tag),
      createTextNode: (text) => new TextNode(text),
      getElementById: (id) => {
        if (!byId.has(id)) byId.set(id, new El('div'));
        return byId.get(id);
      },
      querySelector: () => null,
      querySelectorAll: () => [],
      addEventListener: () => {},
    },
    window: {
      addEventListener: (type, handler) => { (windowListeners[type] = windowListeners[type] || []).push(handler); },
      scrollTo: () => {}, innerWidth: 1200, innerHeight: 800,
    },
    location: {hash: '', protocol},
    localStorage: {
      get length() { return shared.storage.size; },
      key: (index) => [...shared.storage.keys()][index] ?? null,
      getItem,
      setItem: (key, value) => {
        const oldValue = getItem(key);
        const newValue = String(value);
        shared.storage.set(key, newValue);
        shared.writes.push({tab, key, value: newValue});
        if (oldValue !== newValue) shared.pending.push({from: tab, event: {key, oldValue, newValue}});
      },
      removeItem: (key) => {
        const oldValue = getItem(key);
        shared.storage.delete(key);
        if (oldValue !== null) shared.pending.push({from: tab, event: {key, oldValue, newValue: null}});
      },
    },
    requestAnimationFrame: () => {},
    ResizeObserver: class { observe() {} },
    fetch: async (path, init) => {
      const body = init && init.body ? JSON.parse(init.body) : null;
      const route = path.split('?')[0];
      server.calls.push({route, body});
      if (server.offline) throw new TypeError('Failed to fetch');
      const reply = server.routes[route](body);
      const status = reply.status || 200;
      return {ok: status < 400, status, json: async () => reply.data};
    },
  });
  tab.context = context;
  tab.run = (code) => vm.runInContext(code, context);
  tab.el = (id) => context.document.getElementById(id);
  tab.commits = () => server.calls.filter((c) => c.route === '/api/battery/commit').map((c) => c.body);
  tab.load = () => vm.runInContext(SOURCE, context);
  shared.tabs.push(tab);
  return tab;
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const stored = (shared) => {
  const sets = {cards: new Set(), near: new Set(), guides: new Set()};
  let found = false;
  for (const [k, raw] of shared.storage.entries()) {
    if (k !== EXPOSURE_KEY && !k.startsWith(EXPOSURE_TAB_PREFIX)) continue;
    found = true;
    const data = JSON.parse(raw || '{}');
    for (const kind of ['cards', 'near', 'guides']) {
      for (const id of data[kind] || []) sets[kind].add(id);
    }
  }
  return found ? {cards: [...sets.cards], near: [...sets.near], guides: [...sets.guides]} : null;
};
// Values built inside a tab's context are copied out as plain data.
const plain = (value) => JSON.parse(JSON.stringify(value));

/* ---------------------------------------------------------------- scenarios */

async function singleTab(out) {
  const shared = createShared();
  const tab = createTab(shared, PROTOCOL);
  const {run, el, server, calls, commits} = tab;
  tab.load();
  await tick();
  out.offline_at_start = !el('offline-banner').hidden;
  out.calls_at_start = calls.map((c) => c.route);
  if (PROTOCOL === 'file:') return false;
  out.idle_warning_at_start = !el('exposure-notice').hidden;

  // Battery 1: nothing viewed yet, then a card is opened in the middle of the battery.
  await run('startBattery()');
  await run("commitItem('first answer')");
  run("selectFamily('fam_b')");
  await run("commitItem('second answer')");
  await run("commitItem('third answer')");
  out.stored_mid_battery = stored(shared);
  await run("commitItem('fourth answer')");
  out.first_battery = commits().map((body) => body.exposure_history);
  out.first_battery_handles = [handle(1, 0), handle(1, 1)];
  out.commit_fields = Object.keys(commits()[0]).sort();
  out.stage_after_first = run('state.drill.stage');
  out.stored_history = stored(shared);

  // Battery 2, a repeat run: the Near items and guides of battery 1 were already shown.
  run('resetDrill()');
  out.idle_warning = !el('exposure-notice').hidden;
  await run('startBattery()');
  await run("commitItem('again')");
  out.repeat_first_commit = commits()[4].exposure_history;
  out.start_bodies = calls.filter((c) => c.route === '/api/battery/start').map((c) => c.body);

  // Gap panel: the Far label follows the server's exposure record.
  server.routes['/api/transfer/gap'] = () => gapReply('cued_practice', ['assumption_delta_card']);
  run("state.drill.cases = [{pair_id: 'pair_a', skill_family: 'fam_a'}, {pair_id: 'pair_b', skill_family: 'fam_b'}];"
    + "state.drill.marks = {pair_a: {far: false, near: true}, pair_b: {far: true, near: true}};");
  await run('computeGap()');
  out.gap_request = calls.filter((c) => c.route === '/api/transfer/gap').pop().body;
  out.cued_gap_text = el('gap').textContent;
  server.routes['/api/transfer/gap'] = () => gapReply('uncued', []);
  await run('computeGap()');
  out.uncued_gap_text = el('gap').textContent;

  // Handoff preferences apply in both directions.
  const accepted = (handoff, supplied) => ({data: {status: 'accepted', handoff, supplied_fields: supplied,
    allowed_fields: [], concepts: [], unmapped_concept_ids: []}});
  const required = ['schema_version', 'created_at', 'concept_ids', 'ui_language', 'bilingual_mode'];
  const prefs = () => ({bilingual: el('toggle-bilingual').checked, overlay: run('state.overlay')});
  el('handoff-json').value = '{}';
  run('setBilingual(true); setOverlay(true, false);');
  server.handoffReply = accepted({ui_language: 'en-US', bilingual_mode: 'en_only',
    international_overlay_enabled: false}, [...required, 'international_overlay_enabled']);
  await run('submitHandoff()');
  out.after_english_only_and_overlay_false = prefs();
  run('setOverlay(true, false);');
  server.handoffReply = accepted({ui_language: 'en-US', bilingual_mode: 'bilingual_bridge',
    international_overlay_enabled: false}, required);
  await run('submitHandoff()');
  out.after_bilingual_and_overlay_omitted = prefs();
  run('setOverlay(false, false);');
  server.handoffReply = accepted({ui_language: 'en-US', bilingual_mode: 'en_only',
    international_overlay_enabled: true}, [...required, 'international_overlay_enabled']);
  await run('submitHandoff()');
  out.after_overlay_true = prefs();

  // ui_language and bilingual_mode are separate preferences. A Chinese interface language
  // with English-only terms leaves Bilingual terms off, from either starting position.
  const language = () => ({
    bilingual: el('toggle-bilingual').checked,
    body_class: tab.context.document.body.classList.contains('bilingual'),
    ui_language: run('state.uiLanguage'),
    reported: el('handoff-result').textContent,
  });
  out.ui_language_at_start_of_import = run('state.uiLanguage');
  for (const [name, startOn] of [['zh_ui_english_only_from_on', true], ['zh_ui_english_only_from_off', false]]) {
    run(`setBilingual(${startOn})`);
    server.handoffReply = accepted({ui_language: 'zh-CN', bilingual_mode: 'en_only'}, required);
    await run('submitHandoff()');
    out[name] = language();
  }
  server.handoffReply = accepted({ui_language: 'zh-CN', bilingual_mode: 'en_with_zh_glossary'}, required);
  await run('submitHandoff()');
  out.zh_ui_with_glossary = language();
  server.handoffReply = accepted({ui_language: 'en-US', bilingual_mode: 'en_with_zh_glossary'}, required);
  await run('submitHandoff()');
  out.en_ui_with_glossary = language();
  server.handoffReply = accepted({ui_language: 'en-US', bilingual_mode: 'en_only'}, required);
  await run('submitHandoff()');
  out.en_ui_english_only = language();

  server.handoffReply = {status: 422, data: {detail: {rejected_fields: ['consent_scopes', 'planned_courses'],
    allowed_fields: [], errors: [{path: '/', rule: 'additionalProperties'}], message: 'Rejected.'}}};
  await run('submitHandoff()');
  out.transferfit_rejection_text = el('handoff-result').textContent;
  server.handoffReply = {status: 422, data: {detail: {rejected_fields: ['grades'], allowed_fields: [],
    errors: [{path: '/concept_ids/0', rule: 'public_concept_registry'}], message: 'Rejected.'}}};
  await run('submitHandoff()');
  out.other_rejection_text = el('handoff-result').textContent;

  // A family-scoped battery is requested by skill family. The client holds no pair ID.
  run("diagnoseFamily(state.byId.get('fam_a'))");
  el('drill-scope').value = 'family';
  await run('startBattery()');
  out.scoped_start_body = calls.filter((c) => c.route === '/api/battery/start').pop().body;

  // A failed fetch shows the start-the-server banner, not a raw network error.
  server.offline = true;
  await run('refreshCoach()');
  out.offline_after_fetch_failure = !el('offline-banner').hidden;
  out.generic_banner_hidden = el('banner').hidden;
  server.offline = false;
  await run('refreshCoach()');
  out.offline_cleared_after_success = el('offline-banner').hidden;
  out.commit_buttons = buttons(el('drill'), 'Commit response').length;
  return true;
}

/* Two tabs, one localStorage. Storage events are held back for the whole scenario, so
   everything tab 1 learns about tab 2 comes from reading storage again at the moment
   it records an exposure or submits a commitment. */
async function twoTabsWithoutEvents(out) {
  const shared = createShared();
  const [tab1, tab2] = [createTab(shared), createTab(shared)];
  tab1.load();
  tab2.load();
  await tick();
  const result = {};
  result.storage_listeners = [tab1.listeners('storage'), tab2.listeners('storage')];

  await tab1.run('startBattery()');
  await tab1.run("commitItem('first applied answer')");
  // Tab 2 opens an assumption-delta card while tab 1 is in the middle of its battery.
  tab2.run("selectFamily('fam_b')");
  result.tab2_entry = stored(shared);
  const mark = shared.writes.length;
  // Tab 1 commits its next applied case. It has received no storage event.
  await tab1.run("commitItem('second applied answer')");
  result.tab1_commits = tab1.commits().map((body) => body.exposure_history);
  // That commit released a textbook item in tab 1, which tab 1 then recorded.
  result.after_tab1_near_item = stored(shared);
  tab1.run("selectFamily('fam_a')");
  result.after_tab1_card = stored(shared);
  result.tab1_writes = shared.writes.slice(mark).filter((w) => w.tab === tab1).length;
  // Per-tab keys ensure tab 1 never overwrites tab 2's stored entry.
  result.every_later_write_keeps_tab2_entry = shared.writes.slice(mark)
    .every((w) => w.tab !== tab1 || stored(shared).cards.includes('fam_b'));
  // Each tab's view is the union, whichever tab made the entry.
  result.tab1_view = plain(tab1.run('exposureHistory()'));
  result.tab2_view = plain(tab2.run('exposureHistory()'));
  result.tab1_handle = handle(1, 0);
  result.events_held_back = shared.pending.length > 0;
  out.two_tabs = result;
}

/* The storage event alone updates an idle tab: no click, render, or commitment in it. */
async function twoTabsWithEvents(out) {
  const shared = createShared();
  const [idle, other] = [createTab(shared), createTab(shared)];
  idle.load();
  other.load();
  await tick();
  const result = {};
  result.notice_before = !idle.el('exposure-notice').hidden;
  other.run("selectFamily('fam_a')");
  result.notice_before_delivery = !idle.el('exposure-notice').hidden;
  deliverStorageEvents(shared);
  result.notice_after_delivery = !idle.el('exposure-notice').hidden;
  // An unrelated key leaves the notice alone. A cleared store is re-read, not trusted blindly.
  idle.el('exposure-notice').hidden = true;
  idle.dispatch('storage', {key: 'some.other.key', oldValue: null, newValue: 'x'});
  result.notice_after_unrelated_key = !idle.el('exposure-notice').hidden;
  idle.dispatch('storage', {key: null, oldValue: null, newValue: null});
  result.notice_after_clear_event = !idle.el('exposure-notice').hidden;

  // The idle tab then starts a battery: its first commitment already names the family.
  await idle.run('startBattery()');
  await idle.run("commitItem('answer')");
  result.first_commit = idle.commits()[0].exposure_history;
  // A tab whose own view was wiped from storage by something else puts it back.
  for (const k of [...shared.storage.keys()]) {
    if (k === EXPOSURE_KEY || k.startsWith(EXPOSURE_TAB_PREFIX)) shared.storage.delete(k);
  }
  other.dispatch('storage', {key: null, oldValue: null, newValue: null});
  result.restored_after_wipe = stored(shared);
  out.storage_event = result;
}

/* Overlapping writes across two tabs and >240 handle eviction must never drop exposure. */
async function overlappingAndOverflow(out) {
  const shared = createShared();
  const [tabA, tabB] = [createTab(shared), createTab(shared)];
  tabA.load();
  tabB.load();
  await tick();
  await tabA.run('startBattery()');
  // Simulate interleaved/overlapping writes from tab B and tab A without storage events.
  tabB.run("selectFamily('fam_a')");
  tabA.run("selectFamily('fam_b')");
  await tabA.run("commitItem('applied answer')");
  const commitCards = tabA.commits()[0].exposure_history.assumption_delta_cards;

  // Record 245 distinct unfinished case handles in a fresh tab to trigger pruning.
  const overflowShared = createShared();
  const tabC = createTab(overflowShared);
  tabC.load();
  await tick();
  tabC.run(`
    for (let i = 0; i < 245; i++) {
      recordExposure('near', 'case_' + i.toString(16).padStart(12, '0'));
    }
  `);
  const overflowHistory = plain(tabC.run('exposureHistory()'));
  out.r3_exposure = {
    overlapping_commit_cards: commitCards.sort(),
    overflow_near_count: overflowHistory.near_items.length,
    overflow_near_truncated: Boolean(overflowHistory.near_history_truncated),
  };
}

async function main() {
  const out = {};
  if (await singleTab(out)) {
    await twoTabsWithoutEvents(out);
    await twoTabsWithEvents(out);
    await overlappingAndOverflow(out);
  }
  return out;
}

main().then((out) => { process.stdout.write(JSON.stringify(out)); })
  .catch((error) => { process.stderr.write(String(error && error.stack || error)); process.exit(1); });
