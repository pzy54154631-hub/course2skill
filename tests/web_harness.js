'use strict';

/* Runs web/app.js against a minimal DOM and a scripted API, then prints what the
   client sent and rendered as JSON. Driven by tests/test_api.py. Every tab gets its
   own DOM, script context, and scripted server. Tabs built on the same `shared`
   object see one localStorage, as tabs of one browser do. */

const assert = require('node:assert/strict');
const fs = require('fs');
const vm = require('vm');

const SOURCE = fs.readFileSync(process.argv[2], 'utf8');
const PROTOCOL = process.argv[3] || 'http:';
// Optional: the graph and the overlay as the real API serves them, for the scenario that
// checks the six-family explorer, the live EVSI chart, and the overlay drills.
const LIVE = process.argv[4] ? JSON.parse(fs.readFileSync(process.argv[4], 'utf8')) : null;
const THEME_KEY = 'course2skill.theme';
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

function elements(root, test) {
  const found = [];
  const walk = (node) => {
    if (node.nodeType !== 1) return;
    if (test(node)) found.push(node);
    node.children.forEach(walk);
  };
  walk(root);
  return found;
}

/* ---------------------------------------------------------------- shared browser state */

function createShared() {
  return {storage: new Map(), tabs: [], pending: [], writes: [], systemDark: false};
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
      far_exposure: index === 1
        ? {classification: 'prior_exposure_recorded', sources: ['assumption_delta_card']}
        : {classification: 'no_exposure_recorded', sources: []},
      assessor_guide: {concept_selection: 'g', assumption_diagnosis: 'g', method_adaptation: 'g',
        verification: 'g'},
      observation_checklist: null}))}};
  };
  server.routes = {
    '/api/agent/status': () => ({data: {configured: false, model: null, host: null}}),
    '/api/battery/close': () => ({data: {closed: true}}),
    '/api/graph': () => ({data: {skill_families: FAMILIES, role_relevance_note: 'note',
      sources: [{taxonomy_reference: 'ref'}]}}),
    '/api/diagnostic-pairs': () => ({data: {case_count: 2, items_per_case: 2, total_items: 4}}),
    '/api/comm/templates': () => ({data: {templates: [{template: 'stakeholder', title: 't', task: 'k'}]}}),
    '/api/comm/coach': (body) => ({data: {task: 't', opening: 'o', closing: 'c', follow_up: 'f',
      assessment_scope: 's', legal_notice: body.overlay_enabled ? OVERLAY.legal_notice : null}}),
    '/api/battery/start': () => { server.batteries += 1; server.position = 0; return step(); },
    '/api/battery/commit': () => { server.position += 1; return step(); },
    '/api/transfer/gap': () => gapReply('uncued', []),
    '/api/handoff/import': () => server.handoffReply,
    '/api/overlays/intl': () => ({data: OVERLAY}),
  };
  return server;
}

// A small overlay in the served shape, used when no live payload is supplied.
const OVERLAY = {
  legal_notice: 'Not legal advice. Confirm with your DSO/ISSS.', scope: 'Support only.',
  recruiting_calendar_radar: [{window: 'August', target: 't', why_it_catches_transfers_off_guard: 'w'}],
  communication_drills: [
    {id: 'cpt_stem_opt_recruiter_qa', scenario: 's', calibrated_template: 'If my DSO authorizes it, I can work.',
      legal_notice: 'Educational practice only, not legal advice. Confirm with your DSO/ISSS.',
      official_resource: 'https://www.uscis.gov/x', verification_reminder: 'v'},
    {id: 'modest_to_star_ownership', scenario: 's', before_example: 'We did it.', after_example: 'I did it.'},
  ],
};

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
    getAttribute(key) { return Object.prototype.hasOwnProperty.call(this.attrs, key) ? this.attrs[key] : null; }
    removeAttribute(key) { delete this.attrs[key]; }
    addEventListener(type, handler) { (this.listeners[type] = this.listeners[type] || []).push(handler); }
    click() { for (const handler of this.listeners.click || []) handler({target: this, preventDefault() {}}); }
    get textContent() { return this.children.map((child) => child.textContent).join(''); }
    set textContent(value) { this.children = [new TextNode(value)]; }
    querySelector() { return new El('button'); }
    querySelectorAll() { return []; }
    getBoundingClientRect() { return {width: 0, height: 0, left: 0, right: 0, top: 0, bottom: 0}; }
    get valueAsNumber() { return String(this.value).trim() ? Number(this.value) : NaN; }
    select() {}
    focus() {}
    scrollIntoView() {}
  }

  const tab = {
    server,
    clipboard: [],
    clipboardBlocked: false,
    calls: server.calls,
    dispatch: (type, event) => { for (const handler of windowListeners[type] || []) handler(event); },
    listeners: (type) => (windowListeners[type] || []).length,
  };
  const getItem = (key) => (shared.storage.has(key) ? shared.storage.get(key) : null);
  const session = new Map();
  const context = vm.createContext({
    console, URL, setTimeout, clearTimeout,
    navigator: {clipboard: {writeText: async (text) => {
      if (tab.clipboardBlocked) throw new Error('NotAllowedError');
      tab.clipboard.push(String(text));
    }}},
    document: {
      documentElement: new El('html'),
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
      matchMedia: (query) => ({matches: query.includes('dark') && shared.systemDark, addEventListener() {}}),
    },
    location: {hash: '', protocol},
    sessionStorage: {getItem: key => session.get(key) ?? null, setItem: (key, value) => session.set(key, value),
      removeItem: key => session.delete(key)},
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
      server.calls.push({route, body, headers: init?.headers || {}});
      if (server.offline) throw new TypeError('Failed to fetch');
      const reply = await server.routes[route](body);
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
  const itemHeader = elements(el('drill'), (node) => node.tagName === 'h4')[0];
  assert.equal(itemHeader.textContent, 'Applied case远迁移');
  await run("commitItem('first answer')");
  run("selectFamily('fam_b')");
  await run("commitItem('second answer')");
  await run("commitItem('third answer')");
  out.stored_mid_battery = stored(shared);
  await run("commitItem('fourth answer')");
  assert.match(el('drill').textContent, /Applied case · cued practice/);
  assert.match(el('drill').textContent, /Applied case · no prior exposure recorded/);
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

/* The explicit Light or Dark choice: saved, stamped on <html>, shared across tabs, and
   kept apart from the exposure record. */
async function themeToggle(out) {
  const shared = createShared();
  const tab = createTab(shared);
  tab.load();
  await tick();
  const root = (t) => t.context.document.documentElement.getAttribute('data-theme');
  const label = (t) => t.el('toggle-theme').textContent;
  const result = {at_start: {attr: root(tab), label: label(tab), saved: shared.storage.get(THEME_KEY) ?? null}};
  tab.el('toggle-theme').click();
  result.after_first_click = {attr: root(tab), label: label(tab), saved: shared.storage.get(THEME_KEY)};
  // A second tab opens with the saved choice. A later change reaches it by storage event.
  const second = createTab(shared);
  second.load();
  await tick();
  result.second_tab_at_start = root(second);
  tab.el('toggle-theme').click();
  result.after_second_click = {attr: root(tab), label: label(tab), saved: shared.storage.get(THEME_KEY)};
  result.second_tab_before_event = root(second);
  deliverStorageEvents(shared);
  result.second_tab_after_event = {attr: root(second), label: label(second)};
  result.exposure_keys = [...shared.storage.keys()].filter((k) => k !== THEME_KEY);
  result.exposure_history = plain(tab.run('exposureHistory()'));
  result.bilingual_after_theme = tab.el('toggle-bilingual').checked;

  // No saved choice on a dark operating system: nothing is stamped, and the label follows it.
  const dark = createShared();
  dark.systemDark = true;
  const system = createTab(dark);
  system.load();
  await tick();
  result.system_dark = {attr: root(system), label: label(system), saved: dark.storage.get(THEME_KEY) ?? null};
  // An explicit Light choice then overrides the dark operating-system setting.
  system.el('toggle-theme').click();
  result.light_over_system_dark = {attr: root(system), label: label(system)};
  out.theme = result;
}

/* The six-family explorer, the dumbbell preview, the live EVSI chart, and the coach, on
   the graph and overlay the real API serves when they are supplied. */
async function flagship(out) {
  const shared = createShared();
  const tab = createTab(shared);
  const {run, el, server, calls} = tab;
  if (LIVE) {
    server.routes['/api/graph'] = () => ({data: LIVE.graph});
    server.routes['/api/overlays/intl'] = () => ({data: LIVE.overlay});
  }
  tab.load();
  await tick();
  const result = {};
  const shown = () => plain(run('shownFamilies().map((family) => family.edge_id)'));
  const texts = (id) => elements(el(id), (node) => node.tagName === 'button').map((b) => b.textContent);
  const quiet = () => ({calls: calls.length, writes: shared.writes.length,
    history: plain(run('exposureHistory()')), gap: run('state.gap'), stage: run('state.drill.stage')});

  // 1. Explorer. Filtering and hovering are not exposure: nothing is requested or stored.
  const before = quiet();
  result.all_families = shown();
  result.role_pills = texts('role-filters');
  result.quick_pills = texts('quick-filters');
  result.by_role = {};
  for (const role of plain(run('[...new Set(state.families.flatMap((f) => f.role_relevance.map((r) => r.role_family)))]'))) {
    run(`setRole(${JSON.stringify(role)})`);
    result.by_role[role] = shown();
  }
  run('setRole(null)');
  result.by_quick = {};
  for (const label of plain(run('QUICK_FILTERS'))) {
    run(`quickFilter(${JSON.stringify(label)})`);
    result.by_quick[label] = shown();
    result.quick_status = el('search-status').textContent;
  }
  run('resetSearch()');
  result.after_reset = shown();
  const first = result.all_families[0];
  run('setHover(state.nodes[0].families)');
  result.hover_classes = plain(run('state.nodes.filter((n) => n.kind !== "role").map((n) => n.el.className)'));
  run('setHover(null)');
  result.node_text = plain(run('state.nodes.map((n) => [n.kind, n.el.textContent])'));
  result.filter_status = el('filter-status').textContent;
  result.missing_zh = plain(run(`state.families.flatMap((f) => [f.course_concept.id, f.industry_skill.id,
    ...f.role_relevance.map((r) => r.role_family)]).filter((key) => !ZH[key])`));
  result.explorer_was_quiet = JSON.stringify(quiet()) === JSON.stringify(before);

  // 2. Methodology preview: constants only, before any battery.
  const idle = quiet();
  result.preview_before = el('gap-preview').textContent;
  el('gap-preview-run').click();
  result.preview_text = el('gap-preview').textContent;
  result.preview_button = el('gap-preview-run').textContent;
  result.preview_box_open = el('gap-preview-box').open === true;
  result.gap_panel_during_preview = el('gap').textContent;
  result.preview_was_quiet = JSON.stringify(quiet()) === JSON.stringify(idle);
  el('gap-preview-run').click();
  result.preview_after_hide = el('gap-preview').textContent;
  result.synthetic_preview = plain(run('SYNTHETIC_PREVIEW'));

  // 3. Live EVSI chart. Each case keeps the request the server would get and the local estimate.
  const evsi = [];
  const snapshot = (name) => evsi.push({name, verdict: el('evsi-verdict').textContent,
    chart: el('evsi-live').textContent,
    ...plain(run('({request: evsiRequest(), estimate: estimateEvsi(evsiRequest())})'))});
  snapshot('defaults');
  run('setBelief(0, 0.6)');
  result.belief_after_slider = {shares: plain(run('state.belief')),
    outputs: plain(run('STATES.map((st) => document.getElementById(`belief-out-${st}`).textContent)'))};
  snapshot('concept_prior_0.6');
  run('setBelief(2, 1)');
  result.belief_after_extreme = plain(run('state.belief'));
  run('setBelief(2, 0.2)');
  result.belief_after_recovery = plain(run('state.belief'));
  snapshot('recovered_from_extreme');
  for (const probe of ['classroom_concept_probe', 'assumption_delta_probe']) el(`cost-${probe}`).value = '0.5';
  run('evsiChanged()');
  snapshot('costly_probes');
  for (const probe of ['classroom_concept_probe', 'assumption_delta_probe']) el(`cost-${probe}`).value = '0';
  el('pass-assumption_delta_probe-transfer_gap').value = '0';
  run('evsiChanged()');
  snapshot('free_probes');
  el('evsi-family').value = first;
  el('cost-classroom_concept_probe').value = '0.3';
  el('cost-assumption_delta_probe').value = '0.3';
  run('setBelief(2, 0.9)');
  snapshot('external_gap_with_family');
  el('loss-targeted_concept_review-concept_gap').value = 'abc';
  run('evsiChanged()');
  result.evsi_invalid_input = el('evsi-live').textContent;
  result.evsi = evsi;
  result.evsi_calls = calls.filter((c) => c.route === '/api/evsi/select').length;

  // 4. Detail cards. Opening them is exposure, exactly as before.
  run(`selectFamily(${JSON.stringify(first)})`);
  result.detail_text = el('family-detail').textContent;
  result.cards_recorded = plain(run('exposureHistory()')).assumption_delta_cards;
  buttons(el('family-detail'), 'Practice this family (cued)')[0].click();
  result.test_yourself = {scope: run('state.scope.familyId'), hash: tab.context.location.hash,
    notice_visible: !el('exposure-notice').hidden};

  // 5. Coach: notes stay in the tab, and the template is copied on one click.
  await run('refreshCoach()');
  result.coach_text = el('coach-result').textContent;
  el('coach-notes').value = 'private rehearsal draft';
  el('coach-notes').listeners.input[0]({target: el('coach-notes')});
  await run('refreshCoach()');
  result.coach_notes_kept = el('coach-notes').value;
  const coachCalls = calls.filter((c) => c.route === '/api/comm/coach');
  result.coach_request_fields = Object.keys(coachCalls[coachCalls.length - 1].body).sort();
  result.notes_sent = JSON.stringify(calls).includes('private rehearsal draft');
  const copy = () => buttons(el('coach-result'), 'Copy Template')[0];
  copy().click();
  await tick();
  result.coach_copied = tab.clipboard[tab.clipboard.length - 1];
  result.coach_template = el('coach-template').textContent;
  tab.clipboardBlocked = true;
  copy().click();
  await tick();
  tab.clipboardBlocked = false;
  result.coach_copy_fallback = {notes: run('state.coach.notes'), status: el('coach-result').textContent};
  const boxes = elements(el('coach-result'), (node) => node.tagName === 'input' && node.attrs.type === 'checkbox');
  result.self_check_items = boxes.length;
  const marker = quiet();
  boxes[0].checked = true;
  boxes[0].listeners.change[0]({target: boxes[0]});
  result.self_check_progress = elements(el('coach-result'),
    (node) => node.className === 'check-progress')[0].textContent;
  result.self_check_was_quiet = JSON.stringify(quiet()) === JSON.stringify(marker);

  // 6. The notice travels with the template through both copy paths.
  await run('setOverlay(true, true)');
  await tick();
  result.overlay_text = el('overlay-body').textContent;
  result.overlay_notices = elements(el('overlay-body'),
    (node) => node.className === 'notice legal').map((node) => node.textContent);
  result.overlay_cards = elements(el('overlay-body'), (node) => node.className === 'mini-card')
    .filter((card) => buttons(card, 'Copy Template').length)
    .map((card) => ({text: card.textContent,
      sides: elements(card, (node) => node.className.startsWith('ba-side')).map((node) => node.className),
      notice: elements(card, (node) => node.className === 'notice legal').map((node) => node.textContent)}));
  buttons(el('overlay-body'), 'Copy Template')[0].click();
  await tick();
  result.overlay_copied = tab.clipboard[tab.clipboard.length - 1];
  result.overlay_copy_status = elements(el('overlay-body'),
    (node) => node.className === 'copy-status')[0].textContent;
  tab.clipboardBlocked = true;
  buttons(el('overlay-body'), 'Copy Template')[0].click();
  await tick();
  result.overlay_manual = elements(el('overlay-body'), (node) => node.tagName === 'textarea')[0].value;

  const coachWithNotice = el('coach-template').textContent + '\n\n[Non-legal-advice notice — verify with your DSO/ISSS]\n' + OVERLAY.legal_notice;
  copy().click();
  await tick();
  assert.ok(el('coach-notes').value.endsWith(coachWithNotice));
  tab.clipboardBlocked = false;
  copy().click();
  await tick();
  assert.equal(tab.clipboard.at(-1), coachWithNotice);
  out.flagship = result;
}

async function checkRequestRevisions() {
  const tab = createTab(createShared());
  const {run, el, server} = tab;
  tab.load();
  await tick();
  const deferRoute = (path) => {
    const pending = [];
    server.routes[path] = (body) => new Promise((resolve) => pending.push({body, resolve}));
    return pending;
  };
  const change = (id, value) => {
    const input = el(id);
    input.value = value;
    input.listeners.input[0]({target: input});
  };
  const evsi = deferRoute('/api/evsi/select');
  for (const field of ['loss-targeted_concept_review-concept_gap', 'pass-assumption_delta_probe-transfer_gap',
    'loss-external_prerequisite_resource-concept_gap', 'cost-classroom_concept_probe']) {
    for (const invalid of ['', ' ', 'Infinity']) {
      change(field, invalid);
      assert.equal(el('evsi-submit').disabled, true);
      assert.match(el('evsi-live').textContent, /Enter numbers in every field/);
      assert.doesNotMatch(el('evsi-live').textContent, /Net value of each probe/);
      await run('runEvsi()');
      assert.equal(evsi.length, 0);
    }
    change(field, '0');
    assert.equal(el('evsi-submit').disabled, false);
  }

  const evsiReply = (rationale) => ({data: {decision_type: 'terminal_action', decision: 'targeted_concept_review',
    trace: {rationale}, information_probes: [], terminal_actions: [], resources: []}});
  const first = run('runEvsi()');
  change('belief-concept_gap', '70');
  evsi[0].resolve(evsiReply('obsolete prior'));
  await first;
  assert.equal(el('evsi-result').textContent, '');

  const second = run('runEvsi()');
  change('cost-classroom_concept_probe', '0.2');
  evsi[1].resolve(evsiReply('obsolete cost'));
  await second;
  assert.equal(el('evsi-result').textContent, '');

  const slow = run('runEvsi()');
  const fast = run('runEvsi()');
  evsi[3].resolve(evsiReply('latest answer'));
  await fast;
  evsi[2].resolve(evsiReply('late answer'));
  await slow;
  assert.match(el('evsi-result').textContent, /latest answer/);
  assert.doesNotMatch(el('evsi-result').textContent, /late answer/);

  const coach = deferRoute('/api/comm/coach');
  const oldTemplate = run('refreshCoach()');
  buttons(el('coach'), 't')[0].click(); // Select the scripted stakeholder template.
  run("setOverlay(true, false)");
  const reply = (opening) => ({data: {task: 'task', opening, closing: 'closing', assessment_scope: 'scope'}});
  assert.deepEqual(coach.map(({body}) => [body.template, body.overlay_enabled]), [
    ['technical_interview', false], ['stakeholder', false], ['stakeholder', true],
  ]);
  coach[2].resolve(reply('current opening'));
  await tick();
  coach[1].resolve(reply('obsolete overlay opening'));
  coach[0].resolve(reply('obsolete interview opening'));
  await oldTemplate;
  await tick();
  assert.match(el('coach-result').textContent, /current opening/);
  assert.match(el('coach-result').textContent, /Refunds are counted twice/);
  assert.doesNotMatch(el('coach-result').textContent, /obsolete/);
}

async function checkCoachAgents() {
  const shared = createShared();
  const tab = createTab(shared);
  const {el, run, server} = tab;
  tab.load();
  await tick();
  assert.equal(el('agent-status').textContent, 'Offline Coach Agent');
  for (const stored of [null, 'DeepSeek', [], {provider: 'constructor'}, {provider: 'Custom', url: 4},
    {provider: 'Gemini', url: 'https://example.test', model: 'test', key: []}]) {
    const restored = run('readProviderSettings(' + JSON.stringify(JSON.stringify(stored)) + ')');
    assert.equal(restored.provider, 'Server default');
  }
  run("fillProvider({provider: 'OpenAI'})");
  el('agent-key').value = 'mock-tab-only';
  run('saveProvider()');
  assert.match(el('agent-status').textContent, /Live LLM Agent/);
  assert.ok(run("sessionStorage.getItem('course2skill.llm.session.v1')").includes('mock-tab-only'));
  assert.ok(!JSON.stringify([...shared.storage]).includes('mock-tab-only'));
  assert.equal(createTab(shared).run("sessionStorage.getItem('course2skill.llm.session.v1')"), null);
  server.routes['/api/agent/test-connection'] = () => ({data: {model: 'mock', ok: true}});
  await run('testProvider()');
  assert.match(el('agent-test-result').textContent, /Connected to mock/);

  const pending = [];
  server.routes['/api/agent/roleplay'] = body => new Promise(resolve => pending.push({body, resolve}));
  el('role-scenario').value = 'logging_schema_migration';
  el('role-persona').value = 'staff_ds';
  el('role-message').value = 'An initial response.';
  const obsolete = run('sendInterview()');
  run('resetInterview()');
  el('role-message').value = 'What about OPT?';
  const current = run('sendInterview()');
  const reply = message => ({data: {stakeholder_reply: message, coaching_feedback: {
    strengths: ['Clear ask'], sharper_phrasing: 'I will confirm the date.', clarity_checks: ['Who owns it?'],
    assessment_scope: 'Accent & native-ness are NEVER graded.'}, legal_notice: OVERLAY.legal_notice}});
  pending[1].resolve(reply('current turn'));
  await current;
  pending[0].resolve(reply('obsolete turn'));
  await obsolete;
  assert.doesNotMatch(el('role-turns').textContent, /obsolete/);
  assert.match(el('role-turns').textContent, /current turn/);
  assert.match(el('role-turns').textContent, /Accent & native-ness/);
  buttons(el('role-turns'), 'Copy Template')[0].click();
  await tick();
  assert.ok(tab.clipboard.at(-1).endsWith(OVERLAY.legal_notice));
  el('role-message').value = 'Next turn';
  const next = run('sendInterview()');
  assert.deepEqual(plain(pending[2].body.history.map(t => t.content)), ['What about OPT?', 'current turn']);
  pending[2].resolve(reply('next answer'));
  await next;
  assert.equal(server.calls.at(-1).headers['X-LLM-API-Key'], 'mock-tab-only');
  const delayed = [];
  server.routes['/api/agent/debrief'] = body => new Promise(resolve => delayed.push({body, resolve}));
  run("selectFamily('fam_a')");
  el('debrief-input').value = 'A fresh practice diagnosis.';
  buttons(el('debrief-panel'), 'Debrief in cued practice')[0].click();
  assert.equal(delayed[0].body.cued_practice, true);
  assert.ok(stored(shared).cards.includes('fam_a'));
  await run('startBattery()');
  delayed[0].resolve({data: {reply: 'obsolete diagnosis'}});
  await tick();
  assert.match(el('debrief-panel').textContent, /Finish submitting/);
  assert.doesNotMatch(el('debrief-panel').textContent, /obsolete diagnosis/);
  assert.equal(buttons(el('debrief-panel'), 'Debrief').length, 0);
  for (let i = 0; i < 4; i++) await run("commitItem('local answer')");
  server.routes['/api/drill/evaluate'] = () => ({data: {
    dimensions: Object.fromEntries(['concept_selection','assumption_diagnosis','method_adaptation','verification']
      .map(d => [d, {score: 0, anchor: d, follow_up: 'What next?'}])), near_key_points: []}});
  await run('scoreCase(state.drill.cases[0])');
  el('debrief-input').value = 'After scoring.';
  buttons(el('debrief-panel'), 'Debrief diagnosis')[0].click();
  assert.equal(delayed[1].body.scored_case_handle, handle(1, 0));
  assert.equal(delayed[1].body.cued_practice, false);
  delayed[1].resolve({data: {reply: 'Grounded diagnosis', socratic_follow_up: 'Which check?',
    dimension_feedback: Object.fromEntries(['concept_selection','assumption_diagnosis','method_adaptation','verification']
      .map(d => [d, {strong_points: [], to_develop: [d], anchor: d}])),
    next_step: {decision_type: 'probe', decision: 'classroom_concept_probe', basis: 'Illustrative'},
    tool_trace: [{tool: 'score_4dim_rubric', source: 'coach', result: {basis: 'Practice'}}]}});
  await tick();
  assert.match(el('debrief-panel').textContent, /Which check/);
  assert.match(el('debrief-panel').textContent, /Tool Trace/);
  assert.ok(server.calls.filter(c => !c.route.startsWith('/api/agent/')).every(c => !c.headers['X-LLM-API-Key']));
}

function checkInterfaceLocale() {
  const attributes = {placeholder: 'Write your answer.'};
  const text = {nodeType: 3, data: 'Explore the transfer graph'};
  const root = {
    nodeType: 1, tagName: 'LABEL', childNodes: [text], dataset: {},
    matches: () => false, closest: () => null,
    hasAttribute: key => Object.hasOwn(attributes, key),
    getAttribute: key => attributes[key], setAttribute: (key, value) => { attributes[key] = value; },
  };
  text.parentElement = root;
  const context = vm.createContext({document: {documentElement: root}, ZH: {},
    MutationObserver: class { disconnect() {} observe() {} }});
  const locale = require('path').join(__dirname, '../web/locale-zh.js');
  vm.runInContext(fs.readFileSync(locale, 'utf8'), context);
  vm.runInContext("applyInterfaceLocale('zh-CN')", context);
  assert.equal(text.data, '探索迁移图谱');
  assert.equal(attributes.placeholder, '写下你的答案。');
  vm.runInContext("applyInterfaceLocale('en-US')", context);
  assert.equal(text.data, 'Explore the transfer graph');
  assert.equal(attributes.placeholder, 'Write your answer.');
}

async function checkClassroomBridge() {
  const shared = createShared();
  const tab = createTab(shared);
  const {el, run, server} = tab;
  server.routes['/api/benchmarks/open-source'] = () => ({data: {tasks: [{
    id: 'fixture', name: 'External reference', mapped_family_ids: ['fam_a'], category: 'industry_transfer_benchmark',
    classroom_to_job_gap_tested: {en: 'Discussion', zh: '任务讨论'}, how_to_use_with_course2skill: {en: 'Check', zh: '检查'},
    license_note: 'Upstream terms', url: 'https://example.org', source_repo_or_paper: 'Source',
  }]}});
  const domestic = JSON.parse(fs.readFileSync(require('path').join(__dirname,
    '../community/overlays/cn_tech_quant_recruiting.json'), 'utf8'));
  server.routes['/api/overlays/cn_tech_quant_recruiting'] = () => ({data: domestic});
  tab.load();
  await tick();
  el('bridge-picker').value = 'fam_a';
  el('bridge-add').click();
  assert.match(el('bridge-selected').textContent, /fam_a_concept/);
  assert.deepEqual(plain(run('exposureHistory().assumption_delta_cards')), []);
  el('library').open = true;
  await run('renderLibrary()');
  assert.match(el('library-rows').textContent, /External reference/);
  assert.doesNotMatch(el('library-rows').textContent, /Discussion/);
  assert.deepEqual(plain(run('exposureHistory().assumption_delta_cards')), []);
  el('library-category').value = 'socratic_tutoring_dataset';
  await run('renderLibrary()');
  assert.match(el('library-rows').textContent, /No matching/);
  el('library-category').value = '';
  await run('renderLibrary()');
  const details = el('library-rows').children[0];
  details.open = true;
  details.listeners.toggle[0]();
  assert.match(details.textContent, /Discussion/);
  assert.deepEqual(plain(run('exposureHistory().assumption_delta_cards')), ['fam_a']);
  run("setUiLanguage('zh-CN')");
  assert.equal(el('toggle-bilingual').checked, false);
  await run('chooseDomestic(true, true)');
  assert.equal(el('role-scenario').value, 'cn_metric_discrepancy');
  assert.match(el('role-brief').textContent, /口径|DAU/);
  assert.match(el('cn-planning').textContent, /暑期实习/);
  await run('chooseDomestic(false)');
  assert.equal(el('cn-planning').hidden, true);
  assert.doesNotMatch(el('role-scenario').textContent, /数分/);
  run("startBattery()");
  await tick();
  await run("revealBridge('debrief-panel')");
  assert.equal(run("state.selected"), null);
}

async function main() {
  const out = {};
  if (await singleTab(out)) {
    await twoTabsWithoutEvents(out);
    await twoTabsWithEvents(out);
    await overlappingAndOverflow(out);
    await themeToggle(out);
    await flagship(out);
    await checkRequestRevisions();
    await checkCoachAgents();
    checkInterfaceLocale();
    await checkClassroomBridge();
    await checkArtifactWorkspace();
  }
  return out;
}

async function checkArtifactWorkspace() {
  const tab = createTab(createShared());
  const {el, run, server} = tab;
  const catalog = JSON.parse(fs.readFileSync(require('path').join(__dirname,
    '../community/transfer_graph/multi_major_skills.json'), 'utf8'));
  el('artifact-type').value = 'interview_prep';
  el('artifact-market').value = 'global';
  server.routes['/api/graph/multi-major'] = () => ({data: catalog});
  const markdown = '# 备考卡\n\n## 验证\n按采样率比较恢复曲线。\n';
  server.routes['/api/agent/artifact'] = body => {
    assert.equal(body.discipline, 'ece_eng');
    assert.equal(body.ui_language, 'zh-CN');
    return {data: {...body, markdown, agent_plan: ['识别', '追踪', '匹配', '生成'], mode: 'offline_contextual'}};
  };
  tab.load();
  await tick();
  buttons(el('major-strip'), 'ECE')[0].click();
  run("setUiLanguage('zh-CN')");
  assert.match(el('career-showcase-detail').textContent, /欠采样/);
  el('career-open').click();
  el('artifact-generate').click();
  await tick();
  assert.match(el('artifact-output').textContent, /恢复曲线/);
  assert.equal(el('artifact-plan').children.length, 4);
  assert.equal(el('artifact-download').disabled, false);
  el('artifact-copy').click();
  await tick();
  assert.equal(tab.clipboard.at(-1), markdown);
  let downloaded;
  let contents;
  tab.context.Blob = Blob;
  tab.context.URL = {createObjectURL: blob => { contents = blob; return 'blob:fixture'; }, revokeObjectURL() {}};
  const create = tab.context.document.createElement;
  tab.context.document.createElement = tag => {
    const node = create(tag);
    if (tag === 'a') {
      node.click = () => { downloaded = node.getAttribute('download'); };
      node.remove = () => {};
    }
    return node;
  };
  el('artifact-download').click();
  assert.equal(downloaded, 'ece_control_to_sensor_drift-interview_prep.md');
  assert.equal(await contents.text(), markdown);
  server.routes['/api/agent/artifact'] = () => ({status: 409, data: {detail: 'locked'}});
  el('artifact-generate').click();
  await tick();
  assert.match(el('artifact-status').textContent, /诊断评分/);
  assert.equal(el('artifact-copy').disabled, true);

  const slides = ['问题', '机制', '证据', '陈述'].map((label, i) => ({index: i + 1, stage_label: label,
    title: label, core_message: '核对传感器记录', bullets: ['比较基线'], speaker_notes: '<em>记录</em>',
    cognitive_load: 'low', formula_or_invariant: i === 1 ? '$e=r-y$' : null, sources: []}));
  const deck = {revision: 1, title: '控制系统', slides, revision_log: []};
  server.routes['/api/agent/slides/generate'] = body => {
    assert.equal(body.family_id, 'ece_control_to_sensor_drift');
    assert.equal(body.ui_language, 'zh-CN');
    return {data: {deck, marp_markdown: 'marp 1', beamer_latex: 'tex 1'}};
  };
  server.routes['/api/agent/slides/refine'] = body => {
    assert.equal(body.slide_index, 2);
    assert.equal(body.instruction, '精简');
    return {data: {deck: {...deck, revision: 2, revision_log: [{slides: [2], mode: 'offline'}]},
      marp_markdown: 'marp 2', beamer_latex: 'tex 2'}};
  };
  el('artifact-view-slides').click();
  await tick();
  assert.equal(el('artifact-document').hidden, true);
  assert.equal(el('slide-tabs').children.length, 4);
  el('slide-tabs').children[2].click();
  assert.match(el('slide-stage').textContent, /证据/);
  el('slide-prev').click();
  assert.match(el('slide-stage').textContent, /\$e=r-y\$/);
  assert.equal(el('slide-notes-text').textContent, '<em>记录</em>');
  assert.equal(el('slide-notes-text').children[0].nodeType, 3);
  el('slide-instruction').value = '精简';
  el('slide-editor').listeners.submit[0]({preventDefault() {}});
  await tick();
  assert.match(el('slide-stage').textContent, /v2/);
  el('slide-copy').click();
  await tick();
  assert.equal(tab.clipboard.at(-1), 'marp 2');
  for (const [id, ext, expected] of [['slide-marp', 'md', 'marp 2'], ['slide-beamer', 'tex', 'tex 2']]) {
    el(id).click();
    assert.equal(downloaded, 'ece_control_to_sensor_drift.' + ext);
    assert.equal(await contents.text(), expected);
  }
  el('artifact-view-doc').click();
  el('artifact-view-slides').click();
  await tick();
  assert.match(el('slide-stage').textContent, /v2/);
  server.routes['/api/agent/slides/generate'] = () => ({status: 409, data: {detail: 'locked'}});
  el('artifact-view-slides').click();
  await tick();
  assert.equal(el('slide-workspace').hidden, true);
  assert.equal(el('slide-retry').hidden, false);
  assert.match(el('slide-status').textContent, /diagnostic/);
}

if (require.main === module) {
  main().then((out) => { process.stdout.write(JSON.stringify(out)); })
    .catch((error) => { process.stderr.write(String(error && error.stack || error)); process.exit(1); });
} else {
  module.exports = {createShared, createTab, elements, buttons, tick};
}
