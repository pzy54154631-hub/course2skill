'use strict';

/* Course2Skill web client. Written responses never leave this tab. The API receives
   battery commitments, the IDs of cards and items already viewed, and rater marks. */

const RUBRIC = ['concept_selection', 'assumption_diagnosis', 'method_adaptation', 'verification'];
const STATES = ['concept_gap', 'transfer_gap', 'external_gap'];
const DELTA_FIELDS = [
  ['textbook_assumption', 'Textbook assumption', ''],
  ['production_violation', 'Production violation', 'violation'],
  ['detection_method', 'Detection method', ''],
  ['consequence', 'Consequence', ''],
  ['justified_response', 'Justified response', 'response'],
];
const LABELS = {
  concept_selection: 'Concept selection',
  assumption_diagnosis: 'Assumption diagnosis',
  method_adaptation: 'Method adaptation',
  verification: 'Verification',
  concept_gap: 'Concept gap',
  transfer_gap: 'Transfer gap',
  external_gap: 'External skill gap',
  classroom_concept_probe: 'Classroom concept probe (Near)',
  assumption_delta_probe: 'Assumption-delta probe (Far)',
  targeted_concept_review: 'Targeted concept review',
  targeted_assumption_delta_drill: 'Targeted assumption-delta drill',
  external_prerequisite_resource: 'External prerequisite resource',
};
const STATE_HELP = {
  concept_gap: 'The course concept itself is shaky.',
  transfer_gap: 'The concept is solid in class but missed in messy applied settings.',
  external_gap: 'A tool or skill outside the coursework is missing.',
};
const STATUS = {
  proposed: 'Proposed mapping',
  expert_reviewed: 'Expert reviewed',
  empirically_tested: 'Empirically tested',
};
const DRILL_TITLES = {
  cpt_stem_opt_recruiter_qa: 'Recruiter Q&A: work authorization (CPT and STEM OPT)',
  modest_to_star_ownership: 'STAR framing: from team credit to individual impact',
  cold_outreach_coffee_chat: 'Cold outreach and coffee chats',
};
const ZH = {
  course_concept: '课程概念',
  industry_skill: '行业技能',
  role_relevance: '岗位相关性',
  assumption_delta: '假设差异',
  textbook_assumption: '教材假设',
  production_violation: '生产环境中的违背',
  detection_method: '检测方法',
  consequence: '后果',
  justified_response: '合理应对',
  external_skill_gaps: '课程外技能缺口',
  observed_battery_gap: '观测到的测验差距',
  near: '近迁移',
  far: '远迁移',
  concept_selection: '概念选择',
  assumption_diagnosis: '假设诊断',
  method_adaptation: '方法调整',
  verification: '验证',
  information_probe: '信息探测',
  terminal_action: '终端行动',
  concept_gap: '概念缺口',
  transfer_gap: '迁移缺口',
  external_gap: '课程外缺口',
  technical_interview: '技术面试追问',
  stakeholder: '结论先行的非技术沟通',
  workplace: '站会与代码评审',
  evidence: '依据',
};
const EVSI_DEFAULTS = {
  losses: {
    targeted_concept_review: {concept_gap: 0, transfer_gap: 1, external_gap: 1},
    targeted_assumption_delta_drill: {concept_gap: 1, transfer_gap: 0, external_gap: 1},
    external_prerequisite_resource: {concept_gap: 1, transfer_gap: 1, external_gap: 0},
  },
  probes: {
    classroom_concept_probe: {pass: {concept_gap: 0.25, transfer_gap: 0.85, external_gap: 0.8}, cost: 0.05},
    assumption_delta_probe: {pass: {concept_gap: 0.1, transfer_gap: 0.2, external_gap: 0.6}, cost: 0.1},
  },
};
const HANDOFF_EXAMPLE = {
  schema_version: '1.0.0',
  created_at: '2026-09-01T15:00:00Z',
  concept_ids: ['hypothesis_testing_power', 'svd_conditioning_projection'],
  ui_language: 'en-US',
  bilingual_mode: 'en_only',
  target_roles: ['data_scientist'],
  international_overlay_enabled: false,
};
const HANDOFF_PRIVATE_EXAMPLE = {
  ...HANDOFF_EXAMPLE,
  homework: '<assignment text>',
  grades: {midterm: '<grade>'},
  bkt_mastery: {svd_conditioning_projection: '<mastery estimate>'},
};
const VIEWS = ['explore', 'diagnose', 'practice'];
const OFFLINE_MESSAGE = 'Start the server with uvicorn course2skill.api:app and open http://127.0.0.1:8000';
const TRANSFERFIT_PROFILE_MESSAGE = 'This looks like a TransferFit study profile; import it in SyllabusGuard instead.';
const EXPOSURE_KEY = 'course2skill.exposure.v2';
const EXPOSURE_TAB_PREFIX = 'course2skill.exposure.v3.tab.';
const EXPOSURE_KINDS = ['cards', 'near', 'guides'];
const EXPOSURE_LIMIT = 240; // The API takes at most 256 IDs per list.
const CASE_HANDLE = /^case_[0-9a-f]{12}$/;
const TAB_ID = (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function')
  ? crypto.randomUUID()
  : `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
const TAB_EXPOSURE_KEY = `${EXPOSURE_TAB_PREFIX}${TAB_ID}`;
const EXPOSURE_SOURCES = {
  assumption_delta_card: 'its assumption-delta cards',
  near_item: 'its textbook item',
  feedback_guide: 'its feedback guide',
  unidentified_near_item: 'a textbook item from an earlier battery that can no longer be matched to a case',
  unidentified_feedback_guide: 'a feedback guide from an earlier battery that can no longer be matched to a case',
};
const SVG_NS = 'http://www.w3.org/2000/svg';

const state = {
  families: [],
  byId: new Map(),
  caseCount: 0,
  visible: null,
  selected: null,
  links: [],
  roleNote: '',
  scope: null,
  drill: null,
  gap: null,
  overlay: false,
  uiLanguage: 'en-US',
  overlayData: null,
  templates: [],
  coach: {template: 'technical_interview', directness: 'direct', formality: 'conversational'},
};

/* ---------------------------------------------------------------- helpers */

const $ = (id) => document.getElementById(id);
const PROPERTIES = new Set(['value', 'checked', 'disabled', 'hidden', 'open']);

function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null) continue;
    if (key === 'class') el.className = value;
    else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (PROPERTIES.has(key)) el[key] = value;
    else if (value !== false) el.setAttribute(key, value === true ? '' : value);
  }
  fill(el, children);
  return el;
}

/* Nested arrays are flattened and empty slots skipped. Strings become text nodes. */
function fill(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    el.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
}

function mount(root, ...children) {
  root.replaceChildren();
  fill(root, children);
}

function term(key, label) {
  return h('span', {class: 'term'}, label || LABELS[key] || key,
    ZH[key] ? h('span', {class: 'zh', lang: 'zh-CN'}, ZH[key]) : null);
}

function humanize(id) {
  const text = String(id).replace(/_/g, ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const fmt2 = (value) => value.toFixed(2);
const fmt3 = (value) => value.toFixed(3);

function explain(detail) {
  if (!detail) return '';
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ');
  }
  return detail.message || '';
}

async function api(path, body) {
  const init = body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  };
  let response;
  try { response = await fetch(path, init); } catch (_) {
    // The request never reached a server: opened from disk, or the server is stopped.
    const error = new Error(OFFLINE_MESSAGE);
    error.offline = true;
    throw error;
  }
  let data = null;
  try { data = await response.json(); } catch (_) { /* Non-JSON error body. */ }
  if (!response.ok) {
    const detail = data && data.detail;
    const error = new Error(explain(detail) || `Request failed (${response.status})`);
    error.status = response.status;
    error.detail = detail;
    throw error;
  }
  return data;
}

function showBanner(message) {
  const banner = $('banner');
  mount(banner, h('strong', null, 'Something went wrong'), message);
  banner.hidden = false;
}

function showOffline() {
  $('banner').hidden = true;
  $('offline-banner').hidden = false;
}

async function guarded(task) {
  $('banner').hidden = true;
  try {
    await task();
    $('offline-banner').hidden = true;
  } catch (error) {
    if (error.offline) showOffline(); else showBanner(error.message);
  }
}

/* ---------------------------------------------------------------- exposure history */

/* What this browser has already shown: assumption-delta cards by skill family, Near items
   and feedback guides by case. Each tab writes ONLY its own per-tab key in localStorage
   (`course2skill.exposure.v3.tab.<tabId>`), so concurrent/overlapping writes from two tabs
   can never overwrite one another. Reading takes the union across all tab keys (plus any
   legacy v2 key). If an unmatched case handle is ever pruned past EXPOSURE_LIMIT, the tab
   persists a monotonic truncation flag so the server never classifies later Far commits as
   uncued. */
const exposure = {
  cards: new Set(),
  near: new Set(),
  guides: new Set(),
  near_truncated: false,
  guides_truncated: false,
};

function storageKeys() {
  const keys = [];
  try {
    if (typeof localStorage.length === 'number' && typeof localStorage.key === 'function') {
      for (let i = 0; i < localStorage.length; i += 1) {
        const k = localStorage.key(i);
        if (k) keys.push(k);
      }
      return keys;
    }
    return Object.keys(localStorage);
  } catch (_) {
    return keys;
  }
}

function parseExposureEntry(raw) {
  const entry = {cards: [], near: [], guides: [], near_truncated: false, guides_truncated: false};
  if (!raw) return entry;
  try {
    const saved = JSON.parse(raw) || {};
    for (const kind of EXPOSURE_KINDS) {
      if (Array.isArray(saved[kind])) {
        entry[kind] = saved[kind].filter((id) => typeof id === 'string' && id);
      }
    }
    entry.near_truncated = Boolean(saved.near_truncated);
    entry.guides_truncated = Boolean(saved.guides_truncated);
  } catch (_) { /* Ignore malformed entries. */ }
  return entry;
}

function readStoredExposure() {
  const sets = {cards: new Set(), near: new Set(), guides: new Set()};
  let nearTruncated = false;
  let guidesTruncated = false;
  try {
    const keys = storageKeys().filter((k) => k === EXPOSURE_KEY || k.startsWith(EXPOSURE_TAB_PREFIX));
    if (!keys.length && localStorage.getItem(EXPOSURE_KEY)) keys.push(EXPOSURE_KEY);
    for (const key of keys) {
      const entry = parseExposureEntry(localStorage.getItem(key));
      for (const kind of EXPOSURE_KINDS) for (const id of entry[kind]) sets[kind].add(id);
      if (entry.near_truncated) nearTruncated = true;
      if (entry.guides_truncated) guidesTruncated = true;
    }
  } catch (_) { /* Storage unavailable: history lasts for this tab only. */ }
  return {
    cards: [...sets.cards],
    near: [...sets.near],
    guides: [...sets.guides],
    near_truncated: nearTruncated,
    guides_truncated: guidesTruncated,
  };
}

/* Unmatched case handles come only from batteries left unfinished. Past the limit the
   oldest of them go first, IDs that name a family or pair are always kept, and pruning
   sets a sticky truncation flag so genuine exposure is never silently forgotten. */
function boundedExposure(ids) {
  let extra = ids.length - EXPOSURE_LIMIT;
  if (extra <= 0) return {ids, truncated: false};
  let dropped = false;
  const kept = ids.filter((id) => {
    if (CASE_HANDLE.test(id) && extra > 0) {
      extra -= 1;
      dropped = true;
      return false;
    }
    return true;
  });
  return {ids: kept, truncated: dropped};
}

/* Write ONLY this tab's own key, then return the merged union across all tabs. */
function mergeAndSaveExposure(additions = {}, retired = []) {
  for (const kind of EXPOSURE_KINDS) {
    for (const id of additions[kind] || []) if (id) exposure[kind].add(id);
    for (const id of retired) exposure[kind].delete(id);
  }
  const own = {};
  for (const kind of EXPOSURE_KINDS) {
    const bounded = boundedExposure([...exposure[kind]]);
    own[kind] = bounded.ids;
    if (bounded.truncated && kind === 'near') exposure.near_truncated = true;
    if (bounded.truncated && kind === 'guides') exposure.guides_truncated = true;
    const kept = new Set(bounded.ids);
    for (const id of [...exposure[kind]]) if (!kept.has(id)) exposure[kind].delete(id);
  }
  own.near_truncated = exposure.near_truncated;
  own.guides_truncated = exposure.guides_truncated;
  const hasOwn = own.cards.length || own.near.length || own.guides.length
    || own.near_truncated || own.guides_truncated;
  if (hasOwn) {
    const serialized = JSON.stringify(own);
    try {
      if (localStorage.getItem(TAB_EXPOSURE_KEY) !== serialized) {
        localStorage.setItem(TAB_EXPOSURE_KEY, serialized);
      }
    } catch (_) { /* Storage unavailable. */ }
  }
  const stored = readStoredExposure();
  const merged = {
    near_truncated: stored.near_truncated || exposure.near_truncated,
    guides_truncated: stored.guides_truncated || exposure.guides_truncated,
  };
  for (const kind of EXPOSURE_KINDS) {
    const ids = new Set([...stored[kind], ...exposure[kind]]);
    for (const id of retired) ids.delete(id);
    const bounded = boundedExposure([...ids]);
    merged[kind] = bounded.ids;
    if (bounded.truncated && kind === 'near') merged.near_truncated = true;
    if (bounded.truncated && kind === 'guides') merged.guides_truncated = true;
  }
  return merged;
}

function recordExposure(kind, id) {
  if (id) mergeAndSaveExposure({[kind]: [id]});
}

function exposureHistory() {
  const seen = mergeAndSaveExposure();
  const payload = {
    assumption_delta_cards: seen.cards.filter((id) => state.byId.has(id)),
    near_items: seen.near,
    feedback_guides: seen.guides,
  };
  if (seen.near_truncated) payload.near_history_truncated = true;
  if (seen.guides_truncated) payload.feedback_history_truncated = true;
  return payload;
}

function hasExposure() {
  const history = exposureHistory();
  return history.assumption_delta_cards.length > 0
    || history.near_items.length > 0
    || history.feedback_guides.length > 0
    || Boolean(history.near_history_truncated)
    || Boolean(history.feedback_history_truncated);
}

/* Another tab changed a tab exposure record. Fold it in at once and keep the notice on an
   idle battery panel truthful. */
function onStorageChange(event) {
  if (event.key !== null && event.key !== EXPOSURE_KEY && !event.key.startsWith(EXPOSURE_TAB_PREFIX)) return;
  const exposed = hasExposure();
  const notice = $('exposure-notice');
  if (notice && state.drill && state.drill.stage === 'idle') notice.hidden = !exposed;
}

/* ---------------------------------------------------------------- navigation */

function showView() {
  const requested = location.hash.slice(1);
  const name = VIEWS.includes(requested) ? requested : 'explore';
  for (const view of VIEWS) $(`view-${view}`).hidden = view !== name;
  for (const link of document.querySelectorAll('.steps a')) {
    if (link.dataset.view === name) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  window.scrollTo(0, 0);
  if (name === 'explore') requestAnimationFrame(drawLinks);
}

function go(name) {
  if (location.hash === `#${name}`) showView();
  else location.hash = name;
}

/* ---------------------------------------------------------------- 1. explore */

function renderGraph() {
  const columns = {concept: $('col-concept'), skill: $('col-skill'), role: $('col-role')};
  for (const column of Object.values(columns)) column.replaceChildren();
  state.links = [];
  const roles = new Map();
  const families = state.families.filter((f) => !state.visible || state.visible.has(f.edge_id));
  for (const family of families) {
    const concept = graphNode([family.edge_id], family.course_concept.topic,
      family.course_concept.canonical_courses.join(' · '));
    const skill = graphNode([family.edge_id], humanize(family.industry_skill.id),
      `${humanize(family.transfer_type)} transfer · ${STATUS[family.status] || family.status}`);
    columns.concept.append(concept);
    columns.skill.append(skill);
    state.links.push({from: concept, to: skill, family: family.edge_id});
    for (const role of family.role_relevance) {
      const key = [role.role_family, role.seniority, role.domain].join('|');
      if (!roles.has(key)) {
        roles.set(key, graphNode([], role.role_family, `${role.domain} · ${role.seniority}`));
        columns.role.append(roles.get(key));
      }
      const node = roles.get(key);
      node.dataset.families = `${node.dataset.families} ${family.edge_id}`.trim();
      state.links.push({from: skill, to: node, family: family.edge_id});
    }
  }
  if (state.selected && !families.some((f) => f.edge_id === state.selected)) state.selected = null;
  applySelection();
  renderDetail();
}

function graphNode(families, title, subtitle) {
  const node = h('button', {type: 'button', class: 'node', 'data-families': families.join(' ')},
    h('span', {class: 'node-title'}, title), h('span', {class: 'node-sub'}, subtitle));
  node.addEventListener('click', () => selectFamily(node.dataset.families.split(' ')[0]));
  return node;
}

function selectFamily(edgeId) {
  state.selected = edgeId;
  applySelection();
  renderDetail();
}

function applySelection() {
  for (const node of document.querySelectorAll('#graph .node')) {
    const active = Boolean(state.selected) && node.dataset.families.split(' ').includes(state.selected);
    node.classList.toggle('active', active);
    node.classList.toggle('dim', Boolean(state.selected) && !active);
    node.setAttribute('aria-pressed', String(active));
  }
  drawLinks();
}

function drawLinks() {
  const svg = $('graph-links');
  const box = $('graph').getBoundingClientRect();
  svg.replaceChildren();
  if (!box.width) return;
  for (const link of state.links) {
    const a = link.from.getBoundingClientRect();
    const b = link.to.getBoundingClientRect();
    if (b.left <= a.right) continue; // Columns are stacked on narrow screens.
    const x1 = a.right - box.left;
    const y1 = a.top + a.height / 2 - box.top;
    const x2 = b.left - box.left;
    const y2 = b.top + b.height / 2 - box.top;
    const mid = (x1 + x2) / 2;
    const path = document.createElementNS(SVG_NS, 'path');
    path.setAttribute('d', `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`);
    const active = state.selected === link.family;
    path.setAttribute('class', `link${active ? ' active' : state.selected ? ' dim' : ''}`);
    svg.append(path);
  }
}

function renderDetail() {
  const root = $('family-detail');
  const family = state.byId.get(state.selected);
  if (!family) {
    mount(root, h('div', {class: 'empty'},
      'Select a path to open its assumption-delta cards, external skill gaps, and evidence. ',
      'For an uncued reading of your transfer gap, run the diagnostic battery before opening the cards.'));
    return;
  }
  // The cards are on screen from here on, whenever that happens: before a battery,
  // in the middle of one, or between runs.
  recordExposure('cards', family.edge_id);
  const deltas = family.assumption_delta;
  const gaps = family.external_skill_gaps;
  mount(root,
    h('div', {class: 'card'},
      h('div', {class: 'card-head'},
        h('h3', null, `${family.course_concept.topic} → ${humanize(family.industry_skill.id)}`),
        h('div', {class: 'row'},
          h('span', {class: 'badge accent'}, term(family.transfer_type, `${humanize(family.transfer_type)} transfer`)),
          h('span', {class: 'badge', title: 'Review status of this mapping'}, STATUS[family.status] || family.status))),
      h('p', null, family.industry_skill.observable_task),
      h('div', {class: 'button-row'},
        h('button', {type: 'button', class: 'btn primary', onclick: () => diagnoseFamily(family)},
          'Diagnose this skill family'))),
    h('div', {class: 'stack-sm'},
      h('h4', null, term('assumption_delta', 'Assumption-delta cards')),
      h('div', {class: 'delta-grid'}, deltas.map((delta, i) =>
        h('article', {class: 'delta-card'},
          h('header', null, `Delta ${i + 1} of ${deltas.length}`),
          h('dl', null, DELTA_FIELDS.map(([key, label, tone]) => [
            h('dt', {class: tone}, term(key, label)), h('dd', null, delta[key])])))))),
    h('div', {class: 'split'},
      h('div', {class: 'card'},
        h('h4', null, term('external_skill_gaps', 'External skill gaps')),
        gaps.length
          ? [h('p', {class: 'muted'}, 'This skill also needs the following, which the mapped coursework does not teach.'),
            h('ul', {class: 'gap-list'}, gaps.map((gap) => h('li', null, gap)))]
          : h('p', {class: 'muted'}, 'No evidenced external prerequisite is recorded for this path.')),
      h('div', {class: 'card'},
        h('h4', null, term('role_relevance', 'Role relevance')),
        h('ul', {class: 'gap-list'}, family.role_relevance.map((role) =>
          h('li', null, `${role.role_family} · ${role.domain} · ${role.seniority}`))),
        h('p', {class: 'footnote'}, state.roleNote))),
    h('div', {class: 'card'},
      h('h4', null, term('evidence', 'Evidence')),
      h('ul', {class: 'gap-list'}, family.evidence.map((record) => h('li', null,
        record.source_uri.startsWith('https://')
          ? h('a', {href: record.source_uri, target: '_blank', rel: 'noopener noreferrer'}, record.note)
          : record.note)))));
}

async function searchCourses(event) {
  event.preventDefault();
  const label = $('course-label').value.trim();
  if (!label) return resetSearch();
  await guarded(async () => {
    const result = await api(`/api/graph/map-course?label=${encodeURIComponent(label)}`);
    state.visible = new Set(result.matches.map((match) => match.edge_id));
    $('search-status').textContent = result.matches.length
      ? `${result.matches.length} mapped path${result.matches.length === 1 ? '' : 's'} for “${label}”.`
      : `No mapped path for “${label}” yet. Coursework outside the graph is not assumed to transfer.`;
    renderGraph();
  });
}

function resetSearch() {
  state.visible = null;
  $('course-label').value = '';
  $('search-status').textContent = '';
  renderGraph();
}

function diagnoseFamily(family) {
  state.scope = {label: humanize(family.industry_skill.id), familyId: family.edge_id};
  resetDrill();
  go('diagnose');
}

/* ---------------------------------------------------------------- 2a. drill */

function resetDrill() {
  state.drill = {stage: 'idle', batteryId: null, total: 0, committed: 0, item: null, cases: [],
    responses: [], marks: {}, scale: '', pending: false};
  state.gap = null;
  renderDrill();
  renderGap();
}

/* The server owns the battery: it freezes the cases, weights, and order at the start,
   mints the case IDs for this battery alone, and hands out one prompt per recorded
   commitment. A family-scoped battery is requested by skill family. This client never
   holds a pair ID before the server releases the labels. */
async function startBattery() {
  const scoped = $('drill-scope') && $('drill-scope').value === 'family' && state.scope;
  await guarded(async () => {
    applyStep(await api('/api/battery/start',
      scoped ? {skill_families: [state.scope.familyId]} : {}));
  });
}

async function commitItem(text) {
  const drill = state.drill;
  if (drill.pending) return;
  const item = drill.item;
  drill.pending = true;
  drill.responses[item.position] = text;
  await guarded(async () => {
    // The shared record is read again now, so a card opened a moment ago counts for this
    // commitment whether it was opened here or in another tab.
    const step = await api('/api/battery/commit', {
      battery_id: drill.batteryId, position: item.position, exposure_history: exposureHistory()});
    if (state.drill === drill) applyStep(step); // Ignore the reply to a cancelled battery.
  });
  drill.pending = false;
}

function applyStep(step) {
  const drill = state.drill;
  drill.batteryId = step.battery_id;
  drill.stage = step.stage;
  drill.total = step.total_items;
  drill.committed = step.committed_items;
  drill.item = step.item || null;
  drill.cases = step.cases || [];
  drill.scale = step.rating_scale || '';
  // Whatever this step puts on screen is exposure for any later Far commitment. A Near
  // item is known only by this battery's case handle until the labels are released.
  if (drill.item && drill.item.context === 'N') recordExposure('near', drill.item.case_id);
  if (drill.cases.length) {
    // Battery complete: every Near item and guide was shown. File them under the public
    // pair IDs just released, which the server can match in any later battery, and
    // retire this battery's handles.
    const pairs = drill.cases.map((c) => c.pair_id);
    mergeAndSaveExposure({near: pairs, guides: pairs}, drill.cases.map((c) => c.case_id));
  }
  for (const c of drill.cases) {
    drill.marks[c.pair_id] = {observed: new Set(), ratings: {}, feedback: null, far: null, near: null};
  }
  renderDrill();
}

function orderTrack(drill) {
  const half = drill.total / 2;
  const done = drill.committed;
  const pills = [];
  for (let i = 0; i < drill.total; i += 1) {
    if (i === half) pills.push(h('span', {class: 'track-sep'}, 'then'));
    const far = i < half;
    const status = i < done ? 'done' : i === done ? 'current' : '';
    const locked = !far && done < half;
    pills.push(h('span', {class: `pill ${status}`},
      far ? `Applied case ${i + 1}` : `Textbook item ${i - half + 1}`, locked ? ' · locked' : ''));
  }
  return h('div', {class: 'order-track', role: 'img',
    'aria-label': `Item ${Math.min(done + 1, drill.total)} of ${drill.total}. Applied cases come before textbook items.`}, pills);
}

function renderDrill() {
  const root = $('drill');
  const drill = state.drill;
  if (drill.stage === 'idle') {
    const count = state.caseCount;
    mount(root,
      h('p', {class: 'card-lead'},
        'Applied cases come first, with no hint about which method they call for. The server releases one item per committed response, and textbook items, concept labels, and feedback stay locked until the applied cases are committed.'),
      h('div', {id: 'exposure-notice', class: 'notice', hidden: !hasExposure()},
        h('strong', null, 'Some of this battery may count as cued practice'),
        'This browser has already shown assumption-delta cards, textbook items, or feedback, in this tab or another one. An applied case committed after its matching material was seen is reported as cued, not uncued.'),
      h('div', {class: 'stack-sm'},
        h('label', {for: 'drill-scope'}, 'Battery'),
        h('select', {id: 'drill-scope'},
          h('option', {value: 'full'}, `Full battery: ${count} applied cases, then ${count} textbook items`),
          state.scope ? h('option', {value: 'family', selected: true},
            `Practice on one skill family: ${state.scope.label}`) : null)),
      h('div', {class: 'button-row'},
        h('button', {type: 'button', class: 'btn primary', onclick: startBattery}, 'Start battery')));
    return;
  }
  if (drill.stage === 'administer') {
    const item = drill.item;
    const far = item.context === 'F';
    const box = h('textarea', {id: 'drill-response', rows: 6,
      placeholder: far ? 'What is going wrong, why, what would you do, and how would you check it?'
        : 'Write your answer.'});
    mount(root,
      orderTrack(drill),
      h('h4', null, far ? term('far', 'Applied case · uncued') : term('near', 'Textbook item')),
      h('p', {class: 'prompt'}, item.prompt),
      h('label', {for: 'drill-response'}, 'Your response'),
      box,
      h('p', {class: 'footnote'}, 'Your writing stays in this browser tab. It is never uploaded.'),
      h('div', {class: 'button-row'},
        h('button', {type: 'button', class: 'btn primary', onclick: () => commitItem(box.value)},
          'Commit response'),
        h('button', {type: 'button', class: 'btn', onclick: resetDrill}, 'Cancel battery')));
    box.focus();
    return;
  }
  renderRating(root, drill);
}

function renderRating(root, drill) {
  const complete = drill.cases.every((c) => {
    const marks = drill.marks[c.pair_id];
    return marks.feedback && marks.far !== null && marks.near !== null;
  });
  mount(root,
    h('div', {class: 'notice'},
      h('strong', null, 'Battery complete. Now rate each response against its anchors.'),
      `You, a peer, or a mentor can rate. Each of the four dimensions is scored on its own. ${drill.scale}.`),
    drill.cases.map((c, i) => ratingCase(drill, c, i)),
    h('div', {class: 'button-row'},
      h('button', {type: 'button', class: 'btn primary', disabled: !complete, onclick: computeGap},
        'Compute observed battery gap'),
      h('button', {type: 'button', class: 'btn', onclick: resetDrill}, 'Start over')),
    complete ? null : h('p', {class: 'footnote'},
      'Score every rubric and mark both responses in each case to compute the gap.'));
}

function ratingCase(drill, c, index) {
  const marks = drill.marks[c.pair_id];
  const family = state.byId.get(c.skill_family);
  const half = drill.cases.length;
  const exposed = c.far_exposure.classification !== 'no_exposure_recorded';
  const head = [
    h('div', {class: 'card-head'},
      h('h3', null, `Case ${index + 1}: ${family ? humanize(family.industry_skill.id) : c.pair_id}`),
      h('span', {class: 'badge', title: exposed
        ? `Committed after you had seen ${c.far_exposure.sources.map((source) => EXPOSURE_SOURCES[source] || source).join(', ')}.`
        : 'No earlier view of the matching cards, textbook item, or feedback was recorded.'},
      exposed ? 'Applied case · cued practice' : 'Applied case · no prior exposure recorded')),
    h('details', null,
      h('summary', null, 'Your responses (kept in this tab)'),
      h('p', {class: 'local-echo'}, `Applied case: ${drill.responses[index] || '(left blank)'}`),
      h('p', {class: 'local-echo'}, `Textbook item: ${drill.responses[half + index] || '(left blank)'}`)),
  ];
  if (!marks.feedback) {
    return h('section', {class: 'case'}, head,
      RUBRIC.map((dimension) => h('div', {class: 'dimension'},
        h('strong', null, term(dimension)),
        h('span', {class: 'anchor'}, c.assessor_guide[dimension]),
        c.observation_checklist
          ? c.observation_checklist[dimension].map((label) => h('label', {class: 'check'},
            h('input', {type: 'checkbox', checked: marks.observed.has(label), onchange: (event) => {
              if (event.target.checked) marks.observed.add(label); else marks.observed.delete(label);
            }}), `Response ${humanize(label).toLowerCase()}`))
          : h('label', {class: 'row'}, 'Rating',
            h('select', {onchange: (event) => { marks.ratings[dimension] = Number(event.target.value); }},
              [0, 1, 2].map((score) => h('option', {value: score}, score)))))),
      h('div', {class: 'button-row'},
        h('button', {type: 'button', class: 'btn primary', onclick: () => scoreCase(c)}, 'Score rubric')));
  }
  const feedback = marks.feedback;
  const verdict = (key, legend) => h('fieldset', null, h('legend', null, legend),
    h('div', {class: 'segmented'}, [[true, 'Correct'], [false, 'Not yet']].map(([value, text]) =>
      h('label', null,
        h('input', {type: 'radio', name: `${key}-${c.pair_id}`, checked: marks[key] === value,
          onchange: () => { marks[key] = value; renderDrill(); }}),
        h('span', null, text)))));
  return h('section', {class: 'case'}, head,
    RUBRIC.map((dimension) => {
      const entry = feedback.dimensions[dimension];
      return h('div', {class: 'dimension'},
        h('div', {class: 'row'},
          h('strong', null, term(dimension)),
          h('span', {class: 'pips', 'aria-hidden': 'true'},
            [1, 2].map((step) => h('i', {class: entry.score >= step ? 'on' : ''}))),
          h('span', {class: 'muted'}, `${entry.score} of 2`)),
        h('span', {class: 'anchor'}, entry.anchor),
        h('span', null, 'Ask yourself: ', entry.follow_up));
    }),
    h('div', {class: 'stack-sm'},
      h('h4', null, 'Textbook key points'),
      h('ul', {class: 'gap-list'}, feedback.near_key_points.map((point) => h('li', null, point)))),
    h('div', {class: 'split'},
      verdict('far', 'Applied-case response, judged as a whole'),
      verdict('near', 'Textbook response, against the key points')));
}

async function scoreCase(c) {
  const drill = state.drill;
  const marks = drill.marks[c.pair_id];
  await guarded(async () => {
    const request = {battery_id: drill.batteryId, pair_id: c.pair_id};
    if (c.observation_checklist) request.observations = [...marks.observed];
    else request.ratings = Object.fromEntries(RUBRIC.map((d) => [d, marks.ratings[d] || 0]));
    marks.feedback = await api('/api/drill/evaluate', request);
    renderDrill();
  });
}

async function computeGap() {
  const drill = state.drill;
  await guarded(async () => {
    // Marks only. The server scores them against the pairs, order, and weights it froze.
    state.gap = await api('/api/transfer/gap', {
      battery_id: drill.batteryId,
      marks: Object.fromEntries(drill.cases.map((c) => [c.pair_id,
        {far_correct: drill.marks[c.pair_id].far, near_correct: drill.marks[c.pair_id].near}])),
    });
    renderGap();
    $('gap-card').scrollIntoView({block: 'start'});
  });
}

/* ---------------------------------------------------------------- 2b. gap plot */

function showTooltip(target, title, lines, pointer) {
  const tip = $('tooltip');
  mount(tip, h('b', null, title), lines.map((line) => h('div', null, line)));
  tip.hidden = false;
  const anchor = target.getBoundingClientRect();
  const x = pointer ? pointer.clientX + 14 : anchor.left + anchor.width / 2;
  const y = pointer ? pointer.clientY + 14 : anchor.bottom + 6;
  tip.style.left = `${Math.max(8, Math.min(x, window.innerWidth - tip.offsetWidth - 8))}px`;
  tip.style.top = `${Math.max(8, Math.min(y, window.innerHeight - tip.offsetHeight - 8))}px`;
}

function hideTooltip() { $('tooltip').hidden = true; }

function intervalChart({title, subtitle, min, max, ticks, rows, legend}) {
  const at = (value) => `${((value - min) / (max - min)) * 100}%`;
  const gridlines = () => ticks.map((tick) =>
    h('span', {class: `gridline${tick === 0 ? ' zero' : ''}`, style: `left:${at(tick)}`}));
  return h('figure', {class: 'chart', style: 'margin:0'},
    h('figcaption', null,
      h('div', {class: 'chart-title'}, title), h('div', {class: 'chart-sub'}, subtitle)),
    legend ? h('div', {class: 'legend'}, legend) : null,
    rows.map((row) => {
      const [low, high] = row.interval;
      const reading = [`Score ${fmt2(row.value)}`, `95% interval ${fmt2(low)} to ${fmt2(high)}`];
      const track = h('div', {class: 'track', tabindex: '0', role: 'img',
        'aria-label': `${row.name}: ${reading.join(', ')}`},
      gridlines(),
      h('span', {class: 'interval',
        style: `left:${at(low)};width:calc(${at(high)} - ${at(low)});background:${row.color}`}),
      h('span', {class: 'dot', style: `left:${at(row.value)};background:${row.color}`}));
      track.addEventListener('pointermove', (event) => showTooltip(track, row.name, reading, event));
      track.addEventListener('pointerleave', hideTooltip);
      track.addEventListener('focus', () => showTooltip(track, row.name, reading));
      track.addEventListener('blur', hideTooltip);
      return h('div', {class: 'chart-row'},
        h('span', {class: 'name'}, h('span', {class: 'swatch', style: `background:${row.color}`}), row.label),
        track,
        h('span', {class: 'value'}, h('b', null, fmt2(row.value)), ` [${fmt2(low)}, ${fmt2(high)}]`));
    }),
    h('div', {class: 'chart-axis', 'aria-hidden': 'true'},
      h('span'),
      h('div', {class: 'ticks'}, ticks.map((tick) => h('span', {class: 'tick', style: `left:${at(tick)}`}, tick))),
      h('span', {class: 'value-spacer'})));
}

function renderGap() {
  const root = $('gap');
  const gap = state.gap;
  if (!gap) {
    mount(root, h('div', {class: 'empty'},
      'Complete a battery to see your absolute Near and Far scores and the observed gap between them, each with a 95% interval.'));
    return;
  }
  // The Far label follows the server's per-observation exposure record, never a default.
  const uncued = gap.far_exposure.far_score_label === 'uncued';
  const farName = uncued ? 'Far (uncued applied)' : 'Far (applied, cued practice)';
  const cuedCases = (gap.far_observations || []).filter((o) => o.sources.length);
  // Labels reach this client with the completed battery, never from the graph.
  const caseName = (pairId) => {
    const rated = state.drill.cases.find((c) => c.pair_id === pairId);
    const family = rated && state.byId.get(rated.skill_family);
    return family ? humanize(family.industry_skill.id) : pairId;
  };
  const near = {name: 'Near (classroom)', label: term('near', 'Near · classroom'),
    color: 'var(--series-near)', value: gap.N, interval: gap.ci95.N};
  const far = {name: farName, label: term('far', uncued ? 'Far · uncued applied' : 'Far · applied, cued practice'),
    color: 'var(--series-far)', value: gap.F, interval: gap.ci95.F};
  const delta = {name: 'Observed battery gap', label: 'Near − Far',
    color: 'var(--text)', value: gap.Delta_transfer, interval: gap.ci95.Delta_transfer};
  const forecast = Object.entries(gap.pfa.next_response);
  const conceptName = (id) => {
    const family = state.families.find((f) => f.concept_id === id);
    return family ? family.course_concept.topic : id;
  };
  const items = Object.keys(gap.pair_weights).length;
  mount(root,
    uncued ? null : h('div', {class: 'notice'},
      h('strong', null, 'Practice run, not an uncued measurement'),
      `${gap.far_exposure.exposed_observations} of ${gap.far_exposure.far_observations} applied cases were committed after you had already seen matching material, so the applied score is cued.`,
      h('ul', {class: 'gap-list'}, cuedCases.map((o) => h('li', null,
        `${caseName(o.pair_id)}: seen ${o.sources.map((source) => EXPOSURE_SOURCES[source] || source).join(', ')}`)))),
    intervalChart({
      title: 'Absolute scores',
      subtitle: `Weighted share of ${items} matched item${items === 1 ? '' : 's'} per context marked correct, on a 0 to 1 scale.`,
      min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], rows: [near, far],
      legend: [
        h('span', null, h('span', {class: 'swatch', style: 'background:var(--series-near)'}), 'Near (classroom)'),
        h('span', null, h('span', {class: 'swatch', style: 'background:var(--series-far)'}), farName),
        h('span', null, h('span', {class: 'key-line'}), '95% interval')],
    }),
    intervalChart({
      title: 'Observed Battery Gap',
      subtitle: 'Δ transfer = Near − Far. Above zero, classroom performance is ahead of applied performance.',
      min: -1, max: 1, ticks: [-1, -0.5, 0, 0.5, 1], rows: [delta],
    }),
    h('div', {class: 'table-wrap'}, h('table', null,
      h('thead', null, h('tr', null, h('th', null, 'Measure'), h('th', {class: 'num'}, 'Score'),
        h('th', {class: 'num'}, '95% interval'))),
      h('tbody', null, [near, far, delta].map((row) => h('tr', null,
        h('td', null, row.name), h('td', {class: 'num'}, fmt2(row.value)),
        h('td', {class: 'num'}, `${fmt2(row.interval[0])} to ${fmt2(row.interval[1])}`)))))),
    h('ul', {class: 'footnote'},
      h('li', null, 'Label: ', h('code', null, gap.provenance), '. ', gap.calibration),
      h('li', null, `Intervals: ${gap.interval_method}. A short battery gives wide intervals, and that width is the honest reading.`),
      h('li', null, 'Protocol: ', h('code', null, gap.protocol_status), `. Order control ${gap.order_control.check}. ${gap.order_control.rule}`),
      h('li', null, uncued
        ? 'Exposure: no earlier view of matching cards, textbook items, or feedback was recorded when each applied case was committed.'
        : 'Exposure: classified for each applied case at the moment it was committed.')),
    h('div', {class: 'stack-sm'},
      h('h4', null, 'Forecast for your next response, by context'),
      h('div', {class: 'table-wrap'}, h('table', null,
        h('thead', null, h('tr', null, h('th', null, 'Course concept'),
          h('th', {class: 'num'}, 'Near'), h('th', {class: 'num'}, 'Far'))),
        h('tbody', null, forecast.map(([concept, p]) => h('tr', null,
          h('td', null, conceptName(concept)),
          h('td', {class: 'num'}, fmt2(p.N)), h('td', {class: 'num'}, fmt2(p.F))))))),
      h('p', {class: 'footnote'},
        `Near and Far are tracked as separate states, and the Far state is never started from Near results (isolation check ${gap.pfa.context_isolation_check}). Forecasts use uncalibrated default parameters.`)));
}

/* ---------------------------------------------------------------- 2c. EVSI */

function numberInput(id, value, max) {
  return h('input', {type: 'number', id, value, min: 0, max, step: 0.05, 'aria-label': humanize(id)});
}

function renderEvsiForm() {
  const stateHead = STATES.map((s) => h('th', {class: 'num'}, term(s)));
  mount($('evsi'),
    h('fieldset', {class: 'stack-sm'},
      h('legend', null, 'What do you think is holding you back? Set your prior.'),
      STATES.map((s) => {
        const output = h('output', {id: `belief-out-${s}`, for: `belief-${s}`});
        return h('div', {class: 'slider-row'},
          h('label', {for: `belief-${s}`, title: STATE_HELP[s]}, term(s)),
          h('input', {type: 'range', id: `belief-${s}`, min: 0, max: 100, value: 50, oninput: syncBelief}),
          output);
      }),
      h('p', {class: 'footnote'}, STATES.map((s) => `${LABELS[s]}: ${STATE_HELP[s]}`).join(' '))),
    h('div', {class: 'stack-sm'},
      h('label', {for: 'evsi-family'}, 'Skill family'),
      h('select', {id: 'evsi-family'},
        h('option', {value: ''}, 'No skill family (curriculum actions only)'),
        state.families.map((f) => h('option', {value: f.edge_id}, humanize(f.industry_skill.id))))),
    h('details', null,
      h('summary', null, 'Decision assumptions'),
      h('div', {class: 'stack', style: 'margin-top:10px'},
        h('p', {class: 'footnote'},
          'Starting values are illustrative and yours to edit. They are assumptions, not measured effects.'),
        h('div', {class: 'table-wrap'}, h('table', null,
          h('caption', {class: 'footnote', style: 'text-align:left'}, 'Loss of choosing each action when the true gap is…'),
          h('thead', null, h('tr', null, h('th', null, 'Terminal action'), stateHead)),
          h('tbody', null, Object.entries(EVSI_DEFAULTS.losses).map(([action, losses]) => h('tr', null,
            h('td', null, LABELS[action]),
            STATES.map((s) => h('td', {class: 'num'}, numberInput(`loss-${action}-${s}`, losses[s])))))))),
        h('div', {class: 'table-wrap'}, h('table', null,
          h('caption', {class: 'footnote', style: 'text-align:left'}, 'Chance of an unaided pass on each probe when the true gap is…'),
          h('thead', null, h('tr', null, h('th', null, 'Probe'),
            STATES.map((s) => h('th', {class: 'num'}, term(s))), h('th', {class: 'num'}, 'Cost'))),
          h('tbody', null, Object.entries(EVSI_DEFAULTS.probes).map(([probe, spec]) => h('tr', null,
            h('td', null, LABELS[probe]),
            STATES.map((s) => h('td', {class: 'num'}, numberInput(`pass-${probe}-${s}`, spec.pass[s], 1))),
            h('td', {class: 'num'}, numberInput(`cost-${probe}`, spec.cost))))))))),
    h('div', {class: 'button-row'},
      h('button', {type: 'button', class: 'btn primary', onclick: runEvsi}, 'Find my next step')),
    h('div', {id: 'evsi-result', class: 'stack', 'aria-live': 'polite'}));
  syncBelief();
}

function belief() {
  const raw = STATES.map((s) => Number($(`belief-${s}`).value));
  const total = raw.reduce((a, b) => a + b, 0);
  return total ? raw.map((value) => value / total) : null;
}

function syncBelief() {
  const shares = belief();
  STATES.forEach((s, i) => { $(`belief-out-${s}`).textContent = shares ? fmt2(shares[i]) : '–'; });
}

async function runEvsi() {
  const shares = belief();
  if (!shares) return showBanner('Give at least one gap a prior above zero.');
  const values = (prefix) => Object.fromEntries(STATES.map((s) => [s, Number($(`${prefix}-${s}`).value)]));
  const request = {
    belief: Object.fromEntries(STATES.map((s, i) => [s, shares[i]])),
    losses: Object.fromEntries(Object.keys(EVSI_DEFAULTS.losses).map((a) => [a, values(`loss-${a}`)])),
    probes: Object.keys(EVSI_DEFAULTS.probes).map((probe) => ({
      probe, pass_given_state: values(`pass-${probe}`), cost: Number($(`cost-${probe}`).value)})),
  };
  if ($('evsi-family').value) request.edge_id = $('evsi-family').value;
  await guarded(async () => renderEvsiResult(await api('/api/evsi/select', request)));
}

function renderEvsiResult(result) {
  const share = (p) => `${Math.round(p * 100)}%`;
  const branches = (outcomes) => ['pass', 'fail'].filter((k) => outcomes[k]).map((k) =>
    `${humanize(k)} (${share(outcomes[k].probability)}) → ${LABELS[outcomes[k].terminal_action]}`).join(' · ');
  const probing = result.decision_type === 'probe';
  mount($('evsi-result'),
    h('div', {class: 'notice good'},
      h('strong', null, probing ? 'Gather evidence first' : 'Act now'),
      `${LABELS[result.decision]}. ${result.trace.rationale}`),
    h('div', {class: 'split'},
      h('section', {class: 'evsi-col probes'},
        h('h4', null, term('information_probe', 'Information probes')),
        h('p', {class: 'footnote'}, 'One unaided attempt before any feedback. Ranked by net value.'),
        result.information_probes.map((probe) => h('div', {class: `option${probe.selected ? ' selected' : ''}`},
          h('strong', null, `${probe.rank}. ${LABELS[probe.probe]}`),
          h('span', {class: 'metric'},
            `Net value ${fmt3(probe.net_evsi)} = information ${fmt3(probe.gross_evsi)} − cost ${fmt3(probe.cost)}`),
          h('span', {class: 'muted'}, branches(probe.outcomes))))),
      h('section', {class: 'evsi-col actions'},
        h('h4', null, term('terminal_action', 'Terminal actions')),
        h('p', {class: 'footnote'}, 'These end the decision. They are never ranked as probes.'),
        result.terminal_actions.map((action) => h('div', {class: `option${action.selected ? ' selected' : ''}`},
          h('strong', null, LABELS[action.action]),
          h('span', {class: 'metric'}, action.eligible
            ? `Expected loss if chosen now ${fmt3(action.expected_loss)}`
            : 'Unavailable: no evidenced external prerequisite for the selected skill family'),
          action.lowest_loss_now ? h('span', {class: 'muted'}, 'Lowest expected loss without a probe') : null)))),
    result.resources.length ? h('div', {class: 'stack-sm'},
      h('h4', null, 'External prerequisite resources'),
      h('ul', {class: 'gap-list'}, result.resources.map((r) => h('li', null, `${r.prerequisite}: ${r.resource}`))),
      h('p', {class: 'footnote'},
        'Titles describe prerequisite content. Their effect on learning has not been measured.')) : null);
}

/* ---------------------------------------------------------------- 3. practice */

function segmented(name, options) {
  return h('div', {class: 'segmented'}, options.map((option) => h('label', null,
    h('input', {type: 'radio', name, checked: state.coach[name] === option, onchange: () => {
      state.coach[name] = option;
      refreshCoach();
    }}),
    h('span', null, humanize(option)))));
}

function renderCoach() {
  mount($('coach'),
    h('div', {class: 'template-grid'}, state.templates.map((template) => h('button', {
      type: 'button', class: 'template', 'aria-pressed': String(state.coach.template === template.template),
      onclick: () => { state.coach.template = template.template; renderCoach(); },
    }, h('b', null, term(template.template, template.title)), h('span', null, template.task)))),
    h('div', {class: 'row'},
      h('fieldset', null, h('legend', null, 'Directness'), segmented('directness', ['direct', 'gentle'])),
      h('fieldset', null, h('legend', null, 'Formality'), segmented('formality', ['conversational', 'formal']))),
    h('div', {id: 'coach-result', class: 'stack', 'aria-live': 'polite'}));
  refreshCoach();
}

async function refreshCoach() {
  await guarded(async () => {
    const result = await api('/api/comm/coach', {...state.coach, overlay_enabled: state.overlay});
    mount($('coach-result'),
      h('div', {class: 'stack-sm'}, h('h4', null, 'Your task'), h('p', null, result.task)),
      h('div', {class: 'split'},
        h('div', {class: 'stack-sm'}, h('h4', null, 'A way to open'), h('p', {class: 'quote'}, `“${result.opening} …”`)),
        h('div', {class: 'stack-sm'}, h('h4', null, 'A way to close'), h('p', {class: 'quote'}, `“${result.closing}”`))),
      h('div', {class: 'stack-sm'}, h('h4', null, 'Expect this follow-up'), h('p', null, result.follow_up)),
      h('div', {class: 'stack-sm'},
        h('label', {for: 'coach-notes'}, 'Rehearsal notes'),
        h('textarea', {id: 'coach-notes', rows: 4, placeholder: 'Draft your answer here. It stays in this browser tab.'})),
      h('p', {class: 'footnote'}, result.assessment_scope),
      result.legal_notice ? h('div', {class: 'notice legal'},
        h('strong', null, 'International overlay is on'), result.legal_notice) : null);
  });
}

function renderOverlay(data) {
  const drill = (entry) => h('div', {class: 'mini-card'},
    h('strong', null, DRILL_TITLES[entry.id] || humanize(entry.id)),
    h('p', {class: 'muted'}, entry.scenario),
    entry.calibrated_template ? h('div', {class: 'stack-sm'},
      h('h4', null, 'A sentence to adapt'), h('p', {class: 'quote'}, entry.calibrated_template)) : null,
    entry.before_example ? h('div', {class: 'before-after'},
      h('div', null, h('h4', null, 'Before'), entry.before_example),
      h('div', null, h('h4', null, 'After'), entry.after_example)) : null,
    entry.verification_reminder ? h('p', null, entry.verification_reminder) : null,
    entry.legal_notice ? h('div', {class: 'notice legal', role: 'note'},
      h('strong', null, 'Notice · not part of what you say'), entry.legal_notice) : null,
    entry.official_resource ? h('a', {href: entry.official_resource, target: '_blank', rel: 'noopener noreferrer'},
      `Official guidance (${new URL(entry.official_resource).hostname})`) : null);
  mount($('overlay-body'),
    h('div', {class: 'notice legal', role: 'note'},
      h('strong', null, 'Not legal or immigration advice'), data.legal_notice),
    h('p', {class: 'muted'}, data.scope),
    h('section', {class: 'drawer-section'},
      h('h3', null, 'Recruiting calendar radar'),
      data.recruiting_calendar_radar.map((entry) => h('div', {class: 'mini-card'},
        h('strong', null, entry.window),
        h('p', null, entry.target),
        h('p', {class: 'muted'}, entry.why_it_catches_transfers_off_guard),
        entry.action_checklist ? h('ul', {class: 'gap-list'},
          entry.action_checklist.map((step) => h('li', null, step))) : null))),
    h('section', {class: 'drawer-section'},
      h('h3', null, 'Communication templates'),
      data.communication_drills.map(drill)));
}

async function openOverlay() {
  await guarded(async () => {
    if (!state.overlayData) state.overlayData = await api('/api/overlays/intl');
    renderOverlay(state.overlayData);
    openDrawer('drawer-overlay');
  });
}

function setOverlay(enabled, open) {
  state.overlay = enabled;
  $('toggle-overlay').checked = enabled;
  $('overlay-entry').hidden = !enabled;
  if (state.templates.length) refreshCoach();
  if (enabled && open) openOverlay();
}

function setBilingual(enabled) {
  $('toggle-bilingual').checked = enabled;
  document.body.classList.toggle('bilingual', enabled);
}

/* ---------------------------------------------------------------- drawers */

let lastFocus = null;

function openDrawer(id) {
  lastFocus = document.activeElement;
  $(id).hidden = false;
  $('scrim').hidden = false;
  $(id).querySelector('[data-close]').focus();
}

function closeDrawers() {
  for (const drawer of document.querySelectorAll('.drawer')) drawer.hidden = true;
  $('scrim').hidden = true;
  if (lastFocus) lastFocus.focus();
}

function trapFocus(event) {
  const drawer = document.querySelector('.drawer:not([hidden])');
  if (!drawer) return;
  if (event.key === 'Escape') return closeDrawers();
  if (event.key !== 'Tab') return;
  const focusable = [...drawer.querySelectorAll('a[href], button, textarea, input, select')]
    .filter((el) => !el.disabled && el.offsetParent !== null);
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
  else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
}

/* ---------------------------------------------------------------- handoff import */

function renderAllowlist(fields) {
  mount($('handoff-allowlist'), fields.map((field) => h('span', {class: 'chip'}, field)));
}

function loadHandoffExample(example) {
  $('handoff-json').value = JSON.stringify(example, null, 2);
  $('handoff-result').replaceChildren();
}

async function submitHandoff() {
  const result = $('handoff-result');
  let payload;
  try { payload = JSON.parse($('handoff-json').value); } catch (_) {
    mount(result, h('div', {class: 'notice critical'},
      h('strong', null, '✕ Not sent'), 'This is not valid JSON.'));
    return;
  }
  try {
    const accepted = await api('/api/handoff/import', payload);
    renderAllowlist(accepted.allowed_fields);
    const handoff = accepted.handoff;
    // Two separate preferences. Bilingual terms follow bilingual_mode alone, in both
    // directions: an English-only handoff switches them off whatever the interface
    // language is. ui_language is kept on its own and never turns the terms on.
    const bilingual = handoff.bilingual_mode !== 'en_only';
    setBilingual(bilingual);
    state.uiLanguage = handoff.ui_language;
    // The overlay is optional. An explicit true or false is applied. An omitted field
    // leaves the current setting alone.
    const overlaySupplied = accepted.supplied_fields.includes('international_overlay_enabled');
    if (overlaySupplied) setOverlay(handoff.international_overlay_enabled, false);
    const edgeIds = [...new Set(accepted.concepts.flatMap((c) => c.edge_ids))];
    mount(result,
      h('div', {class: 'notice good'},
        h('strong', null, '✓ Accepted'),
        'Only allowlisted fields were read, and nothing was stored. ',
        `Applied to this tab: bilingual terms ${bilingual ? 'on' : 'off'}; international overlay ${
          overlaySupplied ? (state.overlay ? 'on' : 'off') : 'unchanged (not in the handoff)'}. You can change either at any time. `,
        h('span', {id: 'handoff-ui-language'},
          `Interface language in the handoff: ${state.uiLanguage}. It is kept separately from bilingual terms, and this client's interface text is in English.`)),
      accepted.concepts.length ? h('div', {class: 'stack-sm'},
        h('h4', null, 'Concepts with a graph path'),
        h('div', {class: 'chips'}, accepted.concepts.map((c) => h('span', {class: 'chip'}, c.concept_id))),
        h('div', {class: 'button-row'}, h('button', {type: 'button', class: 'btn primary', onclick: () => {
          state.visible = new Set(edgeIds);
          $('search-status').textContent = `Showing ${edgeIds.length} path${edgeIds.length === 1 ? '' : 's'} from the imported handoff.`;
          closeDrawers();
          renderGraph();
          go('explore');
        }}, 'Show these in the graph'))) : null,
      accepted.unmapped_concept_ids.length ? h('p', {class: 'muted'},
        `Registered public concepts with no graph path yet: ${accepted.unmapped_concept_ids.join(', ')}.`) : null);
  } catch (error) {
    const detail = error.detail;
    if (error.offline) showOffline();
    if (error.status !== 422 || !detail || !detail.rejected_fields) {
      mount(result, h('div', {class: 'notice critical'}, h('strong', null, '✕ Import failed'), error.message));
      return;
    }
    renderAllowlist(detail.allowed_fields);
    mount(result,
      h('div', {class: 'notice critical'}, h('strong', null, '✕ Rejected'), detail.message),
      detail.rejected_fields.includes('consent_scopes') ? h('div', {class: 'notice'},
        h('strong', null, 'Wrong file for this app'), TRANSFERFIT_PROFILE_MESSAGE) : null,
      detail.rejected_fields.length ? h('div', {class: 'stack-sm'},
        h('h4', null, 'Fields refused'),
        h('div', {class: 'chips'}, detail.rejected_fields.map((f) => h('span', {class: 'chip bad'}, f)))) : null,
      h('div', {class: 'stack-sm'},
        h('h4', null, 'Contract rules violated'),
        h('ul', {class: 'gap-list'}, detail.errors.map((e) =>
          h('li', null, h('code', null, e.path), e.rule === 'public_concept_registry'
            ? ' Not a registered public concept ID' : ` ${humanize(e.rule)}`)))));
  }
}

/* ---------------------------------------------------------------- start */

async function init() {
  for (const el of document.querySelectorAll('[data-term]')) {
    if (ZH[el.dataset.term]) el.append(h('span', {class: 'zh', lang: 'zh-CN'}, ZH[el.dataset.term]));
  }
  $('col-concept').dataset.heading = 'Course concept';
  $('col-skill').dataset.heading = 'Industry skill';
  $('col-role').dataset.heading = 'Role relevance';

  window.addEventListener('hashchange', showView);
  window.addEventListener('storage', onStorageChange);
  document.addEventListener('keydown', trapFocus);
  $('course-search').addEventListener('submit', searchCourses);
  $('course-reset').addEventListener('click', resetSearch);
  $('toggle-bilingual').addEventListener('change', (event) => setBilingual(event.target.checked));
  $('toggle-overlay').addEventListener('change', (event) => setOverlay(event.target.checked, true));
  $('open-overlay').addEventListener('click', openOverlay);
  $('open-handoff').addEventListener('click', () => openDrawer('drawer-handoff'));
  $('scrim').addEventListener('click', closeDrawers);
  for (const button of document.querySelectorAll('[data-close]')) button.addEventListener('click', closeDrawers);
  $('handoff-example-valid').addEventListener('click', () => loadHandoffExample(HANDOFF_EXAMPLE));
  $('handoff-example-private').addEventListener('click', () => loadHandoffExample(HANDOFF_PRIVATE_EXAMPLE));
  $('handoff-submit').addEventListener('click', submitHandoff);
  new ResizeObserver(drawLinks).observe($('graph'));

  renderAllowlist(Object.keys(HANDOFF_EXAMPLE));
  loadHandoffExample(HANDOFF_EXAMPLE);
  showView();

  if (location.protocol === 'file:') {
    // Opened from disk: there is no API behind this page.
    showOffline();
    return;
  }

  await guarded(async () => {
    const [graph, pairs, templates] = await Promise.all([
      api('/api/graph'), api('/api/diagnostic-pairs'), api('/api/comm/templates')]);
    state.families = graph.skill_families;
    state.byId = new Map(graph.skill_families.map((f) => [f.edge_id, f]));
    state.roleNote = graph.role_relevance_note;
    state.caseCount = pairs.case_count;
    state.templates = templates.templates;
    $('graph-note').textContent = `${graph.sources.map((s) => s.taxonomy_reference).join(' · ')}. ${graph.role_relevance_note}`;
    renderGraph();
    resetDrill();
    renderEvsiForm();
    renderCoach();
  });
}

init();
