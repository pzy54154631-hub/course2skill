'use strict';

/* Course2Skill web client. Written responses never leave this tab. The API receives
   battery commitments, the IDs of cards and items already viewed, and rater marks. */

const RUBRIC = ['concept_selection', 'assumption_diagnosis', 'method_adaptation', 'verification'];
const STATES = ['concept_gap', 'transfer_gap', 'external_gap'];
const ACTIONS = ['targeted_concept_review', 'targeted_assumption_delta_drill', 'external_prerequisite_resource'];
const PROBES = ['classroom_concept_probe', 'assumption_delta_probe'];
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
const SLIDER_LABELS = {
  concept_gap: 'Concept Gap',
  transfer_gap: 'Transfer Gap',
  external_gap: 'External Gap',
  classroom_concept_probe: 'Classroom Probe Cost',
  assumption_delta_probe: 'Assumption-Delta Probe Cost',
};
const STATUS = {
  proposed: 'Proposed',
  expert_reviewed: 'Expert Reviewed',
  empirically_tested: 'Empirically Tested',
};
const ROLE_SHORT = {
  'Machine Learning Engineer': 'ML Engineer',
  'Quantitative Analyst': 'Quant Analyst',
};
const QUICK_FILTERS = ['APPM 2360', 'STAT 3100', 'STAT 4520', 'Bayes', 'MLE', 'Time Series'];
const DRILLS = {
  cpt_stem_opt_recruiter_qa: {
    title: 'Recruiter Q&A: work authorization (CPT and STEM OPT)',
    before: 'Before · common pitfall',
    after: 'After · a conditional sentence to adapt',
    pitfall: 'Over-explaining visa worries, or saying only “I need sponsorship,” without describing any CPT or OPT period your DSO has confirmed.',
  },
  modest_to_star_ownership: {
    title: 'STAR framing: from team credit to individual impact',
    before: 'Before · high-context team credit',
    after: 'After · STAR with individual impact',
  },
  cold_outreach_coffee_chat: {
    title: 'Cold outreach and coffee chats',
    before: 'Before · common pitfall',
    after: 'After · specific, time-boxed ask',
  },
  technical_project_scope_tradeoff: {
    title: 'Project scope trade-off under a deadline',
    before: 'Before · common pitfall',
    after: 'After · decision-first trade-off',
  },
};
/* Illustrative rehearsal examples for the three universal templates. They are set in
   situations outside every diagnostic skill family on purpose, so reading them never
   hints at the method an applied case calls for. The server supplies the opening and
   closing for the chosen directness and formality. */
const COACH_EXAMPLES = {
  technical_interview: {
    beforeLabel: 'Before · common pitfall',
    afterLabel: 'After · assumption defense',
    before: 'I split the backfill into smaller jobs because that seemed easier to manage.',
    lead: {direct: '', gentle: 'one observation: '},
    body: 'a failed import used to make us restart the entire month. With one job per day we only retry the missing day. That assumes each delivery contains a complete day. If the vendor sends corrections later, I would have the importer reopen the affected day.',
    blank: '[the observation that drove your choice]. The assumption that matters most is [assumption]. If [what would change your mind], I would [what you would do instead].',
    moves: ['Method choice with its reason', 'The assumption that matters most', 'What would change the answer'],
  },
  stakeholder: {
    beforeLabel: 'Before · high-context, decision buried',
    afterLabel: 'After · decision-first',
    before: 'So we looked at a lot of charts this week, and there were some issues in the data pipeline, and the numbers moved around a bit, so maybe it is not fully ready, but it could also be fine.',
    lead: {direct: '', gentle: ''},
    body: 'that we hold Friday’s dashboard launch for one week. Refunds are counted twice in the revenue tile, which overstates last month by about 4%. The fix is in review, and I will confirm the corrected total on Wednesday.',
    blank: 'that we [decision]. [One concrete observation, with a number]. [What it means for the business]. [Next step, owner, and date].',
    moves: ['Decision first', 'One concrete observation', 'Impact in plain terms', 'Next step with a date'],
  },
  workplace: {
    beforeLabel: 'Before · vague update, blunt critique',
    afterLabel: 'After · crisp standup, constructive PR review',
    before: 'Standup: Still working on the export stuff, nothing much to report. PR review: This is wrong. Did you test it?',
    prefix: 'Standup: Yesterday I finished the retry logic for the export job. I am blocked on staging credentials, and the platform team owns the next step. PR review: ',
    blankPrefix: 'Standup: Yesterday I finished [completed work]. I am blocked on [blocker], and [owner] owns the next step. PR review: ',
    lead: {direct: '', gentle: ''},
    body: 'the export converts timestamps to local time twice, so late-night orders land on the wrong day. A test with an order placed at 23:30 UTC would show it.',
    blank: '[what the code does and its consequence]. [A concrete check or test that would show it].',
    moves: ['Done, blocker, next owner', 'Critique of the code, not the person', 'Disagreement grounded in a check'],
  },
};
const SELF_CHECK = [
  ['structure', 'Structure', 'A clear opening, supporting evidence, and a close or next step.'],
  ['decision_first', 'Decision-first lead', 'The first sentence states the decision, answer, or ask.'],
  ['quantified_evidence', 'Quantified evidence', 'At least one concrete number or observation backs the claim.'],
  ['assumption_defense', 'Assumption defense', 'Names the key assumption and what would change your answer.'],
];
/* Offline simulator output, copied from eval/reports/transfer_benchmark.md. Each entry
   is [score, 95% low, 95% high]. These are simulated learners, never a real student. */
const SYNTHETIC_PREVIEW = {
  source: 'eval/reports/transfer_benchmark.md',
  learners: 40,
  pairs: 6,
  interval_method: 'paired learner percentile bootstrap, 2000 replicates',
  groups: [
    {key: 'all', label: 'Simulated applied (pooled)', learners: 40,
      N: [0.704, 0.633, 0.775], F: [0.325, 0.258, 0.392], Delta_transfer: [0.379, 0.292, 0.463]},
    {key: 'far_first', label: 'Simulated applied (far-first · uncued)', learners: 20,
      N: [0.708, 0.608, 0.808], F: [0.292, 0.192, 0.400], Delta_transfer: [0.417, 0.308, 0.517]},
    {key: 'near_first', label: 'Simulated applied (near-first · cued)', learners: 20,
      N: [0.700, 0.592, 0.792], F: [0.358, 0.258, 0.459], Delta_transfer: [0.342, 0.192, 0.467]},
  ],
};
const ZH = {
  mock_interview: '利益相关者模拟面试', debrief: '迁移诊断复盘', coach_trace: '工具调用记录',
  course_concept: '课程概念',
  industry_skill: '行业技能',
  role_relevance: '岗位相关性',
  target_role: '目标岗位',
  all_roles: '全部岗位',
  quick_search: '快速检索',
  mapping_status: '映射状态',
  status_proposed: '待评审',
  status_expert_reviewed: '专家已评审',
  status_empirically_tested: '已实证检验',
  assumption_delta: '假设差异',
  textbook_assumption: '教材假设',
  production_violation: '生产环境中的违背',
  detection_method: '检测方法',
  consequence: '后果',
  justified_response: '合理应对',
  external_skill_gaps: '课程外技能缺口',
  test_yourself: '练习此技能族（有提示）',
  observed_battery_gap: '观测到的测验差距',
  delta_transfer: '迁移差距',
  interval_95: '95% 区间',
  methodology_preview: '方法演示（合成基准）',
  synthetic: '合成数据',
  exposure_cued: '有提示练习',
  exposure_none: '未记录先前接触',
  near: '近迁移',
  far: '远迁移',
  concept_selection: '概念选择',
  assumption_diagnosis: '假设诊断',
  method_adaptation: '方法调整',
  verification: '验证',
  evsi: '样本信息期望价值',
  prior_belief: '先验信念',
  probe_cost: '探测成本',
  net_value: '净价值',
  information_probe: '信息探测',
  terminal_action: '终端行动',
  gather_evidence: '先收集证据',
  act_now: '直接行动',
  concept_gap: '概念缺口',
  transfer_gap: '迁移缺口',
  external_gap: '课程外缺口',
  classroom_concept_probe: '课堂概念探测',
  assumption_delta_probe: '假设差异探测',
  technical_interview: '技术面试追问',
  stakeholder: '结论先行的非技术沟通',
  workplace: '站会与代码评审',
  before: '修改前',
  after: '修改后',
  common_pitfall: '常见误区',
  self_check: '自查清单',
  structure: '结构',
  decision_first: '结论先行',
  quantified_evidence: '量化证据',
  assumption_defense: '假设辩护',
  copy_template: '复制模板',
  rehearsal_notes: '演练笔记',
  recruiting_calendar: '招聘日历提醒',
  communication_templates: '沟通模板',
  legal_notice: '非法律意见提示',
  evidence: '依据',
  // The six course concepts and their industry skills.
  hypothesis_testing_power: '假设检验与统计功效',
  svd_conditioning_projection: '奇异值分解、条件数与投影',
  gradients_taylor_approximation: '梯度与泰勒近似',
  bayes_theorem: '贝叶斯定理',
  mle: '最大似然估计',
  bias_variance: '偏差–方差权衡',
  online_experimentation_diagnosis: '在线实验（A/B 测试）诊断',
  stable_estimation_and_leakage_safe_preprocessing: '稳定估计与防泄漏预处理',
  optimization_stability_and_tail_risk_diagnostics: '优化稳定性与尾部风险诊断',
  cost_sensitive_fraud_and_risk_thresholding: '代价敏感的欺诈与风险阈值决策',
  survival_censoring_and_misspecified_likelihood_diagnostics: '生存删失与似然误设诊断',
  nonstationary_time_series_validation_and_regularization: '非平稳时间序列验证与正则化',
  // Role families.
  'Data Scientist': '数据科学家',
  'Machine Learning Engineer': '机器学习工程师',
  'Quantitative Analyst': '量化分析师',
  'Applied Statistician': '应用统计师',
  // International overlay drills.
  cpt_stem_opt_recruiter_qa: '招聘沟通：工作许可（CPT 与 STEM OPT）',
  modest_to_star_ownership: 'STAR 表达：从团队功劳到个人贡献',
  cold_outreach_coffee_chat: '陌生联系与咖啡聊天',
  technical_project_scope_tradeoff: '期限内的项目范围取舍',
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
const VIEWS = ['explore', 'diagnose', 'practice', 'lab'];
VIEWS.push('copilot');
const OFFLINE_MESSAGE = 'Start the server with uvicorn course2skill.api:app and open http://127.0.0.1:8000';
const TRANSFERFIT_PROFILE_MESSAGE = 'This looks like a TransferFit study profile; import it in SyllabusGuard instead.';
const THEME_KEY = 'course2skill.theme';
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
  coach_debrief: 'a family debrief',
  live_roleplay: 'live roleplay feedback',
  unverified_coach_session: 'the coach session could not be verified',
  unidentified_near_item: 'a textbook item from an earlier battery that can no longer be matched to a case',
  unidentified_feedback_guide: 'a feedback guide from an earlier battery that can no longer be matched to a case',
};
const SVG_NS = 'http://www.w3.org/2000/svg';
const ICONS = {
  sun: 'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4',
  moon: 'M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z',
  search: 'M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4.1-4.1',
  alert: 'M12 4 2.5 20h19L12 4zM12 10v5M12 17.5v.5',
  check: 'M5 12.5l5 5 9-10.5',
  copy: 'M9 9h10v11H9zM5 15V4h10',
  arrow: 'M5 12h14M14 7l5 5-5 5',
  book: 'M4 5h7a2 2 0 0 1 2 2v12a2 2 0 0 0-2-2H4zM20 5h-7v12h7z',
};

const state = {
  families: [],
  byId: new Map(),
  caseCount: 0,
  visible: null,
  role: null,
  quick: null,
  selected: null,
  hover: null,
  nodes: [],
  links: [],
  roleNote: '',
  scope: null,
  drill: null,
  gap: null,
  gapMarks: null,
  preview: false,
  belief: STATES.map(() => 1 / STATES.length),
  overlay: false,
  uiLanguage: 'en-US',
  overlayData: null,
  templates: [],
  checks: {},
  coach: {template: 'technical_interview', directness: 'direct', formality: 'conversational', notes: ''},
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

/* SVG element. Geometry is given in percentages of the plot, so text never scales. */
function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value != null) el.setAttribute(key, value);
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

function icon(name) {
  return s('svg', {class: 'icon', viewBox: '0 0 24 24', width: 16, height: 16, 'aria-hidden': 'true', focusable: 'false'},
    s('path', {d: ICONS[name]}));
}

function term(key, label) {
  const english = label || LABELS[key] || key;
  return h('span', {class: 'term', 'data-term': key}, english,
    ZH[key] ? h('span', {class: 'zh', lang: 'zh-CN', 'data-alternate': english}, ZH[key]) : null);
}

/* Δ with a "transfer" subscript, for running text. */
function deltaSymbol() {
  return h('span', {class: 'math'}, 'Δ', h('sub', null, 'transfer'));
}

function humanize(id) {
  const text = String(id).replace(/_/g, ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function plural(count, one, many) {
  return `${count} ${count === 1 ? one : many}`;
}

const fmt2 = (value) => value.toFixed(2);
const fmt3 = (value) => value.toFixed(3);
const signed3 = (value) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(3)}`;

function explain(detail) {
  if (!detail) return '';
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ');
  }
  return detail.message || '';
}

async function api(path, body, headers = {}, method = 'GET') {
  const init = body === undefined ? {method} : {
    method: 'POST', headers: {'Content-Type': 'application/json', ...headers}, redirect: 'error', body: JSON.stringify(body),
  };
  let response;
  try { response = await fetch(path, {...init, credentials: 'same-origin'}); } catch (_) {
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

async function guarded(task, isCurrent = () => true) {
  $('banner').hidden = true;
  try {
    await task();
    if (isCurrent()) $('offline-banner').hidden = true;
  } catch (error) {
    if (isCurrent()) {
      if (error.offline) showOffline(); else showBanner(error.message);
    }
  }
}

/* ---------------------------------------------------------------- theme */

/* An explicit Light or Dark choice is saved under its own key and stamped on <html> as
   data-theme, where it overrides the operating-system setting in both directions. With
   no saved choice the page follows prefers-color-scheme. */
function storedTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    return saved === 'light' || saved === 'dark' ? saved : null;
  } catch (_) {
    return null;
  }
}

function systemTheme() {
  return typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function activeTheme() {
  return document.documentElement.getAttribute('data-theme') || systemTheme();
}

function applyTheme(explicit) {
  const root = document.documentElement;
  if (explicit) root.setAttribute('data-theme', explicit); else root.removeAttribute('data-theme');
  const active = explicit || systemTheme();
  const next = active === 'dark' ? 'light' : 'dark';
  const button = $('toggle-theme');
  mount(button, icon(active === 'dark' ? 'moon' : 'sun'), `${humanize(active)} theme`);
  button.setAttribute('aria-label', `Color theme: ${active}. Switch to ${next} theme.`);
  button.setAttribute('title', `Switch to ${next} theme`);
}

function setTheme(theme) {
  try { localStorage.setItem(THEME_KEY, theme); } catch (_) { /* Lasts for this tab only. */ }
  applyTheme(theme);
}

function toggleTheme() {
  setTheme(activeTheme() === 'dark' ? 'light' : 'dark');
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

/* Another tab changed a stored record. A theme choice is applied here too. A tab exposure
   record is folded in at once, which keeps the notice on an idle battery panel truthful. */
function onStorageChange(event) {
  if (event.key === THEME_KEY || event.key === null) applyTheme(storedTheme());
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
  if (name === 'lab') openLab();
  if (name === 'copilot') openCopilot();
}

function go(name) {
  if (location.hash === `#${name}`) showView();
  else location.hash = name;
}

/* ---------------------------------------------------------------- 1. explore */

/* Lower-case words, with a course code such as APPM2360 split into "appm 2360". */
function words(text) {
  return (String(text).toLowerCase().replace(/([a-z])(?=\d)/g, '$1 ').match(/[a-z0-9]+/g) || []).join(' ');
}

/* A quick-search pill filters the graph already on screen by whole words in a family's
   course codes, concept, or skill name. It never asks the server anything. */
function familyMatches(family, query) {
  const wanted = words(query);
  const concept = family.course_concept;
  return [concept.id, concept.topic, ...concept.canonical_courses, family.industry_skill.id]
    .some((text) => ` ${words(text)} `.includes(` ${wanted} `));
}

function shownFamilies() {
  return state.families.filter((family) => (!state.visible || state.visible.has(family.edge_id))
    && (!state.role || family.role_relevance.some((role) => role.role_family === state.role)));
}

function pill(label, pressed, onclick, className) {
  return h('button', {type: 'button', class: `pill-btn${className ? ` ${className}` : ''}`,
    'aria-pressed': String(pressed), onclick}, label);
}

function renderFilters() {
  const roles = [...new Set(state.families.flatMap((f) => f.role_relevance.map((r) => r.role_family)))];
  mount($('role-filters'),
    pill(term('all_roles', 'All Roles'), !state.role, () => setRole(null)),
    roles.map((role) => pill(term(role, ROLE_SHORT[role] || role), state.role === role, () => setRole(role))));
  mount($('quick-filters'), QUICK_FILTERS.map((label) =>
    pill(label, state.quick === label, () => quickFilter(label), /\d/.test(label) ? 'code' : '')));
}

/* Choosing the active role again clears it. */
function setRole(role, refocus) {
  state.role = role && state.role !== role ? role : null;
  renderFilters();
  renderGraph();
  const node = refocus && state.nodes.find((n) => n.kind === 'role' && n.role === role);
  if (node) node.el.focus();
}

function quickFilter(label) {
  $('course-label').value = '';
  if (state.quick === label) {
    state.quick = null;
    state.visible = null;
    $('search-status').textContent = '';
  } else {
    const matches = state.families.filter((family) => familyMatches(family, label));
    state.quick = label;
    state.visible = new Set(matches.map((family) => family.edge_id));
    $('search-status').textContent = matches.length
      ? `Quick search “${label}”: ${plural(matches.length, 'path', 'paths')} in the graph on screen.`
      : `Quick search “${label}”: no path in this graph. Coursework outside the graph is not assumed to transfer.`;
  }
  renderFilters();
  renderGraph();
}

function renderGraph() {
  const columns = {concept: $('col-concept'), skill: $('col-skill'), role: $('col-role')};
  for (const column of Object.values(columns)) column.replaceChildren();
  state.nodes = [];
  state.links = [];
  state.hover = null;
  const roles = new Map();
  const families = shownFamilies();
  for (const family of families) {
    const cases = family.diagnostic_case_count;
    const concept = graphNode('concept', [family.edge_id],
      term(family.course_concept.id, family.course_concept.topic),
      family.course_concept.canonical_courses.join(' · '),
      () => selectFamily(family.edge_id));
    const skill = graphNode('skill', [family.edge_id],
      term(family.industry_skill.id, humanize(family.industry_skill.id)),
      [h('span', {class: `status-badge status-${family.status}`, title: 'Review status of this mapping'},
        term(`status_${family.status}`, STATUS[family.status] || humanize(family.status))),
      `${humanize(family.transfer_type)} transfer${cases ? ` · ${plural(cases, 'matched case', 'matched cases')}` : ''}`],
      () => selectFamily(family.edge_id));
    columns.concept.append(concept.el);
    columns.skill.append(skill.el);
    state.links.push({from: concept.el, to: skill.el, family: family.edge_id});
    for (const role of family.role_relevance) {
      const name = role.role_family;
      if (!roles.has(name)) {
        const node = graphNode('role', [], term(name, name), '', () => setRole(name, true));
        node.role = name;
        node.seniority = new Set();
        node.sub = node.el.children[1];
        node.el.setAttribute('title', `Show only paths used by ${name} roles`);
        roles.set(name, node);
        columns.role.append(node.el);
      }
      const node = roles.get(name);
      if (!node.families.has(family.edge_id)) {
        node.families.add(family.edge_id);
        node.el.dataset.families = [...node.families].join(' ');
        state.links.push({from: skill.el, to: node.el, family: family.edge_id});
      }
      node.seniority.add(role.seniority);
      node.sub.textContent = `${plural(node.families.size, 'skill family', 'skill families')} · ${[...node.seniority].join(', ')}`;
    }
  }
  if (state.selected && !families.some((f) => f.edge_id === state.selected)) state.selected = null;
  const total = state.families.length;
  $('filter-status').textContent = !total ? ''
    : families.length
      ? `Showing ${families.length} of ${plural(total, 'skill family', 'skill families')}${state.role ? ` used by ${state.role} roles` : ''}.`
      : 'No path matches these filters. Choose All Roles or Show all.';
  drawLinks();
  renderDetail();
}

function graphNode(kind, families, title, subtitle, onclick) {
  const el = h('button', {type: 'button', class: `node node-${kind}`, 'data-families': families.join(' '), onclick},
    h('span', {class: 'node-title'}, title), h('span', {class: 'node-sub'}, subtitle));
  const node = {el, kind, families: new Set(families)};
  for (const type of ['pointerenter', 'focus']) el.addEventListener(type, () => setHover(node.families));
  for (const type of ['pointerleave', 'blur']) el.addEventListener(type, () => setHover(null));
  state.nodes.push(node);
  return node;
}

function setHover(families) {
  state.hover = families && families.size ? families : null;
  paintGraph();
}

function selectFamily(edgeId) {
  state.selected = edgeId;
  paintGraph();
  renderDetail();
}

/* Highlight state only: the path under the pointer or keyboard focus, else the selected
   family. Geometry is left alone so the stroke can transition smoothly. */
function paintGraph() {
  const focus = state.hover || (state.selected ? new Set([state.selected]) : null);
  for (const node of state.nodes) {
    const selected = Boolean(state.selected) && node.families.has(state.selected);
    const lit = Boolean(focus) && [...node.families].some((id) => focus.has(id));
    node.el.classList.toggle('active', selected);
    node.el.classList.toggle('lit', lit && !selected);
    node.el.classList.toggle('dim', Boolean(focus) && !lit);
    node.el.setAttribute('aria-pressed', String(node.kind === 'role' ? state.role === node.role : selected));
  }
  for (const link of state.links) {
    if (!link.path) continue;
    const lit = Boolean(focus) && focus.has(link.family);
    link.path.setAttribute('class', `link${lit ? ' active' : focus ? ' dim' : ''}`);
  }
}

function drawLinks() {
  const svg = $('graph-links');
  const box = $('graph').getBoundingClientRect();
  svg.replaceChildren();
  for (const link of state.links) link.path = null;
  if (box.width) {
    for (const link of state.links) {
      const a = link.from.getBoundingClientRect();
      const b = link.to.getBoundingClientRect();
      if (b.left <= a.right) continue; // Columns are stacked on narrow screens.
      const x1 = a.right - box.left;
      const y1 = a.top + a.height / 2 - box.top;
      const x2 = b.left - box.left;
      const y2 = b.top + b.height / 2 - box.top;
      const mid = (x1 + x2) / 2;
      link.path = s('path', {d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`});
      svg.append(link.path);
    }
  }
  paintGraph();
}

function renderDetail() {
  renderDebrief();
  const root = $('family-detail');
  const family = state.byId.get(state.selected);
  if (!family) {
    mount(root, h('div', {class: 'empty'},
      h('span', null,
        'Select a path to open its assumption-delta cards, external skill gaps, and evidence. ',
        'For an uncued reading of your transfer gap, run the diagnostic battery before opening the cards.'),
      state.families.length ? h('button', {type: 'button', class: 'btn', onclick: () => go('diagnose')},
        'Open the diagnostic battery', icon('arrow')) : null));
    return;
  }
  // The cards are on screen from here on, whenever that happens: before a battery,
  // in the middle of one, or between runs.
  recordExposure('cards', family.edge_id);
  const deltas = family.assumption_delta;
  const gaps = family.external_skill_gaps;
  const callout = (tone, key, label, glyph, text) => h('div', {class: `callout ${tone}`},
    h('span', {class: 'delta-label'}, icon(glyph), term(key, label)), h('span', null, text));
  mount(root,
    h('div', {class: 'card family-hero'},
      h('div', {class: 'chips'}, family.course_concept.canonical_courses.map((course) =>
        h('span', {class: 'chip'}, course))),
      h('div', {class: 'card-head'},
        h('h3', null, term(family.course_concept.id, family.course_concept.topic), ' → ',
          term(family.industry_skill.id, humanize(family.industry_skill.id))),
        h('div', {class: 'row'},
          h('span', {class: 'badge accent'}, term(family.transfer_type, `${humanize(family.transfer_type)} transfer`)),
          h('span', {class: `status-badge status-${family.status}`, title: 'Review status of this mapping'},
            term(`status_${family.status}`, STATUS[family.status] || humanize(family.status))))),
      h('p', null, family.industry_skill.observable_task),
      h('div', {class: 'button-row'},
        h('button', {type: 'button', class: 'btn primary', onclick: () => diagnoseFamily(family)},
          term('test_yourself', 'Practice this family (cued)'), icon('arrow'))),
      h('p', {class: 'footnote'},
        'The applied case arrives with no hint about which method it calls for. These cards are now on record as seen in this browser, so the server will report this family’s applied score as cued practice. For an uncued reading, take the battery before opening a family’s cards.')),
    h('div', {class: 'stack-sm'},
      h('h4', null, term('assumption_delta', 'Assumption-delta cards')),
      h('div', {class: 'delta-list'}, deltas.map((delta, i) =>
        h('article', {class: 'delta-card'},
          h('header', null, `Assumption delta ${i + 1} of ${deltas.length}`,
            h('span', {class: 'muted'}, 'Textbook → production')),
          h('div', {class: 'delta-compare'},
            h('div', {class: 'delta-side ideal'},
              h('span', {class: 'delta-label'}, icon('book'), term('textbook_assumption', 'Textbook Ideal')),
              h('span', null, delta.textbook_assumption)),
            h('div', {class: 'delta-side violation'},
              h('span', {class: 'delta-label'}, icon('alert'), term('production_violation', 'Production Violation')),
              h('span', null, delta.production_violation))),
          h('div', {class: 'callouts'},
            callout('detect', 'detection_method', 'Detection Method', 'search', delta.detection_method),
            callout('consequence', 'consequence', 'Consequence', 'alert', delta.consequence),
            callout('response', 'justified_response', 'Justified Production Response', 'check', delta.justified_response)))))),
    h('div', {class: 'gap-strip'},
      h('h4', null, term('external_skill_gaps', 'External Skill Gaps')),
      gaps.length
        ? [h('div', {class: 'chips'}, gaps.map((gap) => h('span', {class: 'chip gap'}, gap))),
          h('p', {class: 'footnote'}, 'This skill also needs the above, which the mapped coursework does not teach.')]
        : h('p', {class: 'muted'}, 'No evidenced external prerequisite is recorded for this path.')),
    h('div', {class: 'split'},
      h('div', {class: 'card'},
        h('h4', null, term('role_relevance', 'Role relevance')),
        h('ul', {class: 'gap-list'}, family.role_relevance.map((role) =>
          h('li', null, `${role.role_family} · ${role.domain} · ${role.seniority}`))),
        h('p', {class: 'footnote'}, state.roleNote)),
      h('div', {class: 'card'},
        h('h4', null, term('evidence', 'Evidence')),
        h('ul', {class: 'gap-list'}, family.evidence.map((record) => h('li', null,
          record.source_uri.startsWith('https://')
            ? h('a', {href: record.source_uri, target: '_blank', rel: 'noopener noreferrer'}, record.note)
            : record.note))))));
}

async function searchCourses(event) {
  event.preventDefault();
  const label = $('course-label').value.trim();
  if (!label) return resetSearch();
  await guarded(async () => {
    const result = await api(`/api/graph/map-course?label=${encodeURIComponent(label)}`);
    const careerHit = result.transfer_families?.find(f => f.discipline !== 'ds_math');
    if (careerHit) {
      selectCareer(careerHit.family_id);
      $('career-head').scrollIntoView({block: 'start'});
    }
    state.visible = new Set(result.matches.map((match) => match.edge_id));
    state.quick = null;
    $('search-status').textContent = result.matches.length
      ? `${result.matches.length} mapped path${result.matches.length === 1 ? '' : 's'} for “${label}”.`
      : `No mapped path for “${label}” yet. Coursework outside the graph is not assumed to transfer.`;
    if (result.matches.some(match => match.mapping_scope === 'related_implementation_practice')) {
      $('search-status').append(' ', h('span', null, 'Related implementation practice; this course title alone does not establish coverage.'));
    }
    renderFilters();
    renderGraph();
  });
}

function resetSearch() {
  state.visible = null;
  state.quick = null;
  state.role = null;
  $('course-label').value = '';
  $('search-status').textContent = '';
  renderFilters();
  renderGraph();
}

function diagnoseFamily(family) {
  state.scope = {label: humanize(family.industry_skill.id), familyId: family.edge_id};
  resetDrill();
  go('diagnose');
}

/* ---------------------------------------------------------------- 2a. drill */

function resetDrill() {
  const previous = state.drill?.batteryId;
  if (previous) guarded(() => api('/api/battery/close', {battery_id: previous}));
  state.drill = {stage: 'idle', batteryId: null, total: 0, committed: 0, item: null, cases: [],
    responses: [], marks: {}, scale: '', pending: false};
  state.gap = null;
  state.gapMarks = null;
  renderDrill();
  renderDebrief();
  renderGap();
}

/* The server owns the battery: it freezes the cases, weights, and order at the start,
   mints the case IDs for this battery alone, and hands out one prompt per recorded
   commitment. A family-scoped battery is requested by skill family. This client never
   holds a pair ID before the server releases the labels. */
async function startBattery() {
  const drill = state.drill;
  if (drill.pending) return;
  drill.pending = true;
  renderDebrief();
  const scoped = $('drill-scope') && $('drill-scope').value === 'family' && state.scope;
  await guarded(async () => {
    const step = await api('/api/battery/start', scoped ? {skill_families: [state.scope.familyId]} : {});
    if (state.drill === drill) applyStep(step);
    else await api('/api/battery/close', {battery_id: step.battery_id});
  });
  drill.pending = false;
  renderDebrief();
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
  const newBattery = drill.batteryId !== step.battery_id;
  drill.batteryId = step.battery_id;
  drill.stage = step.stage;
  drill.total = step.total_items;
  drill.committed = step.committed_items;
  if (slideStudio.visible && (newBattery || step.stage === 'rate')) scheduleDeck();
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
      h('h4', null, far ? term('far', 'Applied case') : term('near', 'Textbook item')),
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
      h('span', {class: `badge ${exposed ? 'warn' : 'neutral'}`, title: exposed
        ? `Exposure record: ${c.far_exposure.sources.map((source) => EXPOSURE_SOURCES[source] || source).join(', ')}.`
        : 'No earlier view of the matching cards, textbook item, or feedback was recorded.'},
      c.far_exposure.classification === 'unverified_coach_session' ? 'Applied case · unverified session' :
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
    h('button', {class: 'btn', onclick: () => {
      selectFamily(c.skill_family); go('explore');
      requestAnimationFrame(() => $('debrief-panel').scrollIntoView({block: 'start'}));
    }}, 'Debrief this scored case'),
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
    renderDebrief();
  });
}

async function computeGap() {
  const drill = state.drill;
  await guarded(async () => {
    // Marks only. The server scores them against the pairs, order, and weights it froze.
    const marks = Object.fromEntries(drill.cases.map((c) => [c.pair_id,
      {far_correct: drill.marks[c.pair_id].far, near_correct: drill.marks[c.pair_id].near}]));
    state.gap = await api('/api/transfer/gap', {battery_id: drill.batteryId, marks});
    state.gapMarks = marks; // The marks this gap was scored from, as sent.
    renderGap();
    $('gap-card').scrollIntoView({block: 'start'});
  });
}

/* ---------------------------------------------------------------- 2b. charts */

function showTooltip(target, title, rows, pointer) {
  const tip = $('tooltip');
  mount(tip, h('div', {class: 'tip-title'}, title), rows.map((row) => h('div', {class: 'tip-row'},
    h('span', {class: `tip-key ${row.tone || ''}`}), h('b', null, row.value), row.label)));
  tip.hidden = false;
  const anchor = target.getBoundingClientRect();
  const x = pointer ? pointer.clientX + 14 : anchor.left + anchor.width / 2;
  const y = pointer ? pointer.clientY + 14 : anchor.bottom + 6;
  tip.style.left = `${Math.max(8, Math.min(x, window.innerWidth - tip.offsetWidth - 8))}px`;
  tip.style.top = `${Math.max(8, Math.min(y, window.innerHeight - tip.offsetHeight - 8))}px`;
}

function hideTooltip() { $('tooltip').hidden = true; }

/* One row of a plot. Horizontal positions are percentages of the scale and vertical
   positions percentages of the row, so the plot stretches with its container while
   text and marks keep their pixel size. */
function plotRow({min, max, ticks}, {marks = [], span = null, bars = [], markers = []}) {
  const at = (value) => `${(((Math.max(min, Math.min(max, value)) - min) / (max - min)) * 100).toFixed(2)}%`;
  const svg = s('svg', {class: 'plot', 'aria-hidden': 'true', focusable: 'false'});
  for (const tick of ticks) {
    svg.append(s('line', {class: tick === 0 && min < 0 ? 'grid zero' : 'grid',
      x1: at(tick), x2: at(tick), y1: '0%', y2: '100%'}));
  }
  for (const bar of bars) {
    svg.append(s('rect', {class: `bar ${bar.tone}`, x: at(Math.min(bar.from, bar.to)),
      width: `${((Math.abs(bar.to - bar.from) / (max - min)) * 100).toFixed(2)}%`,
      y: '50%', height: 16, rx: 2.5, transform: 'translate(0 -8)'}));
  }
  for (const marker of markers) {
    svg.append(s('rect', {class: marker.tone, x: at(marker.value), y: '50%', width: 2, height: 24,
      transform: 'translate(-1 -12)'}));
  }
  const spanned = span && span.from !== span.to;
  if (spanned) {
    // The connecting delta bar runs from the Far score to the Near score.
    svg.append(s('line', {class: 'span', x1: at(span.from), x2: at(span.to), y1: span.y, y2: span.y}));
    for (const mark of marks) {
      svg.append(s('line', {class: 'drop', x1: at(mark.value), x2: at(mark.value), y1: mark.y, y2: span.y}));
    }
  }
  for (const mark of marks) {
    if (!mark.interval) continue;
    const [low, high] = mark.interval;
    svg.append(s('line', {class: `whisker ${mark.tone}`, x1: at(low), x2: at(high), y1: mark.y, y2: mark.y}));
    for (const end of [low, high]) {
      svg.append(s('rect', {class: `cap ${mark.tone}`, x: at(end), y: mark.y, width: 2, height: 10,
        transform: 'translate(-1 -5)'}));
    }
  }
  if (spanned && span.label) {
    const middle = (span.from + span.to) / 2;
    const share = (middle - min) / (max - min);
    svg.append(s('text', {class: 'span-label', x: at(middle), y: span.y,
      'text-anchor': share < 0.08 ? 'start' : share > 0.92 ? 'end' : 'middle'}, span.label));
  }
  for (const mark of marks) {
    if (mark.dot === false) continue; // An interval drawn over a bar needs no dot.
    svg.append(s('circle', {class: `dot ${mark.tone}`, cx: at(mark.value), cy: mark.y, r: 6}));
  }
  return svg;
}

function chartRow(scale, row) {
  if (row.divider) return h('div', {class: 'chart-divider'}, row.divider);
  const track = h('div', {class: `track ${row.size || ''}`, tabindex: '0', role: 'img', 'aria-label': row.aria},
    plotRow(scale, row.plot));
  track.addEventListener('pointermove', (event) => showTooltip(track, row.name, row.tip, event));
  track.addEventListener('pointerleave', hideTooltip);
  track.addEventListener('focus', () => showTooltip(track, row.name, row.tip));
  track.addEventListener('blur', hideTooltip);
  return h('div', {class: 'chart-row'},
    h('div', {class: 'name'}, row.label), track, h('div', {class: 'value'}, row.values));
}

function chartFigure({title, badge, subtitle, legend, scale, rows, axisTitle}) {
  const {min, max, ticks} = scale;
  const axis = s('svg', {class: 'plot', 'aria-hidden': 'true', focusable: 'false'}, ticks.map((tick) =>
    s('text', {class: 'tick-label', x: `${(((tick - min) / (max - min)) * 100).toFixed(2)}%`, y: 14,
      'text-anchor': 'middle'}, String(tick).replace('-', '−'))));
  return h('figure', {class: 'chart'},
    h('figcaption', null,
      h('div', {class: 'chart-title'}, title, badge || null),
      subtitle ? h('div', {class: 'chart-sub'}, subtitle) : null),
    legend ? h('div', {class: 'legend'}, legend) : null,
    h('div', {class: 'chart-body'},
      rows.map((row) => chartRow(scale, row)),
      h('div', {class: 'chart-axis', 'aria-hidden': 'true'},
        h('span'), h('div', {class: 'axis-track'}, axis), h('span'))),
    axisTitle ? h('div', {class: 'axis-title'}, axisTitle) : null);
}

/* The dumbbell and forest figures plus their table twin, shared by a real battery and
   the synthetic preview. Each group carries N, F, and D as {value, interval}. Cases are
   single marked responses, so they are drawn without an interval. */
function gapFigures({groups, cases = [], farName, farLabel, subtitle, digits = 2}) {
  const fmt = (value) => value.toFixed(digits);
  const range = (e) => `[${fmt(e.interval[0])}, ${fmt(e.interval[1])}]`;
  const spoken = (e) => `${fmt(e.value)}, 95% interval ${fmt(e.interval[0])} to ${fmt(e.interval[1])}`;
  const verdict = (correct) => (correct ? 'correct' : 'not yet');
  const unit = {min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1]};
  const signed = {min: -1, max: 1, ticks: [-1, -0.5, 0, 0.5, 1]};
  const lanes = (near, far) => [{...near, y: '30%', tone: 'near'}, {...far, y: '70%', tone: 'far'}];
  const groupLabel = (g) => [h('b', null, g.name), g.sub ? h('span', {class: 'muted'}, g.sub) : null];

  const scoreRows = groups.map((g) => ({
    name: g.name, size: 'lanes', label: groupLabel(g),
    aria: `${g.name}. Near (classroom) ${spoken(g.N)}. ${farName} ${spoken(g.F)}. Delta transfer ${fmt(g.D.value)}.`,
    plot: {marks: lanes(g.N, g.F), span: {from: g.F.value, to: g.N.value, y: '50%', label: `Δ ${fmt(g.D.value)}`}},
    values: [
      h('span', null, h('span', {class: 'swatch near'}), h('b', null, fmt(g.N.value)), ` ${range(g.N)}`),
      h('span', null, h('span', {class: 'swatch far'}), h('b', null, fmt(g.F.value)), ` ${range(g.F)}`)],
    tip: [
      {tone: 'near', value: fmt(g.N.value), label: `Near · 95% interval ${fmt(g.N.interval[0])} to ${fmt(g.N.interval[1])}`},
      {tone: 'far', value: fmt(g.F.value), label: `Far · 95% interval ${fmt(g.F.interval[0])} to ${fmt(g.F.interval[1])}`},
      {value: fmt(g.D.value), label: 'Δ transfer (Near − Far)'}],
  }));
  const caseRows = cases.map((c) => ({
    name: c.name, size: 'lanes',
    label: [h('span', null, c.name), c.badge
      ? h('span', {class: `badge ${c.badge.tone}`, title: c.badge.title}, c.badge.label) : null],
    aria: `${c.name}. Near ${verdict(c.near)}. Far ${verdict(c.far)}.${c.badge ? ` ${c.badge.text}.` : ''}`,
    plot: {marks: lanes({value: Number(c.near)}, {value: Number(c.far)}),
      span: {from: Number(c.far), to: Number(c.near), y: '50%'}},
    values: [
      h('span', null, h('span', {class: 'swatch near'}), `Near ${verdict(c.near)}`),
      h('span', null, h('span', {class: 'swatch far'}), `Far ${verdict(c.far)}`)],
    tip: [
      {tone: 'near', value: verdict(c.near), label: 'Near · one marked response'},
      {tone: 'far', value: verdict(c.far), label: 'Far · one marked response'},
      ...(c.badge ? [{value: c.badge.text, label: c.badge.title}] : [])],
  }));
  const scores = chartFigure({
    title: 'Near vs Far absolute scores', subtitle, scale: unit,
    axisTitle: 'Share of matched items marked correct (0 to 1)',
    legend: [
      h('span', null, h('span', {class: 'swatch near'}), term('near', 'Near (classroom)')),
      h('span', null, h('span', {class: 'swatch far'}), farLabel),
      h('span', null, h('span', {class: 'key-line'}), term('interval_95', '95% interval')),
      h('span', null, h('span', {class: 'key-span'}), deltaSymbol(), ' = Near − Far')],
    rows: caseRows.length
      ? [...scoreRows, {divider: 'By case · one marked response per context, so no interval'}, ...caseRows]
      : scoreRows,
  });
  const gaps = chartFigure({
    title: 'Near minus Far',
    badge: h('span', {class: 'badge accent'}, term('observed_battery_gap', 'Observed Battery Gap')),
    subtitle: [deltaSymbol(), ' = Near − Far. Right of zero, classroom performance is ahead of applied performance.'],
    scale: signed, axisTitle: 'Near − Far (−1 to 1)',
    rows: groups.map((g) => ({
      name: g.name, label: groupLabel(g),
      aria: `${g.name}. Observed battery gap ${spoken(g.D)}.`,
      plot: {marks: [{...g.D, y: '50%', tone: 'ink'}]},
      values: [h('span', null, h('b', null, fmt(g.D.value)), ` ${range(g.D)}`)],
      tip: [{value: fmt(g.D.value),
        label: `Δ transfer · 95% interval ${fmt(g.D.interval[0])} to ${fmt(g.D.interval[1])}`}],
    })),
  });
  const cell = (e) => h('td', {class: 'num'}, `${fmt(e.value)} ${range(e)}`);
  const table = h('div', {class: 'table-wrap'}, h('table', null,
    h('caption', {class: 'footnote', style: 'text-align:left'}, 'Table view: score and 95% interval for every mark in the charts.'),
    h('thead', null, h('tr', null, h('th', null, 'Group'), h('th', {class: 'num'}, 'Near (classroom)'),
      h('th', {class: 'num'}, farName), h('th', {class: 'num'}, 'Observed battery gap (Near − Far)'))),
    h('tbody', null, groups.map((g) => h('tr', null, h('td', null, g.name), cell(g.N), cell(g.F), cell(g.D))))));
  return [scores, gaps, table];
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
  const unverified = gap.far_exposure.far_score_label === 'unverified_coach_session';
  const farName = unverified ? 'Far (unverified coach session)' :
    uncued ? 'Far (uncued applied)' : 'Far (applied, cued practice)';
  const observations = gap.far_observations || [];
  const cuedCases = observations.filter((o) => o.sources.length);
  const seen = (o) => o.sources.map((source) => EXPOSURE_SOURCES[source] || source).join(', ');
  // Labels reach this client with the completed battery, never from the graph.
  const caseName = (pairId) => {
    const rated = state.drill.cases.find((c) => c.pair_id === pairId);
    const family = rated && state.byId.get(rated.skill_family);
    return family ? humanize(family.industry_skill.id) : pairId;
  };
  // One row per case: the marks this gap was scored from, with the exposure status the
  // server recorded for that case when its applied response was committed.
  const cases = Object.entries(state.gapMarks || {}).map(([pairId, marks]) => {
    const observation = observations.find((o) => o.pair_id === pairId);
    const cued = Boolean(observation) && observation.sources.length > 0;
    return {
      name: caseName(pairId), near: marks.near_correct, far: marks.far_correct,
      badge: observation ? {
        tone: cued ? 'warn' : 'neutral',
        text: observation.classification === 'unverified_coach_session' ? 'Unverified session' :
          cued ? 'Cued practice' : 'No prior exposure recorded',
        label: observation.classification === 'unverified_coach_session' ? 'Unverified session' :
          cued ? term('exposure_cued', 'Cued practice') : term('exposure_none', 'No prior exposure recorded'),
        title: cued ? `Exposure record: ${seen(observation)}.`
          : 'No earlier view of the matching cards, textbook item, or feedback was recorded.',
      } : null,
    };
  });
  const forecast = Object.entries(gap.pfa.next_response);
  const conceptName = (id) => {
    const family = state.families.find((f) => f.concept_id === id);
    return family ? family.course_concept.topic : id;
  };
  const items = Object.keys(gap.pair_weights).length;
  mount(root,
    uncued ? null : h('div', {class: 'notice'},
      h('strong', null, 'Practice run, not an uncued measurement'),
      unverified ? 'The server could not verify the coach session for every applied response.' :
        `${gap.far_exposure.exposed_observations} of ${gap.far_exposure.far_observations} applied cases had prior exposure recorded, so the applied score is cued.`,
      h('ul', {class: 'gap-list'}, cuedCases.map((o) => h('li', null,
        `${caseName(o.pair_id)}: ${o.classification === 'unverified_coach_session' ? '' : 'seen '}${seen(o)}`)))),
    gapFigures({
      groups: [{name: 'This battery', sub: plural(items, 'matched case', 'matched cases'),
        N: {value: gap.N, interval: gap.ci95.N}, F: {value: gap.F, interval: gap.ci95.F},
        D: {value: gap.Delta_transfer, interval: gap.ci95.Delta_transfer}}],
      cases, farName,
      farLabel: unverified ? farName : term('far', uncued ? 'Far · uncued applied' : 'Far · applied, cued practice'),
      subtitle: `Weighted share of ${plural(items, 'matched item', 'matched items')} per context marked correct, on a 0 to 1 scale.`,
    }),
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

/* ---------------------------------------------------------------- 2c. methodology preview */

/* A guided look at the charts on the offline simulator's numbers. It draws constants
   only: no request is made, and the battery, its marks, and the exposure history are
   neither read nor written. */
function renderPreview() {
  const root = $('gap-preview');
  if (!state.preview) {
    root.replaceChildren();
    return;
  }
  const estimate = ([value, low, high]) => ({value, interval: [low, high]});
  const all = SYNTHETIC_PREVIEW.groups[0];
  const three = (value) => value.toFixed(3);
  mount(root,
    h('div', {class: 'notice synthetic', role: 'note'},
      h('strong', null, term('synthetic', 'Synthetic benchmark. Not your data, and not any student’s.')),
      h('span', null,
        `These are ${SYNTHETIC_PREVIEW.learners} simulated held-out learners on ${SYNTHETIC_PREVIEW.pairs} matched pairs from the offline benchmark (`,
        h('code', null, SYNTHETIC_PREVIEW.source),
        '). They describe the simulator only. This preview makes no request and leaves your battery and exposure history untouched.')),
    gapFigures({
      groups: SYNTHETIC_PREVIEW.groups.map((g) => ({name: g.label, sub: `${g.learners} simulated learners`,
        N: estimate(g.N), F: estimate(g.F), D: estimate(g.Delta_transfer)})),
      farName: 'Far (simulated applied)',
      farLabel: term('far', 'Far · simulated applied'),
      subtitle: 'Synthetic benchmark. Equal-weight share of matched items answered correctly by simulated learners, on a 0 to 1 scale.',
      digits: 3,
    }),
    h('div', {class: 'stack-sm'},
      h('h4', null, 'How to read it'),
      h('ol', {class: 'guide'},
        h('li', null, h('b', null, 'Near (classroom). '),
          `The blue dot is the share of matched textbook items answered correctly: ${three(all.N[0])} here. Its whisker is the 95% interval.`),
        h('li', null, h('b', null, 'Far (applied). '),
          `The orange dot shows the share of applied cases answered correctly. Across both orders it is ${three(all.F[0])}.`),
        h('li', null, h('b', null, 'The connecting bar is ', deltaSymbol(), '. '),
          `Near − Far = ${three(all.Delta_transfer[0])}, with a 95% interval of ${three(all.Delta_transfer[1])} to ${three(all.Delta_transfer[2])}. Both absolute scores stay on the chart, because a gap can also shrink when classroom performance drops.`),
        h('li', null, h('b', null, 'Order arms. '),
          'The simulator plants a cueing effect when textbook items come first, which lifts Far in the near-first arm. That is why your battery always runs applied cases before textbook items.'),
        h('li', null, h('b', null, 'What it is not. '),
          'Item difficulties are uncalibrated, so this is an observed battery gap. It is not an employment or readiness estimate.'))),
    h('p', {class: 'footnote'},
      `Intervals: ${SYNTHETIC_PREVIEW.interval_method}. Your own chart appears above once you complete a battery, and a short battery will show much wider intervals.`));
}

function setGapPreview(open) {
  state.preview = open;
  const box = $('gap-preview-box');
  if (box.open !== open) box.open = open;
  const button = $('gap-preview-run');
  button.textContent = open ? 'Hide Guided Illustrative Gap Preview' : 'Run Guided Illustrative Gap Preview';
  button.setAttribute('aria-expanded', String(open));
  renderPreview();
}

/* ---------------------------------------------------------------- 2d. EVSI */

let evsiRevision = 0;

function numberInput(id, value, max) {
  return h('input', {type: 'number', id, value, min: 0, max, step: 0.05, 'aria-label': humanize(id),
    oninput: evsiChanged});
}

function renderEvsiForm() {
  const stateHead = STATES.map((st) => h('th', {class: 'num'}, term(st)));
  mount($('evsi'),
    h('div', {class: 'evsi-inputs'},
      h('fieldset', {class: 'stack-sm'},
        h('legend', null, term('prior_belief', 'Prior belief: what do you think is holding you back?')),
        STATES.map((st, index) => h('div', {class: 'slider-row'},
          h('label', {for: `belief-${st}`, title: STATE_HELP[st]}, term(st, SLIDER_LABELS[st])),
          h('input', {type: 'range', id: `belief-${st}`, min: 0, max: 100, step: 1, value: 33,
            oninput: (event) => setBelief(index, event.target.valueAsNumber / 100)}),
          h('output', {id: `belief-out-${st}`, for: `belief-${st}`}))),
        h('p', {class: 'footnote'},
          'Moving one slider rescales the other two, so the three always sum to 1. ',
          STATES.map((st) => `${LABELS[st]}: ${STATE_HELP[st]}`).join(' '))),
      h('fieldset', {class: 'stack-sm'},
        h('legend', null, term('probe_cost', 'Probe cost, in the same units as the losses')),
        PROBES.map((probe) => h('div', {class: 'slider-row'},
          h('label', {for: `cost-${probe}`}, SLIDER_LABELS[probe]),
          h('input', {type: 'range', id: `cost-${probe}`, min: 0, max: 0.5, step: 0.01,
            value: EVSI_DEFAULTS.probes[probe].cost, oninput: evsiChanged}),
          h('output', {id: `cost-out-${probe}`, for: `cost-${probe}`}))),
        h('div', {class: 'stack-sm'},
          h('label', {for: 'evsi-family'}, 'Skill family'),
          h('select', {id: 'evsi-family', onchange: evsiChanged},
            h('option', {value: ''}, 'No skill family (curriculum actions only)'),
            state.families.map((f) => h('option', {value: f.edge_id}, humanize(f.industry_skill.id))))))),
    h('div', {id: 'evsi-live', class: 'stack', 'aria-live': 'polite'}),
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
            STATES.map((st) => h('td', {class: 'num'}, numberInput(`loss-${action}-${st}`, losses[st])))))))),
        h('div', {class: 'table-wrap'}, h('table', null,
          h('caption', {class: 'footnote', style: 'text-align:left'}, 'Chance of an unaided pass on each probe when the true gap is…'),
          h('thead', null, h('tr', null, h('th', null, 'Probe'),
            STATES.map((st) => h('th', {class: 'num'}, term(st))))),
          h('tbody', null, Object.entries(EVSI_DEFAULTS.probes).map(([probe, spec]) => h('tr', null,
            h('td', null, LABELS[probe]),
            STATES.map((st) => h('td', {class: 'num'}, numberInput(`pass-${probe}-${st}`, spec.pass[st], 1)))))))))),
    h('div', {class: 'button-row'},
      h('button', {type: 'button', id: 'evsi-submit', class: 'btn primary', onclick: runEvsi}, 'Find my next step'),
      h('span', {class: 'footnote'}, 'Asks the server for the ranked probes, their pass and fail branches, and any external resources.')),
    h('div', {id: 'evsi-result', class: 'stack', 'aria-live': 'polite'}));
  syncBelief();
}

/* Set one prior and rescale the other two in proportion, so the three always sum to 1. */
function setBelief(index, share) {
  const value = Math.max(0, Math.min(1, share));
  const others = STATES.map((_, i) => i).filter((i) => i !== index);
  const rest = others.reduce((sum, i) => sum + state.belief[i], 0);
  for (const i of others) {
    state.belief[i] = rest > 0 ? (state.belief[i] * (1 - value)) / rest : (1 - value) / others.length;
  }
  state.belief[index] = value;
  syncBelief();
}

function syncBelief() {
  STATES.forEach((st, i) => {
    $(`belief-${st}`).value = Math.round(state.belief[i] * 100);
    $(`belief-out-${st}`).textContent = fmt2(state.belief[i]);
  });
  evsiChanged();
}

/* An input changed: an earlier server result no longer matches what is on screen. */
function evsiChanged() {
  evsiRevision++;
  $('evsi-result').replaceChildren();
  updateEvsiLive();
}

function evsiRequest() {
  const values = (prefix) => Object.fromEntries(STATES.map((st) => [st, $(`${prefix}-${st}`).valueAsNumber]));
  const request = {
    belief: Object.fromEntries(STATES.map((st, i) => [st, state.belief[i]])),
    losses: Object.fromEntries(ACTIONS.map((action) => [action, values(`loss-${action}`)])),
    probes: PROBES.map((probe) => ({
      probe, pass_given_state: values(`pass-${probe}`), cost: $(`cost-${probe}`).valueAsNumber})),
  };
  if ($('evsi-family').value) request.edge_id = $('evsi-family').value;
  return request;
}

function validEvsiRequest(request) {
  const nonnegative = (n) => Number.isFinite(n) && n >= 0;
  return Object.values(request.belief).every(nonnegative)
    && Object.values(request.losses).every((loss) => Object.values(loss).every(nonnegative))
    && request.probes.every((design) => nonnegative(design.cost)
      && Object.values(design.pass_given_state).every((q) => nonnegative(q) && q <= 1));
}

/* Match the server's one-step rule: a probe's value is the expected reduction in
   terminal decision loss minus its cost. */
function estimateEvsi(request) {
  const family = request.edge_id ? state.byId.get(request.edge_id) : null;
  const eligible = ACTIONS.filter((action) => action !== 'external_prerequisite_resource'
    || Boolean(family && family.external_skill_gaps.length));
  const prior = STATES.map((st) => request.belief[st]);
  const pass = (design) => STATES.map((st) => design.pass_given_state[st]);

  const best = (masses) => {
    let choice = null;
    for (const action of eligible) {
      const risk = STATES.reduce((sum, st, i) => sum + masses[i] * request.losses[action][st], 0);
      if (!choice || risk < choice.risk) choice = {action, risk};
    }
    return choice;
  };
  const now = best(prior);
  const probes = request.probes.map((design) => {
    const chance = pass(design);
    let posterior = 0;
    for (const passed of [true, false]) {
      const joint = prior.map((p, i) => p * (passed ? chance[i] : 1 - chance[i]));
      if (joint.reduce((sum, mass) => sum + mass, 0)) posterior += best(joint).risk;
    }
    const gross = Math.max(0, now.risk - posterior);
    return {probe: design.probe, gross_evsi: gross, cost: design.cost, net_evsi: gross - design.cost};
  });
  let chosen = null;
  for (const probe of probes) if (!chosen || probe.net_evsi > chosen.net_evsi) chosen = probe;
  const acquire = Boolean(chosen) && chosen.net_evsi > 1e-12;
  return {decision_type: acquire ? 'probe' : 'terminal_action',
    decision: acquire ? chosen.probe : now.action,
    current_terminal_action: now.action, prior_risk: now.risk, probes};
}

function updateEvsiLive() {
  const request = evsiRequest();
  for (const design of request.probes) {
    $(`cost-out-${design.probe}`).textContent = Number.isFinite(design.cost) ? fmt2(design.cost) : '—';
  }
  const valid = validEvsiRequest(request);
  $('evsi-submit').disabled = !valid;
  if (!valid) {
    mount($('evsi-live'), h('div', {class: 'empty'},
      'Enter numbers in every field. Losses and costs must be zero or greater, and pass probabilities must be between 0 and 1.'));
    return;
  }
  const estimate = estimateEvsi(request);
  const probing = estimate.decision_type === 'probe';
  const reach = Math.max(0.5, ...estimate.probes.flatMap((p) => [p.gross_evsi, p.cost]));
  const limit = Math.ceil(reach * 10 - 1e-9) / 10;
  const half = Number((limit / 2).toFixed(2));
  mount($('evsi-live'),
    h('div', {id: 'evsi-verdict', class: `verdict ${probing ? 'probe' : 'act'}`},
      icon(probing ? 'search' : 'arrow'),
      h('div', null,
        h('strong', null, probing
          ? term('gather_evidence', 'Gather evidence first')
          : term('act_now', 'Act now (probe not worth its cost)')),
        probing
          ? `${LABELS[estimate.decision]} has the highest net value (${signed3(estimate.probes.find((p) => p.probe === estimate.decision).net_evsi)}), so one unaided attempt is worth its cost before you choose an action.`
          : `No probe has a positive net value. The lowest expected loss now is ${LABELS[estimate.current_terminal_action]} (${fmt3(estimate.prior_risk)}).`)),
    chartFigure({
      title: term('net_value', 'Net value of each probe'),
      subtitle: 'Net value = information value − probe cost, in loss units. It updates as you move a slider.',
      scale: {min: -limit, max: limit, ticks: [-limit, -half, 0, half, limit]},
      axisTitle: 'Net value (expected drop in decision loss, minus cost)',
      legend: [
        h('span', null, h('span', {class: 'swatch bar'}), 'Net value above zero: worth its cost'),
        h('span', null, h('span', {class: 'swatch bar off'}), 'Zero or below: not worth its cost'),
        h('span', null, h('span', {class: 'key-tick'}), 'Information value before cost')],
      rows: estimate.probes.map((probe) => {
        const worth = probe.net_evsi > 1e-12;
        const status = worth ? 'Worth its cost' : 'Not worth its cost';
        return {
          name: LABELS[probe.probe],
          label: [h('b', null, term(probe.probe)), h('span', {class: 'muted'}, status)],
          aria: `${LABELS[probe.probe]}. Net value ${signed3(probe.net_evsi)}: information ${fmt3(probe.gross_evsi)} minus cost ${fmt3(probe.cost)}. ${status}.`,
          plot: {bars: [{from: 0, to: probe.net_evsi, tone: worth ? 'on' : 'off'}],
            markers: [{value: probe.gross_evsi, tone: 'gross'}]},
          values: [h('span', null, h('b', null, signed3(probe.net_evsi))),
            h('span', null, `info ${fmt3(probe.gross_evsi)} − cost ${fmt3(probe.cost)}`)],
          tip: [{value: signed3(probe.net_evsi), label: `Net value · ${status.toLowerCase()}`},
            {value: fmt3(probe.gross_evsi), label: 'Information value before cost'},
            {value: fmt3(probe.cost), label: 'Probe cost'}],
        };
      }),
    }),
    h('p', {class: 'footnote'},
      'Computed in this browser from your prior, costs, and decision assumptions with the server’s formula. Nothing here is a measured learning effect.'));
}

async function runEvsi() {
  const revision = ++evsiRevision;
  const request = evsiRequest();
  if (!validEvsiRequest(request)) return;
  const isCurrent = () => revision === evsiRevision;
  await guarded(async () => {
    const result = await api('/api/evsi/select', request);
    if (isCurrent()) renderEvsiResult(result);
  }, isCurrent);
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
      invalidateInterview();
      refreshCoach();
    }}),
    h('span', null, humanize(option)))));
}

/* A Before and After pair, side by side. */
function beforeAfter(before, after) {
  const side = (tone, key, entry) => h('div', {class: `ba-side ${tone}`},
    h('span', {class: 'delta-label'}, icon(tone === 'after' ? 'check' : 'alert'), term(key, entry.label)),
    h('p', null, entry.text),
    entry.moves ? h('div', {class: 'chips'}, entry.moves.map((move) => h('span', {class: 'chip'}, move))) : null);
  return h('div', {class: 'before-after'}, side('before', 'before', before), side('after', 'after', after));
}

/* A private checklist. It is kept in this tab, and nothing about it is sent or scored. */
function selfCheck(scope) {
  const checked = state.checks[scope] || (state.checks[scope] = new Set());
  const progress = h('span', {class: 'check-progress'});
  const sync = () => { progress.textContent = `${checked.size} of ${SELF_CHECK.length} checked`; };
  sync();
  return h('fieldset', {class: 'self-check'},
    h('legend', null, term('self_check', 'Self-check rubric'), progress),
    SELF_CHECK.map(([key, label, help]) => h('label', {class: 'check'},
      h('input', {type: 'checkbox', checked: checked.has(key), onchange: (event) => {
        if (event.target.checked) checked.add(key); else checked.delete(key);
        sync();
      }}),
      h('span', null, h('b', null, term(key, label)), `. ${help}`))),
    h('p', {class: 'footnote'},
      h('b', null, 'Accent & native-ness are NEVER graded. '),
      'This is a private self-check on structure and evidence. It stays in this tab and is never scored or uploaded.'));
}

async function copyText(text) {
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_) { /* Clipboard permission denied, or not a secure context. */ }
  return false;
}

/* One click copies the text. Where the clipboard is unavailable, `fallback` says where
   the text went instead. */
function copyButton(template, {legalNotice, copied = 'Copied to the clipboard.', fallback}) {
  const text = legalNotice
    ? `${template}\n\n[Non-legal-advice notice — verify with your DSO/ISSS]\n${legalNotice}`
    : template;
  const status = h('span', {class: 'copy-status', role: 'status'});
  return h('div', {class: 'button-row'},
    h('button', {type: 'button', class: 'btn small', onclick: async () => {
      if (await copyText(text)) {
        status.textContent = copied;
      } else if (fallback) {
        status.textContent = fallback(text);
      } else {
        const manual = h('textarea', {readonly: true, rows: 5, value: text, 'aria-label': 'Template to copy'});
        mount(status, 'Select and copy the text below.', manual);
        manual.select();
      }
    }}, icon('copy'), term('copy_template', 'Copy Template')),
    status);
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

let coachRevision = 0;

async function refreshCoach() {
  const revision = ++coachRevision;
  const isCurrent = () => revision === coachRevision;
  const coach = state.coach;
  const request = {template: coach.template, directness: coach.directness,
    formality: coach.formality, overlay_enabled: state.overlay};
  $('coach-result').replaceChildren();
  await guarded(async () => {
    const result = await api('/api/comm/coach', request);
    if (!isCurrent()) return;
    const example = COACH_EXAMPLES[request.template];
    const lead = example ? example.lead[request.directness] || '' : '';
    const notes = h('textarea', {id: 'coach-notes', rows: 4, value: coach.notes,
      placeholder: 'Draft your answer here. It stays in this browser tab.',
      oninput: (event) => { coach.notes = event.target.value; }});
    const template = example
      ? `${example.blankPrefix || ''}${result.opening} ${lead}${example.blank} ${result.closing}`
      : `${result.opening} … ${result.closing}`;
    mount($('coach-result'),
      h('div', {class: 'stack-sm'}, h('h4', null, 'Your task'), h('p', null, result.task)),
      example ? h('div', {class: 'stack-sm'},
        h('h4', null, 'Before and after · illustrative example'),
        beforeAfter(
          {label: example.beforeLabel, text: `“${example.before}”`},
          {label: example.afterLabel, moves: example.moves,
            text: `“${example.prefix || ''}${result.opening} ${lead}${example.body} ${result.closing}”`})) : null,
      h('div', {class: 'split'},
        h('div', {class: 'stack-sm'}, h('h4', null, 'A way to open'), h('p', {class: 'quote'}, `“${result.opening} …”`)),
        h('div', {class: 'stack-sm'}, h('h4', null, 'A way to close'), h('p', {class: 'quote'}, `“${result.closing}”`))),
      h('div', {class: 'stack-sm'}, h('h4', null, 'Expect this follow-up'), h('p', null, result.follow_up)),
      h('div', {class: 'stack-sm'},
        h('h4', null, 'Fill-in template'),
        h('p', {id: 'coach-template', class: 'quote'}, template),
        copyButton(template, {legalNotice: result.legal_notice, fallback: (text) => {
          coach.notes = coach.notes ? `${coach.notes}\n${text}` : text;
          notes.value = coach.notes;
          return 'The clipboard is unavailable here, so the template was added to your rehearsal notes.';
        }})),
      h('div', {class: 'stack-sm'},
        h('label', {for: 'coach-notes'}, term('rehearsal_notes', 'Rehearsal notes')), notes),
      selfCheck(`coach:${request.template}`),
      h('p', {class: 'footnote'}, result.assessment_scope),
      result.legal_notice ? h('div', {class: 'notice legal'},
        h('strong', null, 'International overlay is on'), result.legal_notice) : null);
  }, isCurrent);
}

function renderOverlay(data) {
  const drill = (entry) => {
    const meta = DRILLS[entry.id] || {};
    const before = entry.before_example || entry.common_pitfall || meta.pitfall;
    const after = entry.after_example || entry.calibrated_template;
    return h('div', {class: 'mini-card'},
      h('strong', null, term(entry.id, meta.title || humanize(entry.id))),
      h('p', {class: 'muted'}, entry.scenario),
      before && after ? beforeAfter(
        {label: meta.before || 'Before · common pitfall', text: before},
        {label: meta.after || 'After', text: after}) : after ? h('p', {class: 'quote'}, after) : null,
      entry.verification_reminder ? h('p', null, entry.verification_reminder) : null,
      // Keep the notice separate from the spoken line in both the card and its copy.
      entry.legal_notice ? h('div', {class: 'notice legal', role: 'note'},
        h('strong', null, term('legal_notice', 'Not legal advice · confirm with your DSO/ISSS · not part of what you say')),
        entry.legal_notice) : null,
      entry.official_resource ? h('a', {href: entry.official_resource, target: '_blank', rel: 'noopener noreferrer'},
        `Official guidance (${new URL(entry.official_resource).hostname})`) : null,
      after ? copyButton(after, {
        legalNotice: entry.legal_notice,
        copied: entry.legal_notice
          ? 'Copied. Confirm your own authorization and dates with your DSO/ISSS before you use it.'
          : 'Copied to the clipboard.'}) : null,
      selfCheck(`overlay:${entry.id}`));
  };
  mount($('overlay-body'),
    h('div', {class: 'notice legal', role: 'note'},
      h('strong', null, 'Not legal or immigration advice'), data.legal_notice),
    h('p', {class: 'muted'}, data.scope),
    h('section', {class: 'drawer-section'},
      h('h3', null, term('recruiting_calendar', 'Recruiting calendar radar')),
      data.recruiting_calendar_radar.map((entry) => h('div', {class: 'mini-card'},
        h('strong', null, entry.window),
        h('p', null, entry.target),
        h('p', {class: 'muted'}, entry.why_it_catches_transfers_off_guard),
        entry.action_checklist ? h('ul', {class: 'gap-list'},
          entry.action_checklist.map((step) => h('li', null, step))) : null,
        entry.source_uri && entry.source_uri.startsWith('https://')
          ? h('a', {href: entry.source_uri, target: '_blank', rel: 'noopener noreferrer'},
            `Source (${new URL(entry.source_uri).hostname})`) : null))),
    h('section', {class: 'drawer-section'},
      h('h3', null, term('communication_templates', 'Communication templates')),
      data.communication_drills.map(drill)));
}

async function openOverlay() {
  await guarded(async () => {
    if (!state.overlayData) state.overlayData = await api('/api/overlays/intl');
    if (!state.overlay) return;
    renderOverlay(state.overlayData);
    openDrawer('drawer-overlay');
  });
}

function setOverlay(enabled, open) {
  invalidateInterview();
  state.overlay = enabled;
  $('toggle-overlay').checked = enabled;
  $('overlay-entry').hidden = !enabled;
  if (state.templates.length) refreshCoach();
  if (enabled && open) openOverlay();
}

function setBilingual(enabled) {
  $('toggle-bilingual').checked = enabled;
  document.body.classList.toggle('bilingual', enabled);
  renderDebrief();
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

/* Public concepts only. A selection never starts a battery or reveals a solution. */
const bridgeConcepts = new Map();
let bridgeFamily = '';
let references;
let domestic;
let domesticEnabled = false;
let libraryRevision = 0;
const localText = (pair) => pair[state.uiLanguage === 'zh-CN' ? 'zh' : 'en'];

async function libraryData() {
  if (!references) {
    references = api('/api/benchmarks/open-source').then(result => result.tasks)
      .catch(error => { references = null; throw error; });
  }
  return references;
}

function familyName(id) {
  const concept = state.byId.get(id)?.course_concept;
  return (state.uiLanguage === 'zh-CN' && ZH[concept?.id]) || concept?.topic || id;
}

function renderBridge() {
  const ids = [...new Set([...bridgeConcepts.values()].flat())];
  if (!ids.includes(bridgeFamily)) bridgeFamily = ids[0] || '';
  mount($('bridge-selected'), [...bridgeConcepts.keys()].map(id => h('code', {class: 'chip'}, id)));
  const choose = h('select', {'aria-label': 'Bridge practice family', onchange: e => {
    bridgeFamily = e.target.value;
  }}, ids.map(id => h('option', {value: id}, familyName(id))));
  choose.value = bridgeFamily;
  mount($('bridge-paths'), ids.length ? [choose,
    h('button', {class: 'btn', onclick: () => revealBridge('family-detail')}, 'Open assumption cards and tasks')]
    : h('p', {class: 'muted'}, bridgeConcepts.size ? 'No local path for this concept yet.' : 'Choose a concept or import a handoff.'));
  $('bridge-debrief').disabled = !ids.length;
}

function revealBridge(target) {
  if (!state.byId.has(bridgeFamily)) return;
  if (target === 'debrief-panel') {
    const drill = state.drill;
    const activeCase = drill?.cases.find(c => c.skill_family === bridgeFamily);
    if (drill?.pending || drill?.stage === 'administer' ||
        (activeCase && !drill.marks[activeCase.pair_id]?.feedback)) {
      go('diagnose');
      return;
    }
  }
  state.role = state.quick = state.visible = null;
  renderFilters();
  state.selected = bridgeFamily;
  renderGraph(); // Records card exposure before displaying the family.
  go('explore');
  if (target === 'family-detail') {
    const id = bridgeFamily;
    guarded(async () => {
      const tasks = (await libraryData()).filter(task => task.mapped_family_ids.includes(id));
      if (state.selected === id) $('family-detail').append(h('section', {class: 'card stack-sm'},
        h('h4', null, 'Related open-source tasks'),
        tasks.length ? tasks.map(task => referenceCard(task))
          : h('p', null, 'No catalog entry is mapped to this family yet.')));
    });
  }
  $(target).scrollIntoView({block: 'start'});
}

function referenceCard(task) {
  const details = h('details', {class: 'mini-card'}, h('summary', null, task.name));
  // Details and outbound links only appear after the exposure is on record.
  details.addEventListener('toggle', () => {
    if (!details.open || details.dataset.loaded) return;
    for (const id of task.mapped_family_ids) recordExposure('cards', id);
    details.dataset.loaded = 'true';
    const bilingualLine = pair => h('p', {'data-alternate': pair.zh}, pair.en);
    details.append(bilingualLine(task.classroom_to_job_gap_tested),
      bilingualLine(task.how_to_use_with_course2skill),
      h('p', {class: 'footnote'}, task.license_note),
      h('a', {href: task.url, target: '_blank', rel: 'noopener noreferrer'}, task.source_repo_or_paper));
  });
  return details;
}

async function renderLibrary() {
  const rev = ++libraryRevision;
  if (!$('library').open) return;
  await guarded(async () => {
    const all = await libraryData();
    if (rev !== libraryRevision) return;
    const category = $('library-category').value, family = $('library-family').value;
    const tasks = all.filter(task => (!category || task.category === category) &&
      (!family || task.mapped_family_ids.includes(family)));
    // Filtering links a named concept to these tasks, even before opening their descriptions.
    if (family && tasks.length) recordExposure('cards', family);
    mount($('library-rows'), tasks.length ? tasks.map(referenceCard) : 'No matching references.');
  });
}

function renderPickers() {
  const selected = $('bridge-picker').value, filter = $('library-family').value;
  const options = () => state.families.map(f => h('option', {value: f.edge_id}, familyName(f.edge_id)));
  mount($('bridge-picker'), options());
  if (state.byId.has(selected)) $('bridge-picker').value = selected;
  mount($('library-family'), h('option', {value: ''}, 'All families'), options());
  $('library-family').value = filter;
  renderBridge();
}

function renderScenarios(selected) {
  const cnRows = domesticEnabled && domestic ? domestic.communication_drills : [];
  mount($('role-scenario'), scenarios.map(s => h('option', {value: s.id}, humanize(s.id))),
    cnRows.map(entry => h('option', {value: entry.id}, localText(entry.title))));
  if (scenarios.some(s => s.id === selected) || cnRows.some(s => s.id === selected)) $('role-scenario').value = selected;
}

function renderDomestic() {
  $('cn-planning').hidden = !domesticEnabled;
  if (!domesticEnabled || !domestic) return;
  mount($('cn-planning'), h('p', null, localText(domestic.scope)),
    h('div', {class: 'calendar-grid'}, domestic.recruiting_calendar_radar.map(entry =>
      h('article', {class: 'mini-card'}, h('h4', null, localText(entry.window)), h('p', null, localText(entry.target))))),
    h('div', {class: 'button-row'}, domestic.communication_drills.map(entry =>
      h('button', {class: 'btn', onclick: () => {
        $('role-scenario').value = entry.id;
        resetInterview();
        $('role-message').focus();
      }}, localText(entry.title)))));
}

async function chooseDomestic(enabled, launch = false) {
  domesticEnabled = enabled;
  $('cn-toggle').checked = enabled;
  const selected = $('role-scenario').value;
  if (enabled && !domestic) {
    await guarded(async () => { domestic = await api('/api/overlays/cn_tech_quant_recruiting'); });
    if (!domestic) domesticEnabled = $('cn-toggle').checked = false;
  }
  if (domesticEnabled !== enabled) return;
  renderDomestic();
  renderScenarios(launch && enabled ? domestic.communication_drills[0].id : selected);
  resetInterview();
  if (launch) { go('practice'); $('role-message').focus(); }
}

function setUiLanguage(language) {
  state.uiLanguage = language;
  $('ui-language').value = language;
  document.documentElement.setAttribute('lang', language);
  if (typeof applyInterfaceLocale === 'function') applyInterfaceLocale(language);
  if (studio.family) selectCareer(studio.family.family_id);
  renderPickers();
  renderLibrary();
  renderDomestic();
  renderScenarios($('role-scenario').value);
  updateBrief();
}

function initBridge() {
  $('ui-language').addEventListener('change', event => setUiLanguage(event.target.value));
  $('bridge-add').addEventListener('click', () => {
    const family = state.byId.get($('bridge-picker').value);
    if (!family) return;
    bridgeConcepts.set(family.course_concept.id, [family.edge_id]);
    bridgeFamily = family.edge_id;
    renderBridge();
  });
  $('bridge-clear').addEventListener('click', () => { bridgeConcepts.clear(); renderBridge(); });
  $('bridge-debrief').addEventListener('click', () => revealBridge('debrief-panel'));
  $('bridge-diagnose').addEventListener('click', () => go('diagnose'));
  $('bridge-us').addEventListener('click', () => chooseDomestic(false, true));
  $('bridge-cn').addEventListener('click', () => chooseDomestic(true, true));
  $('cn-toggle').addEventListener('change', e => chooseDomestic(e.target.checked));
  $('library').addEventListener('toggle', renderLibrary);
  for (const id of ['library-category', 'library-family']) $(id).addEventListener('change', renderLibrary);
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
    bridgeConcepts.clear();
    for (const c of accepted.concepts) bridgeConcepts.set(c.concept_id, c.edge_ids);
    for (const id of accepted.unmapped_concept_ids) bridgeConcepts.set(id, []);
    setUiLanguage(handoff.ui_language);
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
          `Interface language in the handoff: ${state.uiLanguage}. Glossary settings are separate.`)),
      accepted.concepts.length ? h('div', {class: 'stack-sm'},
        h('h4', null, 'Concepts with a graph path'),
        h('div', {class: 'chips'}, accepted.concepts.map((c) => h('span', {class: 'chip'}, c.concept_id))),
        h('div', {class: 'button-row'}, h('button', {type: 'button', class: 'btn primary', onclick: () => {
          state.visible = new Set(edgeIds);
          state.quick = null;
          $('search-status').textContent = `Showing ${edgeIds.length} path${edgeIds.length === 1 ? '' : 's'} from the imported handoff.`;
          closeDrawers();
          renderFilters();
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

const SESSION_LLM = 'course2skill.llm.session.v1';
const PRESETS = {
  OpenAI: ['https://api.openai.com/v1', 'gpt-4o-mini'],
  DeepSeek: ['https://api.deepseek.com/v1', 'deepseek-chat'],
  'Qwen (DashScope)': ['https://dashscope.aliyuncs.com/compatible-mode/v1', 'qwen-plus'],
  'Moonshot Kimi': ['https://api.moonshot.cn/v1', 'moonshot-v1-8k'],
  'Zhipu GLM': ['https://open.bigmodel.cn/api/paas/v4', 'glm-4-plus'],
  OpenRouter: ['https://openrouter.ai/api/v1', 'openai/gpt-4o-mini'],
  Gemini: ['https://generativelanguage.googleapis.com/v1beta/openai', 'gemini-3.5-flash-lite'],
  'Local Ollama': ['http://localhost:11434/v1', 'qwen2.5'],
  Custom: ['', ''],
};
const DEFAULT_SETTINGS = {provider: 'Server default'};
let settings = DEFAULT_SETTINGS;
function readProviderSettings(raw) {
  const config = JSON.parse(raw);
  if (!config || typeof config !== 'object' || Array.isArray(config)) return DEFAULT_SETTINGS;
  const {provider, url, model, key = ''} = config;
  if (provider === 'Offline Coach' || provider === 'Server default') return {provider};
  if (typeof provider !== 'string' || !Object.hasOwn(PRESETS, provider) ||
      typeof url !== 'string' || !url.trim() || typeof model !== 'string' || !model.trim() ||
      typeof key !== 'string' || (key && (url.includes(key) || model.includes(key)))) return DEFAULT_SETTINGS;
  return {provider, url, model, key};
}
try { settings = readProviderSettings(sessionStorage.getItem(SESSION_LLM)); } catch (_) {}
let serverAgent = {configured: false};
let settingsRevision = 0;
let debriefRevision = 0;
let roleRevision = 0;
let scenarios = [];
let conversation = [];

function providerHeaders(config = settings) {
  if (config.provider === 'Server default') return {};
  if (config.provider === 'Offline Coach') return {'X-LLM-Mode': 'offline'};
  return {'X-LLM-Base-URL': config.url, 'X-LLM-Model': config.model, 'X-LLM-API-Key': config.key || ''};
}

function agentStatus() {
  const server = settings.provider === 'Server default';
  const live = server ? serverAgent.configured : settings.provider !== 'Offline Coach';
  $('agent-status').textContent = live ? 'Live LLM Agent · ' + (server ? serverAgent.model : settings.model) : 'Offline Coach Agent';
  $('agent-status').classList.toggle('online', live);
}

function formConfig() {
  const provider = $('agent-provider').value;
  if (!Object.hasOwn(PRESETS, provider)) return {provider};
  const url = $('agent-url').value.trim();
  const model = $('agent-model').value.trim();
  const key = $('agent-key').value.trim();
  if (!url || !model) throw new Error('Enter a base URL and a model ID.');
  if (key && (url.includes(key) || model.includes(key))) throw new Error('Keep the credential in the API key field.');
  return {provider, url, model, key};
}

function fillProvider(config) {
  const enabled = Object.hasOwn(PRESETS, config.provider);
  $('agent-provider').value = config.provider;
  const [url, model] = enabled ? PRESETS[config.provider] : ['', ''];
  $('agent-url').value = config.url ?? url;
  $('agent-model').value = config.model ?? model;
  $('agent-key').value = config.key || '';
  for (const id of ['agent-url', 'agent-model', 'agent-key']) $(id).disabled = !enabled;
  $('agent-test').disabled = config.provider === 'Offline Coach';
  settingsRevision++;
  $('agent-test-result').textContent = '';
}

async function testProvider() {
  const rev = ++settingsRevision;
  const result = $('agent-test-result');
  result.textContent = 'Connecting…';
  try {
    const data = await api('/api/agent/test-connection', {}, providerHeaders(formConfig()));
    if (rev === settingsRevision) result.textContent = 'Connected to ' + data.model + '.';
  } catch (error) {
    if (rev === settingsRevision) result.textContent = error.message;
  }
}

function saveProvider() {
  try {
    const config = formConfig();
    sessionStorage.setItem(SESSION_LLM, JSON.stringify(config));
    settings = config;
  } catch (error) {
    $('agent-test-result').textContent = error.message;
    return;
  }
  settingsRevision++;
  agentStatus();
  renderDebrief();
  resetInterview();
  closeDrawers();
}

function toolTrace(trace) {
  return h('details', {class: 'agent-trace'}, h('summary', null, term('coach_trace', 'Tool Trace')),
    trace.map(entry => h('details', null, h('summary', null, entry.tool + ' · ' + entry.source),
      h('pre', null, JSON.stringify(entry.result, null, 2)))));
}

function renderDebrief() {
  ++debriefRevision;
  const panel = $('debrief-panel');
  const family = state.byId.get(state.selected);
  panel.hidden = !family;
  panel.replaceChildren();
  if (!family) return;
  const drill = state.drill;
  const scored = drill?.cases.find(c => c.skill_family === family.edge_id && drill.marks[c.pair_id]?.feedback);
  const locked = drill?.pending || drill?.stage === 'administer' ||
    (drill?.cases.some(c => c.skill_family === family.edge_id) && !scored);
  panel.append(h('h3', null, term('debrief', 'Engineering diagnosis debrief')));
  if (locked) {
    panel.append(h('p', {class: 'notice'}, 'Finish submitting this diagnostic item first so uncued scoring stays uncontaminated.'));
    return;
  }
  const history = [];
  const answer = h('div', {class: 'stack', 'aria-live': 'polite'});
  const input = h('textarea', {id: 'debrief-input', rows: 4, maxlength: 4000,
    placeholder: 'What changed in production? How would you adapt the method and verify the result?'});
  const button = h('button', {class: 'btn primary', onclick: submit}, scored ? 'Debrief diagnosis' : 'Debrief in cued practice');
  panel.append(h('label', {for: 'debrief-input'}, 'Your practice diagnosis'), input,
    h('p', {class: 'footnote'}, 'Write a new diagnosis of this public case. Live mode sends this practice text to your provider.'),
    button, answer);
  async function submit() {
    const text = input.value.trim();
    if (!text) { input.focus(); return; }
    const rev = ++debriefRevision;
    const current = () => rev === debriefRevision;
    recordExposure('cards', family.edge_id);
    button.disabled = true;
    mount(answer, 'Reviewing your diagnosis…');
    await guarded(async () => {
      const result = await api('/api/agent/debrief', {family_id: family.edge_id, user_diagnosis: text,
        ...chosenWorkflow('debrief'),
        battery_id: scored ? drill.batteryId : null, scored_case_handle: scored?.case_id || null,
        ui_language: state.uiLanguage, cued_practice: !scored, history: history.slice(-12),
        bilingual_mode: $('toggle-bilingual').checked ? 'en_with_zh_glossary' : 'en_only'}, providerHeaders());
      if (!current()) return;
      history.push({role: 'user', content: text}, {role: 'assistant',
        content: (result.reply + ' ' + result.socratic_follow_up).slice(0, 4000)});
      if (input.value.trim() === text) input.value = '';
      mount(answer, reviewBadge(result), h('p', null, result.reply), RUBRIC.map(d => {
        const feedback = result.dimension_feedback[d];
        return h('div', {class: 'dimension'}, h('strong', null, term(d)),
          feedback.strong_points.length ? 'Mentioned: ' + feedback.strong_points.join(', ') : null,
          feedback.to_develop.length ? 'Develop: ' + feedback.to_develop.join(', ') : null,
          scored && feedback.anchor ? h('span', {class: 'anchor'}, feedback.anchor) : null);
      }), h('p', {class: 'quote'}, result.socratic_follow_up),
      result.legal_notice ? h('div', {class: 'notice legal'}, result.legal_notice) : null,
      h('p', {class: 'footnote'}, humanize(result.next_step.decision_type) + ' · ' +
        humanize(result.next_step.decision) + '. ' + result.next_step.basis), toolTrace(result.tool_trace));
    }, current);
    if (current()) {
      button.disabled = false;
      if (answer.textContent === 'Reviewing your diagnosis…') answer.replaceChildren();
    }
  }
}

function invalidateInterview() {
  roleRevision++;
  $('role-send').disabled = false;
}

function resetInterview() {
  chosenWorkflows.delete('roleplay');
  invalidateInterview();
  conversation = [];
  $('role-turns').replaceChildren();
  $('role-message').value = '';
  updateBrief();
}

function updateBrief() {
  const id = $('role-scenario').value;
  const cn = domesticEnabled && domestic?.communication_drills.find(s => s.id === id);
  const item = cn ? {brief: localText(cn.scenario)} : scenarios.find(s => s.id === id);
  $('role-brief').textContent = item?.brief || '';
  $('role-brief-notice').textContent = item?.legal_notice || '';
  $('role-brief-notice').hidden = !item?.legal_notice;
}

async function sendInterview() {
  const input = $('role-message');
  const text = input.value.trim();
  if (!text) { input.focus(); return; }
  const revision = ++roleRevision;
  const current = () => revision === roleRevision;
  $('role-send').disabled = true;
  await guarded(async () => {
    const result = await api('/api/agent/roleplay', {scenario_id: $('role-scenario').value,
      ...chosenWorkflow('roleplay'),
      ui_language: state.uiLanguage, persona: $('role-persona').value, user_message: text, history: conversation.slice(-12),
      directness: state.coach.directness, formality: state.coach.formality, international_overlay: state.overlay}, providerHeaders());
    if (!current()) return;
    if (input.value.trim() === text) input.value = '';
    conversation.push({role: 'user', content: text}, {role: 'assistant', content: result.stakeholder_reply});
    const side = result.coaching_feedback;
    const list = items => h('ul', {class: 'gap-list'}, items.map(t => h('li', null, t)));
    $('role-turns').append(h('article', {class: 'role-turn stack-sm'}, h('strong', null, 'You'), h('p', {'data-verbatim': true}, text),
      reviewBadge(result), h('strong', null, humanize($('role-persona').value)), h('p', {class: 'quote'}, result.stakeholder_reply),
      h('aside', {class: 'agent-sidebar stack-sm'}, h('h4', null, 'Coaching feedback'),
        side.strengths.length ? [h('strong', null, 'What worked'), list(side.strengths)] : null,
        h('strong', null, 'Sharper phrasing'), h('p', null, side.sharper_phrasing),
        h('strong', null, 'Clarity checks'), list(side.clarity_checks), h('small', null, side.assessment_scope)),
      result.legal_notice ? h('div', {class: 'notice legal'}, result.legal_notice) : null,
      copyButton([result.stakeholder_reply, ...side.strengths, side.sharper_phrasing, ...side.clarity_checks,
        side.assessment_scope].join('\n'), {legalNotice: result.legal_notice})));
  }, current);
  if (current()) $('role-send').disabled = false;
}

const MAJORS = {
  ds_math: ['DS / Math', 'DS / 数学'], cs_swe: ['CS / Software', 'CS / 软件工程'],
  econ_fin: ['Economics / Finance', '经济 / 量化金融'], ece_eng: ['ECE / Engineering', 'ECE / 工程'],
  bio_health: ['Bio / Health', '生物 / 医疗分析'],
};
const PLAN = ['Identify course assumptions', 'Trace production failure modes', 'Match open-source practice tasks', 'Generate the deliverable'];
const studio = {families: [], family: null, result: null, revision: 0};
const slideStudio = {visible: false, version: 0, timer: null, key: null, result: null, index: 0, busy: false};

function slideRequest() {
  return {family_id: studio.family.family_id, target_market: $('artifact-market').value,
    ui_language: state.uiLanguage, project_notes: $('artifact-notes').value.trim() || null};
}

function showDeckFormat(slides) {
  slideStudio.visible = slides;
  $('artifact-view-doc').setAttribute('aria-pressed', String(!slides));
  $('artifact-view-slides').setAttribute('aria-pressed', String(slides));
  $('artifact-slides').hidden = !slides;
  for (const id of ['artifact-document', 'artifact-type-wrap', 'artifact-generate', 'artifact-plan', 'workflow-memory']) {
    $(id).hidden = slides;
  }
  $('artifact-notes-wrap').hidden = !slides && $('artifact-type').value !== 'resume_star';
  if (slides) scheduleDeck();
  else {
    clearTimeout(slideStudio.timer);
    slideStudio.version++;
  }
}

function scheduleDeck(delay = 0) {
  clearTimeout(slideStudio.timer);
  const version = ++slideStudio.version;
  slideStudio.busy = true;
  $('slide-workspace').hidden = true;
  $('slide-retry').hidden = true;
  $('slide-status').textContent = 'Loading deck…';
  slideStudio.timer = setTimeout(() => requestDeck(version), delay);
}

async function requestDeck(version, instruction) {
  const context = slideRequest();
  const key = JSON.stringify(context);
  const body = instruction ? {deck: slideStudio.result.deck, instruction, ui_language: state.uiLanguage} : context;
  // A named target in a typed command overrides the currently displayed frame.
  if (instruction && !/\b(?:all|slide\s*-?\d+)\b|第\s*\d+\s*[页頁张]|全部|所有|全篇/i.test(instruction)) {
    body.slide_index = slideStudio.index + 1;
  }
  if (state.drill?.batteryId) body.battery_id = state.drill.batteryId;
  try {
    const result = await api('/api/agent/slides/' + (instruction ? 'refine' : 'generate'), body,
      instruction ? providerHeaders() : {});
    if (version !== slideStudio.version) return;
    if (instruction || key !== slideStudio.key || !slideStudio.result) {
      slideStudio.result = result;
      if (instruction && result.deck.target_market && result.deck.target_market !== context.target_market) {
        $('artifact-market').value = result.deck.target_market;
        resetArtifact(false);
      }
      slideStudio.key = JSON.stringify(slideRequest());
      slideStudio.index = instruction ? result.deck.revision_log.at(-1).slides[0] - 1 : 0;
    }
    if (studio.family.discipline === 'ds_math') recordExposure('cards', studio.family.family_id);
    $('slide-workspace').hidden = false;
    $('slide-retry').hidden = true;
    $('slide-status').textContent = '';
    if (instruction) {
      $('slide-instruction').value = '';
      $('slide-status').textContent = result.deck.revision_log.at(-1).mode === 'live_llm'
        ? 'Slide revised with your provider.' : 'Slide revised offline.';
    }
    renderSlide();
  } catch (error) {
    if (version !== slideStudio.version) return;
    if (error.status === 409 || !instruction) {
      $('slide-workspace').hidden = true;
      $('slide-retry').hidden = false;
    }
    $('slide-status').textContent = error.status === 409
      ? 'Finish or close the active diagnostic, then reload the deck.' : error.message;
  } finally {
    if (version === slideStudio.version) {
      slideStudio.busy = false;
      $('slide-controls').disabled = false;
    }
  }
}

function renderSlide() {
  const deck = slideStudio.result.deck;
  const slide = deck.slides[slideStudio.index];
  const select = index => { slideStudio.index = index; renderSlide(); };
  mount($('slide-tabs'), deck.slides.map((s, index) => h('button', {type: 'button',
    'aria-pressed': String(index === slideStudio.index), onclick: () => select(index)}, s.index + ' ' + s.stage_label)));
  $('slide-prev').disabled = slideStudio.index === 0;
  $('slide-next').disabled = slideStudio.index === deck.slides.length - 1;
  const loads = {low: 'Cognitive load · Low', moderate: 'Cognitive load · Moderate', high: 'Cognitive load · High'};
  const sourceUrls = new Set(studio.family.practice_tasks.map(task => task.url));
  mount($('slide-stage'),
    h('div', {class: 'deck-meta'}, h('span', null, 'PMRC'),
      h('span', {title: 'Estimated from visible text and bullet count.'}, loads[slide.cognitive_load]),
      h('span', {title: 'Technical content is grounded in the public pathway and its practice tasks.'}, 'Source Verified'),
      h('span', null, 'v' + deck.revision)),
    h('small', {class: 'deck-pathway'}, deck.title), h('h3', null, slide.title),
    h('p', {class: 'deck-message'}, slide.core_message),
    h('ul', null, slide.bullets.map(text => h('li', null, text))),
    slide.formula_or_invariant && h('code', {class: 'deck-formula', title: slide.formula_or_invariant},
      slide.display_notation || slide.formula_or_invariant),
    slide.sources.filter(source => sourceUrls.has(source.url)).map(source =>
      h('a', {class: 'deck-source', href: source.url, target: '_blank', rel: 'noopener noreferrer'}, source.name)));
  $('slide-notes-text').textContent = slide.speaker_notes;
}

function initSlideEditor() {
  $('artifact-view-doc').addEventListener('click', () => showDeckFormat(false));
  $('artifact-view-slides').addEventListener('click', () => showDeckFormat(true));
  $('slide-retry').addEventListener('click', () => scheduleDeck());
  $('slide-prev').addEventListener('click', () => { slideStudio.index--; renderSlide(); });
  $('slide-next').addEventListener('click', () => { slideStudio.index++; renderSlide(); });
  const refine = instruction => {
    if (!instruction || slideStudio.busy || !slideStudio.result) return;
    slideStudio.busy = true;
    $('slide-controls').disabled = true;
    $('slide-status').textContent = 'Revising slide…';
    requestDeck(++slideStudio.version, instruction);
  };
  for (const chip of document.querySelectorAll('#slide-controls [data-edit]')) {
    chip.addEventListener('click', () => refine(chip.dataset.edit));
  }
  $('slide-editor').addEventListener('submit', event => {
    event.preventDefault();
    refine($('slide-instruction').value.trim());
  });
  $('slide-copy').addEventListener('click', async () => {
    const text = slideStudio.result.marp_markdown;
    if (await copyText(text)) $('slide-status').textContent = 'Marp Markdown copied.';
    else {
      const field = h('textarea', {readonly: true, value: text, 'aria-label': 'Marp Markdown'});
      mount($('slide-status'), 'Select and copy the Markdown.', field);
      field.select();
    }
  });
  $('slide-marp').addEventListener('click', () => downloadMarkdown(slideStudio.result.marp_markdown,
    studio.family.family_id + '.md'));
  $('slide-beamer').addEventListener('click', () => downloadMarkdown(slideStudio.result.beamer_latex,
    studio.family.family_id + '.tex', 'application/x-tex'));
}
const studioText = (en, zh) => state.uiLanguage === 'zh-CN' ? zh : en;
const chosenWorkflows = new Map();
const chosenWorkflow = kind => chosenWorkflows.has(kind) ? {workflow_id: chosenWorkflows.get(kind)} : {};
let workflowRevision = 0;

function reviewBadge(result) {
  const review = result.critic_review;
  const workflow = result.workflow_used;
  if (!review || !workflow) return null;
  if ($('workflow-memory').open) loadWorkflows();
  return h('div', {class: 'review-strip'},
    dual('🧠 Workflow: ' + workflow.name_en, '🧠 工作流：' + workflow.name_zh), criticScorecard(review));
}

function criticScorecard(review) {
  if (!review?.criteria?.length) return null;
  const mark = value => value ? '✓' : '–';
  return h('details', {class: 'critic-card'}, h('summary', null,
      dual('✓ Senior Critic ' + review.score_after + '/4', '✓ 资深工程师评审 ' + review.score_after + '/4')),
      h('p', null, dual(review.summary_en, review.summary_zh)),
      h('strong', null, 'Draft → reviewed'), ' ' + review.score_before + '/4 → ' + review.score_after + '/4',
      h('ul', null, review.criteria.map(c => h('li', null, dual(c.label_en, c.label_zh),
        h('span', null, mark(c.before) + ' → ' + mark(c.after))))));
}

function downloadMarkdown(markdown, filename, mime = 'text/markdown') {
  const url = URL.createObjectURL(new Blob([markdown], {type: mime + ';charset=utf-8'}));
  const link = h('a', {href: url, download: filename});
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function applyWorkflow(row) {
  const kind = row.workflow_kind;
  if (kind === 'roleplay') {
    if (row.target_market === 'cn') await chooseDomestic(true, true);
    if (row.target_market === 'us') $('role-scenario').value = 'cpt_opt_timeline';
    resetInterview();
    chosenWorkflows.set(kind, row.id);
    $('role-message').focus();
  } else if (kind === 'debrief') {
    bridgeFamily = state.byId.has(studio.family.family_id) ? studio.family.family_id : state.byId.keys().next().value;
    chosenWorkflows.set(kind, row.id);
    revealBridge('debrief-panel');
  } else {
    if (row.discipline !== 'all' && studio.family.discipline !== row.discipline) {
      selectCareer(studio.families.find(f => f.discipline === row.discipline).family_id);
    }
    if (row.target_market !== 'any') $('artifact-market').value = row.target_market;
    $('artifact-type').value = kind;
    await generateArtifact(row.id);
  }
}

async function loadWorkflows() {
  const revision = ++workflowRevision;
  const status = $('workflow-status');
  status.textContent = 'Loading workflows…';
  try {
    const {workflows} = await api('/api/agent/workflows');
    if (revision !== workflowRevision) return;
    mount($('workflow-list'), workflows.map(row => {
      const url = '/api/agent/workflows/' + encodeURIComponent(row.id);
      const button = (name, action) => h('button', {class: 'btn small', type: 'button', onclick: async event => {
        const control = event.currentTarget || event.target;
        control.disabled = true;
        try { await action(); } catch (error) { status.textContent = error.message; }
        finally { control.disabled = false; }
      }}, name);
      const learned = row.source === 'online_induced';
      const market = {any: 'Any market', cn: 'China', us: 'United States'}[row.target_market];
      return h('article', {class: 'workflow-row'},
        h('header', null, h('strong', {'data-alternate': row.name_zh}, row.name_en), h('small', null, '×' + row.uses)),
        h('small', null, h('span', null, learned ? 'Learned' : 'Seeded'), ' · ',
          MAJORS[row.discipline] ? h('span', {'data-alternate': MAJORS[row.discipline][1]}, MAJORS[row.discipline][0])
            : h('span', null, 'All disciplines'), ' · ', h('span', null, market)),
        h('p', {'data-alternate': row.description_zh}, row.description_en),
        h('details', null, h('summary', null, 'Workflow steps'),
          h('ol', null, row.parameterized_steps_en.map((step, i) =>
            h('li', {'data-alternate': row.parameterized_steps_zh[i]}, step)))),
        h('div', {class: 'button-row'}, button('Apply Workflow', () => applyWorkflow(row)),
          button('Copy SKILL.md', async () => {
            const {markdown} = await api(url + '/skill');
            if (await copyText(markdown)) status.textContent = 'Skill copied.';
            else {
              const field = h('textarea', {readonly: true, value: markdown, 'aria-label': 'SKILL.md'});
              mount(status, field);
              field.select();
            }
          }), button('Download SKILL.md', async () => {
            const skill = await api(url + '/skill');
            downloadMarkdown(skill.markdown, skill.filename);
          }), learned ? button('Delete', async () => {
            await api(url, undefined, {}, 'DELETE');
            if (chosenWorkflows.get(row.workflow_kind) === row.id) chosenWorkflows.delete(row.workflow_kind);
            await loadWorkflows();
          }) : null));
    }));
    status.textContent = '';
  } catch (error) { if (revision === workflowRevision) status.textContent = error.message; }
}

function displayPlan(steps, done) {
  mount($('artifact-plan'), steps.map(step => h('li', {class: done ? 'done' : ''},
    h('span', {'aria-hidden': true}, done ? '✓' : '○'), step)));
}

function resetArtifact(refreshDeck = true) {
  studio.revision++;
  studio.result = null;
  $('artifact-review').replaceChildren();
  $('artifact-copy').disabled = $('artifact-download').disabled = true;
  $('artifact-generate').disabled = !studio.family;
  $('artifact-notes-wrap').hidden = !slideStudio.visible && $('artifact-type').value !== 'resume_star';
  if (slideStudio.visible && refreshDeck) scheduleDeck(350);
  $('artifact-status').textContent = '';
  const preview = {
    resume_star: ['Project note → evidence → editable resume bullet', '项目摘要 → 验证证据 → 可编辑简历草稿'],
    study_plan_7day: ['Daily tasks, practice resources and mock-interview checkpoints', '每日任务、实战资源与模拟面试'],
    interview_prep: ['Production pitfall, three follow-ups and two practice tasks', '生产失效模式、三个追问与两项实战任务'],
  };
  mount($('artifact-output'), h('div', {class: 'paper-placeholder'},
    h('span', {class: 'paper-fold', 'aria-hidden': true}, '↗'),
    h('h3', null, localText(studio.family.title)), h('p', null, studioText(...preview[$('artifact-type').value]))));
  displayPlan(PLAN, false);
}

function selectCareer(id) {
  const f = studio.families.find(row => row.family_id === id);
  if (!f) return;
  studio.family = f;
  const options = rows => rows.map(r => h('option', {value: r.family_id}, localText(r.title)));
  mount($('career-family'), options(studio.families.filter(r => r.discipline === f.discipline)));
  mount($('artifact-family'), options(studio.families));
  $('career-family').value = $('artifact-family').value = id;
  mount($('major-strip'), Object.entries(MAJORS).map(([key, labels]) =>
    h('button', {type: 'button', class: 'major-chip', 'aria-pressed': String(key === f.discipline),
      onclick: () => selectCareer(studio.families.find(r => r.discipline === key).family_id)}, studioText(...labels))));
  const courses = f.courses.filter(s => /[\u3400-\u9fff]/.test(s) === (state.uiLanguage === 'zh-CN'));
  mount($('career-courses'), courses.slice(0, 3).map(s => h('span', null, s)));
  const detail = $('career-showcase-detail');
  const card = (title, field) => h('div', null, h('h3', null, title), h('p', null, localText(f.assumption_delta[0][field])));
  const reveal = () => {
    if (f.discipline === 'ds_math') recordExposure('cards', id);
    mount(detail, card('Classroom assumption', 'textbook_assumption'), card('On the job', 'production_violation'));
  };
  if (f.discipline === 'ds_math') {
    mount(detail, h('button', {class: 'btn', onclick: reveal}, 'Reveal assumption card (cued practice)'));
  } else reveal();
  $('career-open').disabled = false;
  $('career-count').textContent = studioText('12 pathways · 5 disciplines', '12 条路径 · 5 个学科');
  resetArtifact();
}

function displayMarkdown(markdown, tasks) {
  const urls = new Set(tasks.map(t => t.url));
  const inline = line => line.split(/(\[[^\]\n]+\]\(https:\/\/[^)\s]+\)|\*\*[^*\n]+\*\*)/g).map(part => {
    const link = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
    if (link && urls.has(link[2])) return h('a', {href: link[2], target: '_blank', rel: 'noopener noreferrer'}, link[1]);
    if (/^\*\*[^*]+\*\*$/.test(part)) return h('strong', null, part.slice(2, -2));
    return part;
  });
  const blocks = [];
  let list;
  for (const line of markdown.split('\n')) {
    if (line.startsWith('- ')) {
      if (!list) { list = h('ul'); blocks.push(list); }
      list.append(h('li', null, inline(line.slice(2))));
      continue;
    }
    list = null;
    if (!line.trim()) continue;
    const heading = line.match(/^(#{1,3}) (.+)$/);
    if (heading) blocks.push(h('h' + (heading[1].length + 2), null, inline(heading[2])));
    else if (line.startsWith('> ')) blocks.push(h('blockquote', null, line.slice(2)));
    else blocks.push(h('p', null, inline(line)));
  }
  mount($('artifact-output'), blocks);
}

async function generateArtifact(workflowId) {
  resetArtifact();
  const revision = studio.revision;
  const f = studio.family;
  $('artifact-generate').disabled = true;
  $('artifact-status').textContent = studioText('Preparing your deliverable…', '正在生成交付稿…');
  const kind = $('artifact-type').value;
  const req = {family_id: f.family_id, discipline: f.discipline, artifact_type: kind,
    target_market: $('artifact-market').value, ui_language: state.uiLanguage};
  if (typeof workflowId === 'string') req.workflow_id = workflowId;
  if (kind === 'resume_star' && $('artifact-notes').value.trim()) req.user_project_notes = $('artifact-notes').value.trim();
  try {
    const result = await api('/api/agent/artifact', req, providerHeaders());
    if (revision !== studio.revision) return;
    studio.result = result;
    if (f.discipline === 'ds_math') recordExposure('cards', f.family_id);
    displayPlan(result.agent_plan, true);
    displayMarkdown(result.markdown, f.practice_tasks);
    mount($('artifact-review'), reviewBadge(result));
    $('artifact-copy').disabled = $('artifact-download').disabled = false;
    $('artifact-status').textContent = result.mode === 'live_llm'
      ? studioText('Generated with ', '生成模型：') + result.model : studioText('Generated offline', '已离线生成');
  } catch (error) {
    if (revision === studio.revision) $('artifact-status').textContent = error.status === 409
      ? studioText('Finish scoring this family before generating its artifact.', '请先完成该路径的诊断评分，再生成交付稿。') : error.message;
  } finally {
    if (revision === studio.revision) $('artifact-generate').disabled = false;
  }
}

async function initStudio() {
  $('workflow-memory').addEventListener('toggle', () => {
    if ($('workflow-memory').open) loadWorkflows();
  });
  try {
    studio.families = (await api('/api/graph/multi-major')).skill_families;
    selectCareer(studio.families.find(f => f.discipline === 'cs_swe').family_id);
  } catch (error) {
    $('career-catalog-status').textContent = 'Career catalog unavailable. Reload to try again.';
    return;
  }
  for (const id of ['career-family', 'artifact-family']) $(id).addEventListener('change', e => selectCareer(e.target.value));
  initSlideEditor();
  let lookupRevision = 0;
  $('studio-course-search').addEventListener('submit', async event => {
    event.preventDefault();
    const label = $('studio-course-label').value.trim();
    if (!label) return;
    const revision = ++lookupRevision;
    const output = $('studio-course-results');
    try {
      const result = await api('/api/graph/map-course', {label, discipline: 'all'});
      if (revision !== lookupRevision) return;
      const hits = result.transfer_families;
      if (!hits.length) {
        output.textContent = studioText('No mapped path for this course.', '这门课暂无匹配路径。');
        return;
      }
      selectCareer(hits[0].family_id);
      mount(output, hits.map(f => h('button', {type: 'button', class: 'major-chip',
        onclick: () => selectCareer(f.family_id)}, localText(f.title))));
    } catch (error) {
      if (revision === lookupRevision) output.textContent = error.message;
    }
  });
  $('studio-course-label').addEventListener('input', () => {
    lookupRevision++;
    $('studio-course-results').replaceChildren();
  });
  for (const id of ['artifact-type', 'artifact-market']) $(id).addEventListener('change', resetArtifact);
  $('artifact-notes').addEventListener('input', resetArtifact);
  $('career-open').addEventListener('click', () => { go('practice'); $('artifact-family').focus(); });
  $('artifact-rehearse').addEventListener('click', () => {
    $('roleplay-title').scrollIntoView({block: 'start'});
    $('role-scenario').focus({preventScroll: true});
  });
  $('artifact-generate').addEventListener('click', generateArtifact);
  $('artifact-copy').addEventListener('click', async () => {
    const markdown = studio.result?.markdown;
    if (!markdown) return;
    if (await copyText(markdown)) $('artifact-status').textContent = studioText('Markdown copied.', '已复制 Markdown。');
    else {
      const field = h('textarea', {readonly: true, rows: 4, value: markdown, 'aria-label': 'Markdown'});
      mount($('artifact-status'), studioText('Select and copy the Markdown.', '请选择并复制 Markdown。'), field);
      field.select();
    }
  });
  $('artifact-download').addEventListener('click', () => {
    const r = studio.result;
    if (!r) return;
    downloadMarkdown(r.markdown, r.family_id + '-' + r.artifact_type + '.md');
  });
}

/* ---------------------------------------------------------------- 4. counterfactual lab */

/* Nothing below runs, and no lab endpoint is requested, until the lab view first opens. */
const LAB_LEVELS = {L0: 'L0 Clean Textbook', L1: 'L1 Single Violation', L2: 'L2 Compound Failure', L3: 'L3 Null Control'};
const LAB_BANDS = {nominal: 'Nominal', moderate: 'Moderate', severe: 'Severe'};
const LAB_ACTIONS = {auto: 'Auto', apply_baseline: 'Apply Baseline', intervene: 'Intervene'};
const LAB_PICKS = [
  ['detected_violations', 'candidate_violations', 'Violations you detect'],
  ['proposed_interventions', 'candidate_interventions', 'Interventions to replay'],
  ['verification_checks', 'candidate_verifications', 'Checks before shipping'],
];
// Each process-reward dimension with its weight in the total.
const LAB_REWARDS = {
  concept_selection: ['Concept Selection', 0.15], assumption_abduction: ['Assumption Abduction', 0.30],
  intervention_repair: ['Intervention Repair', 0.35], executable_verification: ['Executable Verification', 0.20],
};
const LAB_STATES = {concept_gap: 'Concept Gap', assumption_transfer_gap: 'Assumption Transfer Gap',
  external_tooling_gap: 'External Tooling Gap'};
const LAB_POLICIES = {textbook_baseline: 'Textbook', over_cautious_heuristic: 'Over-Cautious',
  surface_cue_heuristic: 'Surface-Cue', delta_transfer_neurosymbolic: 'DeltaTransfer Neuro-Symbolic'};
const LAB_EVSI_POLICIES = {
  evsi_2step_lookahead: 'Loss-aware 2-step EVSI', evsi_1step_myopic: 'Myopic 1-step EVSI',
  entropy_greedy_tuned: 'Entropy greedy · tuned threshold', entropy_greedy: 'Entropy greedy · fixed threshold',
  near_first_fixed: 'Fixed near-first script', always_drill_heuristic: 'Always drill · no probe',
  random_probe: 'Random probes',
};
const LAB_SERIES = ['s1', 's2', 's3', 's4'];
const lab = {opened: false, wired: false, scenarios: [], discipline: 'all', level: 'L1', action: 'auto',
  sim: null, proof: null, picks: null, simRevision: 0, proofRevision: 0,
  step: null, trail: [], probes: new Map(), asymmetry: 1.5, evsiRevision: 0, summary: null};

/* English text whose Chinese wording came with the data. The locale layer swaps it in place. */
const dual = (en, zh) => h('span', {'data-alternate': zh}, en);
const figure = (text) => h('b', {'data-verbatim': true}, text);
const signed2 = (value) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(2)}`;

/* Simulator telemetry spans many orders of magnitude: four significant digits, or an exponent. */
function labNumber(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return value == null ? '—' : String(value);
  const size = Math.abs(value);
  const text = size !== 0 && (size >= 1e5 || size < 1e-3) ? value.toExponential(2) : String(Number(value.toPrecision(4)));
  return text.replace(/-/g, '−');
}

/* A 0-to-1 bar. Given a starting share, it animates from there to its value. */
function labMeter(value, label, from) {
  const share = (v) => `${(Math.max(0, Math.min(1, v)) * 100).toFixed(1)}%`;
  const fillBar = h('span', {style: `width:${share(from == null ? value : from)}`});
  if (from != null && from !== value) {
    requestAnimationFrame(() => {
      void fillBar.offsetWidth; // Commit the starting width so the change is animated.
      fillBar.style.width = share(value);
    });
  }
  return h('div', {class: 'lab-meter', role: 'meter', 'aria-label': label, 'aria-valuemin': 0, 'aria-valuemax': 1,
    'aria-valuenow': value.toFixed(3)}, fillBar);
}

const practiceContext = (body) => ({...body, ui_language: state.uiLanguage,
  ...(state.drill?.batteryId ? {battery_id: state.drill.batteryId} : {})});

function labLocked(locked) {
  const status = $('lab-status');
  status.hidden = !locked;
  if (locked) {
    mount(status, h('strong', null, 'The lab is closed while a diagnostic is open'),
      'Finish or close the active diagnostic, and score its case on this pathway, then run the simulation again. The lab names each pathway’s assumptions and repairs, so it would cue an uncued item.');
  }
}

function labFamilies() {
  return lab.scenarios.filter((row) => lab.discipline === 'all' || row.discipline === lab.discipline);
}

function renderLabControls() {
  mount($('lab-disciplines'),
    pill(dual('All', '全部'), lab.discipline === 'all', () => setLabDiscipline('all')),
    Object.entries(MAJORS).map(([key, [en, zh]]) => pill(dual(en, zh), lab.discipline === key, () => setLabDiscipline(key))));
  const families = labFamilies();
  const select = $('lab-family');
  // The first run uses a pathway with no diagnostic case, so opening the lab cues nothing.
  const fallback = families.find((row) => row.discipline !== 'ds_math') || families[0];
  const chosen = families.some((row) => row.family_id === select.value) ? select.value : fallback && fallback.family_id;
  mount(select, families.map((row) => h('option', {value: row.family_id, 'data-alternate': row.title_zh}, row.title_en)));
  if (chosen) select.value = chosen;
  mount($('lab-levels'), Object.entries(LAB_LEVELS).map(([level, label]) =>
    pill(label, lab.level === level, () => setLabLevel(level))));
}

function clearLabSimulation() {
  lab.simRevision++;
  lab.sim = lab.proof = null;
  $('lab-run').disabled = !$('lab-family').value;
  renderLabSimulation();
}

function setLabDiscipline(discipline) {
  lab.discipline = discipline;
  const before = $('lab-family').value;
  renderLabControls();
  if ($('lab-family').value !== before) clearLabSimulation();
}

/* A new level or severity reruns the pathway already on screen. A new pathway waits for Run. */
function rerunLab() {
  if (lab.sim || $('lab-run').disabled) runLabSimulation();
}

function setLabLevel(level) {
  lab.level = level;
  renderLabControls();
  rerunLab();
}

async function runLabSimulation() {
  const family = $('lab-family').value;
  if (!family) return;
  clearLabSimulation();
  const revision = lab.simRevision;
  const isCurrent = () => revision === lab.simRevision;
  $('lab-run').disabled = true;
  await guarded(async () => {
    try {
      const sim = await api('/api/lab/simulate', practiceContext({family_id: family, level: lab.level,
        severity: $('lab-severity').valueAsNumber, seed: 42}));
      if (!isCurrent()) return;
      lab.sim = sim;
      lab.proof = null;
      lab.picks = Object.fromEntries(LAB_PICKS.map(([field]) => [field, new Set()]));
      // A pathway with a diagnostic case has now shown its assumptions: cued practice.
      if (state.byId.has(sim.family_id)) recordExposure('cards', sim.family_id);
      labLocked(false);
    } catch (error) {
      if (!isCurrent() || error.status !== 409) throw error;
      lab.sim = lab.proof = null;
      labLocked(true);
    }
    renderLabSimulation();
  }, isCurrent);
  if (isCurrent()) $('lab-run').disabled = false;
}

function labSignals() {
  const before = lab.sim.ground_truth.diagnostic_signals;
  const after = (lab.proof && lab.proof.diagnostic_signals_after) || {};
  return h('div', {class: 'lab-signals'}, Object.entries(before).map(([key, value]) => {
    const moved = key in after && labNumber(after[key]) !== labNumber(value);
    return h('div', {class: `lab-signal${moved ? ' moved' : ''}`}, h('code', null, key),
      h('span', {'data-verbatim': true}, h('b', null, labNumber(value)),
        moved ? [' → ', h('b', null, labNumber(after[key]))] : null));
  }));
}

function renderLabSimulation() {
  const sim = lab.sim;
  $('lab-proof').replaceChildren();
  if (!sim) {
    $('lab-workbench').replaceChildren();
    mount($('lab-telemetry'), h('div', {class: 'empty'},
      'Choose a pathway and a mutation level, then run the simulation to see its telemetry.'));
    return;
  }
  const truth = sim.ground_truth;
  const scenario = lab.scenarios.find((row) => row.family_id === sim.family_id);
  const metric = () => h('span', {class: 'footnote'}, dual(truth.metric_name_en, truth.metric_name_zh),
    h('span', {'data-verbatim': true}, ` · ${truth.metric_unit}`));
  const kpi = (label, value, extra) => h('div', {class: 'lab-kpi'},
    h('span', {class: 'lab-kpi-label'}, label), h('b', {class: 'lab-kpi-value', 'data-verbatim': true}, labNumber(value)),
    metric(), extra);
  const band = truth.failure_severity_band;
  mount($('lab-telemetry'),
    h('div', {class: 'lab-run-head'},
      h('h4', null, 'Live numerical telemetry'),
      h('strong', null, scenario ? dual(scenario.title_en, scenario.title_zh) : sim.title),
      h('span', {class: 'badge'}, LAB_LEVELS[sim.level]),
      h('span', {class: 'badge synthetic', 'data-verbatim': true}, `seed ${sim.seed} · severity ${fmt2(sim.severity)}`)),
    h('p', null, dual(sim.prompt_en, sim.prompt_zh)),
    h('div', {class: 'lab-kpis'},
      kpi('Textbook Naive Estimate', truth.textbook_naive_estimate),
      kpi('Production Ground Truth', truth.production_ground_truth),
      kpi('Failure Delta', truth.failure_delta, h('span', {class: `lab-band ${band}`},
        icon(band === 'nominal' ? 'check' : 'alert'), LAB_BANDS[band] || humanize(band)))),
    h('div', {class: 'stack-sm'},
      h('h4', null, 'Diagnostic signals'),
      h('div', {id: 'lab-signal-grid'}, labSignals()),
      h('p', {class: 'footnote'}, 'Raw simulator telemetry for this seeded run. After a verified repair, each changed signal shows its value before and after.')),
    h('div', {class: 'lab-assumption'},
      h('h4', null, 'Textbook assumption and formula'),
      h('p', null, dual(sim.textbook_assumption_en, sim.textbook_assumption_zh)),
      h('code', {class: 'lab-formula'}, sim.textbook_formula_latex)));

  const choices = ([field, candidates, legend]) => h('fieldset', {class: 'lab-choice'}, h('legend', null, legend),
    sim[candidates].map((option) => h('label', {class: 'lab-check'},
      h('input', {type: 'checkbox', onchange: (event) => {
        if (event.target.checked) lab.picks[field].add(option.id); else lab.picks[field].delete(option.id);
        clearLabProof();
      }}),
      dual(option.label_en, option.label_zh))));
  mount($('lab-workbench'),
    h('h4', null, 'Diagnosis and counterfactual repair workbench'),
    h('div', {class: 'lab-choices'}, LAB_PICKS.map(choices)),
    h('div', {class: 'button-row'},
      h('span', {class: 'filter-label', id: 'lab-action-label'}, 'Action'),
      h('div', {class: 'segmented', role: 'radiogroup', 'aria-labelledby': 'lab-action-label'},
        Object.entries(LAB_ACTIONS).map(([value, label]) => h('label', null,
          h('input', {type: 'radio', name: 'lab-action', checked: lab.action === value, onchange: () => {
            lab.action = value;
            clearLabProof();
          }}),
          h('span', null, label)))),
      h('button', {type: 'button', id: 'lab-verify', class: 'btn primary', onclick: verifyLabRepair},
        'Verify Repair in Live Simulator')),
    h('p', {class: 'footnote'},
      'Auto intervenes only when you select an intervention. The selected interventions are replayed on the same random draws, so the change in error is the effect of your repair alone.'));
}

function clearLabProof() {
  lab.proofRevision++;
  if (!lab.proof) return;
  lab.proof = null;
  renderLabProof();
}

async function verifyLabRepair() {
  const sim = lab.sim;
  if (!sim) return;
  const [simRevision, proofRevision] = [lab.simRevision, ++lab.proofRevision];
  const isCurrent = () => simRevision === lab.simRevision && proofRevision === lab.proofRevision;
  $('lab-verify').disabled = true;
  await guarded(async () => {
    try {
      const proof = await api('/api/lab/evaluate', practiceContext({
        family_id: sim.family_id, level: sim.level, severity: sim.severity, seed: sim.seed,
        action_decision: lab.action,
        ...Object.fromEntries(LAB_PICKS.map(([field]) => [field, [...lab.picks[field]]]))}));
      if (!isCurrent()) return;
      lab.proof = proof;
      labLocked(false);
      renderLabProof();
    } catch (error) {
      if (!isCurrent() || error.status !== 409) throw error;
      labLocked(true);
    }
  }, isCurrent);
  if (simRevision === lab.simRevision) $('lab-verify').disabled = false;
}

function renderLabProof() {
  mount($('lab-signal-grid'), labSignals());
  const proof = lab.proof;
  if (!proof) {
    $('lab-proof').replaceChildren();
    return;
  }
  const untouched = proof.expected_action === 'apply_baseline';
  const verdict = proof.false_alarm
    ? h('span', {class: 'badge warn'}, icon('alert'), 'False alarm: no assumption was violated in this run')
    : untouched ? h('span', {class: 'badge good'}, icon('check'), 'Baseline kept: no assumption was violated in this run')
      : proof.intervention_repaired ? h('span', {class: 'badge good'}, icon('check'), 'Repair verified on this run')
        : h('span', {class: 'badge'}, 'Error not yet repaired');
  const cell = (label, value) => h('div', null, h('span', {class: 'lab-kpi-label'}, label),
    h('b', {class: 'lab-kpi-value', 'data-verbatim': true}, value));
  const total = proof.total_process_reward;
  mount($('lab-proof'),
    h('div', {class: 'lab-proof-card'},
      h('div', {class: 'card-head'}, h('h4', null, 'Executable repair proof'), verdict),
      h('div', {class: 'lab-before-after'},
        cell('Error Before', labNumber(proof.error_before)), icon('arrow'),
        cell('Error After', labNumber(proof.error_after)), cell('Repair ratio', fmt2(proof.repair_ratio))),
      labMeter(proof.repair_ratio, 'Repair ratio', 0),
      h('p', null, dual(proof.feedback_en, proof.feedback_zh)),
      h('p', {class: 'footnote'}, dual(proof.explanation_en, proof.explanation_zh))),
    h('div', {class: 'lab-proof-card'},
      h('div', {class: 'card-head'}, h('h4', null, 'Four-dimension process reward'),
        h('span', {class: 'badge synthetic'}, 'Scores one simulated run, not a person')),
      Object.entries(LAB_REWARDS).map(([key, [label, weight]]) => h('div', {class: 'lab-meter-row'},
        h('span', null, label, h('span', {class: 'muted', 'data-verbatim': true}, ` × ${fmt2(weight)}`)),
        labMeter(proof.process_rewards[key], label, 0), figure(fmt2(proof.process_rewards[key])))),
      h('div', {class: 'lab-meter-row total'}, h('span', null, 'Total PRV score'),
        labMeter(total, 'Total PRV score', 0), figure(fmt2(total))),
      h('p', {class: 'footnote'}, 'The total is the weighted sum of the four dimensions, each from 0 to 1.')));
}

/* ---- sequential EVSI belief lab ---- */

const labRatio = (value) => `${value.toFixed(2)}x`;

function buildLabEvsi() {
  mount($('lab-evsi'),
    h('div', {class: 'lab-evsi-top'},
      h('div', {class: 'stack-sm'},
        h('h4', null, 'Posterior belief over three latent gaps'),
        h('div', {id: 'lab-belief', class: 'stack-sm'}),
        h('p', {id: 'lab-trail', class: 'chips'})),
      h('div', {class: 'stack-sm'},
        h('div', {class: 'lab-kpi'}, h('span', {class: 'lab-kpi-label'}, 'Shannon entropy (bits)'),
          h('b', {class: 'lab-kpi-value', id: 'lab-entropy', 'data-verbatim': true}, '—')),
        h('div', {class: 'slider-row'},
          h('label', {for: 'lab-asymmetry'}, 'Loss asymmetry'),
          h('input', {type: 'range', id: 'lab-asymmetry', min: 1, max: 3, step: 0.25, value: lab.asymmetry,
            oninput: (event) => { $('lab-asymmetry-out').textContent = labRatio(event.target.valueAsNumber); },
            onchange: (event) => {
              lab.asymmetry = event.target.valueAsNumber;
              guarded(() => stepLabEvsi());
            }}),
          h('output', {id: 'lab-asymmetry-out', for: 'lab-asymmetry', 'data-verbatim': true}, labRatio(lab.asymmetry))),
        h('p', {id: 'lab-penalties', class: 'footnote'}))),
    h('div', {id: 'lab-decisions', class: 'stack'}),
    h('div', {class: 'lab-probe-row'},
      h('label', {for: 'lab-probe'}, 'Probe to answer'),
      h('select', {id: 'lab-probe', class: 'lab-select', onchange: renderLabProbeChance}),
      h('span', {id: 'lab-probe-chance', class: 'footnote'})),
    h('div', {class: 'button-row'},
      h('button', {type: 'button', class: 'btn primary', id: 'lab-pass', onclick: () => answerLabProbe('pass')}, 'Simulate Probe Pass'),
      h('button', {type: 'button', class: 'btn', id: 'lab-fail', onclick: () => answerLabProbe('fail')}, 'Simulate Probe Fail'),
      h('button', {type: 'button', class: 'btn', id: 'lab-reset', onclick: () => {
        lab.trail = [];
        guarded(() => stepLabEvsi());
      }}, 'Reset Posterior')),
    h('p', {class: 'footnote'},
      'Pass probabilities, probe costs, and losses are design assumptions you can inspect in the source. They are not estimated from learners, and no action is credited with a learning effect.'));
}

/* One stateless turn. The server rebuilds the posterior from the design prior and the answers so far. */
async function stepLabEvsi(probe, outcome) {
  const revision = ++lab.evsiRevision;
  const body = {history: lab.trail.map(({probe_id, outcome: answered}) => ({probe_id, outcome: answered})),
    depth: 2, asymmetry_ratio: lab.asymmetry, ui_language: state.uiLanguage};
  if (probe) Object.assign(body, {last_probe_id: probe, last_outcome: outcome});
  for (const id of ['lab-pass', 'lab-fail', 'lab-reset']) $(id).disabled = true;
  try {
    const step = await api('/api/lab/evsi-step', body);
    if (revision !== lab.evsiRevision) return;
    const previous = lab.step && lab.step.belief;
    lab.step = step;
    lab.trail = step.history.map(({probe_id, outcome: answered}) => ({probe_id, outcome: answered}));
    for (const design of step.available_probes) lab.probes.set(design.id, design);
    renderLabEvsi(previous);
  } finally {
    if (revision === lab.evsiRevision) {
      $('lab-reset').disabled = false;
      $('lab-pass').disabled = $('lab-fail').disabled = !(lab.step && lab.step.available_probes.length);
    }
  }
}

function answerLabProbe(outcome) {
  const probe = $('lab-probe').value;
  if (probe) guarded(() => stepLabEvsi(probe, outcome));
}

function labDecisionName(id) {
  const probe = lab.probes.get(id);
  return probe ? dual(probe.label_en, probe.label_zh) : h('span', null, LABELS[id] || humanize(id));
}

function renderLabProbeChance() {
  const row = lab.step && lab.step.entropy_recommendation.probe_rankings.find((r) => r.probe_id === $('lab-probe').value);
  mount($('lab-probe-chance'), row ? [h('span', null, 'Chance of a pass under the current belief'), ' ', figure(fmt2(row.p_pass)),
    ' · ', h('span', null, 'Probe cost'), ' ', figure(fmt2(row.cost))] : null);
}

function renderLabEvsi(previous) {
  const step = lab.step;
  const evsi = step.evsi_recommendation;
  const entropy = step.entropy_recommendation;
  mount($('lab-belief'), Object.entries(LAB_STATES).map(([key, label]) => h('div', {class: 'lab-meter-row'},
    h('span', null, label), labMeter(step.belief[key], label, previous ? previous[key] : null),
    figure(fmt3(step.belief[key])))));
  $('lab-entropy').textContent = fmt3(step.entropy_bits);
  mount($('lab-trail'), lab.trail.length
    ? lab.trail.map((turn, index) => h('span', {class: 'chip'}, `${index + 1}. `, labDecisionName(turn.probe_id), ' · ',
      h('span', null, turn.outcome === 'pass' ? 'Pass' : 'Fail')))
    : h('span', {class: 'footnote'}, 'No probe answered yet. The bars show the design prior.'));
  // The penalty of a wrong action under each true state, read off the loss matrix in use.
  const penalties = Object.keys(LAB_STATES).map((_, index) => Math.max(...Object.values(step.loss_matrix).map((row) => row[index])));
  mount($('lab-penalties'), h('span', null, 'Penalty for a wrong action'), ': ',
    Object.values(LAB_STATES).map((label, index) => [index ? ' · ' : '', h('span', null, label), ' ', figure(fmt2(penalties[index]))]));

  const card = (title, tone, recommendation, metrics) => {
    const probing = recommendation.decision_type === 'probe';
    return h('section', {class: `lab-policy ${tone}`},
      h('h4', null, title),
      h('div', {class: 'lab-decision'},
        h('span', {class: `badge${probing ? ' accent' : ''}`}, icon(probing ? 'search' : 'arrow'), probing ? 'Ask a probe' : 'Stop and act'),
        h('strong', null, labDecisionName(recommendation.decision))),
      h('dl', {class: 'lab-metrics'}, metrics.map(([name, value]) => [h('dt', null, name), h('dd', {'data-verbatim': true}, value)])));
  };
  const gain = entropy.probe_rankings[0];
  mount($('lab-decisions'),
    h('div', {class: 'split'},
      card('Loss-Aware 2-Step EVSI', 'evsi', evsi, [
        ['Expected loss if acting now', fmt3(evsi.terminal_risk_now)],
        ['Expected total risk on the chosen path', fmt3(evsi.expected_total_risk)],
        ['Net value of the best probe after its cost', signed3(evsi.net_value_of_probing)]]),
      card('Shannon Entropy Greedy', 'entropy', entropy, [
        ['Entropy now (bits)', fmt3(entropy.entropy_bits)],
        ['Stopping threshold (bits)', fmt2(entropy.entropy_threshold_bits)],
        ['Largest expected information gain (bits)', gain ? fmt3(gain.shannon_eig) : '—']])),
    step.policies_disagree
      ? h('div', {class: 'notice lab-disagree', role: 'status'},
        h('strong', null, icon('alert'), 'Policy disagreement'),
        dual(step.disagreement_rationale_en, step.disagreement_rationale_zh))
      : h('div', {class: 'notice'}, h('strong', null, 'The two policies agree at this belief'),
        dual(step.disagreement_rationale_en, step.disagreement_rationale_zh)));

  const select = $('lab-probe');
  const suggested = [evsi, entropy].find((r) => r.decision_type === 'probe');
  mount(select, step.available_probes.map((design) =>
    h('option', {value: design.id, 'data-alternate': design.label_zh}, design.label_en)));
  if (step.available_probes.length) select.value = suggested ? suggested.decision : step.available_probes[0].id;
  select.disabled = !step.available_probes.length;
  renderLabProbeChance();
}

/* ---- reproducible ablation summary ---- */

function labInterval([low, high]) {
  return `[${signed3(low)}, ${signed3(high)}]`;
}

function renderLabSummary() {
  const summary = lab.summary;
  const bench = summary.counterfactual_benchmark;
  const evsi = summary.sequential_evsi_ablation;
  const stress = evsi.misspecification_stress_test;
  const agents = Object.keys(LAB_POLICIES).filter((key) => bench.agents[key]);
  const ours = evsi.policies.evsi_2step_lookahead;
  const tuned = evsi.paired_comparisons.evsi_2step_lookahead_vs_entropy_greedy_tuned;
  const policyName = (key) => LAB_EVSI_POLICIES[key] || humanize(key);
  const episodes = evsi.episodes.toLocaleString('en-US');
  $('lab-provenance').textContent = summary.provenance;

  const tile = (label, value, ...notes) => h('div', {class: 'lab-kpi'}, h('span', {class: 'lab-kpi-label'}, label),
    h('b', {class: 'lab-kpi-value', 'data-verbatim': true}, value), notes.map((note) => h('span', {class: 'footnote'}, note)));
  const noted = (label, value) => [h('span', null, label), ' ', h('span', {'data-verbatim': true}, value)];
  const tiles = h('div', {class: 'lab-kpis four'},
    tile('Executable simulator tasks', String(bench.task_count),
      noted('Pathways × levels', `${bench.pathway_count} × ${bench.task_count / bench.pathway_count}`),
      noted('Seed and severity', `${bench.seed} · ${fmt2(bench.severity)}`)),
    tile('Mutated score · DeltaTransfer reference policy', fmt3(bench.agents.delta_transfer_neurosymbolic.mean_mutated_score),
      noted('Textbook reference policy', fmt3(bench.agents.textbook_baseline.mean_mutated_score))),
    tile('Paired synthetic episodes', episodes,
      noted('Seeds', String(evsi.seeds.length)), noted('Probes allowed per episode', String(evsi.max_probes))),
    tile('Mean total risk · 2-step EVSI', fmt3(ours.mean_total_risk),
      noted('95% interval', `[${fmt3(ours.total_risk_ci95[0])}, ${fmt3(ours.total_risk_ci95[1])}]`),
      noted('Paired difference from tuned entropy', `${signed3(tuned.mean_risk_difference)} ${labInterval(tuned.paired_bootstrap_ci95)}`)));

  const unit = {min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1]};
  const scoreRows = (field, measure) => agents.map((key, index) => {
    const value = bench.agents[key][field];
    return {
      name: LAB_POLICIES[key],
      label: [h('span', {class: 'lab-series'}, h('span', {class: `swatch bar ${LAB_SERIES[index]}`}), h('b', null, LAB_POLICIES[key]))],
      aria: `${LAB_POLICIES[key]}. ${measure} ${fmt3(value)}.`,
      plot: {bars: [{from: 0, to: value, tone: LAB_SERIES[index]}]},
      values: [h('span', null, figure(fmt3(value)))],
      tip: [{tone: LAB_SERIES[index], value: fmt3(value), label: measure}],
    };
  });
  const benchChart = chartFigure({
    title: `DeltaTransfer-Bench · four reference policies on ${bench.task_count} simulator tasks`,
    badge: h('span', {class: 'badge synthetic', 'data-verbatim': true}, bench.provenance),
    subtitle: 'Scripted reference policies that read simulator telemetry. They are not learners or language models. Higher is better on both measures.',
    scale: unit, axisTitle: 'Score (0 to 1)',
    legend: agents.map((key, index) => h('span', null, h('span', {class: `swatch bar ${LAB_SERIES[index]}`}), LAB_POLICIES[key])),
    rows: [
      {divider: 'Mutated score · mean process reward on L1 and L2 tasks'},
      ...scoreRows('mean_mutated_score', 'Mutated score'),
      {divider: 'L3 specificity · share of null controls left unchanged'},
      ...scoreRows('L3_specificity', 'L3 specificity')],
  });
  const benchTable = h('details', null, h('summary', null, 'Table view · all benchmark columns'),
    h('div', {class: 'table-wrap'}, h('table', null,
      h('thead', null, h('tr', null, h('th', null, 'Reference policy'),
        ['L0 clean', 'L1 single', 'L2 compound', 'Mutated score [95% interval]', 'L3 specificity', 'Gap L0 − mutated',
          'Abduction F1', 'Repair rate'].map((head) => h('th', {class: 'num'}, head)))),
      h('tbody', null, agents.map((key) => {
        const row = bench.agents[key];
        const [low, high] = row.pathway_bootstrap_ci95.mean_mutated_score;
        return h('tr', null, h('td', null, LAB_POLICIES[key]),
          [fmt3(row.L0_score), fmt3(row.L1_score), fmt3(row.L2_score),
            `${fmt3(row.mean_mutated_score)} [${fmt3(low)}, ${fmt3(high)}]`, fmt3(row.L3_specificity),
            signed3(row.delta_cf), fmt3(row.abduction_f1), fmt3(row.intervention_repair_rate)]
            .map((text) => h('td', {class: 'num', 'data-verbatim': true}, text)));
      })))),
    h('p', {class: 'footnote'}, 'Intervals resample the pathways and describe variation across pathways on this synthetic battery.'));

  const ranked = evsi.policies_ranked_by_mean_total_risk;
  const ceiling = Math.max(1, Math.ceil(Math.max(...ranked.map((key) => evsi.policies[key].total_risk_ci95[1])) * 4) / 4);
  const riskScale = {min: 0, max: ceiling, ticks: Array.from({length: ceiling * 4 + 1}, (_, index) => index / 4)};
  const riskChart = chartFigure({
    title: `Sequential EVSI ablation · mean total risk over ${episodes} paired episodes`,
    badge: h('span', {class: 'badge synthetic', 'data-verbatim': true}, evsi.provenance),
    subtitle: 'Total risk is the terminal decision loss plus probe cost. Lower is better. Whiskers are 95% bootstrap intervals over simulated learners.',
    scale: riskScale, axisTitle: 'Mean total risk (loss units)',
    rows: ranked.map((key) => {
      const row = evsi.policies[key];
      const [low, high] = row.total_risk_ci95;
      return {
        name: policyName(key),
        label: [h('b', null, policyName(key))],
        aria: `${policyName(key)}. Mean total risk ${fmt3(row.mean_total_risk)}, 95% interval ${fmt3(low)} to ${fmt3(high)}.`,
        plot: {bars: [{from: 0, to: row.mean_total_risk, tone: 'on'}],
          marks: [{value: row.mean_total_risk, interval: [low, high], y: '50%', tone: 'ink', dot: false}]},
        values: [h('span', {'data-verbatim': true}, h('b', null, fmt3(row.mean_total_risk)), ` [${fmt3(low)}, ${fmt3(high)}]`),
          h('span', null, h('span', null, 'Probes used'), ' ', h('span', {'data-verbatim': true}, fmt2(row.mean_probes_used)))],
        tip: [{tone: 'near', value: fmt3(row.mean_total_risk), label: 'Mean total risk'},
          {value: fmt3(row.mean_terminal_loss), label: 'Terminal decision loss'},
          {value: fmt3(row.mean_probe_cost), label: 'Probe cost'},
          {value: fmt3(row.misdiagnosis_rate), label: 'Misdiagnosis rate'}],
      };
    }),
  });
  const pairedTable = h('div', {class: 'table-wrap'}, h('table', null,
    h('caption', {class: 'footnote lab-caption'},
      'Paired comparisons on the same simulated learners: 2-step EVSI minus the named policy. A negative difference favors 2-step EVSI.'),
    h('thead', null, h('tr', null, h('th', null, 'Compared with'), h('th', {class: 'num'}, 'Mean risk difference [95% interval]'),
      h('th', {class: 'num'}, 'Probes saved'), h('th', null, 'Reading'))),
    h('tbody', null, Object.entries(evsi.paired_comparisons).map(([name, row]) => {
      const [low, high] = row.paired_bootstrap_ci95;
      return h('tr', null, h('td', null, policyName(name.replace('evsi_2step_lookahead_vs_', ''))),
        h('td', {class: 'num', 'data-verbatim': true}, `${signed3(row.mean_risk_difference)} ${labInterval([low, high])}`),
        h('td', {class: 'num', 'data-verbatim': true}, signed2(row.probes_saved)),
        h('td', null, low <= 0 && high >= 0 ? 'Interval includes zero: not separated'
          : high < 0 ? 'Interval below zero: lower risk for 2-step EVSI' : 'Interval above zero: higher risk for 2-step EVSI'));
    }))));

  const stressPolicies = Object.keys(stress.true_model_exact_expected_total_risk);
  const stressTable = h('div', {class: 'table-wrap'}, h('table', null,
    h('caption', {class: 'footnote lab-caption'},
      'Misspecification stress test: exact expected total risk when simulated learners depart from the model every policy plans with. The lowest value in each row is bold.'),
    h('thead', null, h('tr', null, h('th', {class: 'num'}, 'Model shift'),
      stressPolicies.map((key) => h('th', {class: 'num'}, policyName(key))),
      h('th', {class: 'num'}, 'Regret of 2-step EVSI from the wrong model'))),
    h('tbody', null, stress.shifts.map((shift, index) => {
      const values = stressPolicies.map((key) => stress.true_model_exact_expected_total_risk[key][index]);
      const lowest = Math.min(...values);
      return h('tr', null, h('td', {class: 'num', 'data-verbatim': true}, fmt2(shift)),
        values.map((value) => h('td', {class: 'num', 'data-verbatim': true}, value === lowest ? h('b', null, fmt3(value)) : fmt3(value))),
        h('td', {class: 'num', 'data-verbatim': true}, fmt3(stress.evsi_2step_lookahead_misspecification_regret[index])));
    }))));

  mount($('lab-ablation'),
    h('p', {class: 'card-lead'}, summary.epistemic_notice),
    tiles, benchChart, benchTable, riskChart, pairedTable, stressTable,
    h('details', null, h('summary', null, 'Method limits'),
      h('ul', {class: 'lab-limits'}, evsi.limitations.map((item) => h('li', null, item)),
        h('li', null, stress.perturbation_definition))),
    h('p', {class: 'footnote'}, h('span', null, 'Reproduce with'), ' ', h('code', null, 'python -m eval.run_conference_ablation'),
      ' · ', h('span', null, 'Summary source'), ' ', h('code', null, summary.source)));
}

async function loadLabSummary() {
  lab.summary = await api('/api/lab/benchmark-summary');
  renderLabSummary();
}

async function loadLabCatalog() {
  lab.scenarios = (await api('/api/lab/scenarios')).scenarios;
  renderLabControls();
  await runLabSimulation();
}

function wireLab() {
  lab.wired = true;
  buildLabEvsi();
  renderLabSimulation();
  $('lab-run').addEventListener('click', runLabSimulation);
  $('lab-family').addEventListener('change', clearLabSimulation);
  $('lab-severity').addEventListener('input', (event) => {
    $('lab-severity-out').textContent = fmt2(event.target.valueAsNumber);
  });
  $('lab-severity').addEventListener('change', rerunLab);
}

/* First visit to the lab view: request the catalog, one simulation, the prior, and the summary. */
async function openLab() {
  if (lab.opened) return;
  lab.opened = true;
  if (!lab.wired) wireLab();
  await guarded(async () => {
    try {
      await Promise.all([loadLabCatalog(), stepLabEvsi(), loadLabSummary()]);
    } catch (error) {
      lab.opened = false; // Returning to the view tries again.
      throw error;
    }
  });
}

/* ---------------------------------------------------------------- 5. career copilot */

const copilot = {wired: false, busy: false, workspaces: [], active: null, history: []};
const markets = {global: 'Global', cn: 'China', us: 'United States'};
const copilotPrompts = [
  ['Econometrics → China quant recruiting blind spots, STAR and a 7-day plan', 'econ_fin', 'cn'],
  ['Distributed systems → Interview deep-dive, counterfactual test and a 4-slide deck', 'cs_swe', 'global'],
  ['ML preprocessing → Resume STAR upgrade and open-source benchmarks', 'ds_math', 'global'],
];
const toolLabels = {
  map_course_to_pathways: 'Map course pathways', inspect_assumption_deltas: 'Inspect production assumptions',
  match_open_source_benchmarks: 'Match open-source benchmarks', analyze_jd_and_resume_gap: 'Analyze JD and resume',
  simulate_counterfactual_stress_test: 'Run counterfactual test', recommend_sequential_evsi_probe: 'Select an EVSI probe',
  generate_career_artifact: 'Draft career artifact', generate_pmrc_slide_deck: 'Build PMRC slides',
};
const diagnosticNotice = 'Finish or close the active diagnostic and score any open cases to continue.';
const verbatim = (text) => h('span', {'data-verbatim': true}, text);
const majorLabel = (key) => MAJORS[key] ? dual(...MAJORS[key]) : 'All disciplines';
const actionButton = (label, onclick) => h('button', {type: 'button', class: 'btn small', onclick}, label);

function workspaceControls() {
  const selected = copilot.workspaces.find(w => w.workspace_id === $('workspace-list').value);
  mount($('workspace-badges'), selected ? [h('span', {class: 'badge'}, majorLabel(selected.discipline)),
    h('span', {class: 'badge'}, markets[selected.target_market])] : []);
  for (const id of ['workspace-load', 'workspace-delete']) $(id).disabled = copilot.busy || !selected;
  for (const id of ['workspace-save', 'workspace-list', 'copilot-new', 'copilot-send', 'jd-analyze']) {
    $(id).disabled = copilot.busy;
  }
}

function workspaceOptions(selected) {
  mount($('workspace-list'), copilot.workspaces.length ? copilot.workspaces.map(w =>
    h('option', {value: w.workspace_id, 'data-verbatim': true}, w.title)) : h('option', {value: ''}, 'No saved workspaces'));
  $('workspace-list').value = selected || copilot.workspaces[0]?.workspace_id || '';
  workspaceControls();
}

function activateWorkspace(workspace, turns = [], reports = [], keepDrafts = false) {
  copilot.active = workspace;
  copilot.history = turns.map(({role, content}) => ({role, content}));
  mount($('workspace-active'), workspace ? [h('span', null, 'Active workspace'), ' · ', verbatim(workspace.title)] : 'Unsaved thread');
  $('workspace-title').value = workspace?.title || '';
  $('workspace-role').value = workspace?.target_role || '';
  for (const id of ['workspace-market', 'copilot-market', 'jd-market']) $(id).value = workspace?.target_market || 'global';
  for (const id of ['workspace-discipline', 'copilot-discipline']) $(id).value = workspace?.discipline || 'all';
  if (!keepDrafts) {
    for (const id of ['copilot-message', 'jd-text', 'jd-bullets', 'jd-courses']) $(id).value = '';
    $('copilot-attach').checked = false;
  }
  for (const id of ['copilot-status', 'jd-status', 'workspace-status', 'copilot-turns', 'jd-reports']) mount($(id));
  for (const row of turns) {
    if (row.role === 'user') appendUserMessage(row.content);
    else completeTurn(appendCopilotTurn(), {...row, response: row.content});
  }
  for (const row of reports) $('jd-reports').append(markdownCard(row, 'JD gap report'));
}

function copilotError(status) {
  if (status === 409) return diagnosticNotice;
  if (status === 404) return 'This workspace is unavailable. Reopen the tab to refresh the list.';
  if (status === 422) return 'Check the field limits and use public course titles, a public posting, or your own project summary.';
  return 'The request could not be completed. Check the connection and try again.';
}

async function copilotAction(statusId, pending, action) {
  if (copilot.busy) return;
  copilot.busy = true;
  workspaceControls();
  const status = $(statusId);
  status.textContent = pending;
  try {
    status.textContent = (await action()) || '';
  } catch (error) {
    status.textContent = copilotError(error.status);
  } finally {
    copilot.busy = false;
    workspaceControls();
  }
}

function copilotSubmit(id, handler) {
  $(id).addEventListener('submit', event => { event.preventDefault(); handler(); });
}

function wireCopilot() {
  copilot.wired = true;
  for (const id of ['workspace-discipline', 'copilot-discipline']) {
    mount($(id), ['all', ...Object.keys(MAJORS)].map(value => h('option', {value,
      'data-alternate': MAJORS[value]?.[1]}, MAJORS[value]?.[0] || 'All disciplines')));
  }
  for (const id of ['workspace-market', 'copilot-market', 'jd-market']) {
    mount($(id), Object.entries(markets).map(([value, label]) => h('option', {value}, label)));
  }
  mount($('copilot-prompts'), copilotPrompts.map(([prompt, discipline, market]) => actionButton(prompt, () => {
    $('copilot-message').value = state.uiLanguage === 'zh-CN' ? chineseText(prompt) : prompt;
    $('copilot-discipline').value = discipline;
    $('copilot-market').value = market;
    $('copilot-message').focus();
  })));
  $('workspace-list').addEventListener('change', workspaceControls);
  copilotSubmit('workspace-form', () => copilotAction('workspace-status', 'Saving workspace…', async () => {
    const {workspace} = await api('/api/workspaces', {title: $('workspace-title').value.trim(),
      target_role: $('workspace-role').value.trim(), discipline: $('workspace-discipline').value,
      target_market: $('workspace-market').value, ui_language: state.uiLanguage});
    copilot.workspaces.unshift(workspace);
    workspaceOptions(workspace.workspace_id);
    activateWorkspace(workspace, [], [], true);
    return 'Workspace created. New turns and reports will be saved here.';
  }));
  const detailPath = () => '/api/workspaces/' + encodeURIComponent($('workspace-list').value);
  $('workspace-load').addEventListener('click', () => copilotAction('workspace-status', 'Loading workspace…', async () => {
    const detail = await api(detailPath());
    activateWorkspace(detail.workspace, detail.turns, detail.jd_reports);
    return 'Workspace loaded.';
  }));
  $('workspace-delete').addEventListener('click', () => {
    const selected = copilot.workspaces.find(w => w.workspace_id === $('workspace-list').value);
    if (!selected || !window.confirm((state.uiLanguage === 'zh-CN' ? chineseText('Delete this workspace and its history?')
      : 'Delete this workspace and its history?') + '\n' + selected.title)) return;
    copilotAction('workspace-status', 'Deleting workspace…', async () => {
      await api(detailPath(), undefined, {}, 'DELETE');
      if (copilot.active?.workspace_id === selected.workspace_id) activateWorkspace(null);
      copilot.workspaces = copilot.workspaces.filter(w => w.workspace_id !== selected.workspace_id);
      workspaceOptions();
      return 'Workspace deleted.';
    });
  });
  $('copilot-new').addEventListener('click', () => { activateWorkspace(null); $('copilot-message').focus(); });
  copilotSubmit('copilot-form', sendCopilot);
  copilotSubmit('jd-form', analyzePosting);
}

function openCopilot() {
  if (!copilot.wired) wireCopilot();
  const drill = state.drill;
  const locked = drill?.stage === 'administer' || drill?.cases.some(c => !drill.marks[c.pair_id]?.feedback);
  for (const id of ['copilot-turns', 'jd-reports']) $(id).hidden = Boolean(locked);
  if (locked) $('copilot-status').textContent = diagnosticNotice;
  else if ($('copilot-turns').dataset.locked === 'yes') $('copilot-status').textContent = '';
  $('copilot-turns').dataset.locked = locked ? 'yes' : 'no';
  return copilotAction('workspace-status', 'Loading workspaces…', async () => {
    const data = await api('/api/workspaces');
    copilot.workspaces = data.workspaces;
    if (copilot.active && !data.workspaces.some(w => w.workspace_id === copilot.active.workspace_id)) activateWorkspace(null);
    const selected = data.workspaces.find(w => w.workspace_id === $('workspace-list').value);
    workspaceOptions(selected?.workspace_id);
    $('workspace-storage').textContent = data.persistent ? 'SQLite storage · available after server restart'
      : 'In-memory storage · available until server restart';
  });
}

function exportActions(content, filename, copyLabel, downloadLabel, mime) {
  const status = h('div', {class: 'copy-status', role: 'status'});
  return h('div', null, h('div', {class: 'button-row'},
    actionButton(copyLabel, async () => {
      if (await copyText(content)) status.textContent = 'Copied to the clipboard.';
      else {
        const box = h('textarea', {readonly: true, value: content, 'aria-label': 'Text to copy'});
        mount(status, 'Select and copy the text below.', box);
        box.select();
      }
    }), actionButton(downloadLabel, () => downloadMarkdown(content, filename, mime))), status);
}

function markdownCard(item, label) {
  // SQLite retains the original report Markdown, including the server's authorization notice.
  const notice = item.legal_notice || (label === 'JD gap report' && item.markdown.split('\n')
    .find(line => line.startsWith('Educational communication practice only,') && line.includes('DSO/ISSS')));
  return h('article', {class: 'copilot-output stack-sm'}, h('small', null, label), h('h4', null, verbatim(item.title)),
    notice ? h('aside', {class: 'notice legal'}, notice) : null,
    h('details', null, h('summary', null, 'Read Markdown'), h('pre', null, item.markdown)),
    exportActions(item.markdown, item.filename || 'jd_gap_report_' + item.target_market + '.md',
      label === 'JD gap report' ? 'Copy Markdown Report' : 'Copy Markdown', 'Download .md'));
}

function deliverableCard(item) {
  if (item.type === 'pmrc_slide_deck') {
    const filename = item.family_id || 'pmrc';
    return h('article', {class: 'copilot-output stack-sm'}, h('small', null, '4-Slide PMRC Deck'),
      h('h4', null, verbatim(item.title)), h('ol', null, item.deck.slides.map(slide => h('li', null, verbatim(slide.title)))),
      exportActions(item.marp_markdown, filename + '.md', 'Copy Marp .md', 'Download Marp .md'),
      exportActions(item.beamer_latex, filename + '.tex', 'Copy Beamer .tex', 'Download Beamer .tex', 'application/x-tex'));
  }
  if (item.type === 'counterfactual_telemetry') {
    const truth = item.ground_truth;
    return h('article', {class: 'copilot-output stack-sm'}, h('small', null, 'Counterfactual stress test'),
      h('h4', null, verbatim(item.title)), dual(truth.metric_name_en, truth.metric_name_zh),
      h('dl', {class: 'sim-values'}, [['Textbook estimate', truth.textbook_naive_estimate],
        ['Production Ground Truth', truth.production_ground_truth], ['Failure delta', truth.failure_delta]].map(
        ([label, value]) => h('div', null, h('dt', null, label), h('dd', null, value, ' ', truth.metric_unit)))),
      h('a', {href: '#lab'}, 'Open counterfactual lab'));
  }
  if (item.markdown) return markdownCard(item, item.type === 'jd_gap_report' ? 'JD gap report' : 'Career artifact');
  return null;
}

function appendUserMessage(text) {
  $('copilot-turns').append(h('article', {class: 'copilot-question'}, h('strong', null, 'You'), h('p', null, verbatim(text))));
}

function appendCopilotTurn() {
  const parts = {};
  for (const key of ['plan', 'tools', 'critic', 'workflow', 'reply', 'legal', 'files', 'telemetry']) {
    parts[key] = h('div', {class: 'copilot-' + key});
  }
  parts.reply.setAttribute('data-verbatim', '');
  $('copilot-turns').append(h('article', {class: 'copilot-turn stack-sm'}, h('strong', null, 'Career copilot'), Object.values(parts)));
  parts.trace = new Map();
  return parts;
}

function showPlan(parts, plan) {
  mount(parts.plan, h('strong', null, 'Planned steps'), h('ol', null,
    plan.planned_tools.map(tool => h('li', null, toolLabels[tool] || tool))));
}

function showTool(parts, row) {
  let entry = parts.trace.get(row.step);
  if (!entry) {
    entry = {detail: h('details', {class: 'copilot-tool'}), trace: {}};
    parts.trace.set(row.step, entry);
    parts.tools.append(entry.detail);
  }
  Object.assign(entry.trace, row);
  mount(entry.detail, h('summary', null, h('span', null, toolLabels[row.tool] || row.tool), ' · ',
    h('span', null, row.ok === undefined ? 'Running' : row.ok ? 'Completed' : 'Failed')),
    h('pre', null, JSON.stringify(entry.trace, null, 2)));
}

function showWorkflow(parts, workflow) {
  mount(parts.workflow, ['matched', 'induced'].filter(key => workflow[key]).map(key =>
    h('span', {class: 'badge'}, h('span', null, key === 'matched' ? 'AWM match' : 'AWM learned'), ' · ',
      dual(workflow[key].name_en, workflow[key].name_zh))));
}

function showFiles(parts, items) {
  mount(parts.files, items.map(deliverableCard));
}

function completeTurn(parts, result) {
  if (result.plan && !parts.plan.textContent) showPlan(parts, result.plan);
  if (!parts.trace.size) for (const row of result.tool_trace || []) showTool(parts, row);
  if (!parts.critic.textContent) mount(parts.critic, criticScorecard(result.critic_review));
  if (result.workflow && !parts.workflow.textContent) showWorkflow(parts, result.workflow);
  parts.reply.textContent = result.response;
  if (result.legal_notice) mount(parts.legal, h('aside', {class: 'notice legal'}, result.legal_notice));
  if (!parts.files.textContent) showFiles(parts, result.deliverables || []);
  const t = result.telemetry;
  if (t?.mode) mount(parts.telemetry, h('span', {class: 'badge'}, h('span', null,
    {live_llm: 'Live', offline_planner: 'Offline', offline_fallback: 'Fallback'}[t.mode] || t.mode),
    ' · ', t.elapsed_ms, ' ms · ', t.tool_calls, ' ', h('span', null, 'tool calls'),
    t.retry_count > 0 ? [' · ', t.retry_count, ' ', h('span', null, 'retries')] : null));
}

function turnEvent(parts, name, data) {
  switch (name) {
    case 'plan': showPlan(parts, data); break;
    case 'tool_call':
    case 'tool_result': showTool(parts, data); break;
    case 'critic': mount(parts.critic, criticScorecard(data)); break;
    case 'workflow': showWorkflow(parts, data); break;
    case 'delta': parts.reply.append(document.createTextNode(data.text)); break;
    case 'deliverables': showFiles(parts, data.deliverables); break;
    case 'error': throw Object.assign(new Error(), {status: data.status});
  }
}

async function requestCopilot(body, parts) {
  const headers = providerHeaders();
  const chat = () => api('/api/agent/chat', body, headers);
  // Choose the non-streaming transport before issuing a potentially persistent POST.
  if (typeof ReadableStream === 'undefined' || typeof TextDecoder === 'undefined' ||
      typeof Response === 'undefined' || !('body' in Response.prototype)) return chat();
  const response = await fetch('/api/agent/stream', {method: 'POST', credentials: 'same-origin', redirect: 'error',
    headers: {...headers, 'Content-Type': 'application/json', Accept: 'text/event-stream'}, body: JSON.stringify(body)});
  if ([404, 405, 406, 501].includes(response.status)) {
    // A missing workspace is also a 404. Only replay when the endpoint itself is absent.
    if (response.status !== 404 || (await response.json().catch(() => null))?.detail === 'Not Found') return chat();
  }
  if (!response.ok) throw Object.assign(new Error(), {status: response.status});
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      let boundary;
      while ((boundary = /\r?\n\r?\n/.exec(buffer))) {
        const lines = buffer.slice(0, boundary.index).split(/\r?\n/);
        buffer = buffer.slice(boundary.index + boundary[0].length);
        const name = lines.find(line => line.startsWith('event:'))?.slice(6).trim();
        const payload = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5)).join('\n');
        if (!name || !payload) continue;
        const data = JSON.parse(payload);
        if (name === 'done') return data;
        turnEvent(parts, name, data);
      }
      if (done) throw new Error('Incomplete stream');
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function sendCopilot() {
  const input = $('copilot-message');
  const message = input.value.trim();
  if (!message) { input.focus(); return; }
  return copilotAction('copilot-status', 'Working on your goal…', async () => {
    const body = practiceContext({message, workspace_id: copilot.active?.workspace_id || null,
      discipline: $('copilot-discipline').value, target_market: $('copilot-market').value,
      history: copilot.active ? [] : copilot.history.slice(-12)});
    if ($('copilot-attach').checked) {
      body.jd_text = $('jd-text').value.trim() || null;
      body.project_notes = $('jd-bullets').value.trim() || null;
      if (body.project_notes?.length > 4000) return 'For chat, shorten the attached project bullets to 4,000 characters.';
    }
    appendUserMessage(message);
    const parts = appendCopilotTurn();
    try {
      const result = await requestCopilot(body, parts);
      completeTurn(parts, result);
      copilot.history.push({role: 'user', content: message}, {role: 'assistant', content: result.response});
      if (input.value.trim() === message) input.value = '';
      return 'Turn complete.';
    } catch (error) {
      mount(parts.telemetry, h('span', {class: 'badge'}, 'Turn incomplete'));
      throw error;
    }
  });
}

function metricText(text) {
  return h('span', {'data-verbatim': true}, text.split(/(\[your metric\])/g).map(part =>
    part === '[your metric]' ? h('mark', null, part) : part));
}

function jdReport(report) {
  const group = (heading, rows) => h('section', {class: 'stack-sm'}, h('h5', null, heading),
    rows.length ? rows : h('p', {class: 'footnote'}, 'No matches in this posting.'));
  const pathways = report.matched_pathways.map(path => h('details', {open: true}, h('summary', null, verbatim(path.title)),
    h('span', {class: 'badge'}, majorLabel(path.discipline)),
    path.matched_courses.length ? h('p', null, h('strong', null, 'Completed courses'), ' · ', verbatim(path.matched_courses.join(', '))) : null,
    path.assumption_deltas.map(delta => h('dl', {class: 'assumption-list'},
      [['Classroom assumption', delta.textbook_assumption], ['Production blind spot', delta.production_violation],
        ['How to detect it', delta.detection_method], ['Consequence', delta.consequence],
        ['Justified response', delta.justified_response]].map(([k, v]) => [h('dt', null, k), h('dd', null, verbatim(v))]))),
    h('ul', null, path.external_skill_gaps.map(gap => h('li', null, verbatim(gap))))));
  const benchmarks = report.benchmarks.map(b => h('p', null,
    /^https:\/\/[^\s]+$/i.test(b.url) ? h('a', {href: b.url, target: '_blank', rel: 'noopener noreferrer'}, verbatim(b.name))
      : verbatim(b.name), ' · ', verbatim(b.how_to_use)));
  const stars = report.star_upgrades.map(star => h('div', null, star.original ? h('blockquote', null, verbatim(star.original)) : null,
    h('p', null, metricText(star.upgraded))));
  if (!stars.length && report.star_template) stars.push(metricText(report.star_template));
  const sprint = report.sprint_plan.map(day => h('label', {class: 'sprint-day'}, h('input', {type: 'checkbox'}),
    h('span', null, h('b', null, day.day, ' · ', verbatim(day.focus)), h('span', null, verbatim(day.task)))));
  return h('article', {class: 'copilot-output jd-report stack'}, h('h4', null, verbatim(report.title)),
    report.legal_notice ? h('aside', {class: 'notice legal'}, report.legal_notice) : null,
    group('Matched pathways', pathways), group('External tooling gaps', report.tooling_prerequisites.map(t =>
      h('p', null, h('b', null, verbatim(t.label)), ' · ', verbatim(t.practice)))),
    group('Open-source benchmarks', benchmarks), group('STAR resume upgrades', stars), group('7-day closing sprint', sprint),
    h('p', {class: 'footnote'}, verbatim(report.role_relevance_note)), criticScorecard(report.critic_review),
    exportActions(report.markdown, report.filename, 'Copy Markdown Report', 'Download .md'));
}

function analyzePosting() {
  const text = $('jd-text').value.trim();
  if (!text) { $('jd-text').focus(); return; }
  return copilotAction('jd-status', 'Analyzing the posting…', async () => {
    const courses = $('jd-courses').value.split(/\r?\n/).map(c => c.trim()).filter(Boolean);
    if (courses.length > 24 || courses.some(c => c.length > 200)) return 'Use up to 24 course titles, each within 200 characters.';
    const report = await api('/api/agent/jd-gap', practiceContext({jd_text: text, completed_courses: courses,
      project_bullets: $('jd-bullets').value.trim() || null, target_market: $('jd-market').value,
      workspace_id: copilot.active?.workspace_id || null}), providerHeaders());
    $('jd-reports').prepend(jdReport(report));
    return 'Report ready.';
  });
}

function initAgent() {
  agentStatus();
  // Unloading discards the tab-local diagnostic answers. Release that tab's lock
  // while preserving its scored commitments and recorded practice exposures.
  window.addEventListener('pagehide', event => {
    if (!event.persisted && state.drill?.batteryId && navigator.sendBeacon) {
      navigator.sendBeacon('/api/battery/close', new Blob([JSON.stringify({battery_id: state.drill.batteryId})],
        {type: 'application/json'}));
    }
  });
  $('agent-status').addEventListener('click', () => { fillProvider(settings); openDrawer('drawer-agent'); });
  $('agent-provider').addEventListener('change', event => fillProvider({provider: event.target.value}));
  for (const id of ['agent-url', 'agent-model', 'agent-key']) $(id).addEventListener('input', () => {
    settingsRevision++;
    $('agent-test-result').textContent = '';
  });
  $('agent-test').addEventListener('click', testProvider);
  $('agent-save').addEventListener('click', saveProvider);
  $('role-send').addEventListener('click', sendInterview);
  $('role-reset').addEventListener('click', resetInterview);
  for (const id of ['role-scenario', 'role-persona']) $(id).addEventListener('change', resetInterview);
}

async function init() {
  initAgent();
  initBridge();
  for (const el of document.querySelectorAll('[data-term]')) {
    if (ZH[el.dataset.term]) el.append(h('span', {class: 'zh', lang: 'zh-CN', 'data-alternate': el.textContent}, ZH[el.dataset.term]));
  }
  $('col-concept').dataset.heading = 'Course concept';
  $('col-skill').dataset.heading = 'Industry skill';
  $('col-role').dataset.heading = 'Target role · relevance';

  applyTheme(storedTheme());
  if (typeof window.matchMedia === 'function') {
    const system = window.matchMedia('(prefers-color-scheme: dark)');
    // With no saved choice the label follows the operating-system setting as it changes.
    if (system.addEventListener) system.addEventListener('change', () => applyTheme(storedTheme()));
  }

  window.addEventListener('hashchange', showView);
  window.addEventListener('storage', onStorageChange);
  document.addEventListener('keydown', trapFocus);
  $('course-search').addEventListener('submit', searchCourses);
  $('course-reset').addEventListener('click', resetSearch);
  $('toggle-theme').addEventListener('click', toggleTheme);
  $('toggle-bilingual').addEventListener('change', (event) => setBilingual(event.target.checked));
  $('toggle-overlay').addEventListener('change', (event) => setOverlay(event.target.checked, true));
  $('open-overlay').addEventListener('click', openOverlay);
  $('open-handoff').addEventListener('click', () => openDrawer('drawer-handoff'));
  $('scrim').addEventListener('click', closeDrawers);
  for (const button of document.querySelectorAll('[data-close]')) button.addEventListener('click', closeDrawers);
  $('handoff-example-valid').addEventListener('click', () => loadHandoffExample(HANDOFF_EXAMPLE));
  $('handoff-example-private').addEventListener('click', () => loadHandoffExample(HANDOFF_PRIVATE_EXAMPLE));
  $('handoff-submit').addEventListener('click', submitHandoff);
  // The preview draws constants, so it also works with no server behind the page.
  $('gap-preview-run').addEventListener('click', () => setGapPreview(!state.preview));
  $('gap-preview-box').addEventListener('toggle', () => {
    if ($('gap-preview-box').open !== state.preview) setGapPreview($('gap-preview-box').open);
  });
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
    const [graph, pairs, templates, status] = await Promise.all([
      api('/api/graph'), api('/api/diagnostic-pairs'), api('/api/comm/templates'),
      api('/api/agent/status').catch(() => ({configured: false}))]);
    serverAgent = status;
    agentStatus();
    scenarios = templates.scenarios || [];
    mount($('role-scenario'), scenarios.map(s => h('option', {value: s.id}, humanize(s.id))));
    resetInterview();
    state.families = graph.skill_families;
    state.byId = new Map(graph.skill_families.map((f) => [f.edge_id, f]));
    renderPickers();
    state.roleNote = graph.role_relevance_note;
    state.caseCount = pairs.case_count;
    state.templates = templates.templates;
    $('graph-note').textContent = `${graph.sources.map((src) => src.taxonomy_reference).join(' · ')}. ${graph.role_relevance_note}`;
    renderFilters();
    renderGraph();
    resetDrill();
    renderEvsiForm();
    renderCoach();
    await initStudio();
  });
}

init();
