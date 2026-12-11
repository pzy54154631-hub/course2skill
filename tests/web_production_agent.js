'use strict';

// Node supplies real Fetch, UTF-8 streams, and Blob exports. Only the DOM and clipboard are doubles.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {createShared, createTab, elements, buttons, tick} = require('./web_harness');
const locale = fs.readFileSync(path.join(__dirname, '../web/locale-zh.js'), 'utf8');
const startup = ['/api/graph', '/api/diagnostic-pairs', '/api/comm/templates', '/api/agent/status',
  '/api/comm/coach', '/api/graph/multi-major'];
const origin = process.env.C2S_UI_TEST_ORIGIN;
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const scenario = process.argv[3];
const title = '<img src=x onerror=alert(1)> · 研究';
const goal = 'Data Structures: check my resume STAR against this JD, build slides, run a stress test and pick the next probe.';
const posting = 'Build SQL databases with replication and distributed consistency. CPT work authorization.';
const notes = 'Built a cache for a catalog service.';
const tools = ['map_course_to_pathways', 'inspect_assumption_deltas', 'match_open_source_benchmarks',
  'analyze_jd_and_resume_gap', 'simulate_counterfactual_stress_test', 'recommend_sequential_evsi_probe',
  'generate_career_artifact', 'generate_pmrc_slide_deck'];
const byClass = (root, name) => elements(root, el => el.classList.contains(name));

async function browser() {
  const tab = createTab(createShared());
  const {context, el, run} = tab;
  const calls = [], downloads = [];
  // The shared harness models the four earlier views. Add native operations used by Tab 5.
  const proto = Object.getPrototypeOf(el('workspace-list'));
  proto.prepend = function (child) { this.children.unshift(child); };
  proto.remove = function () {};
  proto.matches = () => false;
  proto.hasAttribute = function (attr) { return this.getAttribute(attr) !== null; };
  Object.defineProperty(proto, 'childNodes', {get() { return this.children; }});
  const originalClick = proto.click;
  proto.click = function () {
    if (this.tagName === 'a') downloads.push({filename: this.attrs.download, url: this.attrs.href});
    originalClick.call(this);
  };
  Object.assign(context, {Blob, ReadableStream, TextDecoder, Response,
    MutationObserver: class { disconnect() {} observe() {} }});
  context.window.confirm = () => true;
  let cookie = '';
  tab.liveFetch = async (route, init) => {
    const response = await fetch(origin + route, {...init, headers: {...init.headers, Cookie: cookie,
      // Assert the UI settings on the outgoing request, then run the real endpoint offline.
      'X-LLM-Mode': 'offline'}});
    if (response.headers.has('set-cookie')) cookie = response.headers.get('set-cookie').split(';')[0];
    return response;
  };
  context.fetch = async (route, init = {}) => {
    calls.push({route, ...init, body: init.body && JSON.parse(init.body)});
    return tab.intercept?.(route, init) ?? tab.liveFetch(route, init);
  };
  const click = id => el(id).click();
  const submit = id => {
    for (const handler of el(id).listeners.submit) handler({preventDefault() {}});
  };
  const wait = async () => {
    for (let i = 0; run('copilot.busy'); i++) {
      assert.ok(i < 10000, 'UI operation timed out');
      await tick();
    }
  };
  run(locale);
  el('artifact-type').value = 'interview_prep';
  el('artifact-market').value = 'global';
  await tab.load();
  assert.deepEqual(calls.map(c => c.route), startup);
  assert.equal(el('view-copilot').hidden, true);
  run("location.hash = '#copilot'; showView()");
  await wait();
  assert.equal(el('view-copilot').hidden, false);
  assert.deepEqual(calls.slice(6).map(c => c.route), ['/api/workspaces']);
  assert.match(el('workspace-storage').textContent, /SQLite/);
  // Native single-selects select the first option when populated.
  for (const id of ['workspace-market', 'workspace-discipline', 'copilot-market', 'copilot-discipline', 'jd-market']) {
    el(id).value = el(id).children[0].value;
  }
  run("settings = {provider:'Custom', url:'https://example.invalid/v1', model:'ui-test', key:'test-key'}");
  return Object.assign(tab, {calls, downloads, click, submit, wait});
}

function fillPosting(tab) {
  tab.el('jd-text').value = posting;
  tab.el('jd-bullets').value = notes;
  tab.el('jd-courses').value = 'Data Structures\nDistributed Systems';
  tab.el('jd-market').value = 'us';
}

function provider(call) {
  assert.equal(call.headers['X-LLM-API-Key'], 'test-key');
  assert.equal(call.headers['X-LLM-Model'], 'ui-test');
  assert.equal(call.credentials, 'same-origin');
  assert.equal(call.redirect, 'error');
}

async function checkExport(tab, root, copyLabel, downloadLabel, expected, suffix) {
  const find = label => elements(root, el => el.tagName === 'button' && el.textContent === label)[0];
  find(copyLabel).click();
  await tick();
  assert.equal(tab.clipboard.at(-1), expected);
  find(downloadLabel).click();
  const file = tab.downloads.at(-1);
  assert.ok(file.filename.endsWith(suffix));
  assert.equal(await (await fetch(file.url)).text(), expected);
}

async function save(tab) {
  const {el, submit, wait, calls} = tab;
  el('workspace-title').value = title;
  el('workspace-role').value = 'Backend engineer';
  el('copilot-message').value = goal;
  el('workspace-market').value = 'us';
  el('workspace-discipline').value = 'cs_swe';
  submit('workspace-form');
  await wait();
  const id = el('workspace-list').value;
  assert.ok(id.startsWith('ws_'));
  assert.match(el('workspace-active').textContent, /<img/);
  assert.equal(elements(el('workspace-active'), n => n.tagName === 'img').length, 0);
  assert.match(el('workspace-badges').textContent, /CS \/ Software.*United States/);
  assert.equal(el('copilot-discipline').value, 'cs_swe');
  assert.equal(el('copilot-message').value, goal);
  const create = calls.at(-1);
  assert.deepEqual(create.body, {title, target_role: 'Backend engineer', discipline: 'cs_swe',
    target_market: 'us', ui_language: 'en-US'});
  assert.equal(create.headers['X-LLM-API-Key'], undefined);
  fillPosting(tab);
  submit('jd-form');
  await wait();
  const req = calls.at(-1);
  provider(req);
  assert.deepEqual(req.body, {jd_text: posting, completed_courses: ['Data Structures', 'Distributed Systems'],
    project_bullets: notes, target_market: 'us', ui_language: 'en-US', workspace_id: id});
  const report = el('jd-reports');
  for (const str of ['Matched pathways', 'Production blind spot', 'External tooling gaps', 'Open-source benchmarks',
    'BIRD', 'STAR resume upgrades', '[your metric]', '7-day closing sprint', 'Senior Critic']) assert.ok(report.textContent.includes(str), str);
  assert.match(byClass(report, 'legal')[0].textContent, /not legal.*DSO\/ISSS/);
  assert.equal(elements(report, n => n.tagName === 'input' && n.attrs.type === 'checkbox').length, 7);
  assert.ok(elements(report, n => n.tagName === 'mark').some(n => n.textContent === '[your metric]'));
  const saved = await (await tab.liveFetch('/api/workspaces/' + id, {})).json();
  await checkExport(tab, report, 'Copy Markdown Report', 'Download .md', saved.jd_reports[0].markdown, '.md');
  el('copilot-message').value = goal;
  el('copilot-attach').checked = true;
  submit('copilot-form');
  await wait();
  assert.equal(el('copilot-status').textContent, 'Turn complete.');
  assert.equal(calls.at(-1).body.workspace_id, id);
  assert.equal(calls.at(-1).body.jd_text, posting);
  assert.equal(calls.at(-1).body.project_notes, notes);
  provider(calls.at(-1));
  tab.click('copilot-new');
  assert.equal(el('workspace-active').textContent, 'Unsaved thread');
  assert.equal(el('copilot-turns').textContent, '');
  assert.equal(el('workspace-list').value, id);
  return {id};
}

async function restore(tab) {
  const {el, click, wait} = tab;
  assert.equal(el('workspace-list').value, payload.id);
  click('workspace-load');
  await wait();
  assert.equal(el('workspace-title').value, title);
  assert.equal(el('workspace-role').value, 'Backend engineer');
  assert.equal(el('jd-market').value, 'us');
  const stored = await (await tab.liveFetch('/api/workspaces/' + payload.id, {})).json();
  const turns = el('copilot-turns');
  assert.match(turns.textContent, /Data Structures/);
  assert.equal(byClass(turns, 'copilot-reply')[0].textContent, stored.turns[1].content);
  assert.equal(byClass(turns, 'copilot-tool').length, stored.turns[1].tool_trace.length);
  assert.equal(byClass(turns, 'copilot-output').length, stored.turns[1].deliverables.length);
  assert.equal(byClass(el('jd-reports'), 'copilot-output').length, stored.jd_reports.length);
  assert.ok(el('jd-reports').textContent.includes(stored.jd_reports[0].markdown));
  tab.context.window.confirm = () => false;
  click('workspace-delete');
  assert.equal(tab.calls.at(-1).method, 'GET');
  tab.context.window.confirm = () => true;
  click('workspace-delete');
  await wait();
  assert.equal(tab.calls.at(-1).method, 'DELETE');
  assert.equal(el('workspace-active').textContent, 'Unsaved thread');
  assert.equal(el('workspace-load').disabled, true);
  assert.equal(turns.textContent + el('jd-reports').textContent, '');
  assert.equal((await tab.liveFetch('/api/workspaces/' + payload.id, {})).status, 404);
  return {workspaceCount: (await (await tab.liveFetch('/api/workspaces', {})).json()).workspaces.length};
}

async function stream(tab) {
  const {el, submit, wait} = tab;
  fillPosting(tab);
  el('copilot-attach').checked = true;
  el('copilot-message').value = goal;
  let writer, frames;
  tab.intercept = (route, init) => route === '/api/agent/stream' ? (async () => {
    const response = await tab.liveFetch(route, init);
    assert.equal(response.status, 200);
    frames = (await response.text()).trimEnd().split('\n\n');
    return new Response(new ReadableStream({start(controller) { writer = controller; }}));
  })() : null;
  submit('copilot-form');
  while (!writer) {
    assert.equal(tab.run('copilot.busy'), true, el('copilot-status').textContent);
    await tick();
  }
  const root = el('copilot-turns');
  let reply = '', result;
  for (const frame of frames) {
    const [event, json] = frame.split('\n');
    const name = event.slice(7), data = JSON.parse(json.slice(6));
    const bytes = Buffer.from(frame.replace('\n', '\r\n') + '\r\n\r\n');
    // Break both a multibyte code point (if present) and the final CRLF delimiter.
    const split = Math.max(1, bytes.findIndex(byte => byte >= 0xc0) + 1);
    for (const chunk of [bytes.subarray(0, split), bytes.subarray(split, -1), bytes.subarray(-1)]) writer.enqueue(chunk);
    await tick();
    if (name === 'plan') assert.ok(byClass(root, 'copilot-plan')[0].textContent.includes('Planned steps'));
    if (name === 'tool_call' || name === 'tool_result') {
      const badge = byClass(root, 'copilot-tool').at(-1);
      assert.ok(badge.textContent.includes(data.tool));
      assert.ok(badge.textContent.includes(name === 'tool_call' ? 'Running' : 'Completed'));
    }
    if (name === 'critic') assert.equal(elements(byClass(root, 'critic-card')[0], n => n.tagName === 'li').length, 4);
    if (name === 'workflow') assert.match(byClass(root, 'copilot-workflow')[0].textContent, /AWM/);
    if (name === 'delta') {
      reply += data.text;
      assert.equal(byClass(root, 'copilot-reply')[0].textContent, reply);
    }
    if (name === 'deliverables') assert.equal(byClass(root, 'copilot-output').length, data.deliverables.length);
    if (name === 'done') result = data;
  }
  await wait();
  assert.equal(reply, result.response);
  assert.deepEqual(result.tool_trace.map(t => t.tool).sort(), [...tools].sort());
  assert.match(byClass(root, 'copilot-telemetry')[0].textContent, /Offline.*\d+ ms.*8 tool calls/);
  const deck = result.deliverables.find(d => d.type === 'pmrc_slide_deck');
  await checkExport(tab, root, 'Copy Marp .md', 'Download Marp .md', deck.marp_markdown, '.md');
  await checkExport(tab, root, 'Copy Beamer .tex', 'Download Beamer .tex', deck.beamer_latex, '.tex');
  for (const [type, label] of [['career_artifact', 'Copy Markdown'], ['jd_gap_report', 'Copy Markdown Report']]) {
    const item = result.deliverables.find(d => d.type === type);
    const card = byClass(root, 'copilot-output').find(c => buttons(c, label).some(b => b.textContent === label));
    await checkExport(tab, card, label, 'Download .md', item.markdown, '.md');
  }
  assert.match(root.textContent, /Counterfactual stress test.*Textbook estimate/s);
  tab.click('copilot-new');
  assert.equal(root.textContent, '');
  assert.equal(el('copilot-attach').checked, false);
}

async function fallback(tab) {
  const {el, submit, wait, calls} = tab;
  const json = (data, status = 200) => new Response(JSON.stringify(data), {status});
  let fail = 405, mode = 'offline_fallback';
  tab.intercept = (route, init) => {
    if (route === '/api/agent/stream') return json({}, fail);
    if (route === '/api/agent/chat') return (async () => {
      const data = await (await tab.liveFetch(route, init)).json();
      // Exercise provider telemetry without making a paid provider call.
      data.telemetry = {...data.telemetry, mode, retry_count: mode === 'live_llm' ? 0 : 2};
      return json(data);
    })();
  };
  el('copilot-message').value = 'Plan a week of econometrics practice.';
  submit('copilot-form');
  await wait();
  assert.deepEqual(calls.slice(-2).map(c => c.route), ['/api/agent/stream', '/api/agent/chat']);
  provider(calls.at(-1));
  assert.match(byClass(el('copilot-turns'), 'copilot-telemetry')[0].textContent, /Fallback.*2 retries/);
  fail = 409;
  el('copilot-message').value = 'Continue from my plan.';
  submit('copilot-form');
  await wait();
  assert.equal(calls.at(-1).body.history.length, 2);
  assert.equal(calls.at(-1).route, '/api/agent/stream');
  assert.match(el('copilot-status').textContent, /diagnostic/);
  assert.equal(el('copilot-message').value, 'Continue from my plan.');
  for (const suffix of ['event: error\ndata: {"status":409}\n\n', '']) {
    tab.intercept = () => new Response('event: delta\ndata: {"text":"partial"}\n\n' + suffix);
    submit('copilot-form');
    await wait();
    assert.equal(calls.at(-1).route, '/api/agent/stream');
    assert.match(el('copilot-status').textContent, suffix ? /diagnostic/ : /could not be completed/);
  }
  tab.intercept = () => json({}, 409);
  fillPosting(tab);
  submit('jd-form');
  await wait();
  assert.match(el('jd-status').textContent, /diagnostic/);
  tab.context.ReadableStream = undefined;
  mode = 'live_llm';
  tab.intercept = async (route, init) => {
    const result = await (await tab.liveFetch(route, init)).json();
    result.telemetry = {...result.telemetry, mode, retry_count: 0};
    return json(result);
  };
  submit('copilot-form');
  await wait();
  assert.equal(calls.at(-1).route, '/api/agent/chat');
  const telemetry = byClass(el('copilot-turns'), 'copilot-telemetry').at(-1).textContent;
  assert.match(telemetry, /Live.*ms.*tool calls/);
  assert.doesNotMatch(telemetry, /retries/);
}

async function localization(tab) {
  const {run, el, submit, wait} = tab;
  tab.context.tabLabels = payload;
  run("setUiLanguage('zh-CN')");
  assert.equal(el('toggle-bilingual').checked, false);
  for (const [en, zh] of run('tabLabels.map(key => [key, chineseText(key)])')) assert.notEqual(zh, en, en);
  for (const key of run('Object.values(toolLabels)')) assert.notEqual(run('chineseText(' + JSON.stringify(key) + ')'), key);
  const prompts = elements(el('copilot-prompts'), n => n.tagName === 'button');
  for (const button of prompts) {
    button.click();
    assert.match(el('copilot-message').value, /[\u3400-\u9fff]/);
  }
  submit('copilot-form');
  await wait();
  assert.equal(tab.calls.at(-1).body.ui_language, 'zh-CN');
  assert.match(byClass(el('copilot-turns'), 'copilot-reply')[0].textContent, /[\u3400-\u9fff]/);
  fillPosting(tab);
  submit('jd-form');
  await wait();
  assert.equal(tab.calls.at(-1).body.ui_language, 'zh-CN');
  assert.match(el('jd-reports').textContent, /岗位差距分析/);
  assert.match(el('jd-reports').textContent, /\[your metric\]/);
  assert.equal(el('toggle-bilingual').checked, false);
}

browser().then(async tab => {
  const action = {save, restore, stream, fallback, locale: localization}[scenario];
  process.stdout.write(JSON.stringify(await action(tab) || {}));
}).catch(error => { console.error(error); process.exitCode = 1; });
