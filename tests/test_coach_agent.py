"""Offline protocol, exposure and privacy regression tests for both coach workflows."""

import json
import logging
import socket

import httpx
import pytest
from fastapi.testclient import TestClient

from course2skill import coach_agent, llm_client, services
from course2skill.api import app
from course2skill.coach_agent import ASSESSMENT_SCOPE, SCENARIOS, recommend_evsi_probe
from course2skill.comm_coach import AUTHORIZATION_NOTICE
from course2skill.llm_client import LLMClient, validate_llm_base_url
from course2skill.schemas import DebriefRequest, RUBRIC_DIMENSIONS

FAMILY = "stat_testing_to_ab_experimentation"
DEBRIEF = {"family_id": FAMILY, "user_diagnosis": "Repeated peeking and SRM both threaten this readout.",
           "cued_practice": True}
TURN = {"scenario_id": "metric_definition_discrepancy", "persona": "staff_ds",
        "user_message": "I recommend we delay the change by 2 days. I will contact Finance. Can you approve?"}
KEY = "byok-unit-test-secret"


@pytest.fixture
def api(monkeypatch):
    for variable in ("BASE_URL", "MODEL", "API_KEY"):
        monkeypatch.delenv("COURSE2SKILL_" + variable, raising=False)
    with TestClient(app) as client:
        assert client.get("/api/agent/status").is_success
        yield client


@pytest.mark.parametrize("url", ["http://example.com", "file:///settings", "https://169.254.169.254",
    "http://0.0.0.0", "https://0.0.0.0", "https://[::]", "https://10.0.0.1", "https://[fe80::1]",
    "https://metadata.google.internal", "https://168.63.129.16", "https://[::ffff:127.0.0.1]",
    "https://user:password@example.com", "https://example.com/?token=secret", "https://[::1]anything",
    "http://127.0.0.2", "https://2130706433", "https://127.1", "https://224.0.0.1"])
def test_rejects_unsafe_base_url(url):
    with pytest.raises(ValueError):
        validate_llm_base_url(url)


@pytest.mark.parametrize("url", ["http://localhost:11434/v1", "http://127.0.0.1/v1",
                                 "http://[::1]:8080/v1", "https://provider.example/v1"])
def test_supported_base_url(url):
    assert validate_llm_base_url(url) == url


def test_connection_pins_checked_address_and_checks_full_dns_answer(api, monkeypatch):
    hdr = {"X-LLM-Base-URL": "https://provider.example/v1", "X-LLM-Model": "test", "X-LLM-API-Key": KEY}
    addresses = ["8.8.8.8", "169.254.169.254"]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 443)) for ip in addresses])
    received = []

    def destination(self, request):
        received.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", destination)
    assert api.post("/api/agent/test-connection", headers=hdr).status_code == 502
    assert not received
    addresses.pop()
    assert api.post("/api/agent/test-connection", headers=hdr).json()["ok"]
    req, = received
    assert req.url.host == "8.8.8.8" and req.headers["host"] == "provider.example"
    assert req.extensions["sni_hostname"] == "provider.example"
    assert set(req.extensions["timeout"].values()) == {25}


def test_battery_locks_before_and_after_commit_until_scored(api):
    step = api.post("/api/battery/start", json={"skill_families": [FAMILY]}).json()
    battery_id = step["battery_id"]
    body = {**DEBRIEF, "battery_id": battery_id, "scored_case_handle": step["item"]["case_id"]}
    for position in range(3):
        for probe in [body, DEBRIEF]:
            refused = api.post("/api/agent/debrief", json=probe)
            assert refused.status_code == 409
            assert refused.json()["detail"] == str(services.DebriefLocked())
        if position < 2:
            assert api.post("/api/battery/commit", json={"battery_id": battery_id, "position": position}).is_success
    assert api.post("/api/drill/evaluate", json={"battery_id": battery_id,
                    "pair_id": body["scored_case_handle"], "observations": []}).is_success
    api.cookies.clear()
    scored = api.post("/api/agent/debrief", json={**body, "cued_practice": False})
    assert scored.is_success
    case = services.engine().pairs[services.engine().edges[FAMILY].diagnostic_pair_ids[0]]
    assert {k: v["anchor"] for k, v in scored.json()["dimension_feedback"].items()} == case["far_item_uncued"]["rubric"]
    assert api.post("/api/agent/debrief", json={**body, "battery_id": None}).status_code == 422
    assert api.post("/api/agent/debrief", json={**body, "scored_case_handle": None,
                                               "cued_practice": False}).status_code == 422
    assert api.post("/api/agent/debrief", json={**body, "scored_case_handle": "case_000000000000"}).status_code == 422
    assert api.post("/api/agent/debrief", json={**body, "active_unscored_families": [FAMILY]}).status_code == 409


def test_cued_practice_is_explicit_and_exposure_survives_new_battery(api):
    assert api.post("/api/agent/debrief", json={**DEBRIEF, "cued_practice": False}).status_code == 422
    result = api.post("/api/agent/debrief", json=DEBRIEF).json()
    assert result["mode"] == "offline_contextual" and result["model"] is None
    assert set(result["dimension_feedback"]) == set(RUBRIC_DIMENSIONS)
    diagnosis = result["dimension_feedback"]["assumption_diagnosis"]
    assert diagnosis["strong_points"]
    assert set(diagnosis["strong_points"] + diagnosis["to_develop"]) == {
        d.production_violation for d in services.engine().edges[FAMILY].assumption_delta}
    outputs = {entry["tool"]: entry["result"] for entry in result["tool_trace"]}
    edge = services.engine().edges[FAMILY]
    assert outputs["get_family_assumption_deltas"] == {
        "assumption_delta": [d.model_dump() for d in edge.assumption_delta],
        "external_skill_gaps": list(edge.industry_skill.external_prerequisites)}
    assert outputs["get_role_context"]["roles"] == [r.model_dump() for r in edge.target_roles]
    assert outputs["recommend_evsi_probe"] == result["next_step"]
    assert recommend_evsi_probe(edge, probe_costs={"assumption_delta_probe": 100,
                               "classroom_concept_probe": 100})["decision_type"] == "terminal_action"
    step = api.post("/api/battery/start", json={"skill_families": [FAMILY]}).json()
    for pos in range(2):
        step = api.post("/api/battery/commit", json={"battery_id": step["battery_id"], "position": pos}).json()
    assert "coach_debrief" in step["cases"][0]["far_exposure"]["sources"]


@pytest.mark.parametrize("term", ["CPT", "OPT", "F-1", "STEM OPT", "visa", "work authorization",
    "我的OPT还没批下来", "我持F1签证", "需要工作许可", "I need H-1B sponsorship", "my STEM extension",
    "My EAD card is pending", "my I-20 end date", "我的签证还在审批", "我持F1", "需要工签"])
def test_offline_interview_notices_and_safe_scenarios(api, term):
    result = api.post("/api/agent/roleplay", json={**TURN, "user_message": "What about " + term + "?"}).json()
    assert result["legal_notice"] == AUTHORIZATION_NOTICE
    assert result["coaching_feedback"]["assessment_scope"] == ASSESSMENT_SCOPE
    assert result["mode"] == "offline_contextual"
    assert api.post("/api/agent/roleplay", json={**TURN, "scenario_id": "cpt_opt_timeline"}).json()[
        "legal_notice"] == AUTHORIZATION_NOTICE


def test_roleplay_uses_message_persona_and_history_without_case_content(api):
    result = api.post("/api/agent/roleplay", json=TURN).json()
    assert len(result["coaching_feedback"]["strengths"]) == 4
    assert result["legal_notice"] is None
    next_turn = {**TURN, "user_message": "Maybe.", "persona": "product_manager",
                 "history": [{"role": "assistant", "content": result["stakeholder_reply"]}]}
    second = api.post("/api/agent/roleplay", json=next_turn).json()
    assert not second["coaching_feedback"]["strengths"]
    assert second["stakeholder_reply"] != result["stakeholder_reply"]
    next_turn["history"].append({"role": "assistant", "content": second["stakeholder_reply"]})
    assert api.post("/api/agent/roleplay", json=next_turn).json()["stakeholder_reply"] != second["stakeholder_reply"]
    forbidden = ("sample ratio mismatch", "peeking", "condition number", "singular value", "gradient clipping",
                 "taylor", "merchant mix", "alert precision", "right-censored", "constant hazard",
                 "forecast origin", "mature labels")
    for scenario in SCENARIOS:
        response = api.post("/api/agent/roleplay", json={**TURN, "scenario_id": scenario})
        content = (response.text + str(SCENARIOS[scenario])).lower()
        assert response.is_success and not any(token in content for token in forbidden)
        assert all(pid not in content for pid in services.engine().pairs)


def mock_provider(monkeypatch, provider):
    # Exercise real configuration, OpenAI envelopes and HTTPX error handling without network.
    monkeypatch.setattr(llm_client, "_PinnedTransport", lambda **_: httpx.MockTransport(provider))
    return {"X-LLM-Base-URL": "https://coach.example/v1", "X-LLM-Model": "practice-1",
            "X-LLM-API-Key": KEY}


@pytest.mark.parametrize("workflow", ["debrief", "roleplay"])
def test_model_selects_tools_across_rounds(api, monkeypatch, workflow):
    rounds = []
    names = (["get_family_assumption_deltas", "score_4dim_rubric"] if workflow == "debrief"
             else ["get_scenario_context", "analyze_communication"])

    def provider(req):
        data = json.loads(req.content)
        rounds.append(data)
        messages = data["messages"]
        assert req.headers["authorization"] == "Bearer " + KEY
        assert KEY not in str(data)
        if len(rounds) > 1:
            assert messages[-1]["role"] == "tool"
            assert messages[-1]["tool_call_id"] == str(len(rounds) - 1)
            assert json.loads(messages[-1]["content"])
        if len(rounds) < 3:
            message = {"tool_calls": [{"id": str(len(rounds)), "type": "function",
                       "function": {"name": names[len(rounds) - 1], "arguments": "{}"}}]}
        else:
            answer = ({"reply": "You caught the stopping issue.", "socratic_follow_up": "What would you verify?"}
                      if workflow == "debrief" else {"stakeholder_reply": "When can you confirm the OPT timeline?",
                      "coaching_feedback": {"strengths": ["You proposed a date."], "sharper_phrasing":
                      "I will confirm once my DSO verifies the date.", "clarity_checks": ["Who owns the update?"]}})
            message = {"content": json.dumps(answer)}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    headers = mock_provider(monkeypatch, provider)
    response = api.post("/api/agent/" + workflow, headers=headers, json=DEBRIEF if workflow == "debrief" else TURN)
    assert response.is_success, response.text
    result = response.json()
    assert result["mode"] == "live_llm" and result["model"] == "practice-1"
    assert len(rounds) == 3
    assert [call["tool"] for call in result["tool_trace"] if call["source"] == "model"] == names
    assert all(term not in response.text for term in (KEY, "employment_" + "probability", "job_readiness_" + "percent"))
    if workflow == "debrief":
        assert set(result["dimension_feedback"]) == set(RUBRIC_DIMENSIONS)
    else:
        assert result["legal_notice"] == AUTHORIZATION_NOTICE


@pytest.mark.parametrize("status", [302, 401, 500])
def test_no_redirect_or_secret_echo_in_errors_or_logs(api, monkeypatch, caplog, status):
    caplog.set_level(logging.DEBUG)
    destinations = []
    def provider(req):
        destinations.append(req.url.host)
        return httpx.Response(status, text=KEY, headers={"Location": "https://elsewhere.example"})
    headers = mock_provider(monkeypatch, provider)
    reply = api.post("/api/agent/test-connection", headers=headers)
    assert reply.status_code == 502
    assert destinations == ["coach.example"]
    assert KEY not in reply.text and KEY not in caplog.text


def test_configurations_do_not_mix_or_persist(api, monkeypatch):
    monkeypatch.setenv("COURSE2SKILL_BASE_URL", "https://server.example/private/path")
    monkeypatch.setenv("COURSE2SKILL_MODEL", "server-1")
    monkeypatch.setenv("COURSE2SKILL_API_KEY", KEY)
    assert api.get("/api/agent/status").json() == {"configured": True, "model": "server-1", "host": "server.example"}
    headers = {"X-LLM-Base-URL": "https://another.example", "X-LLM-Model": "other"}
    assert api.post("/api/agent/test-connection", headers=headers).status_code == 422
    assert api.post("/api/agent/roleplay", json=TURN, headers={"X-LLM-Mode": "offline"}).json()["mode"] == "offline_contextual"
    assert LLMClient.configured({"x-llm-base-url": "http://localhost:11434/v1", "x-llm-model": "local"}).status()["configured"]


def test_model_cannot_escape_tool_scope_and_round_budget(api, monkeypatch):
    requests = []
    def provider(req):
        requests.append(req)
        tool = {"name": "get_role_context", "arguments": "{}"}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls":
            [{"id": str(len(requests)), "type": "function", "function": tool}]}}]})
    hdr = mock_provider(monkeypatch, provider)
    assert api.post("/api/agent/debrief", headers=hdr, json=DEBRIEF).status_code == 502
    assert len(requests) == 4
    assert "tools" not in json.loads(requests[-1].content)
    assert api.post("/api/agent/roleplay", headers=hdr, json=TURN).status_code == 502
    assert len(requests) == 5


@pytest.mark.parametrize("claim", ["Guaranteed job offer", "employment_" + "probability", "job_readiness_" + "percent",
    "You will get an interview.", "Use gradient clipping.", "This will get you hired.", "You will get hired.",
    "You're ready for the job.", "Ready for the market", "Ready for industry", "Offer likelihood: high",
    "Hiring probability is high", "Guaranteed interview", "你肯定能拿到 offer", "稳拿offer", "这次稳了",
    "录用概率很高", "拿到这个岗位的概率很高", "你已具备独立入职能力", "就业率很高",
    "Check multicollinearity first.", "条件数太大", "注意数据泄漏", "先验概率和误拦成本", "重尾分布", "风险率",
    "Fit the scaler inside each training fold.", "sequential testing"])
def test_unsafe_provider_prose_never_reaches_interview(api, monkeypatch, claim):
    def provider(req):
        if json.loads(req.content)["messages"][-1]["role"] == "tool":
            message = {"content": json.dumps({"stakeholder_reply": claim, "coaching_feedback": {
                "strengths": [], "sharper_phrasing": "Set a checkpoint.", "clarity_checks": []}})}
        else:
            message = {"tool_calls": [{"id": "1", "type": "function",
                       "function": {"name": "analyze_communication", "arguments": "{}"}}]}
        return httpx.Response(200, json={"choices": [{"message": message}]})
    reply = api.post("/api/agent/roleplay", json=TURN, headers=mock_provider(monkeypatch, provider))
    assert reply.status_code == 502 and claim not in reply.text


def test_live_interview_during_uncued_case_releases_only_curated_language(api, monkeypatch):
    assert api.post("/api/battery/start", json={"skill_families": [FAMILY]}).is_success

    def provider(req):
        if json.loads(req.content)["messages"][-1]["role"] == "tool":
            message = {"content": json.dumps({"stakeholder_reply": "Unreviewed diagnostic hint and OPT.",
                       "coaching_feedback": {"strengths": ["Other diagnostic hint"]}})}
        else:
            message = {"tool_calls": [{"id": "a", "type": "function", "function": {
                "name": "select_stakeholder_pushback", "arguments": '{"focus":"impact"}'}}]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    reply = api.post("/api/agent/roleplay", json=TURN, headers=mock_provider(monkeypatch, provider))
    assert reply.is_success and "diagnostic hint" not in reply.text
    assert "What would break" in reply.json()["stakeholder_reply"]
    assert reply.json()["legal_notice"] == AUTHORIZATION_NOTICE


def test_closed_battery_cannot_resume_uncued_commitments(api):
    step = api.post("/api/battery/start", json={"skill_families": [FAMILY]}).json()
    battery = {"battery_id": step["battery_id"]}
    assert api.post("/api/battery/close", json=battery).is_success
    assert api.post("/api/agent/debrief", json=DEBRIEF).is_success
    assert api.post("/api/battery/commit", json={**battery, "position": 0}).status_code == 422


@pytest.mark.parametrize("field", ["user_message", "history"])
def test_scoped_practice_refuses_labelled_classroom_material_before_transport(api, field):
    private = "Homework solution: private submission"
    body = {**TURN, field: private if field == "user_message" else [{"role": "user", "content": private}]}
    reply = api.post("/api/agent/roleplay", json=body)
    assert reply.status_code == 422 and private not in reply.text
    assert api.post("/api/agent/debrief", json={**DEBRIEF, "grades": [4]}).status_code == 422


def test_disallowed_tool_family_never_dispatches(api, monkeypatch):
    def provider(req):
        call = {"name": "get_family_assumption_deltas", "arguments": '{"family_id":"unauthorized-family"}'}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [
            {"id": "1", "type": "function", "function": call}]}}]})
    reply = api.post("/api/agent/debrief", json=DEBRIEF, headers=mock_provider(monkeypatch, provider))
    assert reply.status_code == 502 and "unauthorized-family" not in reply.text


@pytest.mark.parametrize("session_kind", ["missing", "different", "unissued"])
def test_far_commit_requires_original_session_for_uncued_provenance(api, session_kind):
    step = api.post("/api/battery/start", json={"skill_families": [FAMILY]}).json()
    battery = {"battery_id": step["battery_id"]}
    case = step["item"]["case_id"]
    api.cookies.clear()
    if session_kind == "different":
        assert api.get("/api/agent/status").is_success
    elif session_kind == "unissued":
        api.cookies.set("c2s_practice", "f" * 48)
    practice = api.post("/api/agent/debrief", json=DEBRIEF)
    if session_kind == "different":
        assert practice.is_success
        assert all("anchor" not in dim for dim in practice.json()["dimension_feedback"].values())
    else:
        assert practice.status_code == 409 and "session cookie" in practice.json()["detail"]
    for pair in services.engine().pairs.values():
        assert all(anchor not in practice.text for anchor in pair["far_item_uncued"]["rubric"].values())
    for position in range(2):
        step = api.post("/api/battery/commit", json={**battery, "position": position}).json()
    assert "unverified_coach_session" in step["cases"][0]["far_exposure"]["sources"]
    gap = api.post("/api/transfer/gap", json={**battery, "marks": {
        case: {"near_correct": True, "far_correct": True}}}).json()
    assert gap["far_exposure"]["far_score_label"] == "unverified_coach_session"


def test_unpaired_family_debrief_uses_graph_principles():
    edge = services.engine().edges[FAMILY].model_copy(update={"diagnostic_pair_ids": []})
    result = coach_agent.debrief_diagnosis(DebriefRequest(**DEBRIEF), LLMClient(), edge)
    assert result["socratic_follow_up"] and all("anchor" not in dim for dim in result["dimension_feedback"].values())


def test_practice_provider_cannot_repeat_item_answers(api, monkeypatch):
    pair = services.engine().pairs["pair_bayes_threshold_01"]
    anchor = pair["far_item_uncued"]["rubric"]["method_adaptation"]
    def provider(req):
        assert anchor not in req.content.decode()
        if json.loads(req.content)["messages"][-1]["role"] == "tool":
            message = {"content": json.dumps({"reply": anchor, "socratic_follow_up": "What changed?"})}
        else:
            message = {"tool_calls": [{"id": "a", "type": "function", "function": {
                "name": "score_4dim_rubric", "arguments": "{}"}}]}
        return httpx.Response(200, json={"choices": [{"message": message}]})
    reply = api.post("/api/agent/debrief", json={**DEBRIEF, "family_id": pair["skill_family"]},
                     headers=mock_provider(monkeypatch, provider))
    assert reply.status_code == 502 and anchor not in reply.text


@pytest.mark.parametrize("live", [False, True])
def test_roleplay_exposure_begins_when_freeform_provider_text_is_released(api, monkeypatch, live):
    def provider(req):
        if json.loads(req.content)["messages"][-1]["role"] == "tool":
            message = {"content": json.dumps({"stakeholder_reply": "Who will brief the vendor?",
                "coaching_feedback": {"strengths": [], "sharper_phrasing": "Name a contact.", "clarity_checks": []}})}
        else:
            message = {"tool_calls": [{"id": "a", "type": "function", "function": {
                "name": "analyze_communication", "arguments": "{}"}}]}
        return httpx.Response(200, json={"choices": [{"message": message}]})
    headers = mock_provider(monkeypatch, provider) if live else {"X-LLM-Mode": "offline"}
    assert api.post("/api/agent/roleplay", json=TURN, headers=headers).is_success
    battery = api.post("/api/battery/start", json={"skill_families": [FAMILY]}).json()["battery_id"]
    for position in range(2):
        step = api.post("/api/battery/commit", json={"battery_id": battery, "position": position}).json()
    assert step["cases"][0]["far_exposure"]["sources"] == (["live_roleplay"] if live else [])

