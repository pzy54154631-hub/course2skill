"""Round trips against a real ``python -m course2skill.mcp_server`` child process."""

import json
import re
import subprocess
import sys
import threading

import pytest

from course2skill.drill_engine import OBSERVATIONS
from course2skill.graph_engine import DATA_ROOT, GraphEngine
from course2skill.mcp_server import PROTOCOL_VERSIONS, TOOLS

COMMAND = [sys.executable, "-m", "course2skill.mcp_server"]
GRAPH = GraphEngine()
PAIR = "pair_svd_leakage_01"
PUBLIC = dict(schema_version="1.0.0", created_at="2026-01-01T12:00:00Z",
              concept_ids=["hypothesis_testing_power"], ui_language="en-US", bilingual_mode="en_only")
FORBIDDEN = ("homework assignment_text syllabus_text submission grades bkt_mastery mastery_prior "
             "p_l0 p_lt gpa traits budget visa").split()
UNREGISTERED = ["homework_prompt_123", "secret_token"]
EXPECTED_TOOLS = ["lookup_assumption_deltas", "map_course_to_skills", "run_far_transfer_probe",
                  "compute_transfer_gap", "select_evsi_probe", "coach_technical_communication",
                  "import_public_concept_handoff"]


def states(concept, transfer, external):
    return {"concept_gap": concept, "transfer_gap": transfer, "external_gap": external}


def events(far_correct, near_correct, first="F"):
    pair = GRAPH.pairs[PAIR]
    order = (("F", "far_item_uncued", far_correct), ("N", "near_item", near_correct))
    return [dict(learner_id="L1", battery_id="b1", sequence=i, pair_id=PAIR,
                 concept_id=pair["concept_id"], item_id=pair[key]["item_id"], context=context,
                 correct=correct)
            for i, (context, key, correct) in enumerate(order if first == "F" else order[::-1])]


def call(name, arguments):
    return {"method": "tools/call", "params": {"name": name, "arguments": arguments}}


def exchange(lines: list[str]) -> list[dict]:
    """Send raw lines, close stdin, and decode every line the server wrote."""
    done = subprocess.run(COMMAND, input=("\n".join(lines) + "\n").encode("utf-8"),
                          capture_output=True, timeout=60, cwd=DATA_ROOT)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert b"\r" not in done.stdout
    return [json.loads(line) for line in done.stdout.split(b"\n") if line]


def converse(requests: dict[str, dict]) -> dict[str, dict]:
    """Run one initialized session. Keys become JSON-RPC ids and index the replies."""
    lines = [json.dumps({"jsonrpc": "2.0", "id": "init", "method": "initialize", "params": {
        "protocolVersion": PROTOCOL_VERSIONS[0], "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "0"}}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})]
    lines += [json.dumps({"jsonrpc": "2.0", "id": key, **body}) for key, body in requests.items()]
    replies = exchange(lines)
    assert all(reply["jsonrpc"] == "2.0" for reply in replies)
    assert [reply["id"] for reply in replies] == ["init", *requests]
    return {reply["id"]: reply for reply in replies}


def structured(reply, *, failed=False):
    result = reply["result"]
    assert result["isError"] is failed
    assert result["content"][0]["type"] == "text"
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    return result["structuredContent"]


@pytest.fixture(scope="module")
def session():
    probe = {"probe": "assumption_delta_probe", "pass_given_state": states(1, 0, 0), "cost": 0.1}
    losses = {"targeted_concept_review": states(0, 1, 1),
              "targeted_assumption_delta_drill": states(1, 0, 1),
              "external_prerequisite_resource": states(1, 1, 0)}
    return converse({
        "ping": {"method": "ping"},
        "list": {"method": "tools/list", "params": {}},
        "deltas": call("lookup_assumption_deltas", {"query": "STAT 3100"}),
        "deltas_all": call("lookup_assumption_deltas", {}),
        "deltas_edge": call("lookup_assumption_deltas",
                            {"query": "calc_gradients_to_optimization_diagnostics"}),
        "map": call("map_course_to_skills", {"label": "APPM 2360"}),
        "map_bad": call("map_course_to_skills", {"label": "APPM 2360", "grades": "A"}),
        "probe_first": call("run_far_transfer_probe", {"pair_ids": [PAIR]}),
        "probe_family": call("run_far_transfer_probe",
                             {"skill_families": [GRAPH.pairs[PAIR]["skill_family"]]}),
        "probe_both": call("run_far_transfer_probe", {
            "pair_ids": [PAIR], "skill_families": [GRAPH.pairs[PAIR]["skill_family"]]}),
        # Declared history, marks without a battery, and unknown batteries unlock nothing.
        "probe_declared": call("run_far_transfer_probe",
                               {"pair_id": PAIR, "administered_contexts": ["F", "N"]}),
        "probe_unbound": call("run_far_transfer_probe", {"pair_id": PAIR, "observations": []}),
        "probe_unknown": call("run_far_transfer_probe", {"battery_id": "SENTINEL-BATTERY"}),
        "probe_unknown_score": call("run_far_transfer_probe", {
            "battery_id": "SENTINEL-BATTERY", "pair_id": PAIR, "observations": []}),
        "gap_unknown": call("compute_transfer_gap", {"battery_id": "SENTINEL-BATTERY", "marks": {
            PAIR: {"far_correct": True, "near_correct": True}}}),
        "gap": call("compute_transfer_gap", {"events": events(False, True)}),
        "gap_near_flipped": call("compute_transfer_gap", {"events": events(False, False)}),
        "gap_near_first": call("compute_transfer_gap", {"events": events(True, True, first="N")}),
        "evsi": call("select_evsi_probe", {"belief": states(0.5, 0.5, 0), "losses": losses,
                                           "probes": [probe]}),
        "evsi_terminal": call("select_evsi_probe", {
            "belief": states(0, 0, 1), "losses": losses, "probes": [probe],
            "edge_id": "linalg_svd_to_stable_ml_preprocessing"}),
        "coach": call("coach_technical_communication", {"template": "stakeholder"}),
        "coach_overlay": call("coach_technical_communication", {
            "template": "technical_interview", "directness": "gentle", "overlay_enabled": True}),
        "handoff": call("import_public_concept_handoff", {"handoff": PUBLIC}),
        "handoff_glossary": call("import_public_concept_handoff", {"handoff": {
            **PUBLIC, "concept_ids": ["p_value", "eigenvalues_pca", "taylor_remainder", "bayes_theorem"]}}),
        # Keyed by position: a JSON-RPC id is echoed by protocol, so it must not hold the token.
        **{f"unregistered_{index}": call("import_public_concept_handoff", {"handoff": {
            **PUBLIC, "concept_ids": ["p_value", token]}}) for index, token in enumerate(UNREGISTERED)},
        "handoff_flat": call("import_public_concept_handoff", PUBLIC),
        **{f"reject_{field}": call("import_public_concept_handoff",
                                   {"handoff": {**PUBLIC, field: "PRIVATE-VALUE"}})
           for field in FORBIDDEN},
        "unknown_tool": call("export_grades", {}),
        "bad_arguments": call("map_course_to_skills", ["APPM 2360"]),
        "unknown_method": {"method": "resources/list"},
        "bad_params": {"method": "tools/call", "params": [1]},
    })


def test_initialize_handshake_and_ping(session):
    result = session["init"]["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSIONS[0]
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"] == {"name": "course2skill", "version": "0.1.0"}
    assert "Far case before any Near item" in result["instructions"]
    assert session["ping"]["result"] == {}


def test_tools_list(session):
    tools = session["list"]["result"]["tools"]
    assert [tool["name"] for tool in tools] == EXPECTED_TOOLS == list(TOOLS)
    for tool in tools:
        assert tool["description"] and tool["inputSchema"]["type"] == "object"
        assert tool["inputSchema"]["additionalProperties"] is False
    handoff = tools[-1]["inputSchema"]["properties"]["handoff"]
    assert handoff["additionalProperties"] is False
    assert not set(FORBIDDEN) & set(handoff["properties"])
    # The published input schema lists the registered public concept IDs.
    assert handoff["properties"]["concept_ids"]["items"]["enum"] == list(GRAPH.registry.ids)
    assert len(GRAPH.registry.ids) == 19 and "TransferFit" not in tools[-1]["description"]
    probe = next(tool for tool in tools if tool["name"] == "run_far_transfer_probe")
    assert "administered_contexts" not in probe["inputSchema"]["properties"]
    assert "order" not in probe["inputSchema"]["properties"]


def test_graph_tools(session):
    deltas = structured(session["deltas"])["matches"]
    assert [m["edge_id"] for m in deltas] == ["stat_testing_to_ab_experimentation", "bayes_to_decision_thresholding"]
    assert set(deltas[0]["assumption_delta"][0]) == {
        "textbook_assumption", "production_violation", "detection_method", "consequence",
        "justified_response"}
    assert deltas[0]["external_skill_gaps"] and deltas[0]["evidence"]
    assert len(structured(session["deltas_all"])["matches"]) == len(GRAPH.edges)
    assert [m["concept_id"] for m in structured(session["deltas_edge"])["matches"]] == [
        "gradients_taylor_approximation"]

    mapped = structured(session["map"])["matches"][0]
    assert mapped["edge_id"] == "linalg_svd_to_stable_ml_preprocessing"
    assert mapped["employment_readiness"] == "unassessed" and mapped["role_relevance"]
    assert mapped["external_skill_gaps"] == ["scikit-learn Pipeline / cross-validation workflow"]
    # Pair IDs would label the diagnostic cases, so the graph tools carry a count instead.
    assert "diagnostic_pair_ids" not in mapped and mapped["diagnostic_case_count"] == 1
    assert PAIR not in json.dumps([session["map"], session["deltas_all"]])
    failure = structured(session["map_bad"], failed=True)
    assert failure["error"] == "invalid_arguments" and failure["errors"][0]["path"] == "/grades"


class Conversation:
    """A live server process, for steps that depend on an earlier reply."""

    def __enter__(self):
        self.process = subprocess.Popen(COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, cwd=DATA_ROOT)
        self.watchdog = threading.Timer(60, self.process.kill)
        self.watchdog.start()
        self.sent = 0
        return self

    def tool(self, name, arguments, *, failed=False):
        self.sent += 1
        message = {"jsonrpc": "2.0", "id": self.sent, **call(name, arguments)}
        self.process.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        assert reply["id"] == self.sent
        return structured(reply, failed=failed)

    def __exit__(self, *exc):
        self.watchdog.cancel()
        self.process.kill()
        self.process.stdout.close()
        self.process.stderr.close()
        self.process.stdin.close()


def test_far_transfer_probe_starts_a_server_owned_battery(session):
    first = structured(session["probe_first"])
    pair = GRAPH.pairs[PAIR]
    assert first["stage"] == "administer" and first["protocol_status"] == "prospective_frozen_battery"
    assert first["item"] == {"position": 0, "context": "F", "case_id": first["pair_ids"][0],
                             "prompt": pair["far_item_uncued"]["prompt_en"]}
    assert first["weights"] == {first["pair_ids"][0]: 1.0}
    # The case ID is random and belongs to this battery: a second battery gets another.
    by_family = structured(session["probe_family"])
    assert by_family["item"]["prompt"] == first["item"]["prompt"]
    for step in (first, by_family):
        assert re.fullmatch(r"case_[0-9a-f]{12}", step["item"]["case_id"])
    assert by_family["pair_ids"] != first["pair_ids"]
    assert structured(session["probe_both"], failed=True)["error"] == "invalid_arguments"
    # Nothing about the pair is released with the first prompt.
    text = json.dumps(first)
    for hidden in (PAIR, pair["concept_id"], pair["skill_family"], pair["near_item"]["prompt_en"][:30],
                   "assessor_guide"):
        assert hidden not in text

    assert structured(session["probe_declared"], failed=True)["error"] == "invalid_arguments"
    assert structured(session["probe_unbound"], failed=True)["error"] == "invalid_request"
    for key in ("probe_unknown", "probe_unknown_score", "gap_unknown"):
        assert structured(session[key], failed=True)["error"] == "invalid_request"
        assert "SENTINEL" not in json.dumps(session[key]) and "assessor_guide" not in json.dumps(session[key])


def test_battery_advances_only_on_recorded_commitments_and_scores_frozen_record():
    pair = GRAPH.pairs[PAIR]
    probe, gap = "run_far_transfer_probe", "compute_transfer_gap"
    marks = {PAIR: {"far_correct": False, "near_correct": True}}
    with Conversation() as server:
        start = server.tool(probe, {"pair_ids": [PAIR]})
        battery_id = start["battery_id"]
        assert server.tool(probe, {"battery_id": battery_id}) == start      # Reading never advances.
        # Before any commitment: no feedback, no gap, no skipping, no re-freezing.
        for early in ({"battery_id": battery_id, "pair_id": PAIR, "observations": []},
                      {"battery_id": battery_id, "commit_position": 1},
                      {"battery_id": battery_id, "pair_ids": [PAIR]},
                      {"battery_id": battery_id, "skill_families": [pair["skill_family"]]},
                      {"battery_id": battery_id, "exposure_history": {}}):
            assert server.tool(probe, early, failed=True)["error"] == "invalid_request"
        assert server.tool(gap, {"battery_id": battery_id, "marks": marks}, failed=True)

        second = server.tool(probe, {"battery_id": battery_id, "commit_position": 0})
        assert second["item"] == {"position": 1, "context": "N", "case_id": start["pair_ids"][0],
                                  "prompt": pair["near_item"]["prompt_en"]}
        assert "assessor_guide" not in json.dumps(second)
        assert server.tool(probe, {"battery_id": battery_id, "commit_position": 0}, failed=True)
        guide = server.tool(probe, {"battery_id": battery_id, "commit_position": 1})
        assert guide["stage"] == "rate" and guide["cases"][0]["pair_id"] == PAIR
        assert guide["cases"][0]["assessor_guide"] == pair["far_item_uncued"]["rubric"]
        assert guide["cases"][0]["far_exposure"]["classification"] == "no_exposure_recorded"

        feedback = server.tool(probe, {"battery_id": battery_id, "pair_id": PAIR,
                                       "observations": list(OBSERVATIONS[PAIR]["verification"])})
        scores = {name: entry["score"] for name, entry in feedback["dimensions"].items()}
        assert scores == {"concept_selection": 0, "assumption_diagnosis": 0, "method_adaptation": 0,
                          "verification": 2}
        assert feedback["scoring_method"] == "human_anchored_ordinal"

        frozen = server.tool(gap, {"battery_id": battery_id, "marks": marks})
        assert frozen["provenance"] == "observed_battery_gap"
        assert frozen["protocol_status"] == "prospective_frozen_battery"
        assert (frozen["N"], frozen["F"], frozen["Delta_transfer"]) == (1.0, 0.0, 1.0)
        assert frozen["order_control"]["check"] == "passed" and frozen["pair_weights"] == {PAIR: 1.0}
        assert frozen["far_exposure"]["far_score_label"] == "uncued"
        refused = server.tool(gap, {"battery_id": battery_id, "marks": marks,
                                    "pair_weights": {PAIR: 1.0}}, failed=True)
        assert refused["error"] == "invalid_arguments"

        # A repeat run reports the earlier Near item under the first battery's case ID and
        # the guide under the public pair ID, so its Far score is cued practice.
        again = server.tool(probe, {"pair_ids": [PAIR]})
        repeat = again["battery_id"]
        assert again["pair_ids"] != start["pair_ids"]
        server.tool(probe, {"battery_id": repeat, "commit_position": 0, "exposure_history": {
            "near_items": start["pair_ids"], "feedback_guides": [PAIR]}})
        server.tool(probe, {"battery_id": repeat, "commit_position": 1})
        cued = server.tool(gap, {"battery_id": repeat, "marks": marks})
        assert cued["far_observations"][0]["sources"] == ["near_item", "feedback_guide"]
        assert cued["far_exposure"]["far_score_label"] == "cued_practice"


def test_transfer_gap_tool_labels_caller_supplied_events_as_retrospective(session):
    gap = structured(session["gap"])
    assert gap["provenance"] == "observed_battery_gap"
    assert gap["protocol_status"] == "caller_supplied_retrospective"
    assert (gap["N"], gap["F"], gap["Delta_transfer"]) == (1.0, 0.0, 1.0)
    assert all(low <= gap[key] <= high for key, (low, high) in gap["ci95"].items())
    assert gap["order_control"]["check"] == "not_verified"
    assert gap["order_control"]["prospective"] is False
    assert gap["pfa"]["far_initialized_from_near"] is False
    # Flipping the Near outcome moves the Near forecast and leaves the Far forecast alone.
    flipped = structured(session["gap_near_flipped"])
    concept = GRAPH.pairs[PAIR]["concept_id"]
    assert gap["pfa"]["next_response"][concept]["F"] == flipped["pfa"]["next_response"][concept]["F"]
    assert gap["pfa"]["next_response"][concept]["N"] > flipped["pfa"]["next_response"][concept]["N"]
    assert structured(session["gap_near_first"], failed=True)["error"] == "invalid_request"


def test_evsi_tool_separates_probes_from_terminal_actions(session):
    evsi = structured(session["evsi"])
    assert evsi["decision_type"] == "probe" and evsi["decision"] == "assumption_delta_probe"
    assert evsi["information_probes"][0]["context"] == "F"
    assert evsi["information_probes"][0]["net_evsi"] == pytest.approx(0.4)
    assert not any(action["selected"] for action in evsi["terminal_actions"])
    terminal = structured(session["evsi_terminal"])
    assert terminal["decision_type"] == "terminal_action"
    assert terminal["decision"] == "external_prerequisite_resource"
    assert terminal["resources"] and terminal["resource_effectiveness"] == "not_measured"


def test_coach_tool_and_overlay_notice(session):
    coach = structured(session["coach"])
    assert coach["title"] == "Decision-First Stakeholder Explanation"
    assert coach["overlay"] is None and "never graded" in coach["assessment_scope"]
    overlay = structured(session["coach_overlay"])
    assert overlay["directness"] == "gentle" and "DSO/ISSS" in overlay["legal_notice"]
    qa = overlay["overlay"]["communication_drills"][0]
    assert "DSO/ISSS" in qa["legal_notice"] and "not legal" in qa["legal_notice"]
    assert "not legal" not in qa["calibrated_template"] and "36 months" not in qa["calibrated_template"]


def test_handoff_tool_accepts_the_allowlist(session):
    accepted = structured(session["handoff"])
    assert accepted["status"] == "accepted" and accepted["stored"] is False
    assert accepted["concepts"] == [{"concept_id": "hypothesis_testing_power",
                                     "edge_ids": ["stat_testing_to_ab_experimentation"]}]
    assert structured(session["handoff_flat"], failed=True)["error"] == "invalid_request"
    # SyllabusGuard glossary IDs map through the crosswalk or come back as unmapped.
    glossary = structured(session["handoff_glossary"])
    assert glossary["concepts"] == [
        {"concept_id": "p_value", "edge_ids": ["stat_testing_to_ab_experimentation"]},
        {"concept_id": "eigenvalues_pca", "edge_ids": ["linalg_svd_to_stable_ml_preprocessing"]},
        {"concept_id": "taylor_remainder", "edge_ids": ["calc_gradients_to_optimization_diagnostics"]},
        {"concept_id": "bayes_theorem", "edge_ids": ["bayes_to_decision_thresholding"]}]
    assert glossary["unmapped_concept_ids"] == []


@pytest.mark.parametrize("token", UNREGISTERED)
def test_handoff_tool_rejects_unregistered_tokens_without_echo(session, token):
    reply = session[f"unregistered_{UNREGISTERED.index(token)}"]
    detail = structured(reply, failed=True)
    assert detail["error"] == "public_concept_handoff_rejected" and detail["stored"] is False
    assert detail["errors"] == [{"path": "/concept_ids/1", "rule": "public_concept_registry"}]
    assert token not in json.dumps(reply)


@pytest.mark.parametrize("field", FORBIDDEN)
def test_handoff_tool_rejects_forbidden_fields(session, field):
    reply = session[f"reject_{field}"]
    detail = structured(reply, failed=True)
    assert detail["error"] == "public_concept_handoff_rejected"
    assert detail["rejected_fields"] == [field] and detail["stored"] is False
    assert "PRIVATE-VALUE" not in json.dumps(reply)


def test_protocol_errors(session):
    assert session["unknown_tool"]["error"]["code"] == -32602
    assert session["bad_arguments"]["error"]["code"] == -32602
    assert session["bad_params"]["error"]["code"] == -32602
    assert session["unknown_method"]["error"]["code"] == -32601
    replies = exchange(["{not json", "[]", json.dumps({"jsonrpc": "1.0", "id": 5, "method": "ping"}),
                        json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled"}),
                        json.dumps({"jsonrpc": "2.0", "id": 9, "result": {}}), "",
                        json.dumps({"jsonrpc": "2.0", "id": 6, "method": "ping"})])
    assert [(r["id"], r.get("error", {}).get("code")) for r in replies] == [
        (None, -32700), (None, -32600), (5, -32600), (6, None)]


def test_older_protocol_version_is_honored_and_unknown_falls_back():
    def negotiate(version):
        return exchange([json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                     "params": {"protocolVersion": version}})])[0]["result"]
    assert negotiate(PROTOCOL_VERSIONS[-1])["protocolVersion"] == PROTOCOL_VERSIONS[-1]
    assert negotiate("1999-01-01")["protocolVersion"] == PROTOCOL_VERSIONS[0]


def test_replies_arrive_line_by_line_while_stdin_stays_open():
    process = subprocess.Popen(COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, cwd=DATA_ROOT)
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    try:
        for request_id, body in enumerate([{"method": "ping"},
                                           call("map_course_to_skills", {"label": "STAT 3400"})]):
            message = {"jsonrpc": "2.0", "id": request_id, **body}
            process.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
            process.stdin.flush()
            reply = json.loads(process.stdout.readline())
            assert reply["id"] == request_id and "result" in reply
        assert len(reply["result"]["structuredContent"]["matches"]) == 3
        process.stdin.close()
        assert process.wait(timeout=30) == 0
        assert process.stdout.read() == b""
    finally:
        watchdog.cancel()
        process.kill()
        process.stdout.close()
        process.stderr.close()
