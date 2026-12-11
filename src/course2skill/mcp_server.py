"""Model Context Protocol server: newline-delimited JSON-RPC 2.0 over stdin and stdout.

Run with ``python -m course2skill.mcp_server``. Only protocol messages are written
to stdout, one JSON object per line.
"""

import copy
import json
import sys
from collections.abc import Callable
from typing import NamedTuple

from pydantic import ValidationError

from . import __version__, services
from .llm_client import LLMClient
from .schemas import (
    ArtifactRequest, JDGapRequest, LabEvaluateRequest, LabEVSIStepRequest, LabSimulateRequest,
    RoleplayRequest,
)

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700, -32600, -32601, -32602, -32603)
INSTRUCTIONS = (
    "Course2Skill works on public course concepts and public industry cases only. Never send "
    "homework, syllabus text, submissions, grades, or mastery estimates. Administer the uncued "
    "Far case before any Near item through a server-issued battery, report both absolute Near "
    "and Far scores with the observed battery gap, and treat role relevance as distinct from "
    "employment readiness.")


class Tool(NamedTuple):
    description: str
    input_schema: dict
    call: Callable[[dict], dict]


def _modeled(description: str, model, operation) -> Tool:
    return Tool(description, model.model_json_schema(),
                lambda arguments: operation(model.model_validate(arguments)))


def _import_handoff(arguments: dict) -> dict:
    if set(arguments) != {"handoff"}:
        raise ValueError("Pass the handoff object as the single argument named 'handoff'")
    return services.import_handoff(arguments["handoff"])


def _handoff_input() -> dict:
    """The wire schema, narrowed to the IDs in the public concept registry."""
    handoff = copy.deepcopy({k: v for k, v in services.HANDOFF_SCHEMA.items()
                             if k not in ("$schema", "$id")})
    handoff["properties"]["concept_ids"]["items"]["enum"] = list(services.engine().registry.ids)
    return {"type": "object", "additionalProperties": False, "required": ["handoff"],
            "properties": {"handoff": handoff}}


_HANDOFF_INPUT = _handoff_input()

TOOLS: dict[str, Tool] = {
    "lookup_assumption_deltas": _modeled(
        "List the 5-tuple assumption deltas (textbook assumption, production violation, detection "
        "method, consequence, justified response) for matching skill families.",
        services.DeltaQuery, lambda q: services.lookup_assumption_deltas(q.query)),
    "map_course_to_skills": _modeled(
        "Map a course code, coarse topic, or concept ID to industry skills, role relevance, and "
        "external prerequisites. Employment readiness is never estimated.",
        services.CourseQuery, lambda q: services.map_course(q.label, q.discipline)),
    "run_far_transfer_probe": _modeled(
        "Administer uncued Far-transfer cases before their Near items through a server-owned "
        "battery. Call with no battery_id to freeze the cases, weights, and order and get the "
        "first prompt. Call with battery_id and commit_position to record a commitment and get "
        "the next prompt or, once every item is committed, the labels and rater's guide. Call "
        "with battery_id, pair_id, and a rater's observations or ratings to score four "
        "independent rubric dimensions.",
        services.FarProbeRequest, services.far_transfer_probe),
    "compute_transfer_gap": _modeled(
        "Compute absolute Near and Far scores and the observed battery Delta_transfer with "
        "intervals, plus context-specific PFA forecasts. Send battery_id with a rater's marks to "
        "score the server-frozen battery (prospective_frozen_battery). Events sent without a "
        "battery are computed as caller_supplied_retrospective, with order control unverified.",
        services.GapRequest, services.transfer_gap),
    "select_evsi_probe": _modeled(
        "Rank the Near and Far information probes by expected value of sample information and "
        "report terminal actions separately.",
        services.EVSIRequest, services.evsi_select),
    "coach_technical_communication": _modeled(
        "Return a practice task, follow-up, and phrasing for a technical interview, stakeholder "
        "explanation, or workplace review. Accent is never graded. The optional international "
        "overlay carries a non-legal-advice notice.",
        services.CoachRequest, services.comm_coach),
    "import_public_concept_handoff": Tool(
        "Validate an allowlist-only concept handoff exported by SyllabusGuard. Any other field "
        "and any concept ID outside the public concept registry is rejected, and nothing is stored.",
        _HANDOFF_INPUT, _import_handoff),
}


def _result(request_id, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def career_tools():
    """One stdio process owns one practice session, including its diagnostic lock."""
    owner = services.establish_coach_session(None)
    return {**TOOLS,
            "run_far_transfer_probe": TOOLS["run_far_transfer_probe"]._replace(
                call=lambda args: services.far_transfer_probe(services.FarProbeRequest.model_validate(args), owner)),
            "generate_career_artifact": _modeled(
                "Generate interview preparation, a resume STAR draft, or a seven-day plan as Markdown.",
                ArtifactRequest, lambda req: services.agent_artifact(req, owner, LLMClient.configured)),
            "stakeholder_mock_interview": _modeled(
                "Rehearse a stakeholder interview. Send the public scenario, persona, new response and prior turns.",
                RoleplayRequest, lambda req: services.agent_roleplay(req, owner, LLMClient.configured)),
            "simulate_counterfactual_scenario": _modeled(
                "Run one of the 48 executable DeltaTransfer-Bench micro-sandboxes: 12 pathways across "
                "five majors at level L0 (clean textbook), L1 (single violation), L2 (compound failure) "
                "or L3 (null control), with an adjustable severity. Returns the simulator telemetry, the "
                "naive estimate against its reference, and the candidate violations, interventions and "
                "checks. Figures are simulator output, not learner or hiring outcomes.",
                LabSimulateRequest, lambda req: services.lab_simulate(req, owner)),
            "verify_counterfactual_diagnosis": _modeled(
                "Replay a proposed intervention on the same seeded simulator run. Returns error_before, "
                "error_after, repair_ratio, false_alarm, and the four-dimension process reward vector "
                "(concept selection, assumption abduction, intervention repair, executable verification).",
                LabEvaluateRequest, lambda req: services.lab_evaluate(req, owner)),
            "run_sequential_evsi_step": _modeled(
                "Advance the sequential Bayesian posterior over concept_gap, assumption_transfer_gap and "
                "external_tooling_gap by one pass or fail probe outcome, then compare the loss-aware "
                "two-step EVSI recommendation with the Shannon entropy-greedy one. Pass probabilities, "
                "probe costs and losses are design assumptions, not learner estimates.",
                LabEVSIStepRequest, services.lab_evsi_step),
            "analyze_jd_and_resume_gap": _modeled(
                "Compare a public job description, in English or Chinese, with the 12 skill pathways "
                "and the student's own project bullets. Returns the matched pathways with their "
                "assumption deltas, external tooling prerequisites, open-source practice benchmarks, "
                "STAR rewrites that keep [your metric] for any result the student has not measured, a "
                "seven-day sprint for the cn, us or global market, and a Markdown report. Hiring "
                "outcomes, pay and readiness are never estimated.",
                JDGapRequest, lambda req: services.agent_jd_gap(req, owner, LLMClient.configured))}


def _error(request_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tool_result(payload: dict, *, failed: bool = False) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(payload, allow_nan=False)}],
            "structuredContent": payload, "isError": failed}


def _call_tool(request_id, params: dict, catalog) -> dict:
    name = params.get("name")
    if not isinstance(name, str):
        return _error(request_id, INVALID_PARAMS, "Tool name must be a string")
    tool = catalog.get(name)
    arguments = params.get("arguments", {})
    if tool is None:
        return _error(request_id, INVALID_PARAMS, "Unknown tool")
    if not isinstance(arguments, dict):
        return _error(request_id, INVALID_PARAMS, "Tool arguments must be an object")
    try:
        return _result(request_id, _tool_result(tool.call(arguments)))
    except services.HandoffRejected as exc:
        failure = exc.detail
    except ValidationError as exc:
        # Locations and rules only. Argument values are not echoed.
        failure = {"error": "invalid_arguments", "errors": [
            {"path": "/" + "/".join(str(part) for part in e["loc"]), "message": e["msg"]}
            for e in exc.errors()]}
    except ValueError as exc:
        failure = {"error": "invalid_request", "message": str(exc)}
    return _result(request_id, _tool_result(failure, failed=True))


def handle(message, catalog=TOOLS) -> dict | None:
    """Answer one decoded message. Notifications and client responses yield no reply."""
    if not isinstance(message, dict):
        return _error(None, INVALID_REQUEST, "Invalid Request")
    request_id = message.get("id")
    method = message.get("method")
    if method is None and ("result" in message or "error" in message):
        return None
    if message.get("jsonrpc") != "2.0" or not isinstance(method, str):
        return _error(request_id, INVALID_REQUEST, "Invalid Request")
    if "id" not in message:
        return None
    params = message.get("params", {})
    if not isinstance(params, dict):
        return _error(request_id, INVALID_PARAMS, "Params must be an object")

    if method == "initialize":
        requested = params.get("protocolVersion")
        return _result(request_id, {
            "protocolVersion": requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "course2skill", "version": __version__},
            "instructions": INSTRUCTIONS})
    if method == "ping":
        return _result(request_id, {})
    if method == "tools/list":
        return _result(request_id, {"tools": [
            {"name": name, "description": tool.description, "inputSchema": tool.input_schema}
            for name, tool in catalog.items()]})
    if method == "tools/call":
        try:
            return _call_tool(request_id, params, catalog)
        except Exception:  # Keep the session alive. Details stay out of the protocol stream.
            return _error(request_id, INTERNAL_ERROR, "Internal error")
    return _error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}")


def serve(stdin=None, stdout=None, catalog=TOOLS) -> None:
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            response = _error(None, PARSE_ERROR, "Parse error")
        else:
            response = handle(message, catalog)
        if response is not None:
            stdout.write(json.dumps(response, separators=(",", ":")).encode("utf-8") + b"\n")
            stdout.flush()


def main() -> None:
    serve(catalog=career_tools() if "--career" in sys.argv[1:] else TOOLS)


if __name__ == "__main__":
    main()
