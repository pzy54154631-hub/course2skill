"""REST API and static host for the zero-build web client."""

import json
import sqlite3
from typing import Any, Literal

from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__, autonomous_agent, services
from .graph_engine import DATA_ROOT
from .llm_client import LLMClient, ProviderError
from .schemas import (
    ArtifactRequest, CopilotRequest, DebriefRequest, Discipline, JDGapRequest, LabEvaluateRequest,
    LabEVSIStepRequest, LabSimulateRequest, RoleplayRequest, SlideDeckRequest, SlideDeckRefineRequest,
    WorkspaceCreate,
)
from .workspace_store import WorkspaceNotFound

WEB_ROOT = DATA_ROOT / "web"
STORAGE_UNAVAILABLE = "Workspace storage is unavailable"

app = FastAPI(
    title="Course2Skill",
    version=__version__,
    description="Classroom-to-industry transfer graph, uncued far-transfer drills, observed "
                "Near/Far battery gaps, and communication practice over public data.",
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # Report the location and rule. Submitted values are not echoed back.
    errors = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    if request.url.path.startswith("/api/agent/"):
        # Unknown field names can themselves be user-supplied secrets.
        for error in errors:
            if error["type"] == "extra_forbidden":
                error["loc"] = ["body"]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.exception_handler(sqlite3.Error)
async def storage_unavailable(request: Request, exc: sqlite3.Error):
    # A full disk or a failing volume. The driver's message can name server paths, so it stays out.
    return JSONResponse(status_code=503, content={"detail": STORAGE_UNAVAILABLE})


def _run(operation, *args):
    try:
        return operation(*args)
    except services.HandoffRejected as exc:
        raise HTTPException(status_code=422, detail=exc.detail) from None
    except ValidationError as exc:
        # Location and rule only, as for request bodies. Values are not echoed.
        raise HTTPException(status_code=422, detail=[
            {"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]}
            for e in exc.errors(include_input=False, include_url=False, include_context=False)]) from None
    except services.DebriefLocked as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except WorkspaceNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@app.get("/health")
def health():
    eng = services.engine()
    return {"status": "ok", "version": __version__, "skill_families": len(eng.edges),
            "diagnostic_pairs": len(eng.pairs), "web_client": WEB_ROOT.is_dir()}


@app.get("/api/graph")
def graph():
    return services.graph()


@app.get("/api/health")
def api_health():
    return {"status": "ok"}


@app.get("/api/graph/multi-major")
def multi_major(discipline: Discipline = "all"):
    return services.multi_major(discipline)


@app.get("/api/graph/map-course")
def map_course(label: str = Query(min_length=1, max_length=200,
                                  description="Course code, coarse topic, or concept ID."),
               discipline: Discipline | None = None):
    return services.map_course(label, discipline)


@app.post("/api/graph/map-course")
def map_course_body(request: services.CourseQuery):
    return services.map_course(request.label, request.discipline)


@app.get("/api/diagnostic-pairs")
def diagnostic_pairs():
    return services.diagnostic_pairs()


@app.post("/api/battery/roster")
def battery_roster(request: services.RosterRequest):
    return _run(services.battery_roster, request)


def _issue_cookie(http: Request, response: Response, owner: str):
    if http.cookies.get("c2s_practice") != owner:
        response.set_cookie("c2s_practice", owner, httponly=True, samesite="strict",
                            secure=http.url.scheme == "https", path="/api")


def _coach_session(http: Request, response: Response):
    owner = services.establish_coach_session(http.cookies.get("c2s_practice"))
    _issue_cookie(http, response, owner)
    response.headers["Cache-Control"] = "no-store"
    return owner


@app.post("/api/battery/start")
def battery_start(request: services.BatteryStart, http: Request, response: Response):
    return _run(services.battery_start, request, _coach_session(http, response))


@app.post("/api/battery/close")
def battery_close(request: services.DrillProgress, http: Request, response: Response):
    return _run(services.close_coach_battery, request, _coach_session(http, response))


@app.post("/api/battery/commit")
def battery_commit(request: services.BatteryCommit, http: Request):
    return _run(services.battery_commit, request, http.cookies.get("c2s_practice"))


@app.post("/api/drill/next")
def drill_next(request: services.DrillProgress):
    return _run(services.drill_next, request)


@app.post("/api/drill/evaluate")
def drill_evaluate(request: services.DrillEvaluation):
    return _run(services.drill_evaluate, request)


@app.post("/api/transfer/gap")
def transfer_gap(request: services.GapRequest):
    return _run(services.transfer_gap, request)


@app.post("/api/evsi/select")
def evsi_select(request: services.EVSIRequest):
    return _run(services.evsi_select, request)


@app.get("/api/comm/templates")
def comm_templates():
    return services.coach_templates()


@app.get("/api/agent/status")
def agent_status(http: Request, response: Response):
    _coach_session(http, response)
    return _run(LLMClient.configured).status()


@app.post("/api/agent/test-connection")
def agent_test_connection(http: Request):
    return _run(_run(LLMClient.configured, http.headers).test_connection)


@app.post("/api/agent/debrief")
def agent_debrief(request: DebriefRequest, http: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    owner = (_coach_session(http, response) if request.battery_id and request.scored_case_handle
             else http.cookies.get("c2s_practice"))
    return _run(services.agent_debrief, request, owner,
                lambda: LLMClient.configured(http.headers))


@app.post("/api/agent/artifact")
def artifact(request: ArtifactRequest, http: Request, response: Response):
    return _run(services.agent_artifact, request, _coach_session(http, response),
                lambda: LLMClient.configured(http.headers))


@app.post("/api/agent/slides/generate")
def generate_slides(request: SlideDeckRequest, http: Request, response: Response):
    return _run(services.agent_slide_deck, request, _coach_session(http, response),
                lambda: LLMClient.configured(http.headers))


@app.post("/api/agent/slides/refine")
def refine_slides(request: SlideDeckRefineRequest, http: Request, response: Response):
    return _run(services.agent_slide_deck_refine, request, _coach_session(http, response),
                lambda: LLMClient.configured(http.headers))


@app.post("/api/agent/roleplay")
def agent_roleplay(request: RoleplayRequest, http: Request, response: Response):
    owner = _coach_session(http, response)
    return _run(services.agent_roleplay, request, owner, lambda: LLMClient.configured(http.headers))


@app.get("/api/agent/workflows")
def agent_workflows(http: Request, response: Response):
    memory = _run(services.workflow_memory, _coach_session(http, response))
    return {"workflows": memory.list()}


@app.get("/api/agent/workflows/{workflow_id}/skill")
def agent_workflow_skill(workflow_id: str, http: Request, response: Response):
    try:
        return _run(services.workflow_skill, _coach_session(http, response), workflow_id)
    except KeyError:
        raise HTTPException(404, "Unknown workflow") from None


@app.delete("/api/agent/workflows/{workflow_id}")
def delete_agent_workflow(workflow_id: str, http: Request, response: Response):
    owner = _coach_session(http, response)
    _run(services.workflow_memory, owner)
    try:
        services.forget_workflow(owner, workflow_id)
    except KeyError:
        raise HTTPException(404, "Unknown workflow") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"deleted": workflow_id}


@app.post("/api/agent/jd-gap")
def agent_jd_gap(request: JDGapRequest, http: Request, response: Response):
    return _run(services.agent_jd_gap, request, _coach_session(http, response),
                lambda: LLMClient.configured(http.headers))


def _copilot_events(request: CopilotRequest, http: Request, owner: str):
    """A started Copilot turn. Validation and the diagnostic lock are settled before any output."""
    events = autonomous_agent.stream_career_copilot(
        **services.copilot_arguments(request), owner=owner, client=LLMClient.configured(http.headers))
    return next(events), events


@app.post("/api/agent/chat")
def agent_chat(request: CopilotRequest, http: Request, response: Response):
    owner = _coach_session(http, response)

    def turn():
        first, events = _copilot_events(request, http, owner)
        return [first, *events][-1]["data"]
    return _run(turn)


def _sse(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, allow_nan=False)}\n\n"


@app.post("/api/agent/stream")
def agent_stream(request: CopilotRequest, http: Request):
    owner = services.establish_coach_session(http.cookies.get("c2s_practice"))
    first, events = _run(_copilot_events, request, http, owner)

    def frames():
        yield _sse(first["event"], first["data"])
        try:
            for record in events:
                yield _sse(record["event"], record["data"])
        except services.DebriefLocked as exc:  # A battery opened while the turn was running.
            yield _sse("error", {"status": 409, "detail": str(exc)})
        except WorkspaceNotFound as exc:
            yield _sse("error", {"status": 404, "detail": str(exc)})
        except sqlite3.Error:
            yield _sse("error", {"status": 503, "detail": STORAGE_UNAVAILABLE})
        except Exception:  # The stream has started, so report in-band without internals.
            yield _sse("error", {"status": 500, "detail": "The copilot turn could not be completed"})

    stream = StreamingResponse(frames(), media_type="text/event-stream",
                               headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    _issue_cookie(http, stream, owner)
    return stream


@app.get("/api/workspaces")
def workspaces(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return services.workspace_list()


@app.post("/api/workspaces", status_code=201)
def workspace_create(request: WorkspaceCreate, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return _run(services.workspace_create, request)


@app.get("/api/workspaces/{workspace_id}")
def workspace_detail(workspace_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return _run(services.workspace_detail, workspace_id)


@app.delete("/api/workspaces/{workspace_id}")
def workspace_delete(workspace_id: str):
    return _run(services.workspace_delete, workspace_id)


@app.get("/api/lab/scenarios")
def lab_scenarios(discipline: Discipline | None = None):
    return services.lab_scenarios(discipline)


@app.post("/api/lab/simulate")
def lab_simulate(request: LabSimulateRequest, http: Request, response: Response):
    return _run(services.lab_simulate, request, _coach_session(http, response))


@app.post("/api/lab/evaluate")
def lab_evaluate(request: LabEvaluateRequest, http: Request, response: Response):
    return _run(services.lab_evaluate, request, _coach_session(http, response))


@app.post("/api/lab/evsi-step")
def lab_evsi_step(request: LabEVSIStepRequest):
    return _run(services.lab_evsi_step, request)


@app.get("/api/lab/benchmark-summary")
def lab_benchmark_summary():
    return services.lab_benchmark_summary()


@app.post("/api/comm/coach")
def comm_coach(request: services.CoachRequest):
    return _run(services.comm_coach, request)


@app.get("/api/overlays")
def overlays():
    return services.overlay_catalog()


@app.get("/api/overlays/intl-us")
@app.get("/api/overlays/intl")
def intl_overlay():
    return services.intl_overlay()


@app.get("/api/overlays/{overlay_id}")
def overlay_by_id(overlay_id: str):
    try:
        return services.recruiting_overlay(overlay_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown recruiting overlay") from None


@app.get("/api/benchmarks/open-source")
def open_source_benchmarks(
    category: Literal["industry_transfer_benchmark", "socratic_tutoring_dataset"] | None = None,
    family_id: str | None = None,
):
    return services.open_source_tasks(category, family_id)


@app.post("/api/handoff/import")
def handoff_import(payload: Any = Body(...)):
    return _run(services.import_handoff, payload)


if WEB_ROOT.is_dir():
    app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="web")
