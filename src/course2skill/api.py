"""REST API and static host for the zero-build web client."""

from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import __version__, services
from .graph_engine import DATA_ROOT

WEB_ROOT = DATA_ROOT / "web"

app = FastAPI(
    title="Course2Skill",
    version=__version__,
    description="Classroom-to-industry transfer graph, uncued far-transfer drills, observed "
                "Near/Far battery gaps, and communication practice over public data.",
)


@app.exception_handler(RequestValidationError)
async def invalid_request(_, exc: RequestValidationError):
    # Report the location and rule. Submitted values are not echoed back.
    return JSONResponse(status_code=422, content={"detail": [
        {"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]})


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


@app.get("/api/graph/map-course")
def map_course(label: str = Query(min_length=1, max_length=200,
                                  description="Course code, coarse topic, or concept ID.")):
    return services.map_course(label)


@app.get("/api/diagnostic-pairs")
def diagnostic_pairs():
    return services.diagnostic_pairs()


@app.post("/api/battery/roster")
def battery_roster(request: services.RosterRequest):
    return _run(services.battery_roster, request)


@app.post("/api/battery/start")
def battery_start(request: services.BatteryStart):
    return _run(services.battery_start, request)


@app.post("/api/battery/commit")
def battery_commit(request: services.BatteryCommit):
    return _run(services.battery_commit, request)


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


@app.post("/api/comm/coach")
def comm_coach(request: services.CoachRequest):
    return _run(services.comm_coach, request)


@app.get("/api/overlays/intl")
def intl_overlay():
    return services.intl_overlay()


@app.post("/api/handoff/import")
def handoff_import(payload: Any = Body(...)):
    return _run(services.import_handoff, payload)


if WEB_ROOT.is_dir():
    app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="web")
