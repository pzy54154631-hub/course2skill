"""Command line entry points: map-course, artifact, copilot, drill, evaluate-gap, lab, serve, mcp."""

import json
import sys
from pathlib import Path

import click
import typer

from . import services
from .llm_client import LLMClient, ProviderError
from .schemas import ArtifactRequest, LabSimulateRequest, WorkspaceCreate
from .schemas import RUBRIC_DIMENSIONS

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Classroom-to-industry transfer diagnostics over public data.")
lab_app = typer.Typer(add_completion=False, no_args_is_help=True,
                      help="Executable counterfactual simulators and their benchmark summary.")
app.add_typer(lab_app, name="lab")


@app.callback()
def _console():
    # Legacy consoles cannot encode every character in the public prompts.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def _emit(data) -> None:
    typer.echo(json.dumps(data, indent=2))


def _fail(exc: Exception):
    typer.echo(f"Error: {exc}", err=True)
    raise typer.Exit(code=2)


@app.command("map-course")
def map_course(label: str = typer.Argument(..., help="Course code, coarse topic, or concept ID."),
               discipline: str | None = typer.Option(None, help="Career discipline, or all.")):
    """Map a course to industry skills, assumption deltas, and external prerequisites."""
    try:
        query = services.CourseQuery(label=label, discipline=discipline)
        _emit(services.map_course(query.label, query.discipline))
    except ValueError as exc:
        _fail(exc)


@app.command()
def artifact(family_id: str, artifact_type: str, target_market: str = "global",
             ui_language: str = "en-US", project_notes: str | None = None):
    """Write a career artifact to stdout as Markdown."""
    try:
        request = ArtifactRequest(family_id=family_id, artifact_type=artifact_type,
                                  target_market=target_market, ui_language=ui_language,
                                  user_project_notes=project_notes)
        owner = services.establish_coach_session(None)
        typer.echo(services.agent_artifact(request, owner, LLMClient.configured)["markdown"], nl=False)
    except (ValueError, ProviderError):
        _fail("Check the artifact options, practice notes and provider settings")


@app.command()
def copilot(
    goal: str = typer.Argument(..., help="What you want help with, in English or Chinese."),
    discipline: str = typer.Option("all", help="Career discipline, or all."),
    target_market: str = typer.Option("global", help="cn, us or global."),
    ui_language: str = typer.Option("en-US", help="en-US or zh-CN."),
    jd_file: Path | None = typer.Option(None, exists=True, dir_okay=False, readable=True,
                                        help="Text file with a public job description."),
    project_notes: str | None = typer.Option(None, help="Your own project summary or bullets."),
    db_path: Path | None = typer.Option(None, help="SQLite file that keeps this turn in a workspace."),
    workspace_id: str | None = typer.Option(None, help="Existing workspace to continue."),
    as_json: bool = typer.Option(False, "--json", help="Print the whole turn as JSON."),
):
    """Run one autonomous copilot turn and print its reply as Markdown."""
    from . import autonomous_agent

    try:
        if db_path is not None:
            services.configure_workspace_store(db_path)
            if workspace_id is None:
                created = services.workspace_create(WorkspaceCreate(
                    title=" ".join(goal.split())[:120] or "Career workspace", discipline=discipline,
                    target_market=target_market, ui_language=ui_language))
                workspace_id = created["workspace"]["workspace_id"]
                typer.echo(f"Workspace: {workspace_id}", err=True)
        turn = autonomous_agent.run_career_copilot(
            message=goal, discipline=discipline, target_market=target_market, ui_language=ui_language,
            workspace_id=workspace_id, project_notes=project_notes,
            jd_text=jd_file.read_text(encoding="utf-8") if jd_file else None,
            client=LLMClient.configured())
    except (ValueError, LookupError, OSError):
        _fail("Check the goal, options, job description file and workspace")
    if as_json:
        _emit(turn)
    else:
        typer.echo(turn["response"])


@app.command()
def drill(
    pair_id: list[str] = typer.Option(
        None, "--pair-id", help="Public diagnostic pair. Repeat to build a battery. "
                                "Default: every pair."),
):
    """Administer uncued Far cases before Near items, then score a four-dimension rubric."""
    try:
        step = services.battery_start(services.BatteryStart(pair_ids=list(pair_id) or None))
    except ValueError as exc:
        _fail(exc)
    battery_id = step["battery_id"]
    typer.echo("Work each item out on your own. Nothing you write is collected here.")
    while step["stage"] == "administer":
        item = step["item"]
        kind = "Applied case" if item["context"] == "F" else "Textbook item"
        typer.echo(f"\nItem {item['position'] + 1} of {step['total_items']} · {kind}\n{item['prompt']}")
        typer.prompt("Press Enter to commit your response", default="", show_default=False,
                     prompt_suffix=" ")
        step = services.battery_commit(services.BatteryCommit(
            battery_id=battery_id, position=item["position"]))

    typer.echo(f"\nBattery complete. Rate each applied case ({step['rating_scale']}).")
    for case in step["cases"]:
        typer.echo(f"\nCase {case['pair_id']}")
        marks: dict = {"observations": []} if case["observation_checklist"] else {"ratings": {}}
        for dimension in RUBRIC_DIMENSIONS:
            typer.echo(f"  {dimension}: {case['assessor_guide'][dimension]}")
            if case["observation_checklist"]:
                marks["observations"] += [
                    label for label in case["observation_checklist"][dimension]
                    if typer.confirm(f"    Observed: {label.replace('_', ' ')}?", default=False)]
            else:
                marks["ratings"][dimension] = typer.prompt("    Rating", type=click.IntRange(0, 2))
        feedback = services.drill_evaluate(services.DrillEvaluation(
            battery_id=battery_id, pair_id=case["pair_id"], **marks))
        typer.echo("  Rubric (each dimension scored independently):")
        for dimension, entry in feedback["dimensions"].items():
            typer.echo(f"    {dimension}: {entry['score']}/2. Follow-up: {entry['follow_up']}")
        typer.echo("  Textbook key points: " + "; ".join(feedback["near_key_points"]))


@app.command("evaluate-gap")
def evaluate_gap(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True,
                                help="JSON file with events and optional order and pair_weights."),
):
    """Report absolute Near and Far scores with the observed battery gap and intervals.

    A file of events is a retrospective calculation: the result is labeled
    caller_supplied_retrospective and its order control is unverified.
    """
    try:
        request = services.GapRequest.model_validate(json.loads(path.read_text(encoding="utf-8")))
        result = services.transfer_gap(request)
    except ValueError as exc:
        _fail(exc)
    _emit(result)


@lab_app.command("simulate")
def lab_simulate(
    family_id: str = typer.Argument(..., help="Pathway ID, for example cs_dsa_to_production_latency."),
    level: str = typer.Option("L1", help="L0 clean textbook, L1 single violation, L2 compound "
                                         "failure, or L3 null control."),
    severity: float = typer.Option(1.0, help="Mutation severity from 0.25 to 2.0."),
    seed: int = typer.Option(42, help="Simulator seed."),
    ui_language: str = typer.Option("en-US", help="en-US or zh-CN."),
):
    """Run one seeded counterfactual pathway simulation and print its telemetry as JSON."""
    try:
        request = LabSimulateRequest(family_id=family_id, level=level, severity=severity, seed=seed,
                                     ui_language=ui_language)
        _emit(services.lab_simulate(request))
    except ValueError as exc:
        _fail(exc)


@lab_app.command("benchmark")
def lab_benchmark():
    """Print the summary of the simulator benchmark and the synthetic EVSI ablation as JSON."""
    _emit(services.lab_benchmark_summary())


@app.command()
def serve(host: str = typer.Option("127.0.0.1", help="Interface to bind."),
          port: int = typer.Option(8000, help="Port to bind."),
          db_path: Path | None = typer.Option(
              None, help="SQLite file for workspaces, Copilot turns, JD reports and learned workflows. "
                         "Defaults to COURSE2SKILL_DB_PATH, or to memory when that is unset.")):
    """Start the REST API and web client."""
    import uvicorn

    if db_path is not None:
        try:
            services.configure_workspace_store(db_path)
        except ValueError as exc:
            _fail(exc)
    uvicorn.run("course2skill.api:app", host=host, port=port)


@app.command()
def mcp():
    """Start the MCP server on stdin and stdout."""
    from .mcp_server import main

    main()


if __name__ == "__main__":
    app()
