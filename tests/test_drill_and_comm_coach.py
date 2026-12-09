import json
import re

import httpx
import pytest

from course2skill.comm_coach import AUTHORIZATION_NOTICE, CORE, OFFICIAL_RESOURCE, coach, load_overlay
from course2skill.drill_engine import DrillSession, OBSERVATIONS
from course2skill.graph_engine import DATA_ROOT, GraphEngine, read_json
from course2skill.llm_client import LLMClient
from course2skill.schemas import RUBRIC_DIMENSIONS
from course2skill.transfer_models import counterbalance


@pytest.mark.parametrize("pair_id", OBSERVATIONS)
def test_uncued_then_near_and_independent_rubric(pair_id):
    graph = GraphEngine()
    drill = DrillSession(graph, [pair_id])
    assert drill.prompt() == {"position": 0, "context": "F",
                              "prompt": graph.pairs[pair_id]["far_item_uncued"]["prompt_en"]}
    with pytest.raises(ValueError):
        drill.assessor_guide(pair_id)
    with pytest.raises(ValueError):
        drill.commit(1)
    assert drill.commit(0)["context"] == "N"
    with pytest.raises(ValueError):
        drill.score_observations(pair_id, [])
    assert drill.commit(1) is None
    guide = drill.assessor_guide(pair_id)
    ratings = dict.fromkeys(RUBRIC_DIMENSIONS, 1)
    manual = drill.feedback(pair_id, ratings)["dimensions"]
    assert {dim: mark["score"] for dim, mark in manual.items()} == ratings
    for dim in RUBRIC_DIMENSIONS:
        result = drill.score_observations(pair_id, OBSERVATIONS[pair_id][dim])
        dimensions = result["dimensions"]
        assert dimensions[dim]["score"] == 2
        assert dimensions[dim]["anchor"] == guide[dim]
        assert sum(x["score"] for x in dimensions.values()) == 2
        assert result["evidence"] and result["assumption_delta"]
    with pytest.raises(ValueError):
        drill.feedback(pair_id, {"concept_selection": 1})
    with pytest.raises(ValueError):
        drill.score_observations(pair_id, ["unregistered_check"])


def test_counterbalanced_arm_and_block_order():
    graph = GraphEngine()
    assert set(graph.pairs) == set(OBSERVATIONS) == {
        "pair_ab_peeking_01", "pair_svd_leakage_01", "pair_grad_tail_01",
        "pair_bayes_threshold_01", "pair_mle_censoring_01", "pair_shift_temporal_01",
    }
    order = next(a for a in counterbalance(["a", "b"], 9).values() if a.order == "near_first")
    drill = DrillSession(graph, list(graph.pairs), order)
    contexts = []
    while item := drill.prompt():
        contexts.append(item["context"])
        drill.commit(item["position"])
    assert contexts == ["N"] * len(graph.pairs) + ["F"] * len(graph.pairs)


@pytest.mark.parametrize("template", CORE)
def test_overlay_changes_support_only(template):
    base = coach(template)
    enhanced = coach(template, overlay_enabled=True)
    assert base["language"] == "en-US" and base.pop("overlay") is None
    overlay = enhanced.pop("overlay")
    assert base == enhanced
    qa = next(d for d in overlay["communication_drills"] if d["id"] == "cpt_stem_opt_recruiter_qa")
    assert "DSO/ISSS" in qa["legal_notice"] and "not legal" in qa["legal_notice"]
    assert "not legal" not in qa["calibrated_template"]   # The notice stays out of the spoken line.
    assert overlay["calendar"] and qa["official_resource"].startswith("https://www.uscis.gov/")
    assert any("summer research" in entry["window"] for entry in overlay["calendar"])
    scope = next(d for d in overlay["communication_drills"] if d["id"] == "technical_project_scope_tradeoff")
    assert "two minutes" in scope["scenario"] and scope["after_example"]
    styled = coach(template, directness="gentle", formality="formal")
    assert styled["opening"] != base["opening"] and styled["closing"] != base["closing"]


def test_communication_examples_do_not_rehearse_scored_diagnoses():
    overlay = read_json(DATA_ROOT / "community/overlays/intl_us_recruiting.json")
    script = (DATA_ROOT / "web/app.js").read_text(encoding="utf-8")
    client_examples = script.split("const DRILLS = ", 1)[1].split("const SELF_CHECK", 1)[0]
    examples = json.dumps(overlay["communication_drills"]) + client_examples
    cues = (
        r"sample ratio mismatch|\bsrm\b|peeking|optional stopping|fixed.horizon",
        r"\bpca\b|training.fold|collinear|preprocessing leakage|condition number|out.of.fold",
        r"gradient clipping|learning.rate|taylor|heavy.tail|stress simulation",
        r"bayes|loss threshold|alert precision|false block|merchant calibration",
        r"censor|survival|hazard|kaplan.meier",
        r"rolling.origin|forward validation|temporal shift|forecast origin|regularization",
    )
    for cue in cues:
        assert not re.search(cue, examples, re.IGNORECASE), cue


def test_research_calendar_carries_eligibility_and_funding_checks():
    calendar = load_overlay()["calendar"]
    reu = next(entry for entry in calendar if "REU" in entry["target"])
    assert any("verify F-1/international eligibility" in step for step in reu["action_checklist"])
    summer = next(entry for entry in calendar if "March – April" in entry["window"])
    assert any("DSO/ISSS" in step and "authorized employment" in step for step in summer["action_checklist"])


def test_retention_and_forecast_rubrics_match_the_applied_tasks():
    pairs = GraphEngine().pairs
    retention = pairs["pair_mle_censoring_01"]["far_item_uncued"]
    observations = OBSERVATIONS["pair_mle_censoring_01"]
    assert not re.search("boundary|sandwich", json.dumps([retention, observations]), re.IGNORECASE)
    assert "right-censored" in retention["rubric"]["concept_selection"]
    assert "uses_event_and_survival_contributions" in observations["method_adaptation"]
    assert "hazard" in retention["rubric"]["method_adaptation"]
    assert "checks_later_survival_curve_at_renewals" in observations["verification"]

    forecast = pairs["pair_shift_temporal_01"]["far_item_uncued"]
    assert not re.search("replay|mix of customers|repeat customers|rolling", forecast["prompt_en"], re.IGNORECASE)
    assert "tree depth" in forecast["rubric"]["method_adaptation"]
    assert "compares_capacity_controls_on_forward_windows" in OBSERVATIONS["pair_shift_temporal_01"]["method_adaptation"]


def test_overlay_renders_community_edits_and_keeps_the_notice_separate(tmp_path):
    raw = read_json(DATA_ROOT / "community/overlays/intl_us_recruiting.json")
    shipped = load_overlay()["communication_drills"][0]
    assert shipped["calibrated_template"] == raw["communication_drills"][0]["calibrated_template"]
    assert shipped["legal_notice"] == raw["communication_drills"][0]["legal_notice"]

    edited = "If my DSO authorizes CPT, I can intern this summer."
    raw["communication_drills"] = [
        {"id": "edited", "scenario": "s", "calibrated_template": edited,
         "legal_notice": "Check with your DSO/ISSS first. This is not legal advice."},
        {"id": "thin_notice", "scenario": "s", "calibrated_template": "My OPT starts in June.",
         "legal_notice": "Ask your advisor.", "official_resource": "https://example.com/opt"},
        {"id": "no_notice", "scenario": "Recruiter asks about work authorization.",
         "calibrated_template": "I will confirm and follow up."},
        {"id": "unrelated", "scenario": "Coffee chat.", "after_example": "Could we talk options?",
         "scoring_hook": "accent"}]
    path = tmp_path / "overlay.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    edit, thin, none, unrelated = load_overlay(path)["communication_drills"]
    # A community edit is rendered as written, with its own notice beside it.
    assert edit["calibrated_template"] == edited
    assert edit["legal_notice"] == "Check with your DSO/ISSS first. This is not legal advice."
    # A notice missing a required part is completed, and an unofficial link is replaced.
    assert thin["calibrated_template"] == "My OPT starts in June."
    assert thin["legal_notice"] == "Ask your advisor. " + AUTHORIZATION_NOTICE
    assert thin["official_resource"] == OFFICIAL_RESOURCE
    # A drill about work authorization always gets a notice, never merged into the sentence.
    assert none["calibrated_template"] == "I will confirm and follow up."
    assert none["legal_notice"] == AUTHORIZATION_NOTICE
    assert "legal_notice" not in unrelated and "scoring_hook" not in unrelated


def test_offline_and_compatible_transport():
    client = LLMClient()
    assert client.follow_up("workplace") == client.follow_up("workplace") == coach("workplace")["follow_up"]

    def endpoint(req):
        assert req.url.path == "/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer mock"
        assert json.loads(req.content)["model"] == "demo-model"
        return httpx.Response(200, json={"choices": [{"message": {"content": "What would you verify?"}}]})

    remote = LLMClient(base_url="https://example.invalid/v1", model="demo-model", api_key="mock",
                       transport=httpx.MockTransport(endpoint))
    assert remote.follow_up("technical_interview") == "What would you verify?"
