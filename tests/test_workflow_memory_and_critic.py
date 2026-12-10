import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import httpx
import pytest
from fastapi.testclient import TestClient

from course2skill import career_graph, llm_client, services
from course2skill.api import app
from course2skill.career_artifacts import critique_and_refine_artifact, render_artifact
from course2skill.comm_coach import AUTHORIZATION_NOTICE
from course2skill.schemas import ArtifactRequest
from course2skill.workflow_memory import ARTIFACT_TOOLS, SEEDS, WorkflowMemory


CS = "cs_dsa_to_production_latency"
DS = "stat_testing_to_ab_experimentation"
CRITERIA = {"production_specificity", "structure_and_actionability", "open_source_grounding",
            "epistemic_and_metric_honesty"}
TURN = {"scenario_id": "metric_definition_discrepancy", "persona": "staff_ds", "user_message": "Check with Finance."}


@pytest.fixture
def client():
    with TestClient(app, headers={"X-LLM-Mode": "offline"}) as api:
        yield api


def catalog(client):
    return {r["id"]: r for r in client.get("/api/agent/workflows").json()["workflows"]}


def verify_review(review):
    assert {c["id"] for c in review["criteria"]} == CRITERIA
    assert sum(c["before"] for c in review["criteria"]) == review["score_before"]
    assert sum(c["after"] for c in review["criteria"]) == review["score_after"]
    assert review["max_score"] == 4
    assert review["refined"] == (review["score_before"] < 4)
    assert review["summary_en"] and review["summary_zh"]


@pytest.mark.parametrize("path,body", [
    ("artifact", {"family_id": CS, "artifact_type": "resume_star", "user_project_notes": "Project orchid-secret."}),
    ("debrief", {"family_id": DS, "cued_practice": True, "user_diagnosis": "Project orchid-secret."}),
    ("roleplay", {**TURN, "user_message": "Project orchid-secret."}),
])
def test_execution_reuse_export_and_deletion(client, path, body):
    initial = catalog(client)
    assert set(initial) == {r.id for r in SEEDS}
    result = client.post("/api/agent/" + path, json=body, headers={"X-LLM-API-Key": "test-secret-key"}).json()
    verify_review(result["critic_review"])
    assert result["workflow_used"]["id"] in initial
    learned = result["workflow_induced"]
    row = catalog(client)[learned]
    assert row["source"] == "online_induced" and row["uses"] == 1
    repeated = client.post("/api/agent/" + path, json={**body, "workflow_id": learned}).json()
    assert repeated["workflow_used"]["id"] == repeated["workflow_induced"] == learned
    rows = catalog(client)
    assert rows[learned]["uses"] == 2 and len(rows) == 5
    for step in [*row["parameterized_steps_en"], *row["parameterized_steps_zh"]]:
        assert re.search(r"\[(COURSE|FAMILY|DISCIPLINE|ARTIFACT_TYPE|PERSONA)\]", step)
    exported = client.get(f"/api/agent/workflows/{learned}/skill").json()
    assert (exported["filename"], exported["workflow_id"]) == ("SKILL.md", learned)
    start, header, body = exported["markdown"].split("---\n", 2)
    fields = dict(line.split(": ", 1) for line in header.splitlines())
    assert start == "" and re.fullmatch(r"[a-z0-9-]+", fields["name"])
    assert json.loads(fields["description"]) == row["description_en"]
    assert all(step in body for step in row["parameterized_steps_en"])
    memory_text = json.dumps(rows, ensure_ascii=False) + exported["markdown"]
    assert "orchid-secret" not in memory_text and "test-secret-key" not in memory_text
    for pair in services.engine().pairs.values():
        assert pair["far_item_uncued"]["prompt_en"] not in memory_text
        assert all(anchor not in memory_text for anchor in pair["far_item_uncued"]["rubric"].values())
    assert learned not in catalog(TestClient(app))
    url = f"/api/agent/workflows/{learned}"
    assert client.delete(url).is_success and learned not in catalog(client)
    assert client.delete(url).status_code == client.get(url + "/skill").status_code == 404
    assert client.delete("/api/agent/workflows/" + next(iter(initial))).status_code == 400


def test_memory_uses_closed_vocabulary_and_has_bounded_atomic_induction():
    memory = WorkflowMemory()
    args = ("cs_swe", "us", "resume_star", ARTIFACT_TOOLS)
    with ThreadPoolExecutor(max_workers=8) as pool:
        learned = list(pool.map(lambda _: memory.induce_from_execution(*args), range(32)))
    assert len({r.id for r in learned}) == 1
    assert memory.get(learned[0].id).uses == 32
    for bad in (("private", *args[1:]), (args[0], "private", *args[2:]),
                (*args[:2], "private", args[3]), (*args[:3], ["read_career_family", "private"])):
        with pytest.raises(ValueError):
            memory.induce_from_execution(*bad)
    for discipline, market, kind in product(("ds_math", "cs_swe", "econ_fin", "bio_health", "ece_eng"),
                                             ("us", "cn", "any"), ("resume_star", "interview_prep")):
        memory.induce_from_execution(discipline, market, kind, ARTIFACT_TOOLS)
    assert len(memory.list()) == 24 and memory.get(learned[0].id).uses >= 32
    hits = memory.retrieve("STAR", "cs_swe", "us", "resume_star")
    assert len(hits) == 2 and all(r.workflow_kind == "resume_star" and r.target_market in ("any", "us") for r in hits)


def test_locked_or_mismatched_requests_do_not_train(client):
    initial = catalog(client)
    body = {"family_id": CS, "artifact_type": "interview_prep"}
    assert client.post("/api/agent/artifact", json={**body, "workflow_id": SEEDS[-1].id}).status_code == 422
    client.post("/api/battery/start", json={"skill_families": [DS]}).raise_for_status()
    assert client.post("/api/agent/artifact", json={**body, "family_id": DS}).status_code == 409
    assert catalog(client) == initial


def test_diagnostic_text_in_practice_never_enters_recipe(client):
    catalog(client)
    pair = services.engine().pairs["pair_ab_peeking_01"]
    anchor = next(iter(pair["far_item_uncued"]["rubric"].values()))
    body = {"family_id": DS, "cued_practice": True, "user_diagnosis": anchor}
    result = client.post("/api/agent/debrief", json=body).json()
    key = result["workflow_induced"]
    assert anchor not in client.get(f"/api/agent/workflows/{key}/skill").text
    assert anchor not in json.dumps(catalog(client))
    assert client.post("/api/agent/artifact", json={"family_id": CS, "artifact_type": "resume_star",
                                                    "user_project_notes": anchor}).status_code == 422


@pytest.mark.parametrize("language", ["en-US", "zh-CN"])
def test_critic_marks_individual_dimensions_and_rescores(language):
    family = career_graph.families(services.engine())[CS]
    req = ArtifactRequest(family_id=CS, artifact_type="resume_star", ui_language=language)
    draft = render_artifact(req, family)
    improved = critique_and_refine_artifact(draft, req, family)
    review = improved["critic_review"]
    verify_review(review)
    assert [c["id"] for c in review["criteria"] if not c["before"]] == ["open_source_grounding"]
    assert review["score_after"] == 4 and "[your metric]" in improved["markdown"]
    again = critique_and_refine_artifact(improved, req, family)
    assert not again["critic_review"]["refined"] and again["markdown"] == improved["markdown"]
    weak = {**draft, "markdown": "Guaranteed an offer. Saved $3400 and doubled revenue."}
    repaired = critique_and_refine_artifact(weak, req, family)
    assert repaired["critic_review"]["score_before"] == 0 and repaired["critic_review"]["score_after"] == 4
    assert all(term not in repaired["markdown"] for term in ("3400", "doubled revenue", "Guaranteed"))


def test_live_weak_coaching_replaced_with_verified_advice(client, monkeypatch):
    def provider(req):
        messages = json.loads(req.content)["messages"]
        if messages[-1]["role"] == "tool":
            message = {"content": json.dumps({"stakeholder_reply": "Interesting.", "coaching_feedback": {
                "strengths": ["Your change saved 80% of spending."], "sharper_phrasing": "Good.",
                "clarity_checks": []}})}
        else:
            message = {"tool_calls": [{"type": "function", "id": "a", "function": {
                "name": "analyze_communication", "arguments": "{}"}}]}
        return httpx.Response(200, json={"choices": [{"message": message}]})
    monkeypatch.setattr(llm_client, "_PinnedTransport", lambda **_: httpx.MockTransport(provider))
    result = TestClient(app).post("/api/agent/roleplay", json={**TURN, "user_message": "Can I mention OPT?"},
                                  headers={"X-LLM-Preset": "deepseek", "X-LLM-API-Key": "test-key"}).json()
    review = result["critic_review"]
    verify_review(review)
    assert (review["score_before"], review["score_after"]) == (0, 4)
    assert result["legal_notice"] == AUTHORIZATION_NOTICE and "80%" not in json.dumps(result)
