"""Public PMRC decks, evidence-constrained editing, exports and release locks."""
import json
from copy import deepcopy

import httpx
import pytest
from fastapi.testclient import TestClient

from course2skill import llm_client, services
from course2skill.api import app
from course2skill.comm_coach import AUTHORIZATION_NOTICE
from course2skill.slide_deck import (
    build_career_slide_deck, refine_career_slide_deck, render_beamer_latex, render_marp_markdown,
)

CS = "cs_dsa_to_production_latency"
DS = "stat_testing_to_ab_experimentation"
GENERATE = "/api/agent/slides/generate"
REFINE = "/api/agent/slides/refine"
OFFLINE = {"X-LLM-Mode": "offline"}


@pytest.mark.parametrize("market", ["global", "cn", "us"])
@pytest.mark.parametrize("language,lang", [("en-US", "en"), ("zh-CN", "zh")])
def test_catalog_decks(market, language, lang):
    catalog = services.multi_major()["skill_families"]
    assert len(catalog) >= 12
    majors = set()
    for f in catalog:
        deck = build_career_slide_deck(f["family_id"], target_market=market, ui_language=language)
        assert deck == json.loads(json.dumps(deck))
        majors.add(deck["discipline"])
        assert deck["title"] == f["title"][lang]
        assert deck["target_market"] == market and deck["ui_language"] == language
        assert deck["revision"] == 1 and deck["revision_log"] == []
        slides = deck["slides"]
        assert [s["stage"] for s in slides] == ["problem", "mechanism", "results", "conclusion"]
        assert [s["index"] for s in slides] == [1, 2, 3, 4]
        for s in slides:
            assert 1 <= len(s["bullets"]) <= 4 and s["word_count"] > 0
            assert s["source_verified"] and s["speaker_notes"] and s["core_message"]
            assert s["cognitive_load"] in {"low", "moderate", "high"}
        assert slides[1]["assumption_delta"] == {k: v[lang] for k, v in f["assumption_delta"][0].items()}
        assert slides[1]["formula_or_invariant"] in render_beamer_latex(deck)
        assert slides[2]["sources"][0]["url"] == f["practice_tasks"][0]["url"]
        assert "[your metric]" in slides[3]["bullets"][0]
        audit = deck["pedagogy_audit"]
        assert audit["structure"] == "PMRC" and audit["epistemic_honesty_verified"]
        assert audit["source_verified"] and audit["latex_preserved"]
        assert audit["avg_words_per_slide"] == round(sum(s["word_count"] for s in slides) / 4)
        assert audit["max_bullets_per_slide"] == max(len(s["bullets"]) for s in slides)
    assert majors == {"math_ds", "bio_chem", "econ_finance", "engineering", "cs_systems"}


@pytest.mark.parametrize("instruction,action,target,marker", [
    ("Simplify slide 4", "simplify", 4, "[your metric]"),
    ("降低负荷，第2页", "simplify", 2, "检测"),
    ("Add a Staff DS follow-up question", "followup", 3, "Staff follow-up"),
    ("第1页加入追问", "followup", 1, "资深面试官"),
    ("切到国内秋招面试视角", "cn", 1, "技术一面"),
    ("China campus lens", "cn", 1, "China campus"),
    ("US behavioral interview", "us", 4, "[your metric]"),
    ("第2页改成美国简历风格", "us", 2, "STAR"),
    ("Add open-source benchmark proof", "benchmark", 3, "Google Benchmark"),
    ("第2页加开源实战", "benchmark", 2, "Google Benchmark"),
    ("Make slide 1 bilingual", "bilingual", 1, " / "),
    ("第3页用双语", "bilingual", 3, " / "),
    ("Emphasize risk on slide 3", "focus", 3, None),
])
def test_targeted_revisions(instruction, action, target, marker):
    language = "zh-CN" if any(ord(c) > 127 for c in instruction) else "en-US"
    original = build_career_slide_deck(CS, ui_language=language)
    deck = refine_career_slide_deck(original, instruction, ui_language=language)
    assert original["revision"] == 1 and deck["revision"] == 2
    assert deck["revision_log"][0]["action"] == action and deck["revision_log"][0]["slides"] == [target]
    selected = deck["slides"][target - 1]
    assert selected != original["slides"][target - 1]
    assert all(s == original["slides"][i] for i, s in enumerate(deck["slides"]) if i != target - 1)
    if marker:
        assert marker in " ".join(selected["bullets"])
    if action == "simplify":
        assert selected["cognitive_load"] == "low" and len(selected["bullets"]) <= 3
    if action == "followup":
        assert ("先说决策" if language == "zh-CN" else "Start with your decision") in selected["speaker_notes"]
    if action == "benchmark":
        assert any(s["name"] == marker for s in selected["sources"])
    assert deck["pedagogy_audit"]["avg_words_per_slide"] == round(sum(s["word_count"] for s in deck["slides"]) / 4)


def test_repeated_whole_deck_and_explicit_target():
    deck = refine_career_slide_deck(build_career_slide_deck(DS), "China lens on all slides")
    assert deck["target_market"] == "cn" and deck["revision_log"][0]["slides"] == [1, 2, 3, 4]
    result = refine_career_slide_deck(deck, "精简第1页", slide_index=4)
    assert result["revision"] == 3 and result["revision_log"][-1]["slides"] == [4]
    assert result["slides"][:3] == deck["slides"][:3]
    with pytest.raises(ValueError):
        refine_career_slide_deck(result, "Simplify slide 12")


@pytest.mark.parametrize("release", ["close", "commit"])
def test_active_owner_and_explicit_battery_block_both_routes(release):
    owner = TestClient(app, headers=OFFLINE)
    visitor = TestClient(app, headers=OFFLINE)
    generate = {"family_id": CS}
    deck = owner.post(GENERATE, json=generate).json()["deck"]
    refine = {"deck": deck, "instruction": "Add a follow-up"}
    start = owner.post("/api/battery/start", json={"skill_families": [DS]}).json()
    token = {"battery_id": start["battery_id"]}
    for path, body in ((GENERATE, generate), (REFINE, refine)):
        assert owner.post(path, json=body).status_code == 409
        assert visitor.post(path, json={**body, **token}).status_code == 409
        assert visitor.post(path, json=body).is_success
    if release == "close":
        assert owner.post("/api/battery/close", json=token).is_success
    else:
        for i in range(start["total_items"]):
            assert owner.post("/api/battery/commit", json={**token, "position": i}).is_success
    for path, body in ((GENERATE, generate), (REFINE, refine)):
        result = owner.post(path, json={**body, **token})
        assert result.is_success and result.headers["cache-control"] == "no-store"
        assert result.json()["marp_markdown"] == render_marp_markdown(result.json()["deck"])


@pytest.mark.parametrize("response,mode", [
    ({"action": "focus", "option": 1}, "live_llm"),
    ({"action": "focus", "option": True}, "offline"),
    ({"action": "focus", "option": 13}, "offline"),
    ({"action": "focus", "option": 1, "core_message": "Reduced costs by 81%."}, "offline"),
    ("invalid JSON", "offline"), (None, "offline"),
])
def test_live_selection_and_fallback(response, mode):
    def provider(request):
        prompt, context = json.loads(request.content)["messages"]
        assert "Cognitive Load Theory" in prompt["content"]
        assert json.loads(context["content"])["slides"][0]["index"] == 1
        if response is None:
            return httpx.Response(503)
        content = response if isinstance(response, str) else json.dumps(response)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = llm_client.LLMClient(base_url="http://localhost/v1", model="mock", transport=httpx.MockTransport(provider))
    deck = refine_career_slide_deck(build_career_slide_deck(CS), "Tailor slide 1", client=client)
    assert deck["revision_log"][0]["mode"] == mode
    key = "consequence" if mode == "live_llm" else "detection_method"
    assert deck["slides"][0]["core_message"] == deck["slides"][1]["assumption_delta"][key]
    assert "81%" not in json.dumps(deck)


def test_battery_opened_during_provider_call_blocks_release(monkeypatch):
    owner = TestClient(app)
    deck = owner.post(GENERATE, json={"family_id": CS}).json()["deck"]
    def provider(request):
        assert owner.post("/api/battery/start", json={"skill_families": [DS]}).is_success
        return httpx.Response(503)
    monkeypatch.setattr(llm_client, "_PinnedTransport", lambda **_: httpx.MockTransport(provider))
    reply = owner.post(REFINE, json={"deck": deck, "instruction": "Simplify slide 2"},
                       headers={"X-LLM-Preset": "deepseek", "X-LLM-API-Key": "fixture_key"})
    assert reply.status_code == 409


def test_verified_content_and_strict_input_boundary():
    client = TestClient(app, headers=OFFLINE)
    base = build_career_slide_deck(CS)
    for key in ("title", "core_message", "formula_or_invariant", "speaker_notes"):
        forged = deepcopy(base)
        forged["slides"][1][key] = "Unverified observation"
        assert client.post(REFINE, json={"deck": forged, "instruction": "simplify"}).status_code == 422
    for body in ({"project_notes": "成绩：PRIVATE"}, {"unknown": "PRIVATE"}, {"family_id": "missing"}):
        result = client.post(GENERATE, json={"family_id": CS, **body})
        assert result.status_code == 422 and "PRIVATE" not in result.text
    for body in ({"slide_index": 0}, {"unknown": True}, {"instruction": "作业答案：PRIVATE"}):
        assert client.post(REFINE, json={"deck": base, "instruction": "shorter", **body}).status_code == 422


def test_export_structure_math_notes_and_sources():
    notes = "Measured 14% on A&B_set. CPT timing. -->\n---\n\\input{sample}"
    deck = build_career_slide_deck(CS, project_notes=notes)
    formula = deck["slides"][1]["formula_or_invariant"]
    assert notes in deck["slides"][3]["speaker_notes"] and AUTHORIZATION_NOTICE in deck["slides"][3]["speaker_notes"]
    md = render_marp_markdown(deck)
    assert md.startswith("---\nmarp: true\ntheme: default\npaginate: true\nmath: katex\n---")
    assert len(md.split("\n\n---\n\n")) == 4 and md.count("<!--") == md.count("-->") == 4
    tex = render_beamer_latex(deck)
    assert tex.startswith(r"\documentclass{beamer}") and r"\usetheme{Madrid}" in tex
    assert tex.count(r"\begin{frame}{") == tex.count(r"\end{frame}") == 4
    assert r"\frame{\titlepage}" in tex and tex.rstrip().endswith(r"\end{document}")
    assert r"14\% on A\&B\_set" in tex and r"\input{sample}" not in tex
    assert formula in md and formula in tex
    url = deck["slides"][2]["sources"][0]["url"]
    assert url in md and url in tex
    assert r"\usepackage[UTF8,fontset=fandol]{ctex}" in render_beamer_latex(build_career_slide_deck(CS, ui_language="zh-CN"))
