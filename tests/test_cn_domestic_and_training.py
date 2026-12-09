"""Domestic recruiting, source provenance and reproducible public training seeds."""

import json
import os
import re
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, FormatChecker

from course2skill import coach_agent, services
from course2skill.api import app
from course2skill.graph_engine import DATA_ROOT, read_json
from course2skill.llm_client import LLMClient, LLM_PRESETS, validate_llm_base_url
from training.train_unsloth_dpo import mathdial_example

client = TestClient(app)


def validate_file(data, schema):
    contract = read_json(DATA_ROOT / "schemas" / schema)
    Draft202012Validator.check_schema(contract)
    Draft202012Validator(contract, format_checker=FormatChecker()).validate(data)


def test_overlay_catalog_and_legacy_routes():
    rows = client.get("/api/overlays").json()["overlays"]
    assert {row["overlay_id"] for row in rows} == {"intl_us_recruiting", "cn_tech_quant_recruiting"}
    legacy = client.get("/api/overlays/intl").json()
    for alias in ("intl-us", "intl_us_recruiting"):
        assert client.get(f"/api/overlays/{alias}").json() == legacy
    assert client.get("/api/overlays/unknown").status_code == 404
    raw = client.get("/api/overlays/cn_tech_quant_recruiting").json()
    validate_file(raw, "cn_recruiting_overlay.schema.json")
    assert raw == read_json(DATA_ROOT / "community/overlays/cn_tech_quant_recruiting.json")
    text = json.dumps(raw, ensure_ascii=False).lower()
    assert not coach_agent.TECHNICAL_CUES.search(text)
    assert not re.search(r"\d+\s*[%％]|主成分|共线性|删失|阈值|滚动原点|梯度|转正率|就业率", text)
    assert not any(pair in text for pair in services.engine().pairs)
    assert len(raw["recruiting_calendar_radar"]) == 4
    assert len(raw["communication_drills"]) == 4
    for drill in raw["communication_drills"]:
        reply = client.post("/api/agent/roleplay", headers={"X-LLM-Mode": "offline"}, json={
            "scenario_id": drill["id"], "persona": "hiring_manager", "ui_language": "zh-CN",
            "user_message": "我建议先确认安排。我会提前两天同步。请确认可以吗？"})
        assert reply.is_success
        assert drill["example"]["zh"] in reply.json()["coaching_feedback"]["sharper_phrasing"]


@pytest.mark.parametrize(("query", "concepts"), [
    ("线性代数", {"svd_conditioning_projection"}),
    ("概率论与数理统计", {"hypothesis_testing_power", "bayes_theorem", "mle"}),
    ("回归分析", {"svd_conditioning_projection"}), ("时间序列", {"bias_variance"}),
    ("机器学习", {"svd_conditioning_projection", "bias_variance", "gradients_taylor_approximation"}),
    ("高等数学", {"gradients_taylor_approximation"}), ("数理统计", {"hypothesis_testing_power", "mle"}),
    ("计量经济学", {"svd_conditioning_projection", "hypothesis_testing_power"}),
])
def test_chinese_course_crosswalk(query, concepts):
    with_body = client.post("/api/graph/map-course", json={"label": query})
    assert with_body.json() == client.get("/api/graph/map-course", params={"label": query}).json()
    assert {m["course_concept"]["id"] for m in with_body.json()["matches"]} == concepts
    assert all("diagnostic_pair_ids" not in row for row in with_body.json()["matches"])


@pytest.mark.parametrize("query", ["数据结构", "算法"])
def test_implementation_course_is_labeled_as_related_practice(query):
    matches = client.post("/api/graph/map-course", json={"label": query}).json()["matches"]
    assert matches and all(row["mapping_scope"] == "related_implementation_practice" for row in matches)


def test_domestic_practice_rejects_marked_private_material():
    response = client.post("/api/agent/roleplay", json={"scenario_id": "cn_internship_timeline",
        "persona": "hiring_manager", "user_message": "成绩：私人内容", "ui_language": "zh-CN"})
    assert response.status_code == 422 and "私人内容" not in response.text


def test_catalog_filters_and_public_sources():
    endpoint = "/api/benchmarks/open-source"
    catalog = client.get(endpoint).json()
    validate_file(catalog, "open_source_transfer_tasks.schema.json")
    assert catalog == read_json(DATA_ROOT / "community/benchmarks/open_source_transfer_tasks.json")
    tasks = catalog["tasks"]
    assert len(tasks) == 8
    assert {row["id"] for row in tasks} == {
        "ds_1000", "infiagent_dabench", "mle_bench", "science_agent_bench", "bird_sql",
        "mathdial", "mathtutorbench", "bridge_tutoring"}
    for row in tasks:
        url = urlsplit(row["url"])
        assert url.scheme == "https" and url.hostname
        assert set(row["mapped_family_ids"]) <= services.engine().edges.keys()
        for field in ("classroom_to_job_gap_tested", "how_to_use_with_course2skill"):
            assert re.search(r"[\u4e00-\u9fff]", row[field]["zh"])
        assert row["provenance"] == "external_open_source_reference"
    for category in {row["category"] for row in tasks}:
        for family in [None, *services.engine().edges, "pca_leakage", "unmapped"]:
            params = {"category": category}
            if family:
                params["family_id"] = family
            expected = [r for r in tasks if r["category"] == category and
                        (not family or family in r["mapped_family_ids"] + r["mapped_task_ids"])]
            assert client.get(endpoint, params=params).json()["tasks"] == expected


@pytest.mark.parametrize("preset", ["deepseek", "qwen", "kimi", "glm"])
def test_china_presets(preset):
    url, model = LLM_PRESETS[preset]
    if preset == "deepseek":
        assert model == "deepseek-flash"
    assert validate_llm_base_url(url) == url
    config = LLMClient.configured({"x-llm-preset": preset, "x-llm-api-key": "example-secret"})
    assert (config.base_url, config.model) == (url, model)
    script = (DATA_ROOT / "web/app.js").read_text(encoding="utf-8")
    assert f"['{url}', '{model}']" in script


def test_cpu_export_is_reproducible_and_public(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for target in (first, second):
        subprocess.run([sys.executable, "-m", "training.export_sft_dpo_dataset", "--output-dir", str(target)],
                       cwd=DATA_ROOT, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert {p.name for p in first.iterdir()} == {"sft_transfer_coach.jsonl", "dpo_socratic_vs_spoiler.jsonl"}
    for path in first.iterdir():
        output = path.read_bytes()
        assert output == (second / path.name).read_bytes()
        assert b"\r" not in output
        rows = [json.loads(line) for line in output.decode("utf-8").splitlines()]
        assert {r["family_id"] for r in rows if r["family_id"]} == set(services.engine().edges)
        for row in rows:
            assert row["provenance"] == "synthetic_curriculum_seed"
            assert not re.search(r"homework|assignment_text|syllabus_text|student_submission|bkt_mastery|gpa",
                                 json.dumps(row), re.I)
            if path.name.startswith("sft"):
                assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
                assert re.search(r"[\u4e00-\u9fff]", row["messages"][-1]["content"])
            else:
                assert row["prompt"][-1]["role"] == "user"
                assert all(row[k][0]["role"] == "assistant" for k in ("chosen", "rejected"))
                assert row["chosen"] != row["rejected"] and "95%" not in str(row["chosen"])
        if path.name.startswith("sft"):
            for family in services.engine().edges.values():
                answers = " ".join(r["messages"][-1]["content"] for r in rows if r["family_id"] == family.edge_id)
                assert all(d.production_violation in answers for d in family.assumption_delta)
                assert all(d in answers for d in family.industry_skill.rubric_dimensions)
                assert all(gap in str(rows) for gap in family.industry_skill.external_prerequisites)
        forbidden = ["15/(15+200)", "90/1089", "7.0%", "8.3%", "far_item_uncued"]
        for pair in services.engine().pairs.values():
            near, far = pair["near_item"], pair["far_item_uncued"]
            forbidden.extend([pair["pair_id"], near["item_id"], far["item_id"], near["prompt_en"],
                              far["prompt_en"], *near["key_points"], *far["rubric"].values()])
        for row in rows:
            # Compare decoded content, including rejected turns and text containing quotes.
            content = "\n".join(m["content"] for field in ("messages", "prompt", "chosen", "rejected")
                                for m in row.get(field, []))
            assert not any(text in content for text in forbidden)
            assert not any(pair_id in str(row) for pair_id in services.engine().pairs)


@pytest.mark.parametrize("style", [{"directness": "gentle"}, {"formality": "formal"}])
def test_chinese_offline_roleplay_followups_and_checkpoints(style):
    for scenario in coach_agent.SCENARIOS:
        result = client.post("/api/agent/roleplay", headers={"X-LLM-Mode": "offline"}, json={
            "scenario_id": scenario, "persona": "staff_ds", "ui_language": "zh-CN",
            "user_message": "我会再确认。", **style}).json()
        for text in (result["stakeholder_reply"], result["coaching_feedback"]["sharper_phrasing"]):
            assert re.search(r"[\u4e00-\u9fff]", text)
            assert not re.search(r"\b(?:Please|checkpoint|Which|Could we|report back)\b", text)


def test_mathdial_conversion_keeps_the_dialogue_prefix():
    result = mathdial_example({"question": "Which two amounts should we compare?",
        "conversation": "Student: I counted both.|EOM|Teacher: (focus) Which one changed?|EOM|Student: Only the first."})
    assert "I counted both." in result["prompt"][0]["content"]
    assert "Only the first." not in str(result)
    assert result["completion"] == [{"role": "assistant", "content": "Which one changed?"}]


def test_browser_syntax_and_workflows():
    node = shutil.which("node")
    assert node, "Node.js is required for the web workflow checks"
    for script in ("web/app.js", "web/locale-zh.js"):
        subprocess.run([node, "--check", script], cwd=DATA_ROOT, check=True)
    result = subprocess.run([node, "tests/web_harness.js", "web/app.js"], cwd=DATA_ROOT,
                            check=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout)["ui_language_at_start_of_import"] == "en-US"
