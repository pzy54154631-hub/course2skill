"""Career practice spans twelve families. Scored diagnostics remain a six-pair battery."""
import json
import os
import re
import subprocess
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from course2skill import llm_client
from course2skill.api import app
from course2skill.graph_engine import DATA_ROOT

OFFLINE = {"X-LLM-Mode": "offline"}
API = TestClient(app, headers=OFFLINE)
CS = "cs_dsa_to_production_latency"
DS = "stat_testing_to_ab_experimentation"
COURSES = {
    CS: ["数据结构", "CSCI 2270", "Data Structures"],
    "cs_db_to_distributed_consistency": ["操作系统", "计算机网络", "数据库", "Operating Systems", "Databases"],
    "econ_ols_to_causal_endogeneity": ["计量经济学", "Econometrics"],
    "fin_bs_to_liquidity_slippage": ["公司金融", "金融工程", "Corporate Finance"],
    "ece_control_to_sensor_drift": ["信号与系统", "自动控制原理", "Signals and Systems", "Control Systems"],
    "bio_rct_to_observational_confounding": ["生物统计", "Biostatistics"],
}


def artifact(kind="interview_prep", **fields):
    return {"family_id": CS, "artifact_type": kind, **fields}


def test_public_catalog_and_filters():
    assert API.get("/api/health").json() == {"status": "ok"}
    url = "/api/graph/multi-major"
    rows = API.get(url).json()["skill_families"]
    assert len(rows) == len({f["family_id"] for f in rows}) == 12
    assert {f["family_id"] for f in rows if f["discipline"] != "ds_math"} == set(COURSES)
    for key, count in dict(ds_math=6, cs_swe=2, econ_fin=2, ece_eng=1, bio_health=1).items():
        filtered = API.get(url, params={"discipline": key}).json()["skill_families"]
        assert filtered == [f for f in rows if f["discipline"] == key]
        assert len(filtered) == count
    assert API.get(url, params={"discipline": "bogus"}).status_code == 422
    for f in rows:
        assert f["title"]["en"] != f["title"]["zh"] and f["target_roles"] and f["external_skill_gaps"]
        assert all(len(d) == 5 for d in f["assumption_delta"])
        assert len({t["url"] for t in f["practice_tasks"]}) == 2 and len(f["interview_prompts"]) == 3


@pytest.mark.parametrize("family_id,labels", COURSES.items())
def test_course_mapping(family_id, labels):
    for label in labels:
        data = API.post("/api/graph/map-course", json={"label": label}).json()
        assert family_id in {r["family_id"] for r in data["transfer_families"]}
        data = API.post("/api/graph/map-course", json={"label": label, "discipline": "all"}).json()
        assert any(m["family_id"] == family_id and m["assumption_delta"] for m in data["matches"])


@pytest.mark.parametrize("language", ["zh-CN", "en-US"])
@pytest.mark.parametrize("kind", ["interview_prep", "resume_star", "study_plan_7day"])
def test_bilingual_artifacts(kind, language):
    note = "Built a cache for a catalog."
    body = artifact(kind, ui_language=language, user_project_notes=note, target_market="cn", discipline="cs_swe")
    reply = API.post("/api/agent/artifact", json=body)
    assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
    result = reply.json()
    assert result == API.post("/api/agent/artifact", json=body).json()
    assert result["mode"] == "offline_contextual" and len(result["agent_plan"]) == 4
    md = result["markdown"]
    assert md.startswith("# ") and ("国内校招" if language == "zh-CN" else "China campus") in md
    if kind == "resume_star":
        assert note in md and "[your metric]" in md
        assert not re.search(r"\d+(?:\.\d+)?\s*%", md)
    else:
        assert md.count("](https://") == 2
        if kind == "interview_prep":
            assert len(re.findall(r"^### [123]\.", md, re.M)) == 3
        else:
            assert len(re.findall(r"^## (?:Day|第) \d", md, re.M)) == 7


def test_validation_and_uncued_family_lock():
    client = TestClient(app, headers=OFFLINE)
    start = client.post("/api/battery/start", json={"skill_families": [DS]}).json()
    assert client.post("/api/agent/artifact", json=artifact(family_id=DS)).status_code == 409
    assert client.post("/api/agent/artifact", json=artifact()).status_code == 200
    for position in [0, 1]:
        guide = client.post("/api/battery/commit", json={"battery_id": start["battery_id"], "position": position}).json()
    assert client.post("/api/agent/artifact", json=artifact(family_id=DS)).status_code == 409
    case = guide["cases"][0]
    assert client.post("/api/drill/evaluate", json={"battery_id": start["battery_id"],
                       "pair_id": case["pair_id"], "observations": []}).is_success
    assert client.post("/api/agent/artifact", json=artifact(family_id=DS)).is_success
    for fields in ({"discipline": "econ_fin"}, {"family_id": "missing"},
                   {"user_project_notes": "成绩：PRIVATE"}, {"homework_text": "PRIVATE"}):
        response = client.post("/api/agent/artifact", json=artifact(**fields))
        assert response.status_code == 422 and "PRIVATE" not in response.text


def test_live_provider_selects_grounded_artifact(monkeypatch):
    def provider(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "tool":
            assert json.loads(messages[-1]["content"])["family_id"] == CS
            answer = {"content": json.dumps({"delta_index": 0, "focus": 2, "lead_task": 1})}
        else:
            answer = {"tool_calls": [{"type": "function", "id": "read", "function":
                      {"name": "read_career_family", "arguments": "{}"}}]}
        return httpx.Response(200, json={"choices": [{"message": answer}]})
    monkeypatch.setattr(llm_client, "_PinnedTransport", lambda **_: httpx.MockTransport(provider))
    result = TestClient(app).post("/api/agent/artifact", json=artifact(), headers={
        "X-LLM-Preset": "deepseek", "X-LLM-API-Key": "fixture_key"}).json()
    assert result["mode"] == "live_llm" and "### 1. What happens" in result["markdown"]
    assert result["markdown"].index("[Google Benchmark]") < result["markdown"].index("[YCSB]")


def test_downstream_skill_config_runs_real_stdio():
    folder = DATA_ROOT / "skills/course2skill-career-bridge"
    skill = (folder / "SKILL.md").read_text(encoding="utf-8")
    assert "name: course2skill-career-bridge" in skill and "generate_career_artifact" in skill
    config = json.loads((folder / "mcp.json").read_text())["mcpServers"]["course2skill"]
    assert config["command"] == "python"
    requests = [{"method": "tools/list"}, {"method": "tools/call", "params": {
        "name": "generate_career_artifact", "arguments": artifact("resume_star")}},
        {"method": "tools/call", "params": {"name": "stakeholder_mock_interview", "arguments": {
            "scenario_id": "logging_schema_migration", "persona": "product_manager", "user_message": "I suggest delaying."}}}]
    wire = "".join(json.dumps({"jsonrpc": "2.0", "id": n, **r}) + "\n" for n, r in enumerate(requests))
    replies = subprocess.run([sys.executable, *config["args"]], input=wire.encode(),
                             cwd=DATA_ROOT, capture_output=True, timeout=45, check=True,
                             env={k: v for k, v in os.environ.items() if not k.startswith("COURSE2SKILL_")})
    listing, draft, turn = [json.loads(line)["result"] for line in replies.stdout.splitlines()]
    names = {t["name"] for t in listing["tools"]}
    assert {"map_course_to_skills", "generate_career_artifact", "stakeholder_mock_interview"} <= names
    assert "[your metric]" in draft["structuredContent"]["markdown"]
    assert turn["structuredContent"]["stakeholder_reply"]
