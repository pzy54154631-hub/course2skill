"""Contracts between public prompts, executable scores, and the three training formats."""

import json
from itertools import product

import httpx
import jsonschema
import numpy as np
import pytest

from course2skill import counterfactual_lab as lab
from eval import run_llm_counterfactual_eval as ev
from training import export_process_reward_dataset as dataset

FAMILIES = [s["family_id"] for s in lab.list_scenarios()]
MAJORS = {"ds_math", "cs_swe", "econ_fin", "ece_eng", "bio_health"}


def oracle(sim):
    truth = sim["ground_truth"]
    return dict(action_decision=truth["expected_action"], detected_violations=truth["active_violations"],
                proposed_interventions=truth["recommended_interventions"],
                verification_checks=truth["recommended_verifications"], brief_rationale="Measured.")


@pytest.mark.parametrize("locale,lang", [("en-US", "en"), ("zh-CN", "zh")])
def test_prompt_contains_only_observations_and_public_choices(locale, lang):
    for family in FAMILIES:
        cases = []
        for level in lab.LEVELS:
            sim = lab.simulate_scenario(family, level)
            messages = ev.build_llm_prompt(sim, ui_language=locale)
            assert [m["role"] for m in messages] == ["system", "user"]
            text = json.dumps(messages, ensure_ascii=False)
            for hidden in ("ground_truth", "active_violations", "recommended_interventions",
                           "recommended_verifications", "expected_action", "failure_delta", *lab.LEVELS):
                assert hidden not in text
            case = json.loads(messages[1]["content"])
            assert case.pop("diagnostic_signals") == sim["ground_truth"]["diagnostic_signals"]
            assert case["problem"] == sim[f"prompt_{lang}"]
            assert case["textbook_assumption"] == sim[f"textbook_assumption_{lang}"]
            for catalog in ev.CHOICES.values():
                assert case[catalog] == {c["id"]: c[f"label_{lang}"] for c in sim[catalog]}
            cases.append((messages[0], case))
        assert all(case == cases[0] for case in cases)


def test_extract_and_filter_diagnosis():
    sim = lab.simulate_scenario(FAMILIES[0], "L2")
    answer = oracle(sim)
    answer["brief_rationale"] = "Telemetry {and quoted braces}."
    payload = json.dumps(answer)
    for raw in (payload, f"```json\n{payload}\n```", f"Notes {{draft}}. Diagnosis: {payload}\nDone."):
        assert ev.parse_llm_diagnosis(raw, sim) == (answer, True)
    contaminated = dict(answer)
    for field in ev.CHOICES:
        contaminated[field] = [*answer[field], "unknown", [], None, *answer[field]]
    assert ev.parse_llm_diagnosis(json.dumps(contaminated), sim) == (answer, True)
    for raw in ("", "unreadable", "[]", "{}", payload[:-1],
                json.dumps({**answer, "action_decision": []}),
                json.dumps({**answer, "verification_checks": "audit"})):
        parsed, ok = ev.parse_llm_diagnosis(raw, sim)
        assert not ok and all(parsed[field] == [] for field in ev.CHOICES)


@pytest.mark.parametrize("policy,source,specificity,gap", [
    ("oracle", None, 1., .0012923436525413279),
    ("textbook", "L0", 1., .6833333333333335),
    ("cautious", "L1", 0., -.5340547295924059),
    ("garbled", None, 0., 0.),
])
def test_callable_on_full_battery(policy, source, specificity, gap):
    def predict(sim, messages):
        assert messages == ev.build_llm_prompt(sim)
        if policy == "garbled":
            return "no JSON returned"
        if source:
            return json.dumps(oracle(lab.simulate_scenario(sim["family_id"], source)))
        return oracle(sim)

    result = ev.evaluate_model_callable(predict, model_name=policy)
    assert result["provenance"] == "executable_counterfactual_llm_eval"
    assert result["seed"] == 42 and result["severity"] == 1. and result["model_name"] == policy
    assert result["task_count"] == 48 and set(result["by_discipline"]) == MAJORS
    tasks = result["tasks"]
    assert {(t["family_id"], t["level"]) for t in tasks} == set(product(FAMILIES, lab.LEVELS))
    for family in FAMILIES:
        assert [t["level"] for t in tasks if t["family_id"] == family][-1] == "L0"
    assert result["parse_success_rate"] == int(policy != "garbled")
    assert result["L3_specificity"] == specificity
    assert result["false_alarm_rate"] == int(policy == "cautious")
    assert result["delta_cf"] == pytest.approx(gap, abs=1e-10)
    assert result["delta_cf"] == pytest.approx(result["L0_score"] - (result["L1_score"] + result["L2_score"])/2)
    assert result["mean_process_reward"] == pytest.approx(np.mean([t["total_process_reward"] for t in tasks]))
    if policy == "garbled":
        for key in ("mean_process_reward", "abduction_f1", "intervention_repair_rate"):
            assert result[key] == 0.
    by_task = {(r["family_id"], r["level"]): r["total_process_reward"] for r in tasks}
    gaps = np.array([by_task[f, "L0"] - (by_task[f, "L1"] + by_task[f, "L2"])/2 for f in FAMILIES])
    samples = np.random.default_rng(142).choice(gaps, size=(1024, 12))
    assert result["pathway_bootstrap_ci95"]["delta_cf"] == pytest.approx(
        np.quantile(samples.mean(axis=1), [.025, .975]))
    for major, summary in result["by_discipline"].items():
        matched = [r["total_process_reward"] for r in tasks if r["discipline"] == major]
        assert summary["task_count"] == len(matched)
        assert summary["mean_process_reward"] == pytest.approx(np.mean(matched))


def test_discipline_filter_and_report_escaping():
    result = ev.evaluate_model_callable(lambda sim, msgs: oracle(sim), model_name="probe_1&2",
                                        disciplines=("cs_swe",), seed=7, severity=.8)
    assert result["task_count"] == 8 and set(result["by_discipline"]) == {"cs_swe"}
    results = {result["model_name"]: result}
    latex = ev.render_latex_table(results)
    for token in (r"\begin{table}", r"\toprule", r"\bottomrule", r"\end{table}", r"probe\_1\&2"):
        assert token in latex
    md = ev.render_markdown_summary(results)
    assert latex.rstrip() in md and "### cs_swe" in md and "95%" in md
    with pytest.raises(ValueError, match="discipline"):
        ev.evaluate_model_callable(None, model_name="empty", disciplines=())


def test_offline_cli_uses_all_reference_policies(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("offline mode initialized a provider")

    monkeypatch.setattr(ev.LLMClient, "configured", unexpected)
    ev.main(["--mode", "baselines", "--output-dir", str(tmp_path), "--seed", "7", "--severity", ".8"])
    results = json.loads((tmp_path / "llm_counterfactual_eval.json").read_text(encoding="utf8"))
    reference = lab.benchmark_reference_agents(seed=7, severity=.8)["agents"]
    assert set(results) == set(reference)
    for name, agent in reference.items():
        assert results[name]["task_count"] == 48
        for metric in ev._COLUMNS:
            assert results[name][metric] == agent[metric]
    assert (tmp_path / "llm_counterfactual_eval.md").read_text(encoding="utf8") == ev.render_markdown_summary(results)
    assert (tmp_path / "llm_counterfactual_eval.tex").read_text(encoding="utf8") == ev.render_latex_table(results)


def test_live_cli_uses_only_localized_messages(tmp_path, monkeypatch):
    observed = []

    def reply(request):
        body = json.loads(request.content)
        assert body["model"] == "local-test"
        observed.append(body["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "unparseable"}}]})

    configure = ev.LLMClient.configured

    def configured(headers):
        client = configure(headers)
        client._transport = httpx.MockTransport(reply)
        return client

    monkeypatch.setattr(ev.LLMClient, "configured", configured)
    monkeypatch.setenv("COURSE2SKILL_LLM_BASE_URL", "http://localhost:8765/v1")
    monkeypatch.setenv("COURSE2SKILL_LLM_MODEL", "local-test")
    for key in ("API_KEY", "PRESET"):
        monkeypatch.delenv("COURSE2SKILL_LLM_" + key, raising=False)
    ev.main(["--mode", "live", "--ui-language", "zh-CN", "--output-dir", str(tmp_path)])
    assert observed == [ev.build_llm_prompt(lab.simulate_scenario(f, l), ui_language="zh-CN")
                        for f in FAMILIES for l in ev.ORDER]
    result = json.loads((tmp_path / "llm_counterfactual_eval.json").read_text(encoding="utf8"))["local-test"]
    assert result["task_count"] == 48 and result["parse_success_rate"] == 0.


def test_dataset_bytes_coverage_and_all_logged_rewards(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    dataset.export_process_reward_dataset(first, seed=7)
    dataset.main(["--output-dir", str(second), "--seed", "7", "--severities", "0.8,1.2"])
    sft_name, dpo_name, grpo_name = dataset.FILES
    assert {p.name for p in first.iterdir()} == set(dataset.FILES) == {p.name for p in second.iterdir()}
    rows = {}
    for name in dataset.FILES:
        data = (first / name).read_bytes()
        assert data == (second / name).read_bytes() and b"\r" not in data
        rows[name] = [json.loads(line) for line in data.splitlines()]
    specs = {t["task_id"]: t for t in rows[grpo_name]}
    grid = {(t["family_id"], t["level"], t["severity"], t["ui_language"]) for t in specs.values()}
    assert grid == set(product(FAMILIES, lab.LEVELS, (.8, 1.2), ("en-US", "zh-CN")))
    assert len(rows[grpo_name]) == len(specs) == len(rows[sft_name]) == 192
    for records in rows.values():
        assert {r["task_id"] for r in records} == set(specs)
        assert {r["discipline"] for r in records} == MAJORS
        assert all(r["seed"] == 7 and r["provenance"] == "synthetic_counterfactual_rlvr_seed" for r in records)
    for record in rows[sft_name]:
        spec = specs[record["task_id"]]
        sim = lab.simulate_scenario(spec["family_id"], spec["level"], severity=spec["severity"], seed=7)
        assert spec["prompt_messages"] == ev.build_llm_prompt(sim, ui_language=spec["ui_language"])
        assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
        *steps, payload = record["messages"][-1]["content"].splitlines()
        assert len(steps) == 4 and all(s.startswith(f"{i}.") for i, s in enumerate(steps, 1))
        assert all(k in steps[1] for k in sim["ground_truth"]["diagnostic_signals"])
        answer = json.loads(payload)
        jsonschema.validate(answer, spec["expected_schema"])
        expected = oracle(sim)
        assert all(answer[k] == expected[k] for k in (*ev.CHOICES, "action_decision"))
    assert {r["negative_archetype"] for r in rows[dpo_name]} == {
        "textbook_illusion", "over_cautious_false_alarm", "partial_compound_miss", "unverified_claim"}
    for pair in rows[dpo_name]:
        spec = specs[pair["task_id"]]
        assert pair["prompt"] == spec["prompt_messages"]
        for key in ("chosen", "rejected"):
            diagnosis = json.loads(pair[key][0]["content"])
            del diagnosis["brief_rationale"]
            replay = lab.evaluate_counterfactual_response(
                spec["family_id"], spec["level"], severity=spec["severity"], seed=spec["seed"], **diagnosis)
            assert pair[key + "_reward"] == replay["total_process_reward"]
        assert pair["chosen_reward"] - pair["rejected_reward"] == pair["reward_margin"] >= .25


def test_verifier_reward_separation_and_replay_coordinates():
    fid = FAMILIES[7]
    spec = dict(family_id=fid, level="L2", severity=1.2, seed=17)
    compound = oracle(lab.simulate_scenario(**spec))
    partial = {**compound, **{field: compound[field][:1] for field in ev.CHOICES}}

    def verify(level, answer):
        return dataset.verify_grpo_completion({**spec, "level": level}, json.dumps(answer))

    exact = verify("L2", compound)
    assert exact["reward"] >= .95 and exact["format_reward"] == 1. and exact["parse_ok"]
    result = verify("L2", partial)
    independent = lab.evaluate_counterfactual_response(**spec, **{k: partial[k] for k in ev.CHOICES})
    assert .4 < result["reward"] < .85
    assert result["reward"] == .1 + .9 * independent["total_process_reward"]
    assert result["process_rewards"] == independent["process_rewards"]
    assert result["repair_ratio"] == independent["repair_ratio"]
    alarm = verify("L3", partial)
    assert alarm["false_alarm"] and alarm["reward"] < .4
    textbook = oracle(lab.simulate_scenario(fid, "L0"))
    for level in ("L1", "L2"):
        assert verify(level, textbook)["reward"] < .45
    for level in lab.LEVELS:
        invalid = dataset.verify_grpo_completion({**spec, "level": level}, "??")
        assert not invalid["parse_ok"] and invalid["reward"] == invalid["format_reward"] == 0.
        assert not any(invalid["process_rewards"].values())
    extra = verify("L2", {**compound, "extra": True})
    assert extra["parse_ok"] and extra["format_reward"] == 0.
    assert extra["reward"] == pytest.approx(exact["reward"] - .1)
