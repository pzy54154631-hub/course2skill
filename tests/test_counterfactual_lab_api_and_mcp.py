"""The counterfactual lab over REST, MCP and the CLI: runs, repair proofs, belief steps, the lock."""
import json
import math
import subprocess

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from course2skill import active_evsi, counterfactual_lab, mcp_server, services
from course2skill.api import app
from course2skill.cli import app as cli
from course2skill.graph_engine import DATA_ROOT
from course2skill.schemas import LabSimulateRequest

OFFLINE = {"X-LLM-Mode": "offline"}
API = TestClient(app, headers=OFFLINE)
CS = "cs_dsa_to_production_latency"
ECE = "ece_control_to_sensor_drift"
DS = "stat_testing_to_ab_experimentation"
PAIR = "pair_svd_leakage_01"
PAIR_FAMILY = "linalg_svd_to_stable_ml_preprocessing"
SIMULATE, EVALUATE, EVSI = "/api/lab/simulate", "/api/lab/evaluate", "/api/lab/evsi-step"
SCENARIOS, SUMMARY = "/api/lab/scenarios", "/api/lab/benchmark-summary"
FAMILIES = [row["family_id"] for row in counterfactual_lab.list_scenarios(None)]


def _ids(options):
    return [option["id"] if isinstance(option, dict) else option for option in options]


# A real intervention, but one that belongs to another pathway.
FOREIGN_FIX = next(choice for choice in _ids(counterfactual_lab.get_scenario(ECE)["available_interventions"])
                   if choice not in _ids(counterfactual_lab.get_scenario(CS)["available_interventions"]))
STATES = list(active_evsi.DEFAULT_STATES)
REWARDS = {"concept_selection": 0.15, "assumption_abduction": 0.30, "intervention_repair": 0.35,
           "executable_verification": 0.20}
CORE_TOOLS = ["lookup_assumption_deltas", "map_course_to_skills", "run_far_transfer_probe",
              "compute_transfer_gap", "select_evsi_probe", "coach_technical_communication",
              "import_public_concept_handoff"]
LAB_TOOLS = ["simulate_counterfactual_scenario", "verify_counterfactual_diagnosis", "run_sequential_evsi_step"]
START_CALLS = ["/api/graph", "/api/diagnostic-pairs", "/api/comm/templates", "/api/agent/status",
               "/api/comm/coach", "/api/graph/multi-major"]
# Assembled at run time so this file never contains the banned metric names itself.
BANNED = ["job_readiness" + "_percent", "employment" + "_probability", "job" + "-ready",
          "Generated" + " by", "prohibited_solutions" + "_emitted"]


def clean(text):
    return not [phrase for phrase in BANNED if phrase.lower() in text.lower()]


def simulate(client=API, **fields):
    return client.post(SIMULATE, json={"family_id": CS, **fields})


ANSWER_KEYS = {"active_violations", "expected_action", "recommended_interventions", "recommended_verifications"}
EXPLANATIONS = {"explanation_en", "explanation_zh"}


def offline_run(sim):
    return counterfactual_lab.simulate_scenario(sim["family_id"], sim["level"],
                                                severity=sim["severity"], seed=sim["seed"])


def assert_blind(sim):
    for field in ANSWER_KEYS | EXPLANATIONS:
        assert f'"{field}"' not in json.dumps(sim)


def assert_reference(proof, sim):
    reference = offline_run(sim)
    for field in ANSWER_KEYS:
        assert proof[field] == reference["ground_truth"][field]
    for field in EXPLANATIONS:
        assert proof[field] == reference[field]


def repair(sim, **fields):
    """Use the offline oracle to construct a known repair for these coordinates."""
    truth = offline_run(sim)["ground_truth"]
    return {"family_id": sim["family_id"], "level": sim["level"], "severity": sim["severity"], "seed": sim["seed"],
            "detected_violations": truth["active_violations"],
            "proposed_interventions": truth["recommended_interventions"],
            "verification_checks": truth["recommended_verifications"], **fields}


def nothing(level="L3", family=CS, **fields):
    return {"family_id": family, "level": level, "detected_violations": [], "proposed_interventions": [],
            "verification_checks": [], **fields}


def tool(catalog, name, arguments, *, failed=False):
    reply = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": name, "arguments": arguments}}, catalog=catalog)
    result = reply["result"]
    assert result["isError"] is failed
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    return result["structuredContent"]


# ---------------------------------------------------------------- REST: catalog and simulation

def test_scenarios_list_48_tasks_across_five_disciplines():
    catalog = API.get(SCENARIOS).json()
    assert catalog["provenance"] == "executable_counterfactual_simulator"
    assert catalog["task_count"] == 48 == len(catalog["scenarios"]) * len(catalog["levels"])
    assert list(catalog["levels"]) == ["L0", "L1", "L2", "L3"]
    assert [row["family_id"] for row in catalog["scenarios"]] == FAMILIES and len(FAMILIES) == 12
    by_discipline = {}
    for row in catalog["scenarios"]:
        by_discipline.setdefault(row["discipline"], []).append(row["family_id"])
        assert row["title_en"] and row["title_zh"] and row["available_violations"]
    assert {d: len(ids) for d, ids in by_discipline.items()} == {
        "ds_math": 6, "cs_swe": 2, "econ_fin": 2, "ece_eng": 1, "bio_health": 1}
    for discipline, ids in by_discipline.items():
        listed = API.get(SCENARIOS, params={"discipline": discipline}).json()
        assert [row["family_id"] for row in listed["scenarios"]] == ids and listed["task_count"] == 4 * len(ids)
    assert API.get(SCENARIOS, params={"discipline": "all"}).json() == catalog
    assert API.get(SCENARIOS, params={"discipline": "astrology"}).status_code == 422
    assert clean(json.dumps(catalog))


@pytest.mark.parametrize("family", FAMILIES)
def test_every_pathway_simulates_at_every_level(family):
    bands = {}
    for level in ("L0", "L1", "L2", "L3"):
        response = simulate(family_id=family, level=level)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        sim = response.json()
        truth = sim["ground_truth"]
        assert (sim["provenance"], sim["family_id"], sim["level"], sim["severity"], sim["seed"]) == (
            "executable_counterfactual_simulator", family, level, 1.0, 42)
        for key in ("textbook_naive_estimate", "production_ground_truth", "failure_delta"):
            assert isinstance(truth[key], float) and math.isfinite(truth[key])
        assert truth["diagnostic_signals"] and all(
            isinstance(value, float) and math.isfinite(value) for value in truth["diagnostic_signals"].values())
        for group in ("candidate_violations", "candidate_interventions", "candidate_verifications"):
            assert sim[group] and all(option["id"] and option["label_en"] and option["label_zh"] for option in sim[group])
        assert sim["prompt_en"] and sim["prompt_zh"] and sim["textbook_formula_latex"]
        assert_blind(sim)
        reference = offline_run(sim)
        assert {k: v for k, v in reference.items() if k not in EXPLANATIONS | {"ground_truth"}} == {
            k: v for k, v in sim.items() if k != "ground_truth"}
        assert truth == {k: v for k, v in reference["ground_truth"].items() if k not in ANSWER_KEYS}
        bands[level] = truth["failure_severity_band"]
        assert clean(response.text)
    assert bands == {"L0": "nominal", "L1": "moderate", "L2": "severe", "L3": "nominal"}


def test_simulation_is_seeded_and_follows_its_request():
    default = simulate().json()
    assert default["level"] == "L1" and default == simulate(level="L1", severity=1.0, seed=42).json()
    assert default == services.lab_simulate(LabSimulateRequest(family_id=CS))
    mild, harsh = (simulate(level="L2", severity=s).json()["ground_truth"]["failure_delta"] for s in (0.5, 2.0))
    assert 0 < mild < harsh
    assert simulate(seed=7).json()["ground_truth"] != default["ground_truth"]
    chinese = simulate(ui_language="zh-CN")
    assert chinese.is_success and chinese.json()["ground_truth"] == default["ground_truth"]
    for severity in (0.25, 2.0):
        assert simulate(severity=severity).is_success


@pytest.mark.parametrize("fields", [
    {"level": "L4"}, {"level": "l1"}, {"severity": 0.2}, {"severity": 2.5}, {"severity": "1.0"},
    {"seed": -1}, {"seed": 100001}, {"seed": 1.5}, {"ui_language": "fr-FR"}, {"family_id": ""},
    {"family_id": "PRIVATE_family"}, {"homework_text": "PRIVATE"}, {"grades": {"midterm": "PRIVATE"}},
])
def test_simulate_rejects_out_of_contract_input_without_echo(fields):
    response = simulate(**fields)
    assert response.status_code == 422 and "PRIVATE" not in response.text
    assert "ground_truth" not in response.text


# ---------------------------------------------------------------- REST: executable repair proof

def test_full_repair_is_verified_on_the_same_run():
    sim = simulate(level="L2").json()
    response = API.post(EVALUATE, json=repair(sim))
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    proof = response.json()
    assert_reference(proof, sim)
    assert proof["error_before"] == pytest.approx(sim["ground_truth"]["failure_delta"])
    assert 0 <= proof["error_after"] < proof["error_before"] and proof["repair_ratio"] > 0.9
    assert proof["intervention_repaired"] is True and proof["false_alarm"] is False
    assert proof["abduction_exact_match"] is True
    assert set(proof["process_rewards"]) == set(REWARDS)
    assert all(0 <= proof["process_rewards"][name] <= 1 for name in REWARDS)
    assert proof["total_process_reward"] == pytest.approx(
        sum(weight * proof["process_rewards"][name] for name, weight in REWARDS.items()))
    assert proof["total_process_reward"] > 0.9
    assert set(proof["diagnostic_signals_after"]) == set(sim["ground_truth"]["diagnostic_signals"])
    assert proof["feedback_en"] and proof["feedback_zh"] and clean(response.text)

    untouched = API.post(EVALUATE, json=nothing("L2", action_decision="apply_baseline")).json()
    assert_reference(untouched, sim)
    assert untouched["error_after"] == pytest.approx(untouched["error_before"])
    assert untouched["intervention_repaired"] is False
    assert untouched["total_process_reward"] < proof["total_process_reward"]
    partial = API.post(EVALUATE, json=repair(sim, proposed_interventions=proof["recommended_interventions"][:1])).json()
    assert partial["error_after"] > proof["error_after"]


@pytest.mark.parametrize("family", [CS, DS, ECE])
def test_null_control_flags_a_false_alarm_only_when_touched(family):
    sim = simulate(family_id=family, level="L3").json()
    kept = API.post(EVALUATE, json=nothing(family=family)).json()
    assert_reference(kept, sim)
    assert kept["false_alarm"] is False
    option = next(o["id"] for o in sim["candidate_interventions"] if o["id"] != counterfactual_lab.KEEP)
    tripped = API.post(EVALUATE, json=nothing(family=family, proposed_interventions=[option],
                                              action_decision="intervene")).json()
    assert tripped["false_alarm"] is True
    assert tripped["total_process_reward"] < kept["total_process_reward"]


@pytest.mark.parametrize("fields", [
    {"detected_violations": ["PRIVATE_violation"]}, {"proposed_interventions": ["PRIVATE_fix"]},
    {"verification_checks": ["PRIVATE_check"]}, {"proposed_interventions": [FOREIGN_FIX]},
    {"action_decision": "guess"}, {"level": "L9"}, {"family_id": "PRIVATE_family"},
    {"detected_violations": "lock_contention"}, {"detected_violations": [""]},
    {"detected_violations": ["lock_contention"] * 17}, {"solution": "PRIVATE"}, {"severity": 3.0},
])
def test_evaluate_rejects_foreign_choices_and_bad_input_without_echo(fields):
    response = API.post(EVALUATE, json={**nothing("L1"), **fields})
    assert response.status_code == 422 and "PRIVATE" not in response.text
    assert "error_before" not in response.text


def test_evaluate_requires_level_and_all_three_lists():
    full = nothing("L1")
    for missing in ("level", "detected_violations", "proposed_interventions", "verification_checks"):
        assert API.post(EVALUATE, json={k: v for k, v in full.items() if k != missing}).status_code == 422
    assert API.post(EVALUATE, json=full).is_success


# ---------------------------------------------------------------- REST: sequential EVSI

def test_evsi_step_starts_at_the_design_prior():
    step = API.post(EVSI, json={}).json()
    assert step["provenance"] == "bayesian_sequential_evsi"
    assert [step["belief"][state] for state in STATES] == pytest.approx(list(active_evsi.DEFAULT_PRIOR))
    assert (step["step"], step["history"], step["depth"], step["asymmetry_ratio"]) == (0, [], 2, 1.5)
    assert step["entropy_bits"] == pytest.approx(
        -sum(p * math.log2(p) for p in active_evsi.DEFAULT_PRIOR))
    assert len(step["available_probes"]) == 5
    assert step["loss_matrix"] == {action: list(row)
                                   for action, row in active_evsi.asymmetric_loss_matrix(1.5).items()}
    for recommendation in (step["evsi_recommendation"], step["entropy_recommendation"]):
        assert recommendation["decision_type"] in {"probe", "terminal_action"} and recommendation["decision"]
    assert step["evsi_recommendation"]["depth"] == 2
    assert isinstance(step["policies_disagree"], bool)
    assert step["disagreement_rationale_en"] and step["disagreement_rationale_zh"]
    assert clean(json.dumps(step))


def test_evsi_step_applies_bayes_rule_and_replays_history():
    prior = API.post(EVSI, json={}).json()
    probe = prior["available_probes"][0]
    failed = API.post(EVSI, json={"last_probe_id": probe["id"], "last_outcome": "fail"}).json()
    passing = dict(zip(STATES, probe["pass_given_state"])) if isinstance(probe["pass_given_state"], list) \
        else probe["pass_given_state"]
    weights = [prior["belief"][state] * (1 - passing[state]) for state in STATES]
    assert [failed["belief"][state] for state in STATES] == pytest.approx([w / sum(weights) for w in weights])
    assert failed["step"] == 1 and [(h["probe_id"], h["outcome"]) for h in failed["history"]] == [(probe["id"], "fail")]
    assert probe["id"] not in {p["id"] for p in failed["available_probes"]} and len(failed["available_probes"]) == 4
    assert failed["entropy_bits"] != pytest.approx(prior["entropy_bits"])

    # The server is stateless: the returned history alone rebuilds the same posterior.
    replayed = API.post(EVSI, json={"history": failed["history"]}).json()
    assert replayed["belief"] == pytest.approx(failed["belief"])
    assert replayed["evsi_recommendation"] == failed["evsi_recommendation"]
    second = failed["available_probes"][0]["id"]
    chained = API.post(EVSI, json={"history": failed["history"], "last_probe_id": second,
                                   "last_outcome": "pass"}).json()
    assert chained["step"] == 2 and [h["probe_id"] for h in chained["history"]] == [probe["id"], second]
    explicit = API.post(EVSI, json={"belief": failed["belief"]}).json()
    assert explicit["belief"] == pytest.approx(failed["belief"])


def test_evsi_policies_part_ways_and_say_why():
    step = API.post(EVSI, json={"last_probe_id": "L0_near_probe", "last_outcome": "fail"}).json()
    evsi, entropy = step["evsi_recommendation"], step["entropy_recommendation"]
    assert step["policies_disagree"] is True
    # A terminal action is never a probe: the loss-aware policy stops while entropy keeps asking.
    assert (evsi["decision_type"], entropy["decision_type"]) == ("terminal_action", "probe")
    assert evsi["decision"] in active_evsi.DEFAULT_ACTIONS and evsi["net_value_of_probing"] <= 0
    assert entropy["entropy_bits"] > entropy["entropy_threshold_bits"]
    assert "Entropy" in step["disagreement_rationale_en"] and step["disagreement_rationale_zh"]
    chinese = API.post(EVSI, json={"last_probe_id": "L0_near_probe", "last_outcome": "fail",
                                   "ui_language": "zh-CN"}).json()
    assert chinese["belief"] == step["belief"] and chinese["policies_disagree"] is True


def test_evsi_loss_asymmetry_and_depth_are_request_controls():
    matrices = {}
    for ratio in (1.0, 3.0, 4.0):
        step = API.post(EVSI, json={"asymmetry_ratio": ratio}).json()
        assert step["asymmetry_ratio"] == ratio
        matrices[ratio] = step["loss_matrix"]
        assert step["loss_matrix"] == {action: list(row) for action, row in
                                       active_evsi.asymmetric_loss_matrix(ratio).items()}
    assert matrices[1.0] != matrices[3.0]
    default = API.post(EVSI, json={"asymmetry_ratio": None}).json()
    assert default["asymmetry_ratio"] is None
    assert default["loss_matrix"] == {action: list(row) for action, row in active_evsi.DEFAULT_LOSS_MATRIX.items()}
    assert API.post(EVSI, json={"depth": 1}).json()["evsi_recommendation"]["depth"] == 1


@pytest.mark.parametrize("body", [
    {"depth": 0}, {"depth": 3}, {"asymmetry_ratio": 0.5}, {"asymmetry_ratio": 4.5},
    {"last_outcome": "maybe", "last_probe_id": "L0_near_probe"}, {"last_probe_id": "L0_near_probe"},
    {"last_outcome": "pass"}, {"last_probe_id": "PRIVATE_probe", "last_outcome": "pass"},
    {"history": [{"probe_id": "L0_near_probe", "outcome": "fail"}] * 11},
    {"history": [{"probe_id": ["PRIVATE"], "outcome": "fail"}]},
    {"history": [{"probe_id": "L0_near_probe", "outcome": "pass", "grades": "PRIVATE"}]},
    {"belief": dict.fromkeys(STATES, 1e308)},
    {"history": [{"probe_id": "L0_near_probe", "outcome": "PRIVATE"}]},
    {"history": [{"probe_id": "L0_near_probe", "outcome": "fail"}],
     "last_probe_id": "L0_near_probe", "last_outcome": "pass"},
    {"belief": {"concept_gap": 0.9, "assumption_transfer_gap": 0.9, "external_tooling_gap": 0.9}},
    {"belief": {"concept_gap": 1.0}}, {"ui_language": "de-DE"}, {"bkt_mastery": {"x": "PRIVATE"}},
])
def test_evsi_step_rejects_invalid_turns_without_echo(body):
    response = API.post(EVSI, json=body)
    assert response.status_code == 422 and "PRIVATE" not in response.text


# ---------------------------------------------------------------- REST: ablation summary

def test_benchmark_summary_is_a_compact_view_of_the_stored_report():
    response = API.get(SUMMARY)
    assert response.status_code == 200 and len(response.content) < 40_000 and clean(response.text)
    summary = response.json()
    report = json.loads((DATA_ROOT / "eval/reports/conference_ablation.json").read_text(encoding="utf-8"))
    assert summary["provenance"] == "synthetic_ablation_and_executable_simulator" == report["provenance"]
    assert summary["source"] == "eval/reports/conference_ablation.json" and summary["epistemic_notice"]

    bench, stored = summary["counterfactual_benchmark"], report["counterfactual_benchmark"]
    assert (bench["task_count"], bench["pathway_count"], bench["discipline_count"]) == (48, 12, 5)
    assert list(bench["agents"]) == ["textbook_baseline", "over_cautious_heuristic", "surface_cue_heuristic",
                                     "delta_transfer_neurosymbolic"]
    for name, row in bench["agents"].items():
        for key in ("L0_score", "L1_score", "L2_score", "mean_mutated_score", "L3_specificity", "delta_cf"):
            assert row[key] == stored["agents"][name][key] and 0 <= row["mean_mutated_score"] <= 1
    assert set(bench["per_discipline"]) == {"ds_math", "cs_swe", "econ_fin", "ece_eng", "bio_health"}
    assert "per_task" not in response.text

    evsi, source = summary["sequential_evsi_ablation"], report["sequential_evsi_ablation"]
    assert evsi["episodes"] == 2500 == source["config"]["episodes"] and len(evsi["seeds"]) == 5
    assert len(evsi["policies"]) == 7 and set(evsi["policies_ranked_by_mean_total_risk"]) == set(evsi["policies"])
    risks = [evsi["policies"][name]["mean_total_risk"] for name in evsi["policies_ranked_by_mean_total_risk"]]
    assert risks == sorted(risks)
    for name, row in evsi["policies"].items():
        low, high = row["total_risk_ci95"]
        assert low <= row["mean_total_risk"] <= high
        assert row["mean_total_risk"] == source["policies"][name]["mean_total_risk"]
    tuned = evsi["paired_comparisons"]["evsi_2step_lookahead_vs_entropy_greedy_tuned"]
    assert len(tuned["paired_bootstrap_ci95"]) == 2 and "mean_risk_difference" in tuned
    stress = evsi["misspecification_stress_test"]
    assert stress["provenance"] == "synthetic_misspecification_stress_test"
    assert all(len(row) == len(stress["shifts"]) for row in stress["true_model_exact_expected_total_risk"].values())
    assert evsi["limitations"] and evsi["loss_asymmetry_sweep"]


@pytest.mark.parametrize("damage", ["missing", "not_json", "wrong_shape"])
def test_benchmark_summary_recomputes_when_the_report_is_unusable(monkeypatch, tmp_path, damage):
    stored = API.get(SUMMARY).json()
    path = tmp_path / "conference_ablation.json"
    if damage != "missing":
        path.write_text("{not json" if damage == "not_json" else json.dumps({"provenance": "x"}), encoding="utf-8")
    monkeypatch.setattr(services, "ABLATION_REPORT", path)
    computed = API.get(SUMMARY).json()
    assert computed["source"] == "computed_on_request"
    assert computed["provenance"] == "synthetic_ablation_and_executable_simulator"
    assert computed["counterfactual_benchmark"]["task_count"] == 48
    assert set(computed["counterfactual_benchmark"]) == set(stored["counterfactual_benchmark"])
    assert set(computed["sequential_evsi_ablation"]) == set(stored["sequential_evsi_ablation"])
    def _assert_nested_approx(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            assert set(a) == set(b)
            for k in a:
                _assert_nested_approx(a[k], b[k])
        elif isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                _assert_nested_approx(x, y)
        elif isinstance(a, float) or isinstance(b, float):
            assert a == pytest.approx(b, rel=1e-9, abs=1e-9)
        else:
            assert a == b

    _assert_nested_approx(computed["counterfactual_benchmark"]["agents"], stored["counterfactual_benchmark"]["agents"])
    assert "per_task" not in json.dumps(computed) and clean(json.dumps(computed))


# ---------------------------------------------------------------- the uncued-diagnostic lock

@pytest.mark.parametrize("release", ["close", "commit_and_score"])
def test_open_uncued_battery_locks_simulate_and_evaluate_until_released(release):
    owner = TestClient(app, headers=OFFLINE)
    visitor = TestClient(app, headers=OFFLINE)
    runs = {family: simulate(owner, family_id=family).json() for family in (CS, DS)}
    proofs = {family: repair(run) for family, run in runs.items()}
    start = owner.post("/api/battery/start", json={"skill_families": [DS]}).json()
    token = {"battery_id": start["battery_id"]}

    def statuses(client, extra=None):
        return {(path, family): client.post(path, json={**body, **(extra or {})}).status_code
                for family in (CS, DS)
                for path, body in ((SIMULATE, {"family_id": family}), (EVALUATE, proofs[family]))}

    # Any uncommitted item closes the lab for the whole session, and for a caller naming the battery.
    assert set(statuses(owner).values()) == {409}
    assert set(statuses(visitor, token).values()) == {409}
    assert set(statuses(visitor).values()) == {200}
    locked = owner.post(SIMULATE, json={"family_id": CS})
    assert "ground_truth" not in locked.text and "candidate" not in locked.text and clean(locked.text)
    # Read-only catalog, belief steps and the summary carry no cue for a case and stay open.
    assert owner.get(SCENARIOS).is_success and owner.post(EVSI, json={}).is_success and owner.get(SUMMARY).is_success

    if release == "close":
        assert owner.post("/api/battery/close", json=token).is_success
    else:
        for position in range(start["total_items"]):
            guide = owner.post("/api/battery/commit", json={**token, "position": position}).json()
        # Every item is committed: other pathways open, the unscored case's own pathway stays shut.
        after_commit = statuses(owner)
        assert {after_commit[(path, CS)] for path in (SIMULATE, EVALUATE)} == {200}
        assert {after_commit[(path, DS)] for path in (SIMULATE, EVALUATE)} == {409}
        assert visitor.post(SIMULATE, json={"family_id": DS, **token}).status_code == 409
        assert owner.post("/api/drill/evaluate", json={**token, "pair_id": guide["cases"][0]["pair_id"],
                                                       "observations": []}).is_success
    assert set(statuses(owner).values()) == {200}
    assert set(statuses(owner, token).values()) == {200}
    released = owner.post(SIMULATE, json={"family_id": DS, **token})
    assert released.headers["cache-control"] == "no-store" and released.json() == runs[DS]


def test_lab_run_on_a_diagnostic_pathway_is_recorded_as_cued_exposure():
    def far_exposure(family, path=SIMULATE):
        client = TestClient(app, headers=OFFLINE)
        body = {"family_id": family} if path == SIMULATE else nothing(family=family)
        assert client.post(path, json=body).is_success
        step = client.post("/api/battery/start", json={"skill_families": [DS]}).json()
        for position in range(step["total_items"]):
            step = client.post("/api/battery/commit", json={"battery_id": step["battery_id"],
                                                            "position": position}).json()
        return step["cases"][0]["far_exposure"]

    for path in (SIMULATE, EVALUATE):
        seen = far_exposure(DS, path)
        assert seen["classification"] == "prior_exposure_recorded" and "coach_debrief" in seen["sources"]
    # A run on another pathway never marks this family's applied score as cued.
    assert far_exposure(CS) == {"classification": "no_exposure_recorded", "sources": [],
                                "classified_at": "far_commitment"}


# ---------------------------------------------------------------- MCP

def test_career_catalog_adds_three_lab_tools_and_core_tools_are_unchanged():
    assert list(mcp_server.TOOLS) == CORE_TOOLS and not set(LAB_TOOLS) & set(mcp_server.TOOLS)
    catalog = mcp_server.career_tools()
    assert list(catalog)[:len(CORE_TOOLS)] == CORE_TOOLS and set(LAB_TOOLS) <= set(catalog)
    listed = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, catalog=catalog)["result"]["tools"]
    assert [entry["name"] for entry in listed] == list(catalog)
    schemas = {entry["name"]: entry for entry in listed if entry["name"] in LAB_TOOLS}
    for name, entry in schemas.items():
        assert entry["inputSchema"]["additionalProperties"] is False and clean(entry["description"])
    assert schemas[LAB_TOOLS[0]]["inputSchema"]["required"] == ["family_id"]
    assert schemas[LAB_TOOLS[0]]["inputSchema"]["properties"]["level"]["enum"] == ["L0", "L1", "L2", "L3"]
    assert set(schemas[LAB_TOOLS[1]]["inputSchema"]["required"]) == {
        "family_id", "level", "detected_violations", "proposed_interventions", "verification_checks"}
    assert "required" not in schemas[LAB_TOOLS[2]]["inputSchema"]
    # The default profile does not expose them.
    core = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert [entry["name"] for entry in core] == CORE_TOOLS
    for name in LAB_TOOLS:
        refused = mcp_server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                     "params": {"name": name, "arguments": {}}})
        assert refused["error"]["message"] == "Unknown tool"


def test_mcp_lab_tools_run_the_simulator_the_repair_and_the_belief_step():
    catalog = mcp_server.career_tools()
    simulated, verified, stepped = LAB_TOOLS
    sim = tool(catalog, simulated, {"family_id": CS, "level": "L2", "severity": 1.5})
    assert sim == API.post(SIMULATE, json={"family_id": CS, "level": "L2", "severity": 1.5}).json()
    assert sim["ground_truth"]["failure_severity_band"] == "severe"
    assert_blind(sim)

    proof = tool(catalog, verified, repair(sim))
    assert_reference(proof, sim)
    assert {"error_before", "error_after", "repair_ratio", "false_alarm", "process_rewards",
            "total_process_reward"} <= set(proof)
    assert proof["error_after"] < proof["error_before"] and proof["repair_ratio"] > 0.9
    assert proof["false_alarm"] is False and set(proof["process_rewards"]) == set(REWARDS)
    null = tool(catalog, simulated, {"family_id": ECE, "level": "L3"})
    option = next(o["id"] for o in null["candidate_interventions"] if o["id"] != counterfactual_lab.KEEP)
    assert tool(catalog, verified, nothing(family=ECE, proposed_interventions=[option]))["false_alarm"] is True

    prior = tool(catalog, stepped, {})
    assert set(prior["belief"]) == set(STATES) and prior["step"] == 0
    after = tool(catalog, stepped, {"history": prior["history"], "last_probe_id": "L0_near_probe",
                                    "last_outcome": "fail", "asymmetry_ratio": 3.0})
    assert after["step"] == 1 and after["policies_disagree"] is True
    assert after["evsi_recommendation"]["decision_type"] == "terminal_action"
    assert after["entropy_recommendation"]["decision_type"] == "probe"
    assert clean(json.dumps([sim, proof, null, prior, after]))

    for name, arguments, error in (
            (simulated, {"family_id": CS, "level": "PRIVATE"}, "invalid_arguments"),
            (simulated, {"family_id": CS, "grades": "PRIVATE"}, "invalid_arguments"),
            (simulated, {"family_id": "PRIVATE_family"}, "invalid_request"),
            (verified, nothing("L1", proposed_interventions=["PRIVATE_fix"]), "invalid_request"),
            (verified, {"family_id": CS}, "invalid_arguments"),
            (stepped, {"depth": 5}, "invalid_arguments"),
            (stepped, {"last_probe_id": "PRIVATE_probe", "last_outcome": "pass"}, "invalid_request")):
        failure = tool(catalog, name, arguments, failed=True)
        assert failure["error"] == error and "PRIVATE" not in json.dumps(failure)


def test_mcp_session_battery_locks_the_lab_tools_until_its_case_is_scored():
    catalog, other = mcp_server.career_tools(), mcp_server.career_tools()
    simulated, verified, stepped = LAB_TOOLS
    probe = "run_far_transfer_probe"
    assert tool(catalog, simulated, {"family_id": CS})["family_id"] == CS
    battery = tool(catalog, probe, {"pair_ids": [PAIR]})["battery_id"]

    for name, arguments in ((simulated, {"family_id": CS}), (verified, nothing()),
                            (simulated, {"family_id": PAIR_FAMILY})):
        locked = tool(catalog, name, arguments, failed=True)
        assert locked["error"] == "invalid_request" and "ground_truth" not in json.dumps(locked)
    assert tool(catalog, stepped, {})["step"] == 0                       # Belief steps cue nothing.
    assert tool(other, simulated, {"family_id": CS})["family_id"] == CS   # Another session is free,
    assert tool(other, simulated, {"family_id": CS, "battery_id": battery}, failed=True)  # unless it names it.

    for position in (0, 1):
        guide = tool(catalog, probe, {"battery_id": battery, "commit_position": position})
    assert guide["stage"] == "rate"
    assert tool(catalog, simulated, {"family_id": CS})["family_id"] == CS
    assert tool(catalog, simulated, {"family_id": PAIR_FAMILY}, failed=True)["error"] == "invalid_request"
    assert tool(catalog, verified, nothing(family=PAIR_FAMILY), failed=True)["error"] == "invalid_request"
    tool(catalog, probe, {"battery_id": battery, "pair_id": PAIR, "observations": []})
    assert tool(catalog, simulated, {"family_id": PAIR_FAMILY})["family_id"] == PAIR_FAMILY
    assert tool(catalog, verified, nothing(family=PAIR_FAMILY))["false_alarm"] is False


# ---------------------------------------------------------------- CLI

def test_cli_lab_simulate_and_benchmark():
    runner = CliRunner()
    default = runner.invoke(cli, ["lab", "simulate", CS])
    assert default.exit_code == 0
    assert json.loads(default.stdout) == API.post(SIMULATE, json={"family_id": CS}).json()
    spelled = runner.invoke(cli, ["lab", "simulate", CS, "--level", "L1", "--severity", "1.0"])
    assert spelled.exit_code == 0 and spelled.stdout == default.stdout

    tuned = runner.invoke(cli, ["lab", "simulate", ECE, "--level", "L3", "--severity", "0.5", "--seed", "7",
                                "--ui-language", "zh-CN"])
    assert tuned.exit_code == 0
    assert json.loads(tuned.stdout) == API.post(SIMULATE, json={
        "family_id": ECE, "level": "L3", "severity": 0.5, "seed": 7, "ui_language": "zh-CN"}).json()
    assert_blind(json.loads(tuned.stdout))

    for arguments in (["missing_family"], [CS, "--level", "L9"], [CS, "--severity", "9"], [CS, "--seed", "-1"],
                      [CS, "--ui-language", "fr-FR"]):
        failed = runner.invoke(cli, ["lab", "simulate", *arguments])
        assert failed.exit_code == 2 and "ground_truth" not in failed.output

    summary = runner.invoke(cli, ["lab", "benchmark"])
    assert summary.exit_code == 0
    assert json.loads(summary.stdout) == API.get(SUMMARY).json()
    assert json.loads(summary.stdout)["provenance"] == "synthetic_ablation_and_executable_simulator"
    assert clean(default.stdout + tuned.stdout + summary.stdout)


def test_cli_help_lists_lab_beside_every_existing_command():
    runner = CliRunner()
    listed = runner.invoke(cli, ["--help"]).stdout
    for command in ("map-course", "artifact", "drill", "evaluate-gap", "serve", "mcp", "lab"):
        assert command in listed
    lab_help = runner.invoke(cli, ["lab", "--help"]).stdout
    assert "simulate" in lab_help and "benchmark" in lab_help
    import re
    ansi = lambda s: re.sub(r"\x1b\[[0-9;]*m", "", s)
    assert "--severity" in ansi(runner.invoke(cli, ["lab", "simulate", "--help"]).stdout)


# ---------------------------------------------------------------- downstream skill and web assets

def test_downstream_skill_documents_the_lab_tools_and_commands():
    skill = (DATA_ROOT / "skills/course2skill-career-bridge/SKILL.md").read_text(encoding="utf-8")
    for name in (*LAB_TOOLS, "course2skill lab simulate", "course2skill lab benchmark", "DeltaTransfer-Bench",
                 "false_alarm", "process_rewards", "policies_disagree", "generate_career_artifact"):
        assert name in skill
    assert skill.startswith("---\nname: course2skill-career-bridge\n") and clean(skill)


def test_web_lab_view_is_wired_and_lazy():
    web = DATA_ROOT / "web"
    html, script, styles, locale = ((web / name).read_text(encoding="utf-8")
                                    for name in ("index.html", "app.js", "styles.css", "locale-zh.js"))
    assert '<a href="#lab" data-view="lab"><span class="step-num">4</span>Counterfactual lab</a>' in html
    assert '<section id="view-lab" class="view" aria-labelledby="lab-title" hidden>' in html
    for anchor in ("lab-disciplines", "lab-family", "lab-levels", "lab-severity", "lab-run", "lab-telemetry",
                   "lab-workbench", "lab-proof", "lab-evsi", "lab-ablation", "lab-provenance"):
        assert f'id="{anchor}"' in html
    assert 'min="0.5" max="2" step="0.25"' in html
    assert "const VIEWS = ['explore', 'diagnose', 'practice', 'lab'];" in script
    for path in (SCENARIOS, SIMULATE, EVALUATE, EVSI, SUMMARY):
        assert script.count(f"'{path}'") == 1
    # Every lab request lives in the lab section, and only the lab view opens it.
    first, last = script.index("/api/lab/"), script.rindex("/api/lab/")
    assert script.index("4. counterfactual lab") < first and last < script.index("function initAgent()")
    assert script.count("openLab()") == 2 and "if (name === 'lab') openLab();" in script
    for label in ("L0 Clean Textbook", "L1 Single Violation", "L2 Compound Failure", "L3 Null Control",
                  "Run Simulation", "Verify Repair in Live Simulator", "Simulate Probe Pass",
                  "Simulate Probe Fail", "Reset Posterior", "Policy disagreement", "Total PRV score"):
        assert label in script + html and f'"{label}": "' in locale
    assert '"Counterfactual lab": "' in locale
    for token in ("--series-3", "--series-4"):
        assert styles.count(f"{token}:") == 3            # Light, system dark and chosen dark.
    assert "innerHTML" not in script[script.index("4. counterfactual lab"):script.index("function initAgent()")]
    assert all(clean(text) for text in (html, script, styles, locale))

    harness = subprocess.run(["node", "tests/web_harness.js", "web/app.js"], cwd=DATA_ROOT,
                             capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    assert json.loads(harness.stdout)["calls_at_start"] == START_CALLS
