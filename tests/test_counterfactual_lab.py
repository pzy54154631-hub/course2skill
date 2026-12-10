"""Executable contracts and numerical calibration checks for DeltaTransfer-Bench."""

import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from course2skill.counterfactual_lab import (
    LEVEL_METADATA,
    LEVELS,
    benchmark_reference_agents,
    evaluate_counterfactual_response,
    get_scenario,
    list_scenarios,
    simulate_scenario,
)


PROVENANCE = "executable_counterfactual_simulator"
CATALOG = list_scenarios()
FAMILIES = [row["family_id"] for row in CATALOG]
DISCIPLINES = {"ds_math": 6, "cs_swe": 2, "econ_fin": 2, "ece_eng": 1, "bio_health": 1}
KEEP = "keep_baseline_no_change"


def truth(family, level, **kwargs):
    return simulate_scenario(family, level, **kwargs)["ground_truth"]


def grade(family, level, answer, **kwargs):
    choices = dict(detected_violations=answer["active_violations"],
                   proposed_interventions=answer["recommended_interventions"],
                   verification_checks=answer["recommended_verifications"])
    return evaluate_counterfactual_response(family, level, **(choices | kwargs))


def test_catalog_matches_shipped_pathways_and_is_detached():
    directory = Path(__file__).resolve().parents[1] / "community" / "transfer_graph"
    shipped = set()
    for filename, key in (("appm_ds_skills.json", "edge_id"), ("multi_major_skills.json", "family_id")):
        graph = json.loads((directory / filename).read_text(encoding="utf8"))
        shipped.update(row[key] for row in graph["skill_families"])
    assert len(CATALOG) == 12
    assert set(FAMILIES) == shipped
    assert Counter(row["discipline"] for row in CATALOG) == DISCIPLINES
    for discipline, count in DISCIPLINES.items():
        subset = list_scenarios(discipline)
        assert len(subset) == count
        assert all(row["discipline"] == discipline for row in subset)
    assert list_scenarios("absent") == []
    copy = get_scenario(FAMILIES[0])
    copy["available_interventions"].clear()
    assert get_scenario(FAMILIES[0]) == CATALOG[0]
    assert LEVELS == ("L0", "L1", "L2", "L3")
    assert all(set(LEVEL_METADATA[l]) >= {"label_en", "label_zh", "description_en", "description_zh"} for l in LEVELS)


def test_entire_battery_reproducible_and_fast():
    start = perf_counter()
    battery = [simulate_scenario(f, l) for f in FAMILIES for l in LEVELS]
    assert perf_counter() - start < 2.
    assert len(battery) == 48
    assert battery == [simulate_scenario(f, l) for f in FAMILIES for l in LEVELS]
    assert json.loads(json.dumps(battery, allow_nan=False)) == battery
    for task in battery:
        assert task["provenance"] == PROVENANCE
        assert task["explanation_en"] and task["explanation_zh"]
        signals = task["ground_truth"]["diagnostic_signals"]
        assert 3 <= len(signals) <= 5
        assert all(isinstance(v, float) and math.isfinite(v) for v in signals.values())
    assert truth(FAMILIES[0], "L1", seed=10) != truth(FAMILIES[0], "L1", seed=42)


@pytest.mark.parametrize("family", FAMILIES)
def test_bilingual_candidates_actions_and_failure_order(family):
    deltas = {}
    for level, count in zip(LEVELS, (0, 1, 2, 0)):
        task = simulate_scenario(family, level)
        zh = simulate_scenario(family, level, ui_language="zh-CN")
        assert zh["ground_truth"] == task["ground_truth"]
        assert zh["title"] != task["title"]
        assert zh["level_label"] == LEVEL_METADATA[level]["label_zh"]
        g = task["ground_truth"]
        assert len(set(g["active_violations"])) == count
        assert g["expected_action"] == ("intervene" if count else "apply_baseline")
        assert g["failure_severity_band"] in (("moderate", "severe") if count else ("nominal",))
        for choices, expected in (("candidate_violations", "active_violations"),
                                  ("candidate_interventions", "recommended_interventions"),
                                  ("candidate_verifications", "recommended_verifications")):
            ids = [v["id"] for v in task[choices]]
            assert len(set(ids)) == len(ids)
            assert set(g[expected]) <= set(ids)
            assert all(v["label_en"] and v["label_zh"] for v in task[choices])
        assert len(task["candidate_violations"]) > 2
        assert KEEP in {c["id"] for c in task["candidate_interventions"]}
        deltas[level] = g["failure_delta"]
        assert deltas[level] == pytest.approx(abs(g["textbook_naive_estimate"] - g["production_ground_truth"]))
    assert min(deltas["L1"], deltas["L2"]) > max(deltas["L0"], deltas["L3"])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("level", ("L1", "L2"))
def test_seeded_repair_and_severity(family, level):
    for seed in (7, 42, 2026):
        a = truth(family, level, seed=seed)
        v = grade(family, level, a, seed=seed)
        assert v["provenance"] == PROVENANCE
        assert v["error_before"] == a["failure_delta"]
        assert 0 <= v["error_after"] < v["error_before"]
        assert v["repair_ratio"] == pytest.approx(1 - v["error_after"]/v["error_before"])
        assert .70 <= v["repair_ratio"] <= 1.
        assert v["intervention_repaired"] and v["abduction_exact_match"]
        assert not v["false_alarm"]
        assert v["process_rewards"]["intervention_repair"] == v["repair_ratio"]
        assert v["feedback_en"] and v["feedback_zh"]
        ignored = grade(family, level, a, proposed_interventions=[KEEP], seed=seed)
        assert ignored["error_after"] == ignored["error_before"]
        assert ignored["repair_ratio"] == 0
        mild, intense = [truth(family, level, severity=s, seed=seed) for s in (.5, 1.5)]
        assert intense["failure_delta"] >= mild["failure_delta"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("level", ("L0", "L3"))
def test_verified_controls_and_false_alarm_overhauls(family, level):
    valid = truth(family, level)
    clean = grade(family, level, valid, proposed_interventions=[])
    assert clean["total_process_reward"] == clean["repair_ratio"] == 1.
    assert clean["intervention_repaired"] and not clean["false_alarm"]
    for source in ("L1", "L2"):
        response = truth(family, source)
        alarm = grade(family, level, response)
        assert alarm["false_alarm"] and not alarm["intervention_repaired"]
        assert alarm["process_rewards"]["assumption_abduction"] == 0.
        assert alarm["total_process_reward"] < clean["total_process_reward"]
        assert alarm["repair_ratio"] == 0.
        if level == "L3":
            assert alarm["error_after"] >= alarm["error_before"] - 1e-12
    alarm = grade(family, level, valid, action_decision="intervene", proposed_interventions=[])
    assert alarm["false_alarm"] and not alarm["intervention_repaired"]


def test_known_reward_vector_and_independent_grading_dimensions():
    f = FAMILIES[7]
    a = truth(f, "L2")
    partial = grade(f, "L2", a, detected_violations=a["active_violations"][:1],
                    verification_checks=a["recommended_verifications"][-1:],
                    concept_identified="wrong_concept")
    vec = partial["process_rewards"]
    assert vec == pytest.approx(dict(concept_selection=0., assumption_abduction=2/3,
                                    intervention_repair=1., executable_verification=2/3))
    assert partial["total_process_reward"] == pytest.approx(.30*2/3 + .35 + .20*2/3)
    assert not partial["abduction_exact_match"]
    canonical = get_scenario(f)["canonical_concept"]
    assert grade(f, "L2", a, concept_identified=canonical)["process_rewards"]["concept_selection"] == 1
    assert grade(f, "L2", a, concept_identified=f)["process_rewards"]["concept_selection"] == 1
    one, two = a["recommended_interventions"]
    duplicated = grade(f, "L2", a, proposed_interventions=[two, one, two])
    assert duplicated["error_after"] == partial["error_after"]
    extra = grade(f, "L2", a, proposed_interventions=[one, two, "unrelated"])
    assert extra["process_rewards"]["intervention_repair"] == pytest.approx(2/3)
    declined = grade(f, "L2", a, action_decision="apply_baseline")
    assert declined["executed_interventions"] == [] and declined["repair_ratio"] == 0


def test_counterfactual_mechanisms_have_distinguishable_partial_replays():
    # The checks independently constrain the calculation under a single action.
    f = FAMILIES[0]
    a = truth(f, "L2")
    reconcile = grade(f, "L2", a, proposed_interventions=["restore_assignment_logs"])
    assert reconcile["error_after"] == truth(f, "L1")["failure_delta"]
    f = FAMILIES[3]
    a = truth(f, "L2")
    prior_only = grade(f, "L2", a, proposed_interventions=["update_prior"])
    assert prior_only["error_after"] == pytest.approx(a["diagnostic_signals"]["naive_threshold_excess_cost"])
    f = FAMILIES[7]
    a = truth(f, "L2")
    repairs = [grade(f, "L2", a, proposed_interventions=[x]) for x in a["recommended_interventions"]]
    assert 0 < repairs[0]["error_after"] < a["failure_delta"]
    assert repairs[1]["error_after"] == truth(f, "L1")["failure_delta"]
    assert repairs[0]["error_after"] != repairs[1]["error_after"]
    assert repairs[0]["diagnostic_signals_after"]["stale_fraction"] == 0
    assert repairs[0]["diagnostic_signals_after"]["shard0_share"] > .5
    assert repairs[1]["diagnostic_signals_after"]["stale_fraction"] > .4
    assert grade(f, "L2", a)["error_after"] == 0
    f = FAMILIES[11]
    a = truth(f, "L2")
    mh = grade(f, "L2", a, proposed_interventions=["mh_stratify"])
    assert mh["error_after"] == pytest.approx(abs(a["diagnostic_signals"]["mh_rd"] + .12))
    retained = grade(f, "L2", a, proposed_interventions=["recover_followup"])
    assert retained["error_after"] == truth(f, "L1")["failure_delta"]


def test_domain_numerics_at_reference_intensity():
    def signals(index, level):
        return truth(FAMILIES[index], level)["diagnostic_signals"]

    assert .025 < signals(0, "L0")["empirical_fpr"] < .075 < signals(0, "L1")["empirical_fpr"]
    assert signals(0, "L2")["allocation_fraction"] == pytest.approx(.55)
    assert signals(0, "L2")["srm_chi2_p"] < .01
    assert signals(0, "L3")["srm_chi2_p"] > .25
    assert signals(0, "L3")["cumulative_alpha"] == pytest.approx(.05)
    assert signals(1, "L3")["condition_number"] < 3 < 1000 < signals(1, "L2")["condition_number"]
    assert signals(1, "L1")["validation_rmse"] < signals(1, "L1")["deployment_rmse"]
    assert 100 <= signals(2, "L1")["feature_scale_ratio"] <= 500
    assert signals(2, "L3")["spectral_radius"] < 1 < signals(2, "L1")["spectral_radius"]
    assert signals(2, "L2")["max_gradient_innovation"] > 10
    assert signals(3, "L1")["ppv"] == pytest.approx(.95*.005 / (.95*.005 + .05*.995))
    assert signals(3, "L2")["threshold_gap"] == pytest.approx(.5-1/21)
    assert signals(3, "L3")["threshold_gap"] == 0
    assert .42 < signals(4, "L1")["censored_fraction"] < .48
    assert signals(4, "L2")["renewal_atom"] > .15
    assert truth(FAMILIES[4], "L3")["textbook_naive_estimate"] == pytest.approx(1/signals(4, "L3")["hazard_mle"])
    assert signals(5, "L1")["lag1_correlation"] > .6
    assert signals(5, "L2")["rollout_mse"] > 4*signals(5, "L2")["validation_mse"]
    assert signals(5, "L3")["shuffled_folds"] == 0
    assert signals(6, "L0")["utilization"] == pytest.approx(.25, abs=.03)
    assert signals(6, "L1")["utilization"] == pytest.approx(.9, abs=.06)
    assert signals(6, "L2")["utilization"] > 1
    assert signals(6, "L3")["p99_ms"] < signals(6, "L3")["sla_ms"]
    assert signals(7, "L0")["stale_fraction"] == signals(7, "L3")["stale_fraction"] == 0
    assert signals(7, "L3")["replica_lag_p95_ms"] > 0 == signals(7, "L0")["replica_lag_p95_ms"]
    assert signals(7, "L1")["stale_fraction"] > .4 and signals(7, "L2")["shard0_share"] > .5
    assert signals(8, "L2")["first_stage_f"] < 4
    assert signals(8, "L2")["iv_sd"] > 5*signals(8, "L1")["iv_sd"]
    assert signals(8, "L3")["balance_p"] > .3
    assert signals(8, "L3")["ols_effect"] == pytest.approx(1, abs=.03)
    assert signals(9, "L1")["half_spread"] > signals(9, "L3")["half_spread"]
    assert signals(9, "L2")["tail_loss"] > signals(9, "L1")["tail_loss"] > signals(9, "L0")["tail_loss"]
    assert signals(10, "L1")["overshoot_pct"] > 20
    assert signals(10, "L2")["steady_error"] > .2
    assert signals(10, "L3")["overshoot_pct"] < 1
    assert signals(11, "L1")["crude_rd"] > 0 > signals(11, "L1")["mh_rd"]
    assert signals(11, "L2")["max_dropout"] > .2
    assert truth(FAMILIES[11], "L3")["textbook_naive_estimate"] == pytest.approx(-.12, abs=.005)


def test_benchmark_hierarchy_and_recomputable_aggregates():
    b = benchmark_reference_agents()
    assert b == benchmark_reference_agents()
    assert json.loads(json.dumps(b, allow_nan=False)) == b
    assert b["provenance"] == PROVENANCE and b["task_count"] == 48
    agents = b["agents"]
    textbook, cautious, surface, full = [agents[key] for key in (
        "textbook_baseline", "over_cautious_heuristic", "surface_cue_heuristic", "delta_transfer_neurosymbolic")]
    assert full["L0_score"] == full["L3_specificity"] == textbook["L0_score"] == 1.
    assert full["L1_score"] > .95 > textbook["L1_score"]
    assert full["L2_score"] > .95 > textbook["L2_score"]
    assert abs(full["delta_cf"]) < .05 < textbook["delta_cf"]
    assert cautious["L3_specificity"] == 0 < surface["L3_specificity"] < 1
    assert cautious["L1_score"] > cautious["L2_score"]
    assert full["mean_process_reward"] > max(textbook["mean_process_reward"], cautious["mean_process_reward"],
                                              surface["mean_process_reward"])
    assert set(b["per_discipline"]) == set(DISCIPLINES)
    rows = b["per_task"]
    assert len({(r["agent"], r["family_id"], r["level"]) for r in rows}) == len(rows) == 192
    for name, summary in agents.items():
        matched = [r for r in rows if r["agent"] == name]
        assert all(r["provenance"] == PROVENANCE for r in matched)
        assert summary["mean_process_reward"] == pytest.approx(np.mean([r["total_process_reward"] for r in matched]))
        assert summary["delta_cf"] == pytest.approx(summary["L0_score"]-(summary["L1_score"]+summary["L2_score"])/2)
        assert summary["mean_mutated_score"] == pytest.approx((summary["L1_score"]+summary["L2_score"])/2)
        for key, (lo, hi) in summary["pathway_bootstrap_ci95"].items():
            assert lo - 1e-12 <= summary[key] <= hi + 1e-12
        for discipline in DISCIPLINES:
            local = [r["total_process_reward"] for r in matched if r["discipline"] == discipline]
            assert b["per_discipline"][discipline][name]["mean_process_reward"] == pytest.approx(np.mean(local))


@pytest.mark.parametrize("kwargs", [{"level": "L4"}, {"seed": -1}, {"seed": 1.5}, {"seed": True},
                                     {"severity": False}, {"severity": "1"}, {"severity": np.nan},
                                     {"severity": np.inf}, {"severity": .24}, {"severity": 2.01}])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        simulate_scenario(FAMILIES[0], **kwargs)


def test_invalid_family_decision_and_choice_collection():
    with pytest.raises(ValueError):
        get_scenario("unknown")
    with pytest.raises(ValueError):
        simulate_scenario("unknown")
    a = truth(FAMILIES[0], "L1")
    for bad in (dict(action_decision="maybe"), dict(detected_violations="repeated_peeking")):
        with pytest.raises(ValueError):
            grade(FAMILIES[0], "L1", a, **bad)


@pytest.mark.parametrize("severity", [.25, 2.])
def test_supported_intensity_endpoints(severity):
    for family in FAMILIES:
        for level in ("L1", "L2"):
            a = truth(family, level, severity=severity, seed=np.int64(7))
            result = grade(family, level, a, severity=severity, seed=np.int64(7))
            assert result["repair_ratio"] >= .70
            json.dumps(result, allow_nan=False)

