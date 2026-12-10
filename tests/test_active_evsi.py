import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from course2skill import active_evsi, evsi
from course2skill.active_evsi import (
    DEFAULT_ACTIONS, DEFAULT_LOSS_MATRIX, DEFAULT_PRIOR, DEFAULT_PROBES, DEFAULT_STATES, ENTROPY_STOP_BITS,
    ENTROPY_THRESHOLD_GRID, LEGACY_STATE_MAP, POLICIES, STRESS_POLICIES, SequentialProbe,
    asymmetric_loss_matrix, bayes_update, entropy_greedy_decision, expected_terminal_risk,
    normalize_state_name, probe_evsi_1step, probe_shannon_eig, run_evsi_policy_ablation, run_evsi_step,
    run_misspecification_stress_test, shannon_entropy, solve_evsi_lookahead)

PROBES = {probe.id: probe for probe in DEFAULT_PROBES}
OURS = "evsi_2step_lookahead"
TUNED = "entropy_greedy_tuned"
# Two gap states share one best action here, so telling them apart has no decision value.
SHARED_ACTION_LOSS = {"targeted_concept_review": (0.0, 0.0, 1.2),
                      "targeted_assumption_delta_drill": (0.3, 0.0, 1.2),
                      "external_prerequisite_resource": (1.4, 1.6, 0.0)}
# Assembled at run time so this file never contains the banned strings itself.
BANNED = ["job_readiness" + "_percent", "employment" + "_probability", "job" + "-ready",
          "Generated" + " by", "prohibited_solutions" + "_emitted"]


def random_problem(rng, probe_count=4):
    belief = tuple(rng.dirichlet(np.ones(3)))
    losses = {action: tuple(rng.uniform(0, 3, 3)) for action in DEFAULT_ACTIONS}
    probes = tuple(SequentialProbe(f"probe_{index}", "", "", tuple(rng.uniform(0, 1, 3)),
                                   float(rng.uniform(0, 0.3))) for index in range(probe_count))
    return belief, losses, probes


@pytest.fixture(scope="module")
def ablation():
    return run_evsi_policy_ablation()


@pytest.fixture(scope="module")
def stress():
    return run_misspecification_stress_test()


# --------------------------------------------------------------------------- defaults

def test_default_design_matches_the_three_gap_states():
    assert DEFAULT_STATES == ("concept_gap", "assumption_transfer_gap", "external_tooling_gap")
    assert DEFAULT_ACTIONS == ("targeted_concept_review", "targeted_assumption_delta_drill",
                               "external_prerequisite_resource")
    assert tuple(DEFAULT_LOSS_MATRIX) == DEFAULT_ACTIONS
    table = np.array(list(DEFAULT_LOSS_MATRIX.values()))
    assert table.shape == (3, 3) and (table >= 0).all() and not np.diag(table).any()
    # The penalty depends on which gap was missed, and no two gaps cost the same.
    assert [set(column) - {0.0} for column in table.T] == [{1.4}, {1.6}, {1.1}]
    assert [probe.id for probe in DEFAULT_PROBES] == [
        "L0_near_probe", "L1_single_mutation_probe", "L2_compound_mutation_probe",
        "L3_null_control_probe", "external_tooling_probe"]
    assert [probe.pass_given_state for probe in DEFAULT_PROBES] == [
        (0.20, 0.85, 0.82), (0.12, 0.22, 0.72), (0.08, 0.15, 0.65), (0.35, 0.30, 0.78), (0.65, 0.75, 0.18)]
    assert [probe.cost for probe in DEFAULT_PROBES] == [0.08, 0.12, 0.16, 0.09, 0.10]
    assert all(probe.label_en and probe.label_zh for probe in DEFAULT_PROBES)
    assert not set(PROBES) & set(DEFAULT_ACTIONS)
    with pytest.raises(AttributeError):
        DEFAULT_PROBES[0].cost = 0.0


def test_legacy_state_map_translates_to_the_evsi_module_names():
    assert LEGACY_STATE_MAP == {"concept_gap": "concept_gap", "assumption_transfer_gap": "transfer_gap",
                                "external_tooling_gap": "external_gap"}
    # Same three states in the same order under both vocabularies.
    assert tuple(LEGACY_STATE_MAP) == DEFAULT_STATES
    assert tuple(LEGACY_STATE_MAP.values()) == evsi.STATES
    assert [normalize_state_name(state) for state in DEFAULT_STATES] == list(evsi.STATES)
    for state in DEFAULT_STATES + evsi.STATES:
        assert normalize_state_name(normalize_state_name(state)) == normalize_state_name(state)
        assert normalize_state_name(state) in evsi.STATES
    # A belief keyed by this module's names can be handed to code that expects evsi.py's names.
    belief = {normalize_state_name(state): p for state, p in run_evsi_step()["belief"].items()}
    assert belief == dict(zip(evsi.STATES, DEFAULT_PRIOR))
    for bad in ("tooling_gap", "", "Concept_Gap", "targeted_concept_review", None, 3):
        with pytest.raises(ValueError):
            normalize_state_name(bad)


@pytest.mark.parametrize("fields", [
    dict(id="", pass_given_state=(0.5, 0.5, 0.5), cost=0.1),
    dict(id="p", pass_given_state=(0.5, 1.2, 0.5), cost=0.1),
    dict(id="p", pass_given_state=(0.5, float("nan"), 0.5), cost=0.1),
    dict(id="p", pass_given_state=(), cost=0.1),
    dict(id="p", pass_given_state=(0.5, 0.5, 0.5), cost=-0.1),
    dict(id="p", pass_given_state=(0.5, 0.5, 0.5), cost=float("inf")),
])
def test_invalid_probe_designs_are_rejected(fields):
    with pytest.raises(ValueError):
        SequentialProbe(label_en="", label_zh="", **fields)


# --------------------------------------------------------------------------- Bayes and entropy

def test_bayes_update_matches_hand_computation():
    posterior = bayes_update(DEFAULT_PRIOR, PROBES["L0_near_probe"].pass_given_state, True)
    assert posterior == pytest.approx((0.06 / 0.6475, 0.3825 / 0.6475, 0.205 / 0.6475), abs=1e-15)
    posterior = bayes_update(DEFAULT_PRIOR, PROBES["L0_near_probe"].pass_given_state, False)
    assert posterior == pytest.approx((0.24 / 0.3525, 0.0675 / 0.3525, 0.045 / 0.3525), abs=1e-15)
    # A perfectly discriminating observation leaves a point mass.
    assert bayes_update((0.5, 0.5, 0.0), (1.0, 0.0, 0.3), True) == (1.0, 0.0, 0.0)


def test_bayes_update_stays_normalized_and_averages_back_to_the_prior():
    rng = np.random.default_rng(7)
    for _ in range(100):
        belief, _, probes = random_problem(rng, 1)
        passes = probes[0].pass_given_state
        p_pass = sum(b * q for b, q in zip(belief, passes))
        after_pass, after_fail = bayes_update(belief, passes, True), bayes_update(belief, passes, False)
        for posterior in (after_pass, after_fail):
            assert all(0.0 <= p <= 1.0 for p in posterior)
            assert math.fsum(posterior) == pytest.approx(1.0, abs=1e-12)
        mixed = [p_pass * a + (1 - p_pass) * b for a, b in zip(after_pass, after_fail)]
        assert mixed == pytest.approx(belief, abs=1e-12)


def test_bayes_update_numerical_safety():
    # An outcome with zero probability under the belief leaves the belief unchanged.
    assert bayes_update((1.0, 0.0, 0.0), (0.0, 0.5, 0.5), True) == (1.0, 0.0, 0.0)
    tiny = bayes_update((1e-300, 1.0 - 1e-300, 0.0), (1.0, 0.0, 0.5), True)
    assert tiny == (1.0, 0.0, 0.0)
    for belief, passes in [((0.5, 0.6, 0.1), (0.5, 0.5, 0.5)), ((1.5, -0.5, 0.0), (0.5, 0.5, 0.5)),
                           ((0.5, 0.5), (0.5, 0.5, 0.5)), ((0.2, 0.3, 0.5), (0.5, 1.5, 0.5)),
                           ((float("nan"), 0.5, 0.5), (0.5, 0.5, 0.5))]:
        with pytest.raises(ValueError):
            bayes_update(belief, passes, True)


def test_shannon_entropy_bounds():
    assert shannon_entropy((1.0, 0.0, 0.0)) == 0.0
    assert shannon_entropy((0.5, 0.5, 0.0)) == pytest.approx(1.0)
    assert shannon_entropy((1 / 3, 1 / 3, 1 / 3)) == pytest.approx(math.log2(3))
    assert shannon_entropy(DEFAULT_PRIOR) == pytest.approx(1.5394910703, abs=1e-9)
    rng = np.random.default_rng(11)
    for size in (2, 3, 5):
        for _ in range(50):
            belief = tuple(rng.dirichlet(np.ones(size)))
            assert 0.0 <= shannon_entropy(belief) <= math.log2(size) + 1e-12


def test_information_gain_is_bounded_and_zero_for_an_uninformative_probe():
    rng = np.random.default_rng(13)
    for _ in range(100):
        belief, losses, probes = random_problem(rng, 1)
        gain = probe_shannon_eig(belief, probes[0])
        # A binary outcome carries at most one bit and never more than the prior entropy.
        assert 0.0 <= gain <= min(1.0, shannon_entropy(belief)) + 1e-12
        assert probe_evsi_1step(belief, losses, probes[0])["gross_evsi"] >= 0.0
    flat = SequentialProbe("flat", "", "", (0.4, 0.4, 0.4), 0.05)
    assert probe_shannon_eig(DEFAULT_PRIOR, flat) == pytest.approx(0.0, abs=1e-12)
    estimate = probe_evsi_1step(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, flat)
    assert estimate["gross_evsi"] == pytest.approx(0.0, abs=1e-12)
    assert estimate["net_evsi"] == pytest.approx(-0.05)
    oracle = SequentialProbe("oracle", "", "", (1.0, 0.0, 0.0), 0.0)
    assert probe_shannon_eig((0.5, 0.5, 0.0), oracle) == pytest.approx(1.0)


# --------------------------------------------------------------------------- terminal risk and EVSI

def test_expected_terminal_risk_picks_the_minimum_loss_action():
    assert expected_terminal_risk(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX) == (
        "targeted_assumption_delta_drill", pytest.approx(0.695))
    assert expected_terminal_risk((1.0, 0.0, 0.0), DEFAULT_LOSS_MATRIX) == ("targeted_concept_review", 0.0)
    # The costlier misdiagnosis wins over the more probable state.
    action, risk = expected_terminal_risk((0.52, 0.48, 0.0), DEFAULT_LOSS_MATRIX)
    assert action == "targeted_assumption_delta_drill" and risk == pytest.approx(0.52 * 1.4)
    for losses in [{}, {"a": (1.0, 2.0)}, {"a": (0.0, -1.0, 0.0)}, {"a": (0.0, float("inf"), 0.0)}]:
        with pytest.raises(ValueError):
            expected_terminal_risk(DEFAULT_PRIOR, losses)


def test_one_step_evsi_matches_hand_computation():
    estimate = probe_evsi_1step(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, PROBES["L0_near_probe"])
    assert set(estimate) == {"gross_evsi", "cost", "net_evsi", "p_pass", "posterior_pass",
                             "posterior_fail", "shannon_eig"}
    # Risk now 0.695; after a pass 0.3095 and after a fail 0.1575, both weighted by outcome mass.
    assert estimate["gross_evsi"] == pytest.approx(0.695 - 0.3095 - 0.1575)
    assert estimate["net_evsi"] == pytest.approx(0.228 - 0.08)
    assert estimate["p_pass"] == pytest.approx(0.6475) and estimate["cost"] == 0.08
    assert estimate["posterior_pass"] == bayes_update(DEFAULT_PRIOR, (0.20, 0.85, 0.82), True)
    assert estimate["posterior_fail"] == bayes_update(DEFAULT_PRIOR, (0.20, 0.85, 0.82), False)
    assert estimate["shannon_eig"] == probe_shannon_eig(DEFAULT_PRIOR, PROBES["L0_near_probe"])
    # The null-control probe never changes the best action from this prior, yet it is informative.
    control = probe_evsi_1step(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, PROBES["L3_null_control_probe"])
    assert control["gross_evsi"] == pytest.approx(0.0, abs=1e-12) and control["shannon_eig"] > 0.1


def test_lookahead_report_shape_and_myopic_agreement():
    solved = solve_evsi_lookahead(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, DEFAULT_PROBES, depth=1)
    assert set(solved) == {"decision_type", "decision", "expected_total_risk", "terminal_risk_now",
                           "best_terminal_action", "net_value_of_probing", "depth", "probe_rankings"}
    assert (solved["decision_type"], solved["decision"], solved["depth"]) == ("probe", "L0_near_probe", 1)
    assert solved["expected_total_risk"] == pytest.approx(0.695 - 0.148)
    assert solved["net_value_of_probing"] == pytest.approx(0.148)
    assert solved["best_terminal_action"] == "targeted_assumption_delta_drill"
    rankings = solved["probe_rankings"]
    assert {row["probe_id"] for row in rankings} == set(PROBES) and len(rankings) == 5
    values = [row["lookahead_net_value"] for row in rankings]
    assert values == sorted(values, reverse=True)
    for row in rankings:
        assert set(row) == {"probe_id", "gross_evsi", "net_evsi", "lookahead_net_value", "shannon_eig",
                            "cost", "p_pass"}
        one = probe_evsi_1step(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, PROBES[row["probe_id"]])
        # With depth 1 the lookahead value is the one-step net EVSI.
        assert row["lookahead_net_value"] == pytest.approx(one["net_evsi"], abs=1e-12)
        assert (row["gross_evsi"], row["net_evsi"], row["shannon_eig"]) == (
            one["gross_evsi"], one["net_evsi"], one["shannon_eig"])


def test_lookahead_stops_when_no_probe_pays_for_itself():
    costly = [SequentialProbe(probe.id, "", "", probe.pass_given_state, 5.0) for probe in DEFAULT_PROBES]
    for probes, depth in [(costly, 2), ((), 2), (DEFAULT_PROBES, 0)]:
        solved = solve_evsi_lookahead(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, probes, depth=depth)
        assert solved["decision_type"] == "terminal_action"
        assert solved["decision"] == solved["best_terminal_action"] == "targeted_assumption_delta_drill"
        assert solved["expected_total_risk"] == solved["terminal_risk_now"] == pytest.approx(0.695)
    assert solve_evsi_lookahead(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, costly)["net_value_of_probing"] < 0
    # A certain learner needs no probe at any price.
    solved = solve_evsi_lookahead((0.0, 1.0, 0.0), DEFAULT_LOSS_MATRIX, DEFAULT_PROBES)
    assert solved["decision_type"] == "terminal_action" and solved["expected_total_risk"] == 0.0
    for bad in [dict(depth=-1), dict(depth=1.5), dict(depth=True), dict(min_net_gain=-1.0)]:
        with pytest.raises(ValueError):
            solve_evsi_lookahead(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, DEFAULT_PROBES, **bad)
    with pytest.raises(ValueError):
        solve_evsi_lookahead(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, [DEFAULT_PROBES[0], DEFAULT_PROBES[0]])


def test_bellman_monotonicity_over_random_priors_and_loss_matrices():
    rng = np.random.default_rng(2026)
    probing_helps = lookahead_helps = 0
    for case in range(100):
        belief, losses, probes = random_problem(rng)
        if case % 2:
            probes = DEFAULT_PROBES
        solved = [solve_evsi_lookahead(belief, losses, probes, depth=depth) for depth in range(4)]
        risks = [entry["expected_total_risk"] for entry in solved]
        now = solved[0]["terminal_risk_now"]
        assert all(entry["terminal_risk_now"] == now for entry in solved)
        # Deeper lookahead never raises expected total risk: V_3 <= V_2 <= V_1 <= V_0.
        assert risks[3] <= risks[2] <= risks[1] <= risks[0] == now
        assert all(risk >= 0.0 for risk in risks)
        probing_helps += risks[1] < risks[0]
        lookahead_helps += risks[2] < risks[1]
    # The sample is not vacuous: both inequalities are strict for some of the cases.
    assert probing_helps and lookahead_helps


def test_bellman_monotonicity_at_degenerate_beliefs_and_extreme_probes():
    probes = (SequentialProbe("never", "", "", (0.0, 0.0, 0.0), 0.0),
              SequentialProbe("always", "", "", (1.0, 1.0, 1.0), 0.01),
              SequentialProbe("oracle", "", "", (1.0, 0.0, 0.0), 0.05),
              SequentialProbe("free", "", "", (0.3, 0.9, 0.5), 0.0))
    zero = {action: (0.0, 0.0, 0.0) for action in DEFAULT_ACTIONS}
    for belief in [(1.0, 0.0, 0.0), (0.0, 0.5, 0.5), (1 / 3, 1 / 3, 1 / 3), (1e-12, 1.0 - 1e-12, 0.0)]:
        for losses in (DEFAULT_LOSS_MATRIX, zero, SHARED_ACTION_LOSS):
            risks = [solve_evsi_lookahead(belief, losses, probes, depth=depth)["expected_total_risk"]
                     for depth in range(5)]
            assert all(later <= earlier for earlier, later in zip(risks, risks[1:]))


def test_two_step_lookahead_finds_value_that_myopic_evsi_misses():
    # One answer never flips the best action here, so each probe alone has zero gross EVSI.
    # Two agreeing answers do flip it, which only the two-step recursion can see.
    losses = {"act_a": (0.0, 1.0), "act_b": (0.25, 0.0)}
    probes = [SequentialProbe(name, "", "", (0.8, 0.2), 0.01) for name in ("first", "second")]
    myopic = solve_evsi_lookahead((0.4, 0.6), losses, probes, depth=1)
    lookahead = solve_evsi_lookahead((0.4, 0.6), losses, probes, depth=2)
    assert myopic["decision_type"] == "terminal_action" and myopic["decision"] == "act_b"
    assert myopic["expected_total_risk"] == pytest.approx(0.1)
    assert myopic["probe_rankings"][0]["gross_evsi"] == pytest.approx(0.0, abs=1e-12)
    assert lookahead["decision_type"] == "probe" and lookahead["decision"] == "first"
    # 0.01 for the first probe, then 0.0444 after a pass (probe again) and 0.02 after a fail (stop).
    assert lookahead["expected_total_risk"] == pytest.approx(0.01 + 0.0444 + 0.02)
    assert lookahead["net_value_of_probing"] == pytest.approx(0.0256)

    # The default design shows the same effect after a passed textbook check.
    belief = bayes_update(DEFAULT_PRIOR, PROBES["L0_near_probe"].pass_given_state, True)
    rest = DEFAULT_PROBES[1:]
    myopic = solve_evsi_lookahead(belief, DEFAULT_LOSS_MATRIX, rest, depth=1)
    lookahead = solve_evsi_lookahead(belief, DEFAULT_LOSS_MATRIX, rest, depth=2)
    assert myopic["decision_type"] == "terminal_action" and lookahead["decision_type"] == "probe"
    assert lookahead["expected_total_risk"] < myopic["expected_total_risk"]


def test_entropy_greedy_ignores_losses_and_costs():
    baseline = entropy_greedy_decision(DEFAULT_PRIOR, DEFAULT_LOSS_MATRIX, DEFAULT_PROBES)
    gains = [row["shannon_eig"] for row in baseline["probe_rankings"]]
    assert gains == sorted(gains, reverse=True) and baseline["decision"] == "L0_near_probe"
    assert baseline["entropy_threshold_bits"] == ENTROPY_STOP_BITS == 0.65
    costly = [SequentialProbe(probe.id, "", "", probe.pass_given_state, 9.0) for probe in DEFAULT_PROBES]
    for losses, probes in [(SHARED_ACTION_LOSS, DEFAULT_PROBES), (DEFAULT_LOSS_MATRIX, costly)]:
        other = entropy_greedy_decision(DEFAULT_PRIOR, losses, probes)
        assert (other["decision_type"], other["decision"]) == ("probe", "L0_near_probe")
    stopped = entropy_greedy_decision((0.9, 0.1, 0.0), DEFAULT_LOSS_MATRIX, DEFAULT_PROBES)
    assert stopped["entropy_bits"] < 0.65
    assert (stopped["decision_type"], stopped["decision"]) == ("terminal_action", "targeted_concept_review")


# --------------------------------------------------------------------------- interactive stepper

def test_stepper_opening_turn():
    opening = run_evsi_step()
    assert opening["provenance"] == "bayesian_sequential_evsi"
    assert opening["belief"] == dict(zip(DEFAULT_STATES, DEFAULT_PRIOR))
    assert opening["entropy_bits"] == shannon_entropy(DEFAULT_PRIOR)
    assert opening["step"] == 0 and opening["history"] == [] and opening["depth"] == 2
    assert [probe["id"] for probe in opening["available_probes"]] == list(PROBES)
    assert opening["evsi_recommendation"]["decision"] == opening["entropy_recommendation"]["decision"]
    assert opening["policies_disagree"] is False
    assert "Both policies select" in opening["disagreement_rationale_en"]
    assert "一致选择" in opening["disagreement_rationale_zh"]
    assert json.loads(json.dumps(opening)) == json.loads(json.dumps(opening, ensure_ascii=False))


def test_stepper_applies_bayes_and_never_reoffers_a_probe():
    opening = run_evsi_step()
    first = run_evsi_step(belief=opening["belief"], history=opening["history"],
                          last_probe_id="L0_near_probe", last_outcome="pass")
    expected = bayes_update(DEFAULT_PRIOR, PROBES["L0_near_probe"].pass_given_state, True)
    assert tuple(first["belief"].values()) == expected and first["step"] == 1
    assert first["entropy_bits"] == shannon_entropy(expected)
    assert first["history"] == [{
        "step": 1, "probe_id": "L0_near_probe", "outcome": "pass",
        "outcome_probability": pytest.approx(0.6475), "belief_after": first["belief"],
        "entropy_bits_after": first["entropy_bits"]}]
    assert "L0_near_probe" not in [probe["id"] for probe in first["available_probes"]]
    assert "L0_near_probe" not in [row["probe_id"] for row in first["evsi_recommendation"]["probe_rankings"]]
    assert "L0_near_probe" not in [row["probe_id"] for row in first["entropy_recommendation"]["probe_rankings"]]

    second = run_evsi_step(belief=list(first["belief"].values()), history=first["history"],
                           last_probe_id="L3_null_control_probe", last_outcome="fail")
    assert second["step"] == 2 and [entry["step"] for entry in second["history"]] == [1, 2]
    assert len(second["available_probes"]) == 3
    # Stateless replay from the history alone reaches the same belief and recommendations.
    replay = run_evsi_step(history=second["history"])
    assert tuple(replay["belief"].values()) == pytest.approx(tuple(second["belief"].values()), abs=1e-15)
    for key in ("evsi_recommendation", "entropy_recommendation"):
        assert replay[key]["decision"] == second[key]["decision"]
    minimal = run_evsi_step(history=[{"probe_id": "L0_near_probe", "outcome": "pass"},
                                     {"probe_id": "L3_null_control_probe", "outcome": "fail"}])
    assert minimal["belief"] == replay["belief"] and minimal["step"] == 2


def test_stepper_reaches_a_terminal_action_on_every_answer_path():
    def follow(state, answers):
        recommendation = state["evsi_recommendation"]
        if recommendation["decision_type"] == "terminal_action":
            assert recommendation["decision"] in DEFAULT_ACTIONS
            return [answers]
        return [path for outcome in ("pass", "fail") for path in follow(
            run_evsi_step(belief=state["belief"], history=state["history"],
                          last_probe_id=recommendation["decision"], last_outcome=outcome),
            answers + [outcome])]

    paths = follow(run_evsi_step(), [])
    assert all(len(path) <= len(DEFAULT_PROBES) for path in paths) and max(map(len, paths)) >= 2
    exhausted = run_evsi_step(history=[{"probe_id": name, "outcome": "pass"} for name in PROBES])
    assert exhausted["available_probes"] == [] and exhausted["policies_disagree"] is False
    for key in ("evsi_recommendation", "entropy_recommendation"):
        assert exhausted[key]["decision_type"] == "terminal_action" and exhausted[key]["probe_rankings"] == []


def test_stepper_flags_and_explains_each_kind_of_disagreement():
    # Both policies probe, but with different probes.
    differ = run_evsi_step(last_probe_id="L0_near_probe", last_outcome="pass")
    assert differ["policies_disagree"] is True
    assert differ["evsi_recommendation"]["decision"] == "L3_null_control_probe"
    assert differ["entropy_recommendation"]["decision"] == "external_tooling_probe"
    assert "Null-trap calibration check" in differ["disagreement_rationale_en"]
    assert "largest expected information gain" in differ["disagreement_rationale_en"]
    assert "空对照陷阱校准检查" in differ["disagreement_rationale_zh"]

    # EVSI stops while entropy keeps probing.
    stop = run_evsi_step(last_probe_id="L0_near_probe", last_outcome="fail")
    assert stop["policies_disagree"] is True and stop["entropy_bits"] > ENTROPY_STOP_BITS
    assert stop["evsi_recommendation"]["decision_type"] == "terminal_action"
    assert stop["evsi_recommendation"]["decision"] == "targeted_concept_review"
    assert stop["entropy_recommendation"]["decision_type"] == "probe"
    assert "Loss-aware EVSI stops" in stop["disagreement_rationale_en"]
    assert "针对性概念复习" in stop["disagreement_rationale_zh"]

    # Entropy stops below its threshold while EVSI still buys a cheap, sharp probe.
    sharp = [SequentialProbe("sharp_check", "Sharp check", "精确检查", (0.02, 0.98, 0.5), 0.02)]
    keep = run_evsi_step(belief=(0.85, 0.15, 0.0), probes=sharp)
    assert keep["policies_disagree"] is True and keep["entropy_bits"] < ENTROPY_STOP_BITS
    assert keep["entropy_recommendation"]["decision_type"] == "terminal_action"
    assert keep["evsi_recommendation"]["decision"] == "sharp_check"
    assert "Entropy-greedy stops" in keep["disagreement_rationale_en"]
    assert "精确检查" in keep["disagreement_rationale_zh"]
    for result in (differ, stop, keep):
        assert all(phrase.lower() not in json.dumps(result, ensure_ascii=False).lower() for phrase in BANNED)


def test_stepper_language_and_caller_configuration():
    english, chinese = run_evsi_step(), run_evsi_step(ui_language="zh-CN")
    assert english["available_probes"][0]["label"] == "Clean textbook concept check"
    assert chinese["available_probes"][0]["label"] == "标准教材概念检查"
    assert chinese["evsi_recommendation"]["decision_label"] == "标准教材概念检查"
    assert chinese["state_labels"]["assumption_transfer_gap"] == "假设迁移缺口"
    # Language changes labels only.
    assert chinese["belief"] == english["belief"]
    assert chinese["evsi_recommendation"]["decision"] == english["evsi_recommendation"]["decision"]
    assert chinese["disagreement_rationale_en"] == english["disagreement_rationale_en"]
    by_name = run_evsi_step(belief={"external_tooling_gap": 0.2, "concept_gap": 0.7, "assumption_transfer_gap": 0.1})
    assert list(by_name["belief"].values()) == pytest.approx([0.7, 0.1, 0.2])
    wire = [{"id": probe.id, "label_en": probe.label_en, "label_zh": probe.label_zh,
             "pass_given_state": list(probe.pass_given_state), "cost": probe.cost} for probe in DEFAULT_PROBES]
    listed = run_evsi_step(probes=wire, loss_matrix={k: list(v) for k, v in DEFAULT_LOSS_MATRIX.items()})
    assert listed["evsi_recommendation"] == english["evsi_recommendation"]
    assert run_evsi_step(depth=1, last_probe_id="L0_near_probe", last_outcome="pass")[
        "evsi_recommendation"]["decision_type"] == "terminal_action"


@pytest.mark.parametrize("arguments", [
    dict(last_probe_id="L0_near_probe"),
    dict(last_outcome="pass"),
    dict(last_probe_id="unknown_probe", last_outcome="pass"),
    dict(last_probe_id="L0_near_probe", last_outcome="maybe"),
    dict(history=[{"probe_id": "L0_near_probe", "outcome": "pass"}], last_probe_id="L0_near_probe",
         last_outcome="fail"),
    dict(history=[{"probe_id": "L0_near_probe", "outcome": "pass"}] * 2),
    dict(history=[{"probe_id": "targeted_concept_review", "outcome": "pass"}]),
    dict(belief=(0.5, 0.5)),
    dict(belief=(0.6, 0.6, -0.2)),
    dict(belief={"concept_gap": 1.0}),
    dict(ui_language="fr-FR"),
    dict(depth=-1),
])
def test_stepper_rejects_invalid_turns(arguments):
    with pytest.raises(ValueError):
        run_evsi_step(**arguments)


# --------------------------------------------------------------------------- synthetic ablation

def test_ablation_is_labelled_synthetic_and_covers_seven_policies(ablation):
    assert ablation["provenance"] == "synthetic_ablation_benchmark"
    assert "No human learner data" in ablation["data_notice"] and len(ablation["limitations"]) >= 3
    config = ablation["config"]
    assert config["episodes"] == 2500 and config["seeds"] == [42, 43, 44, 45, 46]
    assert config["learners_per_seed"] == 500 and config["max_probes"] == 4
    assert config["common_random_numbers"] is True
    assert config["near_first_sequence"] == ["L0_near_probe", "L1_single_mutation_probe"]
    assert tuple(ablation["policies"]) == POLICIES and len(POLICIES) == 7
    assert TUNED in POLICIES and set(STRESS_POLICIES) < set(POLICIES)
    for name, metrics in ablation["policies"].items():
        assert {"mean_total_risk", "total_risk_ci95", "mean_terminal_loss", "mean_probe_cost",
                "misdiagnosis_rate", "mean_probes_used"} <= set(metrics)
        assert metrics["mean_total_risk"] == pytest.approx(
            metrics["mean_terminal_loss"] + metrics["mean_probe_cost"], abs=2e-6)
        low, high = metrics["total_risk_ci95"]
        assert low < metrics["mean_total_risk"] < high
        assert 0.0 <= metrics["misdiagnosis_rate"] <= 1.0
        assert 0.0 <= metrics["mean_probes_used"] <= config["max_probes"]
        assert len(metrics["per_seed_mean_total_risk"]) == 5
        assert np.mean(list(metrics["per_seed_mean_total_risk"].values())) == pytest.approx(
            metrics["mean_total_risk"], abs=2e-6)
    policies = ablation["policies"]
    assert policies["always_drill_heuristic"]["mean_probes_used"] == 0.0
    assert policies["always_drill_heuristic"]["mean_probe_cost"] == 0.0
    assert policies["near_first_fixed"]["mean_probes_used"] == 2.0
    assert policies["near_first_fixed"]["mean_probe_cost"] == pytest.approx(0.20)
    assert policies["random_probe"]["mean_probes_used"] == 2.0
    assert policies["entropy_greedy"]["mean_probes_used"] > policies[OURS]["mean_probes_used"]
    assert ablation["policies_ranked_by_mean_total_risk"][0] == OURS
    assert all(phrase.lower() not in json.dumps(ablation).lower() for phrase in BANNED)


def test_ablation_is_byte_identical_across_runs(ablation):
    again = run_evsi_policy_ablation()
    assert json.dumps(again, sort_keys=True) == json.dumps(ablation, sort_keys=True)
    assert json.dumps(again) == json.dumps(ablation)
    small = dict(learners_per_seed=60, seeds=(1, 2), bootstrap_resamples=200, sweep_learners_per_seed=40,
                 misspecification_learners_per_seed=40)
    assert json.dumps(run_evsi_policy_ablation(**small)) == json.dumps(run_evsi_policy_ablation(**small))
    other = run_evsi_policy_ablation(**{**small, "seeds": (3, 4)})
    assert other["policies"] != run_evsi_policy_ablation(**small)["policies"]
    assert other["misspecification_stress_test"]["summary"]["mean_total_risk"] != run_evsi_policy_ablation(
        **small)["misspecification_stress_test"]["summary"]["mean_total_risk"]


def test_common_random_numbers_pair_every_policy_on_the_same_learners():
    arena = active_evsi._Arena(DEFAULT_PRIOR, active_evsi._as_losses(None, 3), DEFAULT_PROBES, 4)
    states, outcomes, orders = active_evsi._population((42, 43), 300, DEFAULT_PRIOR, DEFAULT_PROBES)
    again = active_evsi._population((42, 43), 300, DEFAULT_PRIOR, DEFAULT_PROBES)
    assert all(np.array_equal(a, b) for a, b in zip((states, outcomes, orders), again))
    assert states.shape == (600,) and outcomes.shape == (600, 5)
    assert all(sorted(order) == [0, 1, 2, 3, 4] for order in orders)
    runs = {policy: arena.simulate(policy, states, outcomes, orders) for policy in POLICIES}
    table = np.array(list(DEFAULT_LOSS_MATRIX.values()))
    # The heuristic's loss is fixed by the shared latent state alone.
    assert np.array_equal(runs["always_drill_heuristic"]["terminal_loss"], table[1, states])
    # A fixed script pays the same cost for every learner; an adaptive one cannot exceed the cap.
    assert np.allclose(runs["near_first_fixed"]["probe_cost"], 0.20)
    assert all(run["probes_used"].max() <= 4 for run in runs.values())
    # Policies that open with the same probe see the same answer from the same learner, so
    # every learner who failed it gets the same action from the myopic and two-step policies.
    failed = ~outcomes[:, 0]
    assert np.array_equal(runs["evsi_1step_myopic"]["terminal_loss"][failed], runs[OURS]["terminal_loss"][failed])
    assert np.array_equal(runs["evsi_1step_myopic"]["probe_cost"][failed], runs[OURS]["probe_cost"][failed])


def test_simulation_agrees_with_exact_enumeration(ablation):
    for name, metrics in ablation["policies"].items():
        exact = metrics["model_exact"]
        low, high = metrics["total_risk_ci95"]
        assert low <= exact["expected_total_risk"] <= high, name
        assert metrics["mean_probes_used"] == pytest.approx(exact["expected_probes_used"], abs=0.05)
        assert metrics["misdiagnosis_rate"] == pytest.approx(exact["misdiagnosis_probability"], abs=0.03)
    exact = {name: metrics["model_exact"] for name, metrics in ablation["policies"].items()}
    assert exact["always_drill_heuristic"]["expected_total_risk"] == pytest.approx(0.695)
    assert exact["always_drill_heuristic"]["misdiagnosis_probability"] == pytest.approx(0.55)
    assert exact["evsi_1step_myopic"]["expected_total_risk"] == pytest.approx(0.547)
    # Under the assumed model the two-step policy has the lowest expected total risk of the seven.
    assert min(exact, key=lambda name: exact[name]["expected_total_risk"]) == OURS


def test_two_step_evsi_has_lower_total_risk_than_each_baseline(ablation):
    policies, comparisons = ablation["policies"], ablation["paired_comparisons"]
    assert set(comparisons) == {f"{OURS}_vs_{other}" for other in POLICIES if other != OURS}
    for other in ("always_drill_heuristic", "random_probe", "near_first_fixed", "entropy_greedy"):
        result = comparisons[f"{OURS}_vs_{other}"]
        assert policies[OURS]["mean_total_risk"] < policies[other]["mean_total_risk"]
        low, high = result["paired_bootstrap_ci95"]
        assert low < result["mean_risk_difference"] < high < 0.0, other
        assert result["wilcoxon_p_value"] < 0.01, other
        assert result["wilcoxon_rank_direction"] == "lower_risk", other
        assert result["risk_reduction_abs"] == pytest.approx(-result["mean_risk_difference"], abs=2e-6)
        assert result["risk_reduction_abs"] == pytest.approx(
            policies[other]["mean_total_risk"] - policies[OURS]["mean_total_risk"], abs=2e-6)
        assert result["risk_reduction_pct"] == pytest.approx(
            100 * result["risk_reduction_abs"] / policies[other]["mean_total_risk"], abs=1e-3)
        assert result["probes_saved"] == pytest.approx(
            policies[other]["mean_probes_used"] - policies[OURS]["mean_probes_used"], abs=2e-6)
    assert comparisons[f"{OURS}_vs_entropy_greedy"]["probes_saved"] > 1.0
    assert comparisons[f"{OURS}_vs_always_drill_heuristic"]["probes_saved"] < 0.0


def test_entropy_greedy_tuned_takes_the_exact_best_threshold_on_the_grid(ablation):
    tuning, policies = ablation["entropy_threshold_tuning"], ablation["policies"]
    grid = tuning["grid"]
    assert ENTROPY_THRESHOLD_GRID == (0.50, 0.65, 0.80, 0.95, 1.10, 1.20, 1.30, 1.40)
    assert [row["threshold_bits"] for row in grid] == list(ENTROPY_THRESHOLD_GRID)
    assert ablation["config"]["entropy_threshold_grid_bits"] == list(ENTROPY_THRESHOLD_GRID)
    risks = [row["model_exact_expected_total_risk"] for row in grid]
    # The selected threshold is the first grid value that attains the minimum exact risk.
    selected = tuning["selected_threshold_bits"]
    assert selected == grid[risks.index(min(risks))]["threshold_bits"] == 1.30
    assert ablation["config"]["entropy_greedy_tuned_threshold_bits"] == selected
    assert policies[TUNED]["model_exact"]["expected_total_risk"] == min(risks)
    # The fixed 0.65-bit baseline is one grid point, so tuning can only match or improve on it.
    assert risks[1] == policies["entropy_greedy"]["model_exact"]["expected_total_risk"]
    assert min(risks) < risks[1] - 0.2
    # For the default design the best threshold asks the textbook check once and stops, which
    # is the decision tree of myopic EVSI.
    assert policies[TUNED]["mean_probes_used"] == 1.0
    assert policies[TUNED]["model_exact"] == policies["evsi_1step_myopic"]["model_exact"]
    assert policies[TUNED]["model_exact"]["expected_total_risk"] == pytest.approx(0.547)
    assert ablation["policies_ranked_by_mean_total_risk"][:2] == [OURS, TUNED]


def test_tuned_threshold_is_a_policy_parameter_not_a_new_algorithm():
    arena = active_evsi._Arena(DEFAULT_PRIOR, active_evsi._as_losses(None, 3), DEFAULT_PROBES, 4)
    population = active_evsi._population((7, 8), 200, DEFAULT_PRIOR, DEFAULT_PROBES)
    selected, scores = arena.tuning()
    assert [threshold for threshold, _ in scores] == list(ENTROPY_THRESHOLD_GRID)
    fixed, tuned = arena.simulate("entropy_greedy", *population), arena.simulate(TUNED, *population)
    for name, run in [(("entropy_greedy", ENTROPY_STOP_BITS), fixed), (("entropy_greedy", selected), tuned)]:
        same = arena.simulate(name, *population)
        assert all(np.array_equal(same[field], run[field]) for field in run)
    # A lower threshold never asks fewer probes of the same learner.
    assert (fixed["probes_used"] >= tuned["probes_used"]).all()
    # With only the default threshold on the grid, the tuned baseline is the default baseline.
    small = dict(learners_per_seed=40, seeds=(9,), bootstrap_resamples=100, sweep_learners_per_seed=20,
                 misspecification_learners_per_seed=60)
    single = run_evsi_policy_ablation(entropy_threshold_grid=(ENTROPY_STOP_BITS,), **small)
    assert single["policies"][TUNED] == single["policies"]["entropy_greedy"]
    assert all(row["entropy_greedy_tuned_threshold_bits"] == ENTROPY_STOP_BITS
               and row["evsi_advantage_vs_tuned_abs"] == row["evsi_advantage_abs"]
               for row in single["loss_asymmetry_sweep"]["rows"])
    for bad in [(), (0.5, 0.5), (-0.1,), (float("nan"),), (float("inf"),), "abc"]:
        with pytest.raises(ValueError):
            run_evsi_policy_ablation(entropy_threshold_grid=bad, **small)


def test_two_step_against_the_tuned_entropy_baseline_is_reported_without_overstating_it(ablation):
    result = ablation["paired_comparisons"][f"{OURS}_vs_{TUNED}"]
    exact = {name: ablation["policies"][name]["model_exact"] for name in (OURS, TUNED)}
    # Exact enumeration puts the two-step policy ahead of the oracle-tuned baseline by 0.0105.
    gap = exact[TUNED]["expected_total_risk"] - exact[OURS]["expected_total_risk"]
    assert gap == pytest.approx(0.01049, abs=1e-5)
    # The sample mean agrees in sign, but 2,500 learners do not separate the two policies.
    low, high = result["paired_bootstrap_ci95"]
    assert result["mean_risk_difference"] < 0.0 and low < -gap < high and low < 0.0 < high
    assert result["probes_saved"] < 0.0 and result["wilcoxon_rank_direction"] == "higher_risk"
    # Against the untuned baseline the gap is more than twenty times larger and is resolved.
    untuned = ablation["paired_comparisons"][f"{OURS}_vs_entropy_greedy"]
    assert untuned["risk_reduction_abs"] > 20 * result["risk_reduction_abs"] > 0.0
    assert untuned["paired_bootstrap_ci95"][1] < 0.0
    assert any("entropy_greedy_tuned" in note for note in ablation["limitations"])


def test_two_step_against_myopic_is_reported_without_overstating_it(ablation):
    result = ablation["paired_comparisons"][f"{OURS}_vs_evsi_1step_myopic"]
    exact = {name: ablation["policies"][name]["model_exact"] for name in (OURS, "evsi_1step_myopic")}
    # Exact enumeration puts the two-step policy ahead by about 0.01 loss units.
    gap = exact["evsi_1step_myopic"]["expected_total_risk"] - exact[OURS]["expected_total_risk"]
    assert gap == pytest.approx(0.01049, abs=1e-5)
    # 2,500 learners do not resolve a gap that small: the paired interval contains zero.
    low, high = result["paired_bootstrap_ci95"]
    assert low < -gap < high and low < 0.0 < high
    # The two-step policy spends an extra probe on most learners to avoid a large loss on a few,
    # so the signed ranks point the other way from the mean. Both facts are reported.
    assert result["mean_risk_difference"] < 0.0 and result["probes_saved"] < 0.0
    assert result["wilcoxon_rank_direction"] == "higher_risk"


def test_constructed_case_where_entropy_pays_to_separate_states_with_one_best_action():
    belief = (0.5, 0.5, 0.0)
    step = run_evsi_step(belief=belief, loss_matrix=SHARED_ACTION_LOSS)
    assert step["policies_disagree"] is True and step["entropy_bits"] == pytest.approx(1.0)
    assert step["evsi_recommendation"]["decision_type"] == "terminal_action"
    assert step["evsi_recommendation"]["decision"] == "targeted_concept_review"
    assert step["evsi_recommendation"]["expected_total_risk"] == 0.0
    assert step["entropy_recommendation"]["decision_type"] == "probe"
    assert "does not weigh decision losses or probe costs" in step["disagreement_rationale_en"]
    assert "不考虑决策损失和探测成本" in step["disagreement_rationale_zh"]

    result = run_evsi_policy_ablation(learners_per_seed=100, seeds=(5, 6), prior=belief,
                                      loss_matrix=SHARED_ACTION_LOSS, bootstrap_resamples=300,
                                      sweep_learners_per_seed=20)
    ours, entropy = result["policies"][OURS], result["policies"]["entropy_greedy"]
    # Review is free of loss in both plausible states, so every entropy probe is pure cost.
    assert ours["mean_total_risk"] == 0.0 and ours["mean_probes_used"] == 0.0
    assert ours["model_exact"]["expected_total_risk"] == 0.0
    assert entropy["mean_terminal_loss"] == 0.0 and entropy["mean_probes_used"] >= 1.0
    assert entropy["mean_total_risk"] == entropy["mean_probe_cost"] >= 0.08
    assert entropy["model_exact"]["expected_total_risk"] > 0.08
    paired = result["paired_comparisons"][f"{OURS}_vs_entropy_greedy"]
    assert paired["paired_bootstrap_ci95"][1] < 0.0 and paired["n_nonzero_differences"] == 200
    assert paired["wilcoxon_p_value"] < 0.01 and paired["wilcoxon_rank_direction"] == "lower_risk"
    # Tuning repairs this failure: the first threshold above the 1-bit belief stops at once.
    assert result["config"]["entropy_greedy_tuned_threshold_bits"] == 1.10
    assert result["policies"][TUNED]["mean_total_risk"] == 0.0
    assert result["policies"][TUNED]["mean_probes_used"] == 0.0
    assert result["paired_comparisons"][f"{OURS}_vs_{TUNED}"]["wilcoxon_rank_direction"] == "tie"
    # Identical policies give all-zero differences, which the Wilcoxon fallback reports as a tie.
    same = result["paired_comparisons"][f"{OURS}_vs_evsi_1step_myopic"]
    assert same["n_nonzero_differences"] == 0 and same["wilcoxon_p_value"] == 1.0
    assert same["wilcoxon_rank_direction"] == "tie" and same["paired_bootstrap_ci95"] == [0.0, 0.0]


def test_loss_asymmetry_family_holds_the_mean_penalty_fixed():
    symmetric = asymmetric_loss_matrix(1.0)
    assert tuple(symmetric) == DEFAULT_ACTIONS
    for row, losses in enumerate(symmetric.values()):
        assert losses[row] == 0.0
        assert [value for state, value in enumerate(losses) if state != row] == [pytest.approx(4.1 / 3)] * 2
    for ratio in (1.0, 1.5, 2.0, 3.0, 10.0):
        table = np.array(list(asymmetric_loss_matrix(ratio).values()))
        penalties = table.max(axis=0)
        assert not np.diag(table).any() and (table >= 0).all()
        assert penalties.mean() == pytest.approx((1.4 + 1.6 + 1.1) / 3)
        assert penalties[1] / penalties[2] == pytest.approx(ratio)
        assert penalties[0] / penalties[2] == pytest.approx(math.sqrt(ratio))
    assert np.array(list(asymmetric_loss_matrix(2.0, mean_penalty=1.0).values())).max(axis=0).mean() == pytest.approx(1.0)
    for bad in (0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            asymmetric_loss_matrix(bad)


def test_asymmetry_sweep_shows_a_positive_evsi_advantage_that_widens(ablation):
    sweep = ablation["loss_asymmetry_sweep"]
    rows = sweep["rows"]
    assert [row["asymmetry_ratio"] for row in rows] == [1.0, 1.5, 2.0, 3.0]
    assert sweep["learners_per_seed"] == 200 and all(row["episodes"] == 1000 for row in rows)
    for row in rows:
        assert row["evsi_advantage_abs"] == pytest.approx(
            row["entropy_greedy_mean_total_risk"] - row["evsi_2step_lookahead_mean_total_risk"], abs=2e-6)
        assert row["evsi_advantage_abs"] > 0.0 and row["model_exact_evsi_advantage_abs"] > 0.0
        assert row["paired_bootstrap_ci95"][1] < 0.0 and row["wilcoxon_p_value"] < 0.01
        assert row["wilcoxon_rank_direction"] == "lower_risk"
        assert row["loss_matrix"] == {action: [pytest.approx(value, abs=1e-6) for value in losses]
                                      for action, losses in asymmetric_loss_matrix(row["asymmetry_ratio"]).items()}
    for field, flag in [("evsi_advantage_abs", "advantage_widens_monotonically"),
                        ("model_exact_evsi_advantage_abs", "model_exact_advantage_widens_monotonically")]:
        values = [row[field] for row in rows]
        # The flag is computed from the rows, and for this design both sequences do increase.
        assert sweep[flag] is all(b > a for a, b in zip(values, values[1:])) is True
    assert rows[-1]["evsi_advantage_abs"] > rows[0]["evsi_advantage_abs"] + 0.05
    assert rows[-1]["evsi_advantage_pct"] > rows[0]["evsi_advantage_pct"]


def test_asymmetry_sweep_reports_the_tuned_baseline_closing_the_gap(ablation):
    sweep = ablation["loss_asymmetry_sweep"]
    rows = sweep["rows"]
    for row in rows:
        assert row["entropy_greedy_tuned_threshold_bits"] in ENTROPY_THRESHOLD_GRID
        assert row["evsi_advantage_vs_tuned_abs"] == pytest.approx(
            row["entropy_greedy_tuned_mean_total_risk"] - row["evsi_2step_lookahead_mean_total_risk"], abs=2e-6)
        # Tuning is redone for each loss matrix, so the tuned baseline is never behind the fixed one.
        assert row["model_exact_evsi_advantage_vs_tuned_abs"] <= row["model_exact_evsi_advantage_abs"]
        assert row["entropy_greedy_tuned_mean_total_risk"] <= row["entropy_greedy_mean_total_risk"]
        # The two-step policy is never behind the tuned baseline, in the sample or exactly.
        assert row["evsi_advantage_vs_tuned_abs"] >= 0.0
        assert row["model_exact_evsi_advantage_vs_tuned_abs"] >= 0.0
    for field, flag in [("evsi_advantage_vs_tuned_abs", "advantage_vs_tuned_widens_monotonically"),
                        ("model_exact_evsi_advantage_vs_tuned_abs",
                         "model_exact_advantage_vs_tuned_widens_monotonically")]:
        values = [row[field] for row in rows]
        # Against the tuned baseline the advantage shrinks as the loss grows more asymmetric.
        assert sweep[flag] is all(b > a for a, b in zip(values, values[1:])) is False
        assert values == sorted(values, reverse=True) and values[0] > 0.05
    # Under a symmetric loss the two-step policy is resolved ahead of the tuned baseline.
    assert rows[0]["vs_tuned_paired_bootstrap_ci95"][1] < 0.0
    assert rows[0]["model_exact_evsi_advantage_vs_tuned_abs"] == pytest.approx(0.052149, abs=1e-6)
    # At r = 1.5 the exact gap is under 0.01 and the paired interval contains zero.
    assert 0.0 < rows[1]["model_exact_evsi_advantage_vs_tuned_abs"] < 0.01
    assert rows[1]["vs_tuned_paired_bootstrap_ci95"][0] < 0.0 < rows[1]["vs_tuned_paired_bootstrap_ci95"][1]
    # From r = 2 the two policies make the same decisions for every learner.
    for row in rows[2:]:
        assert row["evsi_advantage_vs_tuned_abs"] == row["model_exact_evsi_advantage_vs_tuned_abs"] == 0.0
        assert row["vs_tuned_paired_bootstrap_ci95"] == [0.0, 0.0]
        assert row["vs_tuned_wilcoxon_rank_direction"] == "tie" and row["vs_tuned_probes_saved"] == 0.0
    assert sweep["model_exact_evsi_risk_never_above_either_entropy_baseline"] is True
    assert sweep["model_exact_evsi_risk_strictly_below_both_entropy_baselines"] is False


def test_ablation_configuration_and_validation():
    capped = run_evsi_policy_ablation(learners_per_seed=40, seeds=(9,), max_probes=1, bootstrap_resamples=100,
                                      sweep_learners_per_seed=20, asymmetry_ratios=(1.0, 4.0),
                                      misspecification_shifts=(0.0, 0.2), misspecification_learners_per_seed=25)
    assert capped["misspecification_stress_test"]["config"]["shifts"] == [0.0, 0.2]
    assert capped["misspecification_stress_test"]["config"]["episodes_per_shift"] == 25
    assert capped["misspecification_stress_test"]["config"]["seeds"] == [9]
    assert all(metrics["mean_probes_used"] <= 1.0 for metrics in capped["policies"].values())
    assert capped["config"]["near_first_sequence"] == ["L0_near_probe"]
    assert [row["asymmetry_ratio"] for row in capped["loss_asymmetry_sweep"]["rows"]] == [1.0, 4.0]
    unprobed = run_evsi_policy_ablation(learners_per_seed=40, seeds=(9,), max_probes=0, bootstrap_resamples=100,
                                        sweep_learners_per_seed=20)
    assert len({metrics["mean_total_risk"] for metrics in unprobed["policies"].values()}) == 1
    for bad in [dict(learners_per_seed=0), dict(seeds=()), dict(seeds=(1, 1)), dict(seeds=(-1,)),
                dict(max_probes=-1), dict(prior=(0.5, 0.5)), dict(prior=(0.7, 0.7, -0.4)),
                dict(loss_matrix={"targeted_concept_review": (0.0, 1.0, 1.0)}),
                dict(probes=[DEFAULT_PROBES[0], DEFAULT_PROBES[0]]), dict(asymmetry_ratios=(0.5,)),
                dict(misspecification_shifts=()), dict(misspecification_shifts=(-0.05,)),
                dict(misspecification_learners_per_seed=0)]:
        with pytest.raises(ValueError):
            run_evsi_policy_ablation(**{"learners_per_seed": 20, "seeds": (1,), "bootstrap_resamples": 50,
                                        "sweep_learners_per_seed": 10, **bad})


# --------------------------------------------------------------------------- misspecification

def test_stress_test_structure_and_labelling(stress):
    assert stress["provenance"] == "synthetic_misspecification_stress_test"
    assert "No human learner data" in stress["data_notice"] and len(stress["limitations"]) >= 2
    config = stress["config"]
    assert config["shifts"] == [0.0, 0.05, 0.10, 0.15] and config["seeds"] == [42, 43, 44]
    assert config["learners_per_seed"] == 300 and config["episodes_per_shift"] == 900
    assert config["policies"] == list(STRESS_POLICIES) == [
        "near_first_fixed", TUNED, "evsi_1step_myopic", OURS]
    assert config["pass_probability_clamp"] == [0.03, 0.97] and config["same_seeds_at_every_shift"] is True
    assert config["nominal_prior"] == dict(zip(DEFAULT_STATES, DEFAULT_PRIOR))
    assert config["entropy_greedy_tuned_threshold_bits"] == 1.30
    assert "nominal" in stress["perturbation_definition"]
    rows, summary = stress["rows"], stress["summary"]
    assert [row["shift"] for row in rows] == summary["shifts"] == config["shifts"]
    for index, row in enumerate(rows):
        assert row["episodes"] == 900 and tuple(row["policies"]) == STRESS_POLICIES
        assert set(row["paired_comparisons"]) == {f"{OURS}_vs_{other}" for other in STRESS_POLICIES[:-1]}
        for policy, metrics in row["policies"].items():
            assert set(metrics) == {"mean_total_risk", "total_risk_ci95", "misdiagnosis_rate",
                                    "mean_probes_used", "true_model_exact"}
            low, high = metrics["total_risk_ci95"]
            assert low < metrics["mean_total_risk"] < high and 0.0 <= metrics["misdiagnosis_rate"] <= 1.0
            # The summary is a per-policy view of the same numbers.
            assert summary["mean_total_risk"][policy][index] == metrics["mean_total_risk"]
            assert summary["misdiagnosis_rate"][policy][index] == metrics["misdiagnosis_rate"]
            assert summary["true_model_exact_expected_total_risk"][policy][index] == metrics[
                "true_model_exact"]["expected_total_risk"]
            assert summary["true_model_exact_misdiagnosis_probability"][policy][index] == metrics[
                "true_model_exact"]["misdiagnosis_probability"]
            # 900 learners put the sample mean within three standard errors of the exact value.
            assert metrics["mean_total_risk"] == pytest.approx(
                metrics["true_model_exact"]["expected_total_risk"], abs=0.06)
            assert metrics["misdiagnosis_rate"] == pytest.approx(
                metrics["true_model_exact"]["misdiagnosis_probability"], abs=0.05)
        # The fixed script asks its two probes whatever the learners do.
        assert row["policies"]["near_first_fixed"]["mean_probes_used"] == 2.0
        assert summary["lowest_mean_total_risk_policy"][index] == row["lowest_mean_total_risk_policy"]
    assert all(len(series) == 4 for table in ("mean_total_risk", "misdiagnosis_rate") for series in
               summary[table].values())
    assert json.loads(json.dumps(stress)) == stress
    assert all(phrase.lower() not in json.dumps(stress).lower() for phrase in BANNED)


def test_stress_test_is_deterministic_and_seed_dependent(stress):
    assert json.dumps(run_misspecification_stress_test()) == json.dumps(stress)
    small = dict(learners_per_seed=60, seeds=(1, 2), bootstrap_resamples=200, shifts=(0.0, 0.1))
    first = run_misspecification_stress_test(**small)
    assert json.dumps(first) == json.dumps(run_misspecification_stress_test(**small))
    other = run_misspecification_stress_test(**{**small, "seeds": (3, 4)})
    assert other["summary"]["mean_total_risk"] != first["summary"]["mean_total_risk"]
    # Exact expectations depend on the design alone, not on the seeds.
    assert other["summary"]["true_model_exact_expected_total_risk"] == first["summary"][
        "true_model_exact_expected_total_risk"]


def test_stress_test_shift_zero_is_the_matched_model(stress, ablation):
    matched = stress["rows"][0]
    assert matched["true_prior"] == dict(zip(DEFAULT_STATES, DEFAULT_PRIOR))
    assert matched["true_pass_given_state"] == {probe.id: list(probe.pass_given_state)
                                                for probe in DEFAULT_PROBES}
    assert active_evsi._shifted_model(DEFAULT_PRIOR, DEFAULT_PROBES, 0.0) == (DEFAULT_PRIOR, DEFAULT_PROBES)
    for policy in STRESS_POLICIES:
        assert matched["policies"][policy]["true_model_exact"] == ablation["policies"][policy]["model_exact"]
    assert matched["evsi_2step_lookahead_misspecification_regret"] == 0.0
    assert matched["lowest_true_model_exact_risk_policy"] == OURS


def test_stress_test_perturbation_alternates_sign_and_respects_the_clamp(stress):
    worst = stress["rows"][-1]
    # 0.15 of prior mass leaves the modal assumption-transfer state, half to each other state.
    assert list(worst["true_prior"].values()) == pytest.approx([0.375, 0.30, 0.325])
    passes = worst["true_pass_given_state"]
    assert passes["L0_near_probe"] == pytest.approx([0.35, 0.70, 0.97])
    # 0.12 - 0.15 and 0.15 - 0.15 would leave the unit interval, so the clamp holds them at 0.03.
    assert passes["L1_single_mutation_probe"] == pytest.approx([0.03, 0.37, 0.57])
    assert passes["L2_compound_mutation_probe"] == pytest.approx([0.23, 0.03, 0.80])
    for row in stress["rows"]:
        assert math.fsum(row["true_prior"].values()) == pytest.approx(1.0)
        for index, probe in enumerate(DEFAULT_PROBES):
            moved = np.array(row["true_pass_given_state"][probe.id]) - np.array(probe.pass_given_state)
            signs = np.array([1.0 if (index + state) % 2 == 0 else -1.0 for state in range(3)])
            assert (moved * signs >= -1e-12).all() and (np.abs(moved) <= row["shift"] + 1e-12).all()
            assert all(0.03 <= q <= 0.97 for q in row["true_pass_given_state"][probe.id])
    # A design value outside the clamp is left where it is unless the shift moves it inward.
    edge = [SequentialProbe("edge", "", "", (0.0, 1.0, 0.99), 0.05)]
    _, (shifted,) = active_evsi._shifted_model(DEFAULT_PRIOR, edge, 0.1)
    assert shifted.pass_given_state == pytest.approx((0.1, 0.9, 0.99))
    # The prior never goes negative, however large the shift.
    prior, _ = active_evsi._shifted_model(DEFAULT_PRIOR, DEFAULT_PROBES, 1.0)
    assert prior == pytest.approx((0.525, 0.0, 0.475))


def test_stress_test_policies_plan_with_the_nominal_model():
    arena = active_evsi._Arena(DEFAULT_PRIOR, active_evsi._as_losses(None, 3), DEFAULT_PROBES, 4)
    truth = active_evsi._shifted_model(DEFAULT_PRIOR, DEFAULT_PROBES, 0.15)
    # A policy that never probes has a hand-computable risk under the shifted prior.
    drill = arena.exact("always_drill_heuristic", truth)
    assert drill["expected_total_risk"] == pytest.approx(0.375 * 1.4 + 0.325 * 1.1)
    assert drill["misdiagnosis_probability"] == pytest.approx(0.70)
    # Passing the nominal model as the truth reproduces the matched-model enumeration.
    for policy in POLICIES:
        assert arena.exact(policy, (DEFAULT_PRIOR, DEFAULT_PROBES)) == arena.exact(policy)
    # Enumeration under the shifted model agrees with a large simulation of the same policies.
    population = active_evsi._population(tuple(range(20)), 600, *truth, 99)
    for policy in STRESS_POLICIES:
        run, exact = arena.simulate(policy, *population), arena.exact(policy, truth)
        assert run["total_risk"].mean() == pytest.approx(exact["expected_total_risk"], abs=0.02)
        assert run["misdiagnosed"].mean() == pytest.approx(exact["misdiagnosis_probability"], abs=0.02)
        assert run["probes_used"].mean() == pytest.approx(exact["expected_probes_used"], abs=0.02)
    # Decisions follow from the answers alone: swapping in other latent states changes nothing
    # about which probes are asked or what they cost.
    nominal = active_evsi._population((0,), 400, DEFAULT_PRIOR, DEFAULT_PROBES, 99)
    states, outcomes, orders = active_evsi._population((0,), 400, *truth, 99)
    assert not np.array_equal(states, nominal[0])
    for policy in STRESS_POLICIES:
        replay = arena.simulate(policy, nominal[0], outcomes, orders)
        played = arena.simulate(policy, states, outcomes, orders)
        assert np.array_equal(replay["probes_used"], played["probes_used"])
        assert np.array_equal(replay["probe_cost"], played["probe_cost"])


def test_stress_test_reports_degradation_including_where_two_step_evsi_falls_behind(stress):
    summary = stress["summary"]
    exact = summary["true_model_exact_expected_total_risk"]
    for policy in STRESS_POLICIES:
        # Every policy loses ground at every step of the shift, in risk and in misdiagnosis.
        assert exact[policy] == sorted(exact[policy]) and len(set(exact[policy])) == 4
        errors = summary["true_model_exact_misdiagnosis_probability"][policy]
        assert errors == sorted(errors) and len(set(errors)) == 4
        # Degradation is gradual: no policy's exact risk rises by more than 0.09 per 0.05 of shift.
        assert max(b - a for a, b in zip(exact[policy], exact[policy][1:])) < 0.09
    # For this design the tuned entropy baseline and myopic EVSI are the same decision tree.
    assert exact[TUNED] == exact["evsi_1step_myopic"]
    # The two-step policy has the lowest exact risk up to a shift of 0.10, by a shrinking margin,
    # and falls behind the one-probe policies at 0.15.
    assert summary["lowest_true_model_exact_risk_policy"] == [OURS, OURS, OURS, TUNED]
    margins = [tuned - ours for tuned, ours in zip(exact[TUNED], exact[OURS])]
    assert margins[0] > margins[1] > margins[2] > 0.0 > margins[3]
    assert margins[3] == pytest.approx(-0.005127, abs=1e-6)
    # It keeps the lower misdiagnosis probability of the two at every shift.
    errors = summary["true_model_exact_misdiagnosis_probability"]
    assert all(ours < tuned for ours, tuned in zip(errors[OURS], errors[TUNED]))
    # 900 learners per shift do not separate the two policies at any shift.
    for row in stress["rows"]:
        low, high = row["paired_comparisons"][f"{OURS}_vs_{TUNED}"]["paired_bootstrap_ci95"]
        assert low < 0.0 < high
    # Planning with the wrong model costs the two-step policy more as the shift grows.
    regret = summary["evsi_2step_lookahead_misspecification_regret"]
    assert regret[0] == 0.0 and regret == sorted(regret) and regret[-1] == pytest.approx(0.16925, abs=1e-6)
    for row, value in zip(stress["rows"], regret):
        assert value == pytest.approx(
            row["policies"][OURS]["true_model_exact"]["expected_total_risk"]
            - row["evsi_2step_lookahead_planning_with_true_model_expected_total_risk"], abs=2e-6)
    # The fixed near-first script stays behind the two-step policy at every shift.
    assert all(ours < fixed for ours, fixed in zip(exact[OURS], exact["near_first_fixed"]))


def test_ablation_embeds_the_compact_stress_summary(ablation, stress):
    embedded = ablation["misspecification_stress_test"]
    assert set(embedded) == {"provenance", "config", "perturbation_definition", "summary"}
    # The default ablation runs the stress test on its first three seeds, which are the defaults.
    assert embedded == {key: stress[key] for key in embedded}
    assert set(embedded["summary"]["mean_total_risk"]) == set(STRESS_POLICIES)
    assert any("misspecification stress test" in note for note in ablation["limitations"])


@pytest.mark.parametrize("arguments", [
    dict(shifts=()), dict(shifts=(0.1, 0.1)), dict(shifts=(-0.05,)), dict(shifts=(1.5,)),
    dict(shifts=(float("nan"),)), dict(shifts="wide"), dict(learners_per_seed=0), dict(seeds=()),
    dict(seeds=(4, 4)), dict(max_probes=-1), dict(prior=(0.5, 0.5)), dict(bootstrap_resamples=0),
    dict(entropy_threshold_grid=()), dict(probes=[DEFAULT_PROBES[0], DEFAULT_PROBES[0]]),
])
def test_stress_test_rejects_invalid_configuration(arguments):
    with pytest.raises(ValueError):
        run_misspecification_stress_test(**{"learners_per_seed": 20, "seeds": (1,), "bootstrap_resamples": 50,
                                            **arguments})


def test_default_ablation_runs_within_the_time_budget():
    started = time.perf_counter()
    run_evsi_policy_ablation()
    assert time.perf_counter() - started < 2.0


def test_module_source_avoids_banned_claims_and_extra_dependencies():
    source = Path(active_evsi.__file__).read_text(encoding="utf-8")
    assert all(phrase.lower() not in source.lower() for phrase in BANNED)
    imports = {line.split()[1].split(".")[0] for line in source.splitlines()
               if line.startswith(("import ", "from "))}
    assert imports <= {"__future__", "math", "dataclasses", "itertools", "numpy", "scipy"}
