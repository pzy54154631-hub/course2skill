import csv
import io
import math
from pathlib import Path

import pytest

from course2skill.graph_engine import DATA_ROOT, GraphEngine, read_json
from course2skill.schemas import DiagnosticBatteryOrder, TransferResponseEvent
from course2skill.transfer_models import (
    BKT, BKTParameters, PFA, PFAParameters, counterbalance, observed_battery_gap,
)
from eval.run_randomized_eval_design import COLUMNS, TEMPLATE, allocation, analyze, power_plan
from eval.run_transfer_benchmark import benchmark, metrics, prepare
from eval.synthetic import LOG_PATH, generate


def event(i, ctx="F", correct=True, pair="a", learner="demo"):
    return TransferResponseEvent(learner_id=learner, battery_id="b", sequence=i,
                                 pair_id=pair, concept_id=pair, item_id=ctx + pair,
                                 context=ctx, correct=correct)


def test_exact_pfa_equation_and_current_response_never_used():
    model = PFA({("a", "F"): PFAParameters(0.7, 0.9, -0.2)}, {"Fa": 0.3})
    for i, outcome, logit in [(0, True, 0.4), (1, False, 1.3), (2, True, 1.1)]:
        upcoming = event(i, correct=outcome)
        assert model.predict(upcoming) == model.predict(event(i, correct=not outcome))
        assert model.observe(upcoming) == pytest.approx(1 / (1 + math.exp(-logit)))
    with pytest.raises(ValueError):
        model.observe(event(1))


@pytest.mark.parametrize("constructor", [PFA, BKT])
@pytest.mark.parametrize("history_context", ["N", "F"])
def test_no_state_crosses_context_learner_or_concept(constructor, history_context):
    trained, cold = constructor(), constructor()
    for i in range(8):
        trained.observe(event(i, history_context))
    other = "F" if history_context == "N" else "N"
    for test in [event(8, other), event(9, history_context, pair="b"),
                 event(1, history_context, learner="other")]:
        assert trained.observe(test) == cold.observe(test)
    assert trained.observe(event(10, history_context)) > cold.observe(event(10, history_context))


def test_bkt_uses_its_own_prior_and_bayesian_update():
    p = BKTParameters(prior=0.1, learn=0.2, guess=0.25, slip=0.1)
    bkt = BKT({("a", "F"): p})
    prediction = bkt.observe(event(0))
    assert prediction == pytest.approx(0.1 * 0.9 + 0.9 * 0.25)
    posterior = 0.09 / prediction
    assert bkt.mastery[("demo", "a", "F")] == pytest.approx(posterior + (1 - posterior) * 0.2)
    with pytest.raises(ValueError):
        bkt.observe(event(0))


@pytest.mark.parametrize("parameters", [
    dict(guess=0.8, slip=0.7),            # Reversed: a correct answer would lower mastery.
    dict(guess=0.5, slip=0.5), dict(guess=0.3, slip=0.7), dict(guess=0.9, slip=0.1),
    dict(guess=0.0), dict(guess=1.0), dict(slip=0.0), dict(slip=1.0),
    dict(prior=0.0), dict(prior=1.0), dict(prior=float("nan")),
    dict(learn=-0.1), dict(learn=1.1), dict(learn=float("nan")), dict(guess=float("nan"))])
def test_bkt_rejects_reversed_or_degenerate_parameters(parameters):
    with pytest.raises(ValueError):
        BKTParameters(**parameters)


def test_bkt_accepts_valid_bounds_and_a_correct_answer_raises_mastery():
    for learn in (0.0, 1.0):
        assert BKTParameters(learn=learn).learn == learn
    edge = BKTParameters(prior=0.5, learn=0.0, guess=0.49, slip=0.5)
    for correct, direction in ((True, 1), (False, -1)):
        bkt = BKT({("a", "F"): edge})
        bkt.observe(event(0, correct=correct))
        assert (bkt.mastery[("demo", "a", "F")] - edge.prior) * direction > 0


def test_bkt_posterior_survives_certain_mastery_and_a_vanishing_slip():
    # learn=1 puts mastery at exactly one after the first response, and 1 - slip rounds to
    # one. An incorrect response then still has likelihood slip, so the update must not
    # divide by 1 - P(correct), which is zero in float64.
    p = BKTParameters(prior=0.25, learn=1.0, guess=0.2, slip=1e-18)
    bkt = BKT({("a", "F"): p})
    first = bkt.observe(event(0, correct=True))
    assert first == pytest.approx(0.25 + 0.75 * 0.2)
    assert bkt.mastery[("demo", "a", "F")] == 1.0
    second = bkt.observe(event(1, correct=False))
    assert second == 1.0
    mastery = bkt.mastery[("demo", "a", "F")]
    assert math.isfinite(mastery) and 0.0 < mastery <= 1.0

    # Without relearning, the posterior itself is exact: slip is the only way to miss.
    held = BKT({("a", "F"): BKTParameters(prior=0.25, learn=0.0, guess=0.2, slip=1e-18)})
    held.mastery[("demo", "a", "F")] = 1.0
    held.observe(event(0, correct=False))
    assert held.mastery[("demo", "a", "F")] == 1.0


@pytest.mark.parametrize("parameters", [
    dict(prior=0.25, learn=1.0, guess=0.2, slip=1e-18),
    dict(prior=1e-12, learn=0.0, guess=1e-300, slip=1e-300),
    dict(prior=1 - 1e-12, learn=0.0, guess=0.5 - 1e-9, slip=0.5 - 1e-9),
    dict(prior=0.5, learn=0.5, guess=1 - 1e-9, slip=1e-18)])
def test_bkt_updates_stay_finite_for_every_response_sequence(parameters):
    p = BKTParameters(**parameters)
    for pattern in range(2 ** 6):
        bkt = BKT({("a", "F"): p})
        for i in range(6):
            correct = bool(pattern >> i & 1)
            before = bkt.mastery.get(("demo", "a", "F"), p.prior)
            prediction = bkt.observe(event(i, correct=correct))
            after = bkt.mastery[("demo", "a", "F")]
            assert math.isfinite(prediction) and 0.0 <= prediction <= 1.0
            assert math.isfinite(after) and 0.0 <= after <= 1.0
            if p.learn == 0.0:   # A correct response never lowers mastery, nor a miss raise it.
                assert after >= before if correct else after <= before


@pytest.mark.parametrize("parameters", [
    dict(slip=float("inf")), dict(guess=float("-inf")), dict(prior=float("inf")),
    dict(learn=float("inf")), dict(slip="0.1"), dict(guess=None), dict(learn=True),
    dict(guess=1e-18, slip=1.0), dict(guess=1 - 1e-17, slip=1e-18)])
def test_bkt_rejects_non_finite_non_numeric_or_saturated_parameters(parameters):
    with pytest.raises(ValueError):
        BKTParameters(**parameters)


def test_context_specific_training_is_independent_of_near_labels():
    def train(near_correct):
        logs = [event(i, "N" if i % 2 else "F", near_correct if i % 2 else i % 3 == 0)
                for i in range(24)]
        return PFA.fit(logs)
    left, right = train(True), train(False)
    assert left.parameters["a", "F"] == right.parameters["a", "F"]
    assert left.parameters["a", "N"] != right.parameters["a", "N"]
    assert not left.last_sequence and not left.counts


def test_weighted_battery_and_intervals():
    events = [event(0, correct=False), event(1, pair="b"), event(2, "N"), event(3, "N", False, "b")]
    scores = observed_battery_gap(events, DiagnosticBatteryOrder(), {"a": 0.75, "b": 0.25})
    assert scores["provenance"] == "observed_battery_gap"
    assert (scores["N"], scores["F"], scores["Delta_transfer"]) == (0.75, 0.25, 0.5)
    for k in ("N", "F", "Delta_transfer"):
        lo, hi = scores["ci95"][k]
        assert lo < scores[k] < hi


def test_counterbalance_and_order_enforcement():
    roster = [f"L{i}" for i in range(20)]
    arms = counterbalance(roster, 121)
    assert arms == counterbalance(reversed(roster), 121)
    assert sum(a.order == "far_first" for a in arms.values()) == 10
    with pytest.raises(ValueError):
        DiagnosticBatteryOrder(order="near_first")
    events = [event(0, "N"), event(1, "F")]
    with pytest.raises(ValueError, match="order"):
        observed_battery_gap(events, DiagnosticBatteryOrder(), {"a": 1})
    near = next(a for a in arms.values() if a.order == "near_first")
    with pytest.raises(ValueError, match="different learner"):
        observed_battery_gap(events, near, {"a": 1})
    with pytest.raises(ValueError, match="allocation"):
        DiagnosticBatteryOrder(design="randomized_counterbalanced", order="near_first")
    events = [event(0, "N", learner=near.assignment.learner_id),
              event(1, "F", learner=near.assignment.learner_id)]
    assert observed_battery_gap(events, near, {"a": 1})["order"] == "near_first"


@pytest.mark.parametrize(("events", "weights"), [
    ([event(0)], {"a": 1}), ([event(1), event(0, "N")], {"a": 1}),
    ([event(0), event(0, "N")], {"a": 1}), ([event(0), event(1, "N", learner="other")], {"a": 1}),
    ([event(0), event(1, "N", pair="b")], {"a": 1}), ([event(0), event(1, "N")], {"a": 0.8}),
])
def test_incomplete_or_invalid_battery_rejected(events, weights):
    with pytest.raises(ValueError):
        observed_battery_gap(events, DiagnosticBatteryOrder(), weights)


def test_split_and_allocation_verified_against_committed_fixture():
    data = read_json(LOG_PATH)
    assert generate() == data
    graph = GraphEngine()
    train, test, _ = prepare(data, graph)
    assert {e.learner_id for e in train}.isdisjoint({e.learner_id for e, _ in test})
    assert max(int(e.battery_id) for e in train) < min(int(e.battery_id) for e, _ in test)
    assert all(int(e.battery_id) == 12 for e, scored in test if scored)
    assignment = data["learners"][0]["assignment"]
    assignment["order"] = "near_first" if assignment["order"] == "far_first" else "far_first"
    with pytest.raises(ValueError, match="allocation"):
        prepare(data, graph)


@pytest.mark.parametrize("filename", ["README.md", "README.zh-CN.md", "PROJECT_SPEC.md"])
def test_published_benchmark_tables_match_report(filename):
    report = read_json(DATA_ROOT / "eval/reports/transfer_benchmark.json")
    doc = (DATA_ROOT / filename).read_text(encoding="utf-8").replace("**", "")
    assert str(report["scored_responses"]) in doc
    for model in report["models"].values():
        row = " | ".join(f"{model[key]:.4f}" for key in ("log_loss", "brier", "ece_10_equal_width"))
        assert row in doc
    for group in [report["battery"], *report["by_order"].values()]:
        cells = []
        for key in ("N", "F", "Delta_transfer"):
            low, high = group["ci95"][key]
            cells.append(f"{group[key]:.3f} [{low:.3f}, {high:.3f}]")
        assert " | ".join(cells) in doc


def test_benchmark_is_repeatable_and_reports_order_contrast():
    first = benchmark()
    assert first == benchmark()
    assert first["scored_responses"] == 480
    assert len(first["diagnostic_pairs"]) == 6
    for metric in ("log_loss", "brier"):
        assert first["models"]["context_specific"][metric] < first["models"]["pooled"][metric]
    assert first["by_order"]["near_first"]["learners"] == 20
    assert len(first["individual_batteries"]) == first["held_out_learners"]
    for row in first["individual_batteries"]:
        assert row["first_exposure_day"] == 10
        assert row["provenance"] == "observed_battery_gap" and len(row["ci95"]) == 3
    m = metrics([1, 0], [0.75, 0.25])
    assert m["log_loss"] == pytest.approx(-math.log(0.75))
    assert m["brier"] == 0.0625 and m["ece_10_equal_width"] == 0.25


def test_empty_trial_and_prospective_power():
    assert analyze(TEMPLATE, 123) == {"status": "design_only", "observed_learners": 0}
    plan = power_plan()
    assert plan["analyzable_per_arm"] == 64 and plan["randomize_per_arm"] == 76
    assert power_plan(effect=0.4)["analyzable_per_arm"] > 64


def test_trial_rejects_seen_items_and_preserves_attrition(monkeypatch):
    # Ephemeral arithmetic checks only, never written as study observations.
    arms = allocation(["u1", "u2", "u3", "u4"], 5)
    rows = [[learner, arm, 20, "x", "y", i, "z", 14, i + 1]
            for i, (learner, arm) in enumerate(arms.items())]

    def stream(*args, **kwargs):
        buffer = io.StringIO()
        csv.writer(buffer).writerows([COLUMNS, *rows])
        buffer.seek(0)
        return buffer

    monkeypatch.setattr(Path, "open", stream)
    result = analyze(TEMPLATE, 5)
    assert "ci95" in result["endpoints"]["delayed"]
    rows[0][-1] = ""
    result = analyze(TEMPLATE, 5)
    assert sum(result["endpoints"]["delayed"]["missing_by_arm"].values()) == 1
    assert "drill_minus_review" not in result["endpoints"]["delayed"]
    rows[0][6] = "x"
    with pytest.raises(ValueError, match="family"):
        analyze(TEMPLATE, 5)
