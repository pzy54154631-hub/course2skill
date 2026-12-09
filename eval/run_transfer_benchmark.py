"""Fit on earlier learners, score the final battery of a later, disjoint cohort."""

import json

import numpy as np

from course2skill.graph_engine import GraphEngine, read_json
from course2skill.schemas import DiagnosticBatteryOrder, TransferResponseEvent
from course2skill.transfer_models import PFA, counterbalance, observed_battery_gap
from .synthetic import HERE, LOG_PATH, SEED

MEASURES = ("N", "F", "Delta_transfer")


def metrics(labels, predictions):
    y = np.asarray(labels, dtype=float)
    p = np.asarray(predictions, dtype=float)
    safe = p.clip(1e-15, 1 - 1e-15)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(np.mean(mask) * abs(y[mask].mean() - p[mask].mean())
              for idx in range(10) if np.any(mask := bins == idx))
    return {"log_loss": float(-np.mean(y * np.log(safe) + (1 - y) * np.log1p(-safe))),
            "brier": float(np.mean((y - p) ** 2)), "ece_10_equal_width": float(ece)}


def cohort_summary(results, seed=SEED):
    values = np.array([[row[k] for k in MEASURES] for row in results])
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(len(values), size=(2000, len(values)))].mean(axis=1)
    return ({"learners": len(values), "provenance": "observed_battery_gap",
             **dict(zip(MEASURES, values.mean(axis=0))),
             "ci95": dict(zip(MEASURES, np.quantile(draws, [0.025, 0.975], axis=0).T.tolist())),
             "interval_method": "paired learner percentile bootstrap, 2000 replicates"}, draws)


def prepare(data, graph):
    if data["provenance"] != "synthetic_validation_trajectories":
        raise ValueError("This benchmark accepts its labeled synthetic validation fixture only")
    learners = data["learners"]
    if len({r["learner_id"] for r in learners}) != len(learners):
        raise ValueError("Learner groups must be disjoint")
    weights = dict.fromkeys(graph.pairs, 1 / len(graph.pairs))
    training, held_out, individual = [], [], []
    days = {"train": [], "held_out": []}
    for cohort, offset in [("train", 0), ("held_out", 10)]:
        roster = [r["learner_id"] for r in learners if r["cohort"] == cohort]
        assignments = counterbalance(roster, data["seed"] + offset)
        for row in (r for r in learners if r["cohort"] == cohort):
            lid = row["learner_id"]
            order = DiagnosticBatteryOrder.model_validate(row["assignment"])
            if order != assignments[lid]:
                raise ValueError("Order tag disagrees with prospective seeded allocation")
            sequence = 0
            previous_day = -1
            for idx, battery in enumerate(row["batteries"]):
                day = battery["day"]
                if day <= previous_day:
                    raise ValueError("Batteries must advance chronologically")
                days[cohort].append(day)
                previous_day = day
                final = idx == len(row["batteries"]) - 1
                events = []
                for pair_id, ctx, correct in battery["responses"]:
                    pair = graph.pairs[pair_id]
                    item = pair["near_item" if ctx == "N" else "far_item_uncued"]
                    event = TransferResponseEvent(
                        learner_id=lid, sequence=sequence, battery_id=str(day),
                        pair_id=pair_id, concept_id=pair["concept_id"], item_id=item["item_id"],
                        context=ctx, correct=correct)
                    events.append(event)
                    sequence += 1
                gap = observed_battery_gap(events, order, weights)
                if cohort == "train":
                    training.extend(events)
                else:
                    held_out.extend((e, final) for e in events)
                    if idx == 0:
                        individual.append({"learner_id": lid, "first_exposure_day": day, **gap})
    if any(r["cohort"] not in days or not r["batteries"] for r in learners):
        raise ValueError("Every learner needs an assigned cohort and complete batteries")
    if max(days["train"]) >= min(days["held_out"]):
        raise ValueError("Training must end before the held-out cohort begins")
    return training, held_out, individual


def benchmark():
    graph = GraphEngine()
    train, test, individual = prepare(read_json(LOG_PATH), graph)
    scores = {}
    for name, pooled in (("pooled", True), ("context_specific", False)):
        model = PFA.fit(train, pooled=pooled)
        predictions, labels = [], []
        for event, final in test:
            p = model.observe(event)
            if final:
                predictions.append(p)
                labels.append(event.correct)
        scores[name] = metrics(labels, predictions)
    observed, _ = cohort_summary(individual)
    by_order = {}
    draws = {}
    for idx, arm in enumerate(("far_first", "near_first")):
        rows = [r for r in individual if r["order"] == arm]
        by_order[arm], draws[arm] = cohort_summary(rows, seed=SEED + idx + 1)
    difference = draws["near_first"] - draws["far_first"]
    contrast = {k: by_order["near_first"][k] - by_order["far_first"][k] for k in MEASURES}
    contrast["ci95"] = dict(zip(MEASURES, np.quantile(difference, [0.025, 0.975], axis=0).T.tolist()))
    return {"data": "synthetic_validation_trajectories", "seed": SEED,
            "diagnostic_pairs": {key: pair["skill_family"] for key, pair in graph.pairs.items()},
            "design": "Fixed synthetic context differences and a planted near-first cueing effect. "
                      "Train on days 0-2. Warm up new learners on days 10-11 and score day 12 "
                      "one response ahead on repeated item families. Estimate battery scores and order effects "
                      "separately on day 10, each learner's first exposure. Equal pair weights; "
                      "unanchored difficulties fixed at zero.",
            "train_learners": len({e.learner_id for e in train}),
            "held_out_learners": len(individual), "train_responses": len(train),
            "scored_responses": len(labels), "models": scores, "battery": observed,
            "by_order": by_order, "near_first_minus_far_first": contrast, "individual_batteries": individual}


def markdown(result):
    rows = ["# Synthetic transfer benchmark", "", result["design"], "",
            f"{result['train_learners']} training learners, {result['held_out_learners']} held-out learners, "
            f"{result['scored_responses']} scored responses across {len(result['diagnostic_pairs'])} pairs.", "",
            "| Model | Log-loss | Brier | ECE (10 bins) |", "|---|---:|---:|---:|"]
    for model, m in result["models"].items():
        rows.append(f"| {model} | {m['log_loss']:.4f} | {m['brier']:.4f} | {m['ece_10_equal_width']:.4f} |")
    rows += ["", "## Observed battery scores", "",
             "Equal-weight matched scores with 95% learner-bootstrap intervals. Provenance is `observed_battery_gap`.",
             "", "| Group | Near | Far | Near minus Far |", "|---|---:|---:|---:|"]
    groups = {"All": result["battery"], **result["by_order"],
              "Near-first minus far-first": result["near_first_minus_far_first"]}
    for name, group in groups.items():
        cells = [f"{group[k]:.3f} [{group['ci95'][k][0]:.3f}, {group['ci95'][k][1]:.3f}]" for k in MEASURES]
        rows.append("| " + " | ".join([name, *cells]) + " |")
    rows += ["", "The arm contrast uses independent within-arm learner resampling. "
             "Order effects and model comparisons describe this simulator only. "
             "The JSON includes matched scores and simultaneous exact intervals for every held-out learner."]
    return "\n".join(rows) + "\n"


def main():
    result = benchmark()
    directory = HERE / "reports"
    directory.mkdir(exist_ok=True)
    (directory / "transfer_benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    report = markdown(result)
    (directory / "transfer_benchmark.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
