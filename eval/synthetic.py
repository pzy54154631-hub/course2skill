"""Regenerate the fixed software-validation fixture: python -m eval.synthetic."""

import json
import math
from pathlib import Path
from random import Random

from course2skill.graph_engine import GraphEngine
from course2skill.transfer_models import battery_schedule, counterbalance

HERE = Path(__file__).resolve().parent
LOG_PATH = HERE / "datasets/synthetic_transfer_logs.json"
SEED = 42031


def generate():
    graph = GraphEngine()
    rng = Random(SEED)
    pair_ids = list(graph.pairs)
    # Center pair effects so changing the catalog size does not shift the context baselines.
    midpoint = (len(pair_ids) - 1) / 2
    pair_offsets = {pair_id: 0.25 * (i - midpoint) for i, pair_id in enumerate(pair_ids)}
    learners = []
    for cohort, count, first_day in (("train", 80, 0), ("held_out", 40, 10)):
        roster = [f"synthetic_{cohort}_{i:03}" for i in range(count)]
        assignments = counterbalance(roster, SEED + first_day)
        for learner in roster:
            order = assignments[learner]
            ability = rng.gauss(0, 0.55)
            history = {}
            batteries = []
            for day in range(first_day, first_day + 3):
                responses = []
                for pair_id, context in battery_schedule(pair_ids, order):
                    s, f = history.get((pair_id, context), (0, 0))
                    near = context == "N"
                    logit = (0.8 if near else -0.85) + ability + pair_offsets[pair_id]
                    logit += 0.4 * s - 0.15 * f
                    if not near and order.order == "near_first":
                        logit += 0.3  # Planted cueing effect for the sensitivity check.
                    success = rng.random() < 1 / (1 + math.exp(-logit))
                    responses.append([pair_id, context, success])
                    history[pair_id, context] = s + success, f + (not success)
                batteries.append({"day": day, "responses": responses})
            learners.append({"learner_id": learner, "cohort": cohort,
                             "assignment": order.model_dump(), "batteries": batteries})
    return {"provenance": "synthetic_validation_trajectories", "seed": SEED,
            "description": "Simulated responses only. No real students, pilot observations, or training interventions.",
            "response_columns": ["pair_id", "context", "correct"], "learners": learners}


if __name__ == "__main__":
    data = generate()
    # One trajectory per line keeps the committed fixture diffable.
    learners = data.pop("learners")
    header = json.dumps(data, indent=2)[:-2]
    lines = [json.dumps(row, separators=(",", ":")) for row in learners]
    LOG_PATH.write_text(header + ',\n  "learners": [\n' + ",\n".join(lines) + "\n  ]\n}\n",
                        encoding="utf-8", newline="\n")
