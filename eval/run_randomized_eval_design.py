"""Prospective two-arm design. Without completed observations, report planning only."""

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import nct, t

from course2skill.graph_engine import GraphEngine

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "sample_transfer_pilot_schema.csv"
ARMS = ("assumption_delta_drill", "classroom_concept_review")
COLUMNS = ("learner_id", "assigned_arm", "scheduled_minutes", "practice_family", "immediate_family",
           "immediate_score", "delayed_family", "retention_day", "delayed_score")


def power_plan(effect=0.5, power=0.8, alpha=0.05, attrition=0.15):
    """Two-sided equal-allocation independent t-test, standardized assumed effect."""
    if not (math.isfinite(effect) and effect > 0 and 0 < alpha < power < 1 and 0 <= attrition < 1):
        raise ValueError("Invalid design assumptions")

    def achieved(n):
        df = 2 * n - 2
        cutoff = t.isf(alpha / 2, df)
        shift = effect * math.sqrt(n / 2)
        return nct.sf(cutoff, df, shift) + nct.cdf(-cutoff, df, shift)

    low, high = 1, 2
    while achieved(high) < power:
        high *= 2
        if high > 10**8:
            raise ValueError("Required sample too large for this planning approximation")
    while high - low > 1:
        mid = (low + high) // 2
        if achieved(mid) >= power:
            high = mid
        else:
            low = mid
    return {"assumed_standardized_effect": effect, "alpha": alpha, "target_power": power,
            "achieved_planning_power": float(achieved(high)), "analyzable_per_arm": high,
            "assumed_attrition": attrition, "randomize_per_arm": math.ceil(high / (1 - attrition))}


def allocation(learner_ids, seed):
    """Call once on the locked enrollment roster before baseline/outcome collection."""
    ids = sorted(learner_ids)
    if not ids or len(set(ids)) != len(ids) or any(not s.strip() for s in ids):
        raise ValueError("A unique nonempty pseudonymous roster is required")
    rng = random.Random(seed)
    rng.shuffle(ids)
    start = rng.randrange(2)
    return {learner: ARMS[(i + start) % 2] for i, learner in enumerate(ids)}


def arm_contrast(values):
    x, y = (np.array(values[a], dtype=float) for a in ARMS)
    if min(len(x), len(y)) < 2:
        raise ValueError("Each arm needs at least two observed learners")
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    diff = x.mean() - y.mean()
    if vx + vy == 0:
        return {"drill_minus_review": float(diff), "ci95": None,
                "interval_status": "No within-arm variation to estimate Welch uncertainty"}
    df = (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))
    half = t.ppf(0.975, df) * math.sqrt(vx + vy)
    return {"drill_minus_review": float(diff), "ci95": [float(diff - half), float(diff + half)]}


def analyze(path, seed):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Expected the supplied pilot CSV header")
        rows = list(reader)
    if not rows:
        return {"status": "design_only", "observed_learners": 0}
    assignments = allocation([r["learner_id"] for r in rows], seed)
    counts = Counter(assignments.values())
    outcomes = {stage: {a: [] for a in ARMS} for stage in ("immediate", "delayed")}
    # Use the same prespecified family in both arms at each stage.
    for stage in ("practice", "immediate", "delayed"):
        families = {r[stage + "_family"] for r in rows}
        if len(families) != 1 or not next(iter(families)).strip():
            raise ValueError("Prespecify one common family per stage across both arms")
    for row in rows:
        arm = row["assigned_arm"]
        if arm != assignments[row["learner_id"]] or row["scheduled_minutes"] != "20":
            raise ValueError("Assignment or time budget differs from the locked design")
        if len({row[s + "_family"] for s in ("practice", "immediate", "delayed")}) != 3:
            raise ValueError("Both assessment families must be unseen and distinct from practice")
        for stage in outcomes:
            raw = row[stage + "_score"]
            if raw == "":
                continue
            score = int(raw)
            if not 0 <= score <= 8:
                raise ValueError("Expected sum of four independently rated 0-2 dimensions")
            if stage == "delayed" and int(row["retention_day"]) != 14:
                raise ValueError("The delayed endpoint is on day 14")
            outcomes[stage][arm].append(score)
    endpoints = {}
    for stage, values in outcomes.items():
        missing = {a: counts[a] - len(values[a]) for a in ARMS}
        result = {"missing_by_arm": missing}
        if any(missing.values()) or min(counts[a] for a in ARMS) < 2:
            result["status"] = "insufficient_complete_randomized_outcomes"
        else:
            result.update(arm_contrast(values))
        endpoints[stage] = result
    return {"status": "observed_data", "randomized_by_arm": dict(counts), "endpoints": endpoints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TEMPLATE)
    parser.add_argument("--seed", type=int, default=48021)
    parser.add_argument("--effect", type=float, default=0.5, help="Assumed standardized difference for planning")
    parser.add_argument("--roster", type=Path, help="Print prospective assignments from one pseudonym per line")
    args = parser.parse_args()
    if args.roster:
        print(json.dumps(allocation(args.roster.read_text(encoding="utf-8").splitlines(), args.seed), indent=2))
        return
    result = {"arms": ARMS, "scheduled_minutes_per_arm": 20,
              "candidate_families": list(GraphEngine().edges),
              "protocol": "Lock roster, seed and item families before assignment. Withhold feedback during "
                          "assessment. Blind rubric raters to arm. Primary endpoint is uncued transfer on an "
                          "unseen family at day 14. Immediate unseen-family transfer is secondary/exploratory. "
                          "Sum four 0-2 dimensions per case. Keep all randomized learners in the CSV, "
                          "including those lost to follow-up. Analyze by assignment with Welch intervals.",
              "power_planning_assumptions": power_plan(effect=args.effect),
              "analysis": analyze(args.data, args.seed)}
    report = json.dumps(result, indent=2)
    if args.data == TEMPLATE and result["analysis"]["status"] == "design_only":
        directory = HERE / "reports"
        directory.mkdir(exist_ok=True)
        (directory / "randomized_eval_design.json").write_text(report + "\n", encoding="utf-8", newline="\n")
        plan = result["power_planning_assumptions"]
        lines = ["# Prospective randomized transfer study", "",
                 "Design only. The pilot template contains zero observed learners.", "",
                 "Both arms receive 20 minutes of practice. Compare assumption-delta drills with classroom concept review.",
                 result["protocol"], "", "## Eligible skill families", "",
                 "Choose three distinct families before assignment, one each for practice, immediate assessment "
                 "and delayed assessment. Use the same selection in both arms.", "",
                 *(f"- `{family}`" for family in result["candidate_families"]),
                 "", "## Sample size assumptions", "",
                 f"At a standardized effect of {args.effect:g}, two-sided alpha {plan['alpha']:g} and "
                 f"{plan['target_power']:.0%} power, the design requires {plan['analyzable_per_arm']} analyzable "
                 f"learners per arm. Allowing {plan['assumed_attrition']:.0%} attrition gives a recruitment "
                 f"target of {plan['randomize_per_arm']} per arm."]
        (directory / "randomized_eval_design.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
