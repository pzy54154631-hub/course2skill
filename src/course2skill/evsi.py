"""One-step pre-feedback probe selection with explicit decision losses."""

from dataclasses import dataclass
from enum import Enum
from math import isclose, isfinite

from .evidence import DecisionTrace
from .schemas import SkillFamilyEdge


class Probe(str, Enum):
    NEAR = "classroom_concept_probe"
    FAR = "assumption_delta_probe"


class Action(str, Enum):
    REVIEW = "targeted_concept_review"
    DRILL = "targeted_assumption_delta_drill"
    RESOURCE = "external_prerequisite_resource"


STATES = ("concept_gap", "transfer_gap", "external_gap")

# Resource titles describe prerequisite content. Their impact has not been measured.
RESOURCES = {
    "SQL aggregation / event logging basics": "PostgreSQL Tutorial, Aggregate Functions",
    "Experiment randomization unit verification": "Trustworthy Online Controlled Experiments, "
                                                  "Randomization Unit",
    "scikit-learn Pipeline / cross-validation workflow": "scikit-learn User Guide, Common pitfalls "
                                                        "and recommended practices",
    "PyTorch / NumPy numerical debugging basics": "PyTorch documentation, Autograd anomaly detection",
}


@dataclass(frozen=True)
class ProbeDesign:
    probe: Probe
    pass_given_state: tuple[float, float, float]
    cost: float

    def __post_init__(self):
        if not isinstance(self.probe, Probe):
            raise ValueError("Only pre-feedback N/F observations are probes")
        if len(self.pass_given_state) != len(STATES) or any(
            not 0 <= p <= 1 for p in self.pass_given_state
        ):
            raise ValueError("Specify one pass probability for each latent gap")
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError("Probe costs must be finite and nonnegative")


def select_probe(belief, losses, probes, *, edge: SkillFamilyEdge | None = None):
    """Use caller-specified decision losses in STATES order and costs in the same units.

    Costs describe choosing an inappropriate action. No learning gain or resource
    efficacy is inferred. The observation model describes an unaided first response.
    """
    belief = tuple(belief)
    if len(belief) != len(STATES) or any(not 0 <= p <= 1 for p in belief) or not isclose(sum(belief), 1):
        raise ValueError("Expected a normalized prior over the three gap states")
    if any(not isinstance(action, Action) for action in losses):
        raise ValueError("Only terminal actions can have a decision loss")
    if not {Action.REVIEW, Action.DRILL} <= losses.keys():
        raise ValueError("Both curriculum actions require a decision loss")
    eligible = dict(losses)
    if edge is None or not edge.industry_skill.external_prerequisites:
        eligible.pop(Action.RESOURCE, None)
    for costs in eligible.values():
        if len(costs) != len(STATES) or any(not isfinite(c) or c < 0 for c in costs):
            raise ValueError("Each terminal action needs three finite nonnegative losses")

    def best_action(masses):
        risks = {action: sum(p * c for p, c in zip(masses, costs))
                 for action, costs in eligible.items()}
        action = min(risks, key=risks.get)
        return action, risks[action]

    action, risk = best_action(belief)
    estimates = {}
    for design in probes:
        if not isinstance(design, ProbeDesign) or design.probe in estimates:
            raise ValueError("Expected distinct probe designs")
        posterior_risk = 0.0
        branches = {}
        for passed in (True, False):
            joint = [p * (q if passed else 1 - q) for p, q in zip(belief, design.pass_given_state)]
            mass = sum(joint)
            if mass:
                posterior_action, weighted_risk = best_action(joint)
                posterior_risk += weighted_risk
                branches["pass" if passed else "fail"] = {
                    "probability": mass, "terminal_action": posterior_action.value}
        gross = risk - posterior_risk
        if gross < -1e-10 * max(1.0, risk):
            raise ArithmeticError("Expected nonnegative value before probe cost")
        gross = max(0.0, gross)
        estimates[design.probe] = {"gross_evsi": gross, "cost": design.cost,
                                   "net_evsi": gross - design.cost, "outcomes": branches}

    chosen = max(estimates, key=lambda p: estimates[p]["net_evsi"], default=None)
    acquire = chosen is not None and estimates[chosen]["net_evsi"] > 1e-12
    decision = chosen.value if acquire else action.value
    prerequisites = edge.industry_skill.external_prerequisites if Action.RESOURCE in eligible else []
    resources = []
    if not acquire and action == Action.RESOURCE:
        resources = [{"prerequisite": name, "resource": RESOURCES.get(name, f"Campus tutoring in {name}")}
                     for name in prerequisites]
    trace = DecisionTrace(decision=decision, rationale=(
        "The expected reduction in terminal decision loss exceeds the cost of this probe."
        if acquire else "Act now at minimum expected loss under the supplied prior and costs."),
        evidence=edge.evidence if edge else [])
    return {"decision_type": "probe" if acquire else "terminal_action",
            "decision": decision, "trace": trace.model_dump(), "resources": resources,
            "current_terminal_action": action.value, "prior_risk": risk,
            "probes": {probe.value: result for probe, result in estimates.items()},
            "external_prerequisites": prerequisites}
