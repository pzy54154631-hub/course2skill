"""Loss-aware sequential Bayesian EVSI for active diagnosis, plus a synthetic policy ablation.

A learner sits in one of three latent gap states. Each diagnostic probe is a
pass/fail observation with a known response model and a cost. After probing,
one terminal action is assigned, and a wrong assignment incurs a decision loss
L(action, state). The solver chooses the next probe by expected reduction in
that loss net of probe cost, using an exact finite-horizon Bellman recursion:

    V_0(b)    = min_a  E_b[L(a, s)]
    V_d(b, P) = min( V_0(b),  min_{p in P}  c_p + E_o[ V_{d-1}(b | o, P - {p}) ] )

so V_d <= V_{d-1} <= V_0 for every belief, probe set and nonnegative loss matrix.

Pass probabilities, probe costs and losses are design assumptions that callers
can replace. They are not estimates from learners, and no terminal action is
credited with a learning effect. The ablation runs on simulated learners only.

Two checks address the usual objections to such an ablation. `entropy_greedy_tuned` gives
the Shannon baseline the stopping threshold that exact enumeration finds best for the loss
matrix and probes at hand, an advantage no deployed policy would have. The misspecification
stress test draws learners from a perturbed response model and a shifted prior while every
policy keeps planning with the nominal ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy import stats

__all__ = [
    "DEFAULT_ACTIONS", "DEFAULT_LOSS_MATRIX", "DEFAULT_PRIOR", "DEFAULT_PROBES", "DEFAULT_STATES",
    "ENTROPY_STOP_BITS", "ENTROPY_THRESHOLD_GRID", "LEGACY_STATE_MAP", "POLICIES", "STRESS_POLICIES",
    "SequentialProbe", "asymmetric_loss_matrix", "bayes_update", "entropy_greedy_decision",
    "expected_terminal_risk", "normalize_state_name", "probe_evsi_1step", "probe_shannon_eig",
    "run_evsi_policy_ablation", "run_evsi_step", "run_misspecification_stress_test", "shannon_entropy",
    "solve_evsi_lookahead",
]

DEFAULT_STATES = ("concept_gap", "assumption_transfer_gap", "external_tooling_gap")
DEFAULT_ACTIONS = ("targeted_concept_review", "targeted_assumption_delta_drill",
                   "external_prerequisite_resource")
# This module's state names mapped to the names `evsi.py` uses for the same three states.
LEGACY_STATE_MAP = {"concept_gap": "concept_gap", "assumption_transfer_gap": "transfer_gap",
                    "external_tooling_gap": "external_gap"}

# Loss of each action in DEFAULT_STATES order. A wrong assignment costs 1.4 when the learner
# has a concept gap, 1.6 for an assumption-transfer gap and 1.1 for a tooling gap.
DEFAULT_LOSS_MATRIX = {
    "targeted_concept_review": (0.0, 1.6, 1.1),
    "targeted_assumption_delta_drill": (1.4, 0.0, 1.1),
    "external_prerequisite_resource": (1.4, 1.6, 0.0),
}
DEFAULT_PRIOR = (0.30, 0.45, 0.25)
ENTROPY_STOP_BITS = 0.65
# Candidate stopping thresholds for the tuned entropy baseline, in bits.
ENTROPY_THRESHOLD_GRID = (0.50, 0.65, 0.80, 0.95, 1.10, 1.20, 1.30, 1.40)

POLICIES = ("always_drill_heuristic", "near_first_fixed", "random_probe", "entropy_greedy",
            "entropy_greedy_tuned", "evsi_1step_myopic", "evsi_2step_lookahead")
STRESS_POLICIES = ("near_first_fixed", "entropy_greedy_tuned", "evsi_1step_myopic", "evsi_2step_lookahead")
_OURS = "evsi_2step_lookahead"
_ENTROPY_BASELINES = ("entropy_greedy", "entropy_greedy_tuned")
_PASS_CLAMP = (0.03, 0.97)
_HEURISTIC_ACTION = "targeted_assumption_delta_drill"
_NEAR_FIRST_SEQUENCE = ("L0_near_probe", "L1_single_mutation_probe")
_EVSI_DEPTH = {"evsi_1step_myopic": 1, "evsi_2step_lookahead": 2}
_OUTCOMES = ("pass", "fail")
_LANGUAGES = ("en-US", "zh-CN")
_SWEEP_STREAM = 7919
_STRESS_STREAM = 15485863
_BOOTSTRAP_STREAM = 104729

_STATE_LABELS = {
    "concept_gap": ("core concept gap", "核心概念缺口"),
    "assumption_transfer_gap": ("assumption-transfer gap", "假设迁移缺口"),
    "external_tooling_gap": ("external tooling gap", "外部工具缺口"),
}
_ACTION_LABELS = {
    "targeted_concept_review": ("targeted concept review", "针对性概念复习"),
    "targeted_assumption_delta_drill": ("targeted assumption-delta drill", "针对性假设差异训练"),
    "external_prerequisite_resource": ("external prerequisite resource", "外部前置技能资源"),
}


@dataclass(frozen=True)
class SequentialProbe:
    """A pass/fail diagnostic observation. It gathers information and is never a terminal action."""

    id: str
    label_en: str
    label_zh: str
    pass_given_state: tuple[float, ...]
    cost: float

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("A probe needs a non-empty string id")
        try:
            passes = tuple(float(p) for p in self.pass_given_state)
            cost = float(self.cost)
        except (TypeError, ValueError) as error:
            raise ValueError("Probe pass probabilities and cost must be numbers") from error
        if not passes or any(not 0.0 <= p <= 1.0 for p in passes):
            raise ValueError("Specify one pass probability in [0, 1] for each latent state")
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("Probe costs must be finite and nonnegative")
        object.__setattr__(self, "pass_given_state", passes)
        object.__setattr__(self, "cost", cost)


DEFAULT_PROBES = (
    SequentialProbe("L0_near_probe", "Clean textbook concept check", "标准教材概念检查",
                    (0.20, 0.85, 0.82), 0.08),
    SequentialProbe("L1_single_mutation_probe", "Single production-assumption violation check",
                    "单一生产假设违背检查", (0.12, 0.22, 0.72), 0.12),
    SequentialProbe("L2_compound_mutation_probe", "Compound production stress test",
                    "复合生产假设压力测试", (0.08, 0.15, 0.65), 0.16),
    SequentialProbe("L3_null_control_probe", "Null-trap calibration check", "空对照陷阱校准检查",
                    (0.35, 0.30, 0.78), 0.09),
    SequentialProbe("external_tooling_probe", "Practical SQL / pipeline tooling prerequisite probe",
                    "SQL / 数据管道工具前置技能检查", (0.65, 0.75, 0.18), 0.10),
)


# --------------------------------------------------------------------------- validation

def _as_belief(belief, size=None):
    try:
        values = tuple(float(p) for p in belief)
    except (TypeError, ValueError) as error:
        raise ValueError("A belief is a sequence of probabilities") from error
    if not values or (size is not None and len(values) != size):
        raise ValueError("The belief needs one probability for each latent state")
    if any(not math.isfinite(p) or p < 0 for p in values):
        raise ValueError("Belief probabilities must be finite and nonnegative")
    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Belief probabilities must sum to 1")
    return tuple(p / total for p in values)


def _as_losses(loss_matrix, size):
    """Return ((action, losses), ...) in caller order after checking shape and sign."""
    if loss_matrix is None:
        loss_matrix = DEFAULT_LOSS_MATRIX
    if not hasattr(loss_matrix, "items") or not loss_matrix:
        raise ValueError("The loss matrix maps each terminal action to one loss per state")
    rows = []
    for action, losses in loss_matrix.items():
        try:
            row = tuple(float(value) for value in losses)
        except (TypeError, ValueError) as error:
            raise ValueError("Decision losses must be numbers") from error
        if not isinstance(action, str) or len(row) != size or any(
                not math.isfinite(value) or value < 0 for value in row):
            raise ValueError("Each terminal action needs one finite nonnegative loss per state")
        rows.append((action, row))
    return tuple(rows)


def _as_probes(probes, size):
    if probes is None:
        probes = DEFAULT_PROBES
    designs = tuple(SequentialProbe(**probe) if isinstance(probe, dict) else probe for probe in probes)
    if any(not isinstance(probe, SequentialProbe) for probe in designs):
        raise ValueError("Expected SequentialProbe designs")
    if len({probe.id for probe in designs}) != len(designs):
        raise ValueError("Probe ids must be distinct; a probe is asked at most once per episode")
    if any(len(probe.pass_given_state) != size for probe in designs):
        raise ValueError("Each probe needs one pass probability per latent state")
    return designs


def _as_grid(values, name, upper=math.inf):
    """Return a nonempty tuple of distinct finite floats in [0, upper]."""
    try:
        grid = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a sequence of numbers") from error
    if not grid or len(set(grid)) != len(grid) or any(
            not math.isfinite(value) or not 0.0 <= value <= upper for value in grid):
        raise ValueError(f"{name} needs distinct finite values of at least 0"
                         + ("" if upper == math.inf else f" and at most {upper}"))
    return grid


def _as_count(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


# --------------------------------------------------------------------------- core math

def _posterior(belief, pass_given_state, passed):
    """Return (posterior, outcome probability). A zero-probability outcome leaves the belief as is."""
    joint = [b * (q if passed else 1.0 - q) for b, q in zip(belief, pass_given_state)]
    mass = math.fsum(joint)
    if mass <= 0.0:
        return belief, 0.0
    return tuple(j / mass for j in joint), mass


def _entropy(belief):
    return max(0.0, -math.fsum(p * math.log2(p) for p in belief if p > 0.0))


def _terminal(belief, losses):
    best_action, best_risk = None, math.inf
    for action, row in losses:
        risk = math.fsum(b * loss for b, loss in zip(belief, row))
        if risk < best_risk:
            best_action, best_risk = action, risk
    return best_action, best_risk


def _eig(belief, probe):
    after = 0.0
    for passed in (True, False):
        posterior, mass = _posterior(belief, probe.pass_given_state, passed)
        if mass > 0.0:
            after += mass * _entropy(posterior)
    return max(0.0, _entropy(belief) - after)


def _continuation(belief, losses, probes, index, depth):
    """Expected total risk of asking probes[index] now, then acting optimally with depth - 1 more."""
    probe = probes[index]
    rest = probes[:index] + probes[index + 1:]
    total = probe.cost
    for passed in (True, False):
        posterior, mass = _posterior(belief, probe.pass_given_state, passed)
        if mass > 0.0:
            total += mass * _value(posterior, losses, rest, depth - 1)
    return total


def _value(belief, losses, probes, depth):
    best = _terminal(belief, losses)[1]
    if depth > 0:
        for index in range(len(probes)):
            best = min(best, _continuation(belief, losses, probes, index, depth))
    return best


def _one_step(belief, losses, probe):
    risk_now = _terminal(belief, losses)[1]
    posterior_pass, p_pass = _posterior(belief, probe.pass_given_state, True)
    posterior_fail, p_fail = _posterior(belief, probe.pass_given_state, False)
    after = 0.0
    if p_pass > 0.0:
        after += p_pass * _terminal(posterior_pass, losses)[1]
    if p_fail > 0.0:
        after += p_fail * _terminal(posterior_fail, losses)[1]
    gross = max(0.0, risk_now - after)
    return {"gross_evsi": gross, "cost": probe.cost, "net_evsi": gross - probe.cost, "p_pass": p_pass,
            "posterior_pass": posterior_pass, "posterior_fail": posterior_fail,
            "shannon_eig": _eig(belief, probe)}


def _solve(belief, losses, probes, depth, min_net_gain):
    action, risk_now = _terminal(belief, losses)
    ranked = []
    if depth > 0:
        for index, probe in enumerate(probes):
            one = _one_step(belief, losses, probe)
            continuation = _continuation(belief, losses, probes, index, depth)
            ranked.append((continuation, {
                "probe_id": probe.id, "gross_evsi": one["gross_evsi"], "net_evsi": one["net_evsi"],
                "lookahead_net_value": risk_now - continuation, "shannon_eig": one["shannon_eig"],
                "cost": probe.cost, "p_pass": one["p_pass"]}))
        ranked.sort(key=lambda entry: entry[0])
    net_value = risk_now - ranked[0][0] if ranked else 0.0
    probing = bool(ranked) and net_value > min_net_gain
    return {"decision_type": "probe" if probing else "terminal_action",
            "decision": ranked[0][1]["probe_id"] if probing else action,
            "expected_total_risk": ranked[0][0] if probing else risk_now,
            "terminal_risk_now": risk_now, "best_terminal_action": action,
            "net_value_of_probing": net_value, "depth": depth,
            "probe_rankings": [row for _, row in ranked]}


def _entropy_greedy(belief, losses, probes, threshold):
    action, risk_now = _terminal(belief, losses)
    bits = _entropy(belief)
    rankings = [{"probe_id": probe.id, "shannon_eig": _eig(belief, probe), "cost": probe.cost,
                 "p_pass": _posterior(belief, probe.pass_given_state, True)[1]} for probe in probes]
    rankings.sort(key=lambda row: -row["shannon_eig"])
    probing = bool(rankings) and bits > threshold
    return {"decision_type": "probe" if probing else "terminal_action",
            "decision": rankings[0]["probe_id"] if probing else action,
            "entropy_bits": bits, "entropy_threshold_bits": threshold,
            "terminal_risk_now": risk_now, "best_terminal_action": action, "probe_rankings": rankings}


# --------------------------------------------------------------------------- public primitives

def normalize_state_name(name: str) -> str:
    """Return the `evsi.py` name of a latent state given under either module's name.

    `assumption_transfer_gap` becomes `transfer_gap` and `external_tooling_gap` becomes
    `external_gap`. A name `evsi.py` already uses is returned unchanged, so the function is
    idempotent. Any other name raises ValueError.
    """
    if isinstance(name, str):
        if name in LEGACY_STATE_MAP:
            return LEGACY_STATE_MAP[name]
        if name in LEGACY_STATE_MAP.values():
            return name
    raise ValueError(f"Unknown latent state {name!r}; expected one of {DEFAULT_STATES} "
                     f"or {tuple(LEGACY_STATE_MAP.values())}")


def bayes_update(belief: tuple[float, ...], pass_given_state: tuple[float, ...],
                 passed: bool) -> tuple[float, ...]:
    """Exact Bayes rule for one pass/fail observation.

    An outcome the belief assigns zero probability carries no usable likelihood, so the
    belief is returned unchanged instead of dividing by zero.
    """
    prior = _as_belief(belief)
    probe = SequentialProbe("observation", "", "", tuple(pass_given_state), 0.0)
    if len(probe.pass_given_state) != len(prior):
        raise ValueError("Each latent state needs one pass probability")
    return _posterior(prior, probe.pass_given_state, bool(passed))[0]


def shannon_entropy(belief: tuple[float, ...]) -> float:
    """Entropy in bits, with 0 * log2(0) taken as 0."""
    return _entropy(_as_belief(belief))


def expected_terminal_risk(belief, loss_matrix) -> tuple[str, float]:
    """Return (best_action, min_expected_risk). Ties go to the first action in the matrix."""
    prior = _as_belief(belief)
    return _terminal(prior, _as_losses(loss_matrix, len(prior)))


def probe_shannon_eig(belief, probe) -> float:
    """Expected information gain H(b) - E_o[H(b | o)] in bits."""
    prior = _as_belief(belief)
    return _eig(prior, _as_probes([probe], len(prior))[0])


def probe_evsi_1step(belief, loss_matrix, probe) -> dict:
    """One-step value of a probe: expected drop in terminal risk, before and after its cost."""
    prior = _as_belief(belief)
    return _one_step(prior, _as_losses(loss_matrix, len(prior)), _as_probes([probe], len(prior))[0])


def solve_evsi_lookahead(belief, loss_matrix, available_probes, *, depth: int = 2,
                         min_net_gain: float = 1e-9) -> dict:
    """Exact finite-horizon Bellman solution with at most `depth` further probes.

    depth=1 is myopic EVSI. A probe is asked at most once per episode. The solver recommends
    a probe only when its lookahead value net of cost exceeds `min_net_gain`; otherwise it
    recommends the terminal action with the lowest expected loss. `probe_rankings` is sorted
    by `lookahead_net_value`, best first. The recursion visits every probe ordering, so cost
    grows as n! / (n - depth)! * 2**depth.
    """
    prior = _as_belief(belief)
    losses = _as_losses(loss_matrix, len(prior))
    probes = _as_probes(available_probes, len(prior))
    depth = _as_count(depth, "depth")
    if not isinstance(min_net_gain, (int, float)) or not math.isfinite(min_net_gain) or min_net_gain < 0:
        raise ValueError("min_net_gain must be finite and nonnegative")
    return _solve(prior, losses, probes, depth, float(min_net_gain))


def entropy_greedy_decision(belief, loss_matrix, available_probes, *,
                            entropy_threshold_bits: float = ENTROPY_STOP_BITS) -> dict:
    """Shannon baseline: ask the max-information-gain probe while entropy exceeds the threshold.

    Probe choice and stopping ignore the loss matrix and probe costs. Once it stops, the
    baseline still receives the minimum-expected-loss terminal action.
    """
    prior = _as_belief(belief)
    return _entropy_greedy(prior, _as_losses(loss_matrix, len(prior)),
                           _as_probes(available_probes, len(prior)), float(entropy_threshold_bits))


def asymmetric_loss_matrix(asymmetry_ratio: float, *, mean_penalty: float | None = None) -> dict:
    """One-parameter loss family for the sensitivity sweep, with the mean penalty held fixed.

    A wrong action costs sqrt(r) on a concept gap, r on an assumption-transfer gap and 1 on a
    tooling gap, rescaled so the three penalties average `mean_penalty` (the default matrix's
    average when omitted). r = 1 is a symmetric loss. Holding the mean fixed separates
    asymmetry from the overall scale of the stakes.
    """
    ratio = float(asymmetry_ratio)
    if not math.isfinite(ratio) or ratio < 1.0:
        raise ValueError("asymmetry_ratio must be finite and at least 1")
    if mean_penalty is None:
        mean_penalty = math.fsum(max(row[state] for row in DEFAULT_LOSS_MATRIX.values())
                                 for state in range(len(DEFAULT_STATES))) / len(DEFAULT_STATES)
    if not math.isfinite(mean_penalty) or mean_penalty <= 0:
        raise ValueError("mean_penalty must be finite and positive")
    shape = (math.sqrt(ratio), ratio, 1.0)
    scale = mean_penalty * len(shape) / math.fsum(shape)
    penalties = tuple(scale * value for value in shape)
    return {action: tuple(0.0 if state == row else penalties[state] for state in range(len(shape)))
            for row, action in enumerate(DEFAULT_ACTIONS)}


# --------------------------------------------------------------------------- interactive stepper

def _label(identifier, probes_by_id, chinese):
    if identifier in probes_by_id:
        probe = probes_by_id[identifier]
        return probe.label_zh if chinese else probe.label_en
    return _ACTION_LABELS.get(identifier, (identifier, identifier))[chinese]


def _rationale(evsi, entropy, probes_by_id):
    """Explain in English and Chinese why the two policies agree or differ at this belief."""
    en = lambda identifier: _label(identifier, probes_by_id, False)  # noqa: E731
    zh = lambda identifier: _label(identifier, probes_by_id, True)  # noqa: E731
    bits, threshold = entropy["entropy_bits"], entropy["entropy_threshold_bits"]
    risk, depth = evsi["terminal_risk_now"], evsi["depth"]
    ours, theirs = evsi["decision"], entropy["decision"]
    if (evsi["decision_type"], ours) == (entropy["decision_type"], theirs):
        return f"Both policies select {en(ours)}.", f"两种策略一致选择「{zh(ours)}」。"
    net = evsi["net_value_of_probing"]
    if evsi["decision_type"] == "terminal_action":
        return (
            f"Entropy-greedy keeps probing with {en(theirs)}: the belief still holds {bits:.2f} bits, "
            f"above its {threshold:.2f}-bit stopping threshold, and it does not weigh decision losses "
            f"or probe costs. Loss-aware EVSI stops: after its cost, the best remaining probe changes "
            f"expected total risk by {-net:+.3f} loss units, so assigning {en(ours)} now, at an "
            f"expected loss of {risk:.3f}, has the lower expected total risk.",
            f"熵贪心策略继续使用「{zh(theirs)}」探测：当前信念仍有 {bits:.2f} 比特不确定性，高于其 "
            f"{threshold:.2f} 比特的停止阈值，且它不考虑决策损失和探测成本。损失感知 EVSI 选择停止："
            f"扣除成本后，最优剩余探测使期望总风险变化 {-net:+.3f} 个损失单位，因此现在直接采用"
            f"「{zh(ours)}」（期望损失 {risk:.3f}）的期望总风险更低。")
    rows = {row["probe_id"]: row for row in evsi["probe_rankings"]}
    cost = rows[ours]["cost"]
    if entropy["decision_type"] == "terminal_action":
        return (
            f"Entropy-greedy stops: the belief holds {bits:.2f} bits, at or below its {threshold:.2f}-bit "
            f"threshold. Loss-aware EVSI asks {en(ours)}: acting now carries an expected loss of "
            f"{risk:.3f}, and with depth-{depth} lookahead this probe lowers expected total risk by "
            f"{net:.3f} loss units after its cost of {cost:.2f}.",
            f"熵贪心策略选择停止：当前信念只有 {bits:.2f} 比特不确定性，未超过其 {threshold:.2f} 比特的阈值。"
            f"损失感知 EVSI 仍选择「{zh(ours)}」：现在直接行动的期望损失为 {risk:.3f}，在 {depth} 步前瞻下，"
            f"该探测扣除 {cost:.2f} 的成本后可使期望总风险降低 {net:.3f} 个损失单位。")
    gain_theirs, gain_ours = rows[theirs]["shannon_eig"], rows[ours]["shannon_eig"]
    net_theirs, cost_theirs = rows[theirs]["lookahead_net_value"], rows[theirs]["cost"]
    return (
        f"Entropy-greedy asks {en(theirs)}, the probe with the largest expected information gain "
        f"({gain_theirs:.3f} bits against {gain_ours:.3f}). Loss-aware EVSI asks {en(ours)}, which "
        f"lowers expected total risk more after probe cost under depth-{depth} lookahead ({net:+.3f} "
        f"against {net_theirs:+.3f} loss units). Information gain counts every bit equally; the loss "
        f"matrix and the probe costs ({cost_theirs:.2f} against {cost:.2f}) do not.",
        f"熵贪心策略选择「{zh(theirs)}」，即期望信息增益最大的探测（{gain_theirs:.3f} 比特，对比 "
        f"{gain_ours:.3f} 比特）。损失感知 EVSI 选择「{zh(ours)}」：在 {depth} 步前瞻下，扣除探测成本后"
        f"它对期望总风险的降低更大（{net:+.3f} 对比 {net_theirs:+.3f} 个损失单位）。信息增益对每一比特"
        f"同等看待；损失矩阵和探测成本（{cost_theirs:.2f} 对比 {cost:.2f}）则不然。")


def run_evsi_step(*, belief=None, history=None, last_probe_id=None, last_outcome=None, depth=2,
                  loss_matrix=None, probes=None, ui_language="en-US") -> dict:
    """Advance one stateless diagnostic turn and recommend the next move under both policies.

    `belief` is the belief after `history`, as a sequence in DEFAULT_STATES order or a mapping
    by state. When it is omitted, the default prior is updated through `history`. Supplying
    `last_probe_id` with `last_outcome` ("pass" or "fail") applies one Bayes update and appends
    the turn to the returned history. Probes already in the history are not offered again.
    """
    if ui_language not in _LANGUAGES:
        raise ValueError(f"ui_language must be one of {_LANGUAGES}")
    chinese = ui_language == "zh-CN"
    size = len(DEFAULT_STATES)
    losses = _as_losses(loss_matrix, size)
    designs = _as_probes(probes, size)
    by_id = {probe.id: probe for probe in designs}
    depth = _as_count(depth, "depth")

    past, used = [], set()
    for entry in history or []:
        entry = dict(entry)
        if entry.get("probe_id") not in by_id or entry.get("outcome") not in _OUTCOMES:
            raise ValueError("Each history entry needs a known probe_id and a pass or fail outcome")
        if entry["probe_id"] in used:
            raise ValueError("A probe appears at most once in a history")
        used.add(entry["probe_id"])
        past.append(entry)

    if belief is None:
        current = DEFAULT_PRIOR
        for entry in past:
            current = _posterior(current, by_id[entry["probe_id"]].pass_given_state,
                                 entry["outcome"] == "pass")[0]
    else:
        if hasattr(belief, "keys"):
            if set(belief) != set(DEFAULT_STATES):
                raise ValueError(f"A belief mapping needs exactly the states {DEFAULT_STATES}")
            belief = [belief[state] for state in DEFAULT_STATES]
        current = _as_belief(belief, size)

    if (last_probe_id is None) != (last_outcome is None):
        raise ValueError("Supply last_probe_id and last_outcome together")
    if last_probe_id is not None:
        if last_probe_id not in by_id or last_outcome not in _OUTCOMES:
            raise ValueError("last_probe_id must be a known probe and last_outcome pass or fail")
        if last_probe_id in used:
            raise ValueError("This probe was already answered in the history")
        current, probability = _posterior(current, by_id[last_probe_id].pass_given_state,
                                          last_outcome == "pass")
        used.add(last_probe_id)
        past.append({"step": len(past) + 1, "probe_id": last_probe_id, "outcome": last_outcome,
                     "outcome_probability": probability,
                     "belief_after": dict(zip(DEFAULT_STATES, current)),
                     "entropy_bits_after": _entropy(current)})

    remaining = tuple(probe for probe in designs if probe.id not in used)
    evsi = _solve(current, losses, remaining, depth, 1e-9)
    entropy = _entropy_greedy(current, losses, remaining, ENTROPY_STOP_BITS)
    disagree = (evsi["decision_type"], evsi["decision"]) != (entropy["decision_type"], entropy["decision"])
    rationale_en, rationale_zh = _rationale(evsi, entropy, by_id)
    for recommendation in (evsi, entropy):
        recommendation["decision_label"] = _label(recommendation["decision"], by_id, chinese)
    return {
        "provenance": "bayesian_sequential_evsi",
        "belief": dict(zip(DEFAULT_STATES, current)),
        "state_labels": {state: _STATE_LABELS[state][chinese] for state in DEFAULT_STATES},
        "entropy_bits": _entropy(current),
        "step": len(past),
        "history": past,
        "depth": depth,
        "evsi_recommendation": evsi,
        "entropy_recommendation": entropy,
        "policies_disagree": disagree,
        "disagreement_rationale_en": rationale_en,
        "disagreement_rationale_zh": rationale_zh,
        "available_probes": [
            {"id": probe.id, "label": probe.label_zh if chinese else probe.label_en,
             "label_en": probe.label_en, "label_zh": probe.label_zh,
             "pass_given_state": list(probe.pass_given_state), "cost": probe.cost}
            for probe in remaining],
    }


# --------------------------------------------------------------------------- policy ablation

class _Arena:
    """One prior, loss matrix and probe set, with each policy's decisions cached by history.

    Every learner shares the prior and every outcome is binary, so a deterministic policy is a
    small decision tree. A history is a tuple of (probe index, passed) pairs. A policy is one
    of POLICIES or ("entropy_greedy", stopping threshold in bits).
    """

    def __init__(self, prior, losses, probes, max_probes, threshold_grid=ENTROPY_THRESHOLD_GRID):
        self.prior, self.losses, self.probes, self.max_probes = prior, losses, probes, max_probes
        self.threshold_grid, self._tuning = threshold_grid, None
        self.pass_table = np.array([probe.pass_given_state for probe in probes],
                                   dtype=float).reshape(len(probes), len(prior))
        self.actions = [action for action, _ in losses]
        self.loss_table = np.array([row for _, row in losses], dtype=float)
        self.wrong = self.loss_table > self.loss_table.min(axis=0) + 1e-12
        self.costs = [probe.cost for probe in probes]
        if _HEURISTIC_ACTION not in self.actions:
            raise ValueError(f"The loss matrix needs the action {_HEURISTIC_ACTION}")
        ids = [probe.id for probe in probes]
        fixed = ([ids.index(name) for name in _NEAR_FIRST_SEQUENCE]
                 if all(name in ids for name in _NEAR_FIRST_SEQUENCE) else list(range(len(ids))))
        self.scripted = min(2, max_probes, len(probes))
        self.near_first = tuple(fixed[:self.scripted])
        self._beliefs = {(): prior}
        self._nodes = {}

    def belief(self, history):
        found = self._beliefs.get(history)
        if found is None:
            index, passed = history[-1]
            found = _posterior(self.belief(history[:-1]), self.probes[index].pass_given_state, passed)[0]
            self._beliefs[history] = found
        return found

    def tuning(self):
        """Return (best threshold, ((threshold, expected total risk), ...)) for entropy-greedy.

        Each grid threshold is scored by exact enumeration under the arena's own prior, probes
        and loss matrix. Ties go to the earliest threshold in the grid.
        """
        if self._tuning is None:
            weights = np.asarray(self.prior, dtype=float)
            scores = []
            for threshold in self.threshold_grid:
                values = self._exact(("entropy_greedy", threshold), (), None, weights, self.pass_table)
                scores.append((threshold, round(float(values[0] + values[1]), 12)))
            self._tuning = (min(scores, key=lambda score: score[1])[0], tuple(scores))
        return self._tuning

    def _stop_bits(self, policy):
        if policy == "entropy_greedy":
            return ENTROPY_STOP_BITS
        if policy == "entropy_greedy_tuned":
            return self.tuning()[0]
        return policy[1] if isinstance(policy, tuple) else None

    def node(self, policy, history, script=None):
        """Return (next probe index or None, terminal action index) for a policy at a history."""
        key = (policy, history)
        found = self._nodes.get(key)
        if found is not None and script is None:
            return found
        belief = self.belief(history)
        if policy == "always_drill_heuristic":
            found = (None, self.actions.index(_HEURISTIC_ACTION))
        else:
            action = self.actions.index(_terminal(belief, self.losses)[0])
            used = {index for index, _ in history}
            remaining = tuple(index for index in range(len(self.probes)) if index not in used)
            budget = min(self.max_probes - len(history), len(remaining))
            stop_bits = None if script is not None else self._stop_bits(policy)
            choice = None
            if script is not None:
                choice = script[len(history)] if len(history) < len(script) else None
            elif budget > 0 and stop_bits is not None:
                if _entropy(belief) > stop_bits:
                    choice = max(remaining, key=lambda index: _eig(belief, self.probes[index]))
            elif budget > 0:
                available = tuple(self.probes[index] for index in remaining)
                plan = _solve(belief, self.losses, available, min(_EVSI_DEPTH[policy], budget), 1e-9)
                if plan["decision_type"] == "probe":
                    choice = next(index for index in remaining if self.probes[index].id == plan["decision"])
            found = (choice, action)
        if script is None:
            self._nodes[key] = found
        return found

    def script_for(self, policy, order=None):
        if policy == "near_first_fixed":
            return self.near_first
        if policy == "random_probe":
            return tuple(int(index) for index in order[:self.scripted])
        return None

    def simulate(self, policy, states, outcomes, orders):
        """Play one episode per learner. Returns per-episode loss, cost, probe count and error flag."""
        count = len(states)
        loss, cost = np.zeros(count), np.zeros(count)
        used, wrong = np.zeros(count), np.zeros(count)
        for learner in range(count):
            script = self.script_for(policy, orders[learner])
            history, spent = (), 0.0
            while True:
                choice, action = self.node(policy, history, script)
                if choice is None:
                    break
                spent += self.costs[choice]
                history += ((choice, bool(outcomes[learner, choice])),)
            state = states[learner]
            loss[learner], cost[learner] = self.loss_table[action, state], spent
            used[learner], wrong[learner] = len(history), self.wrong[action, state]
        return {"terminal_loss": loss, "probe_cost": cost, "total_risk": loss + cost,
                "probes_used": used, "misdiagnosed": wrong}

    def _exact(self, policy, history, script, weights, pass_table):
        """Unnormalized (terminal loss, probe cost, probes used, error probability) from a history.

        `weights` holds the joint probability of each latent state and the history under the
        model that generates the answers. The policy still decides from the arena's own model,
        so the two differ exactly when the policy is misspecified.
        """
        choice, action = self.node(policy, history, script)
        if choice is None:
            return np.array([float(weights @ self.loss_table[action]), 0.0, 0.0,
                             float(weights @ self.wrong[action])])
        mass = float(weights.sum())
        total = np.array([0.0, self.costs[choice] * mass, mass, 0.0])
        for passed in (True, False):
            branch = weights * (pass_table[choice] if passed else 1.0 - pass_table[choice])
            if branch.sum() > 0.0:
                total = total + self._exact(policy, history + ((choice, passed),), script, branch, pass_table)
        return total

    def exact(self, policy, truth=None):
        """Expectations by enumerating every outcome path; no sampling involved.

        `truth` is the (prior, probes) pair that generates the answers. When omitted, answers
        follow the arena's own model.
        """
        weights = np.asarray(self.prior if truth is None else truth[0], dtype=float)
        pass_table = self.pass_table if truth is None else np.array(
            [probe.pass_given_state for probe in truth[1]], dtype=float).reshape(self.pass_table.shape)
        if policy == "random_probe":
            scripts = list(permutations(range(len(self.probes)), self.scripted))
            values = sum(self._exact(policy, (), script, weights, pass_table) for script in scripts) / len(scripts)
        else:
            values = self._exact(policy, (), self.script_for(policy), weights, pass_table)
        return {"expected_total_risk": _round(values[0] + values[1]),
                "expected_terminal_loss": _round(values[0]), "expected_probe_cost": _round(values[1]),
                "expected_probes_used": _round(values[2]), "misdiagnosis_probability": _round(values[3])}


def _round(value):
    return round(float(value), 6)


def _learners(entropy, count, prior, probes):
    """Draw latent states, one fixed response per learner and probe, and a random probe order.

    Fixing each learner's response to every probe up front gives common random numbers: every
    policy meets the same learner, and a probe returns the same outcome whenever it is asked.
    """
    rng = np.random.default_rng(entropy)
    states = rng.choice(len(prior), size=count, p=np.asarray(prior))
    pass_table = np.array([probe.pass_given_state for probe in probes])
    outcomes = rng.random((count, len(probes))) < pass_table[:, states].T
    orders = np.argsort(rng.random((count, len(probes))), axis=1, kind="stable")
    return states, outcomes, orders


def _population(seeds, count, prior, probes, stream=None):
    parts = [_learners(seed if stream is None else [stream, seed], count, prior, probes) for seed in seeds]
    return tuple(np.concatenate([part[field] for part in parts]) for field in range(3))


def _interval(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return [_round(low), _round(high)]


def _paired(ours, theirs, resample):
    """Paired comparison of two policies on the same learners; negative differences favor `ours`.

    The bootstrap interval concerns the mean difference. The Wilcoxon signed-rank test concerns
    the ranks of the differences, which can point the other way when a policy pays a small cost
    on most learners to avoid a large loss on a few, so its direction is reported separately.
    """
    difference = np.round(ours["total_risk"] - theirs["total_risk"], 12)
    nonzero = difference[difference != 0.0]
    statistic, p_value, direction = 0.0, 1.0, "tie"
    if nonzero.size:
        ranks = stats.rankdata(np.abs(nonzero))
        lower, higher = float(ranks[nonzero < 0].sum()), float(ranks[nonzero > 0].sum())
        direction = "lower_risk" if lower > higher else "higher_risk" if higher > lower else "tie"
        try:
            result = stats.wilcoxon(nonzero)
            if math.isfinite(result.pvalue):
                statistic, p_value = float(result.statistic), float(result.pvalue)
        except ValueError:
            pass
    baseline = float(theirs["total_risk"].mean())
    reduction = baseline - float(ours["total_risk"].mean())
    return {"risk_reduction_abs": _round(reduction),
            "risk_reduction_pct": _round(100.0 * reduction / baseline) if baseline > 0 else 0.0,
            "mean_risk_difference": _round(difference.mean()),
            "paired_bootstrap_ci95": _interval(difference[resample].mean(axis=1)),
            "wilcoxon_statistic": statistic, "wilcoxon_p_value": p_value,
            "wilcoxon_rank_direction": direction, "n_nonzero_differences": int(nonzero.size),
            "probes_saved": _round(theirs["probes_used"].mean() - ours["probes_used"].mean())}


def _resample(seeds, count, resamples, stream):
    rng = np.random.default_rng([_BOOTSTRAP_STREAM, stream, *seeds])
    return rng.integers(0, count, size=(resamples, count))


def run_evsi_policy_ablation(*, learners_per_seed: int = 500, seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                             max_probes: int = 4, prior: tuple[float, float, float] = DEFAULT_PRIOR,
                             loss_matrix=None, probes=None,
                             asymmetry_ratios: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0),
                             sweep_learners_per_seed: int = 200, bootstrap_resamples: int = 2000,
                             entropy_threshold_grid: tuple[float, ...] = ENTROPY_THRESHOLD_GRID,
                             misspecification_shifts: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15),
                             misspecification_learners_per_seed: int = 300) -> dict:
    """Compare seven diagnostic policies on the same simulated learners.

    Learners are drawn from `prior` and answer according to the probe response model, so the
    policies' model of the learner is correct by construction. Total risk is terminal decision
    loss plus cumulative probe cost. Comparisons are paired on learners through common random
    numbers, and every number is deterministic given `seeds`.

    `entropy_greedy_tuned` stops at the threshold in `entropy_threshold_grid` with the lowest
    model-exact expected total risk, and the loss-asymmetry sweep tunes it again for each loss
    matrix. The `misspecification_stress_test` entry summarizes
    `run_misspecification_stress_test` on the first three seeds, where the learners no longer
    follow the model the policies assume.
    """
    learners_per_seed = _as_count(learners_per_seed, "learners_per_seed", 1)
    sweep_learners_per_seed = _as_count(sweep_learners_per_seed, "sweep_learners_per_seed", 1)
    stress_learners_per_seed = _as_count(misspecification_learners_per_seed,
                                         "misspecification_learners_per_seed", 1)
    bootstrap_resamples = _as_count(bootstrap_resamples, "bootstrap_resamples", 1)
    max_probes = _as_count(max_probes, "max_probes")
    seeds = tuple(_as_count(seed, "Each seed") for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least one seed, without repeats")
    prior = _as_belief(prior, len(DEFAULT_STATES))
    losses = _as_losses(loss_matrix, len(prior))
    designs = _as_probes(probes, len(prior))
    ratios = tuple(float(ratio) for ratio in asymmetry_ratios)
    grid = _as_grid(entropy_threshold_grid, "entropy_threshold_grid")
    shifts = _as_grid(misspecification_shifts, "misspecification_shifts", 1.0)

    arena = _Arena(prior, losses, designs, max_probes, grid)
    states, outcomes, orders = _population(seeds, learners_per_seed, prior, designs)
    episodes = len(states)
    resample = _resample(seeds, episodes, bootstrap_resamples, 0)
    runs = {policy: arena.simulate(policy, states, outcomes, orders) for policy in POLICIES}

    policies = {}
    for policy, run in runs.items():
        per_seed = run["total_risk"].reshape(len(seeds), learners_per_seed).mean(axis=1)
        policies[policy] = {
            "mean_total_risk": _round(run["total_risk"].mean()),
            "total_risk_ci95": _interval(run["total_risk"][resample].mean(axis=1)),
            "mean_terminal_loss": _round(run["terminal_loss"].mean()),
            "mean_probe_cost": _round(run["probe_cost"].mean()),
            "misdiagnosis_rate": _round(run["misdiagnosed"].mean()),
            "mean_probes_used": _round(run["probes_used"].mean()),
            "per_seed_mean_total_risk": {str(seed): _round(value) for seed, value in zip(seeds, per_seed)},
            "model_exact": arena.exact(policy),
        }

    ours = _OURS
    comparisons = {f"{ours}_vs_{other}": _paired(runs[ours], runs[other], resample)
                   for other in ("entropy_greedy", "entropy_greedy_tuned", "near_first_fixed",
                                 "always_drill_heuristic", "evsi_1step_myopic", "random_probe")}
    tuned_threshold, tuning_scores = arena.tuning()

    sweep_population = _population(seeds, sweep_learners_per_seed, prior, designs, _SWEEP_STREAM)
    sweep_resample = _resample(seeds, len(sweep_population[0]), bootstrap_resamples, 1)
    rows = []
    for ratio in ratios:
        matrix = asymmetric_loss_matrix(ratio)
        sweep_arena = _Arena(prior, _as_losses(matrix, len(prior)), designs, max_probes, grid)
        sweep_runs = {policy: sweep_arena.simulate(policy, *sweep_population)
                      for policy in (ours, *_ENTROPY_BASELINES)}
        exact = {policy: sweep_arena.exact(policy)["expected_total_risk"] for policy in sweep_runs}
        paired = _paired(sweep_runs[ours], sweep_runs["entropy_greedy"], sweep_resample)
        tuned = _paired(sweep_runs[ours], sweep_runs["entropy_greedy_tuned"], sweep_resample)
        rows.append({
            "asymmetry_ratio": ratio,
            "loss_matrix": {action: [_round(value) for value in row] for action, row in matrix.items()},
            "episodes": len(sweep_population[0]),
            "evsi_2step_lookahead_mean_total_risk": _round(sweep_runs[ours]["total_risk"].mean()),
            "entropy_greedy_mean_total_risk": _round(sweep_runs["entropy_greedy"]["total_risk"].mean()),
            "evsi_advantage_abs": paired["risk_reduction_abs"],
            "evsi_advantage_pct": paired["risk_reduction_pct"],
            "paired_bootstrap_ci95": paired["paired_bootstrap_ci95"],
            "wilcoxon_p_value": paired["wilcoxon_p_value"],
            "wilcoxon_rank_direction": paired["wilcoxon_rank_direction"],
            "probes_saved": paired["probes_saved"],
            "model_exact_evsi_advantage_abs": _round(exact["entropy_greedy"] - exact[ours]),
            "entropy_greedy_tuned_threshold_bits": sweep_arena.tuning()[0],
            "entropy_greedy_tuned_mean_total_risk": _round(
                sweep_runs["entropy_greedy_tuned"]["total_risk"].mean()),
            "evsi_advantage_vs_tuned_abs": tuned["risk_reduction_abs"],
            "evsi_advantage_vs_tuned_pct": tuned["risk_reduction_pct"],
            "vs_tuned_paired_bootstrap_ci95": tuned["paired_bootstrap_ci95"],
            "vs_tuned_wilcoxon_p_value": tuned["wilcoxon_p_value"],
            "vs_tuned_wilcoxon_rank_direction": tuned["wilcoxon_rank_direction"],
            "vs_tuned_probes_saved": tuned["probes_saved"],
            "model_exact_evsi_advantage_vs_tuned_abs": _round(exact["entropy_greedy_tuned"] - exact[ours]),
        })

    def widens(field):
        values = [row[field] for row in rows]
        return all(later > earlier for earlier, later in zip(values, values[1:]))

    exact_gaps = [row[field] for row in rows for field in (
        "model_exact_evsi_advantage_abs", "model_exact_evsi_advantage_vs_tuned_abs")]

    stress = _stress(arena, shifts, stress_learners_per_seed, seeds[:3], bootstrap_resamples)

    return {
        "provenance": "synthetic_ablation_benchmark",
        "data_notice": "Simulated learners drawn from the stated prior and probe response model. "
                       "No human learner data is used or implied.",
        "config": {
            "learners_per_seed": learners_per_seed, "seeds": list(seeds), "episodes": episodes,
            "max_probes": max_probes, "prior": dict(zip(DEFAULT_STATES, prior)),
            "loss_matrix": {action: list(row) for action, row in losses},
            "probes": [{"id": probe.id, "pass_given_state": list(probe.pass_given_state), "cost": probe.cost}
                       for probe in designs],
            "near_first_sequence": [designs[index].id for index in arena.near_first],
            "entropy_threshold_bits": ENTROPY_STOP_BITS, "entropy_threshold_grid_bits": list(grid),
            "entropy_greedy_tuned_threshold_bits": tuned_threshold,
            "bootstrap_resamples": bootstrap_resamples, "common_random_numbers": True,
        },
        "policies": policies,
        "policies_ranked_by_mean_total_risk": sorted(POLICIES, key=lambda name: policies[name]["mean_total_risk"]),
        "entropy_threshold_tuning": {
            "definition": "entropy_greedy_tuned stops at the grid threshold with the lowest model-exact "
                          "expected total risk for this prior, loss matrix and probe set; ties go to the "
                          "earliest grid value. The selection uses the model that generates the learners, "
                          "so it is an upper bound on what tuning a single entropy threshold can achieve.",
            "selected_threshold_bits": tuned_threshold,
            "grid": [{"threshold_bits": threshold, "model_exact_expected_total_risk": _round(risk)}
                     for threshold, risk in tuning_scores],
        },
        "paired_comparisons": comparisons,
        "comparison_definition": "Differences are evsi_2step_lookahead minus the named policy on the same "
                                 "learner, so a negative interval favors evsi_2step_lookahead. "
                                 "risk_reduction and probes_saved are the named policy minus evsi_2step_lookahead. "
                                 "wilcoxon_rank_direction says whether the signed ranks give "
                                 "evsi_2step_lookahead lower_risk or higher_risk; it can differ from the sign "
                                 "of the mean difference when the differences are skewed.",
        "loss_asymmetry_sweep": {
            "definition": "A wrong action costs sqrt(r), r and 1 on a concept, assumption-transfer and tooling "
                          "gap, rescaled so the mean penalty stays fixed. r = 1 is a symmetric loss. "
                          "entropy_greedy keeps its fixed threshold; entropy_greedy_tuned is tuned again by "
                          "exact enumeration for each loss matrix. The EVSI policy has no threshold to tune.",
            "learners_per_seed": sweep_learners_per_seed,
            "rows": rows,
            "advantage_widens_monotonically": widens("evsi_advantage_abs"),
            "model_exact_advantage_widens_monotonically": widens("model_exact_evsi_advantage_abs"),
            "advantage_vs_tuned_widens_monotonically": widens("evsi_advantage_vs_tuned_abs"),
            "model_exact_advantage_vs_tuned_widens_monotonically": widens(
                "model_exact_evsi_advantage_vs_tuned_abs"),
            "model_exact_evsi_risk_never_above_either_entropy_baseline": all(gap >= 0.0 for gap in exact_gaps),
            "model_exact_evsi_risk_strictly_below_both_entropy_baselines": all(gap > 0.0 for gap in exact_gaps),
        },
        "misspecification_stress_test": {key: stress[key] for key in (
            "provenance", "config", "perturbation_definition", "summary")},
        "limitations": [
            "In the policy table, the paired comparisons and the loss-asymmetry sweep, learners answer from "
            "the same response model the policies assume. Only the misspecification stress test departs "
            "from it, and it covers one structured family of perturbations.",
            "Total risk is the objective the EVSI policies minimize. Their lower total risk is expected; "
            "the benchmark measures the size of the gap for these design assumptions.",
            f"entropy_greedy stops at a fixed {ENTROPY_STOP_BITS} bits. entropy_greedy_tuned searches a finite "
            "grid of thresholds with exact knowledge of the generating model; a finer grid or a different "
            "stopping rule could change its results.",
            "Pass probabilities, probe costs and decision losses are design assumptions, not estimates "
            "from learners.",
        ],
    }


# --------------------------------------------------------------------------- misspecification

def _shifted_model(prior, probes, shift):
    """Return the (prior, probes) pair that generates learners at misspecification level `shift`.

    `shift` of prior mass moves from the nominal modal state to the other states in equal
    parts. Each pass probability moves by `shift`, upward when probe index plus state index
    is even and downward otherwise, and stops at the clamp. A shift of 0 returns the nominal
    objects themselves.
    """
    if shift == 0.0:
        return prior, probes
    mode = max(range(len(prior)), key=prior.__getitem__)
    moved = min(shift, prior[mode])
    share = moved / (len(prior) - 1)
    true_prior = _as_belief([p - moved if state == mode else p + share for state, p in enumerate(prior)])
    low, high = _PASS_CLAMP
    shifted = []
    for index, probe in enumerate(probes):
        passes = tuple(min(max(q + (shift if (index + state) % 2 == 0 else -shift), min(q, low)), max(q, high))
                       for state, q in enumerate(probe.pass_given_state))
        shifted.append(SequentialProbe(probe.id, probe.label_en, probe.label_zh, passes, probe.cost))
    return true_prior, tuple(shifted)


def _stress(arena, shifts, learners_per_seed, seeds, bootstrap_resamples):
    """Score STRESS_POLICIES, all planning with the arena's model, on learners from shifted models."""
    ours = _OURS
    episodes = learners_per_seed * len(seeds)
    resample = _resample(seeds, episodes, bootstrap_resamples, 2)
    rows = []
    for shift in shifts:
        truth = _shifted_model(arena.prior, arena.probes, shift)
        population = _population(seeds, learners_per_seed, *truth, _STRESS_STREAM)
        runs = {policy: arena.simulate(policy, *population) for policy in STRESS_POLICIES}
        exact = {policy: arena.exact(policy, truth) for policy in STRESS_POLICIES}
        informed = _Arena(truth[0], arena.losses, truth[1], arena.max_probes, arena.threshold_grid)
        informed_risk = informed.exact(ours)["expected_total_risk"]
        rows.append({
            "shift": shift,
            "episodes": episodes,
            "true_prior": {state: _round(p) for state, p in zip(DEFAULT_STATES, truth[0])},
            "true_pass_given_state": {probe.id: [_round(q) for q in probe.pass_given_state]
                                      for probe in truth[1]},
            "policies": {policy: {
                "mean_total_risk": _round(run["total_risk"].mean()),
                "total_risk_ci95": _interval(run["total_risk"][resample].mean(axis=1)),
                "misdiagnosis_rate": _round(run["misdiagnosed"].mean()),
                "mean_probes_used": _round(run["probes_used"].mean()),
                "true_model_exact": exact[policy],
            } for policy, run in runs.items()},
            "lowest_mean_total_risk_policy": min(STRESS_POLICIES, key=lambda name: runs[name]["total_risk"].mean()),
            "lowest_true_model_exact_risk_policy": min(
                STRESS_POLICIES, key=lambda name: exact[name]["expected_total_risk"]),
            "paired_comparisons": {f"{ours}_vs_{other}": _paired(runs[ours], runs[other], resample)
                                   for other in STRESS_POLICIES if other != ours},
            "evsi_2step_lookahead_planning_with_true_model_expected_total_risk": informed_risk,
            "evsi_2step_lookahead_misspecification_regret": _round(
                exact[ours]["expected_total_risk"] - informed_risk),
        })

    def series(field, exact_field=None):
        return {policy: [row["policies"][policy][field] if exact_field is None
                         else row["policies"][policy][field][exact_field] for row in rows]
                for policy in STRESS_POLICIES}

    return {
        "provenance": "synthetic_misspecification_stress_test",
        "data_notice": "Simulated learners drawn from a perturbed prior and probe response model. "
                       "No human learner data is used or implied.",
        "config": {
            "shifts": list(shifts), "learners_per_seed": learners_per_seed, "seeds": list(seeds),
            "episodes_per_shift": episodes, "max_probes": arena.max_probes,
            "policies": list(STRESS_POLICIES),
            "nominal_prior": dict(zip(DEFAULT_STATES, arena.prior)),
            "pass_probability_clamp": list(_PASS_CLAMP),
            "entropy_greedy_tuned_threshold_bits": arena.tuning()[0],
            "bootstrap_resamples": bootstrap_resamples, "same_seeds_at_every_shift": True,
        },
        "perturbation_definition": "At shift d, learners are drawn from a prior with d of probability mass moved "
                                   "from the nominal modal state to the other states in equal parts, and they "
                                   "answer probe i in state s with the nominal pass probability plus d when "
                                   "i + s is even and minus d when it is odd, held within the clamp. Every "
                                   "policy keeps planning and updating with the nominal prior and pass "
                                   "probabilities, and entropy_greedy_tuned keeps the threshold tuned on the "
                                   "nominal model. Shift 0 is the matched model.",
        "rows": rows,
        "summary": {
            "shifts": list(shifts),
            "mean_total_risk": series("mean_total_risk"),
            "misdiagnosis_rate": series("misdiagnosis_rate"),
            "true_model_exact_expected_total_risk": series("true_model_exact", "expected_total_risk"),
            "true_model_exact_misdiagnosis_probability": series("true_model_exact", "misdiagnosis_probability"),
            "lowest_mean_total_risk_policy": [row["lowest_mean_total_risk_policy"] for row in rows],
            "lowest_true_model_exact_risk_policy": [row["lowest_true_model_exact_risk_policy"] for row in rows],
            "evsi_2step_lookahead_misspecification_regret": [
                row["evsi_2step_lookahead_misspecification_regret"] for row in rows],
        },
        "metric_definitions": {
            "mean_total_risk": "Sample mean of terminal decision loss plus probe cost over the simulated learners.",
            "misdiagnosis_rate": "Share of simulated learners assigned an action that is not loss-minimizing "
                                 "for their true state.",
            "true_model_exact": "The same quantities as expectations under the perturbed model, by enumerating "
                                "every outcome path of the nominal-model policy. No sampling is involved.",
            "evsi_2step_lookahead_misspecification_regret": "True-model expected total risk of the nominal-model "
                                                            "two-step policy minus that of a two-step policy "
                                                            "that plans with the perturbed model. It separates "
                                                            "the cost of the wrong model from the perturbed "
                                                            "problem being harder or easier.",
        },
        "limitations": [
            "One structured perturbation family is tested. Other misfit, such as a fourth latent state, "
            "answers that depend on earlier probes, or state-dependent guessing, is not covered.",
            "The perturbation direction is fixed in advance and is not the worst case for any policy.",
            "Pass probabilities, probe costs and decision losses are design assumptions, not estimates "
            "from learners.",
        ],
    }


def run_misspecification_stress_test(*, shifts: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15),
                                     learners_per_seed: int = 300, seeds: tuple[int, ...] = (42, 43, 44),
                                     max_probes: int = 4, prior: tuple[float, float, float] = DEFAULT_PRIOR,
                                     loss_matrix=None, probes=None,
                                     entropy_threshold_grid: tuple[float, ...] = ENTROPY_THRESHOLD_GRID,
                                     bootstrap_resamples: int = 2000) -> dict:
    """Score nominal-model policies on simulated learners who follow a perturbed model.

    For each shift in `shifts` the learners' prior and pass probabilities move away from the
    nominal design as `perturbation_definition` in the result describes, while the two EVSI
    policies, the tuned entropy baseline and the fixed near-first script keep using the
    nominal design. Shift 0 reproduces the matched-model setting. Each row reports sample
    means with bootstrap intervals, exact expectations under the perturbed model, and paired
    comparisons against the two-step policy. Every number is deterministic given `seeds`.
    """
    shifts = _as_grid(shifts, "shifts", 1.0)
    learners_per_seed = _as_count(learners_per_seed, "learners_per_seed", 1)
    bootstrap_resamples = _as_count(bootstrap_resamples, "bootstrap_resamples", 1)
    max_probes = _as_count(max_probes, "max_probes")
    seeds = tuple(_as_count(seed, "Each seed") for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least one seed, without repeats")
    prior = _as_belief(prior, len(DEFAULT_STATES))
    arena = _Arena(prior, _as_losses(loss_matrix, len(prior)), _as_probes(probes, len(prior)), max_probes,
                   _as_grid(entropy_threshold_grid, "entropy_threshold_grid"))
    return _stress(arena, shifts, learners_per_seed, seeds, bootstrap_resamples)
