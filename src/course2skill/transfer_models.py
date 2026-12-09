"""Prior-only PFA and BKT, order-controlled matched-battery measurement."""

from collections import defaultdict
from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .schemas import Context, DiagnosticBatteryOrder, RandomizedAssignment, TransferResponseEvent


@dataclass(frozen=True)
class PFAParameters:
    beta: float = 0.0
    gamma: float = 0.35
    rho: float = -0.2


class PFA:
    """Construct a fresh instance per evaluation. Pooled mode is the explicit baseline."""

    def __init__(self, parameters=None, difficulties=None, *, pooled=False):
        self.parameters = dict(parameters or {})
        self.difficulties = dict(difficulties or {})
        self.pooled = pooled
        self.counts = defaultdict(lambda: [0, 0])
        self.last_sequence = {}

    def stratum(self, event):
        return (event.concept_id, "pooled" if self.pooled else event.context)

    def features(self, event):
        if event.sequence <= self.last_sequence.get(event.learner_id, -1):
            raise ValueError("Responses must advance in strict learner sequence")
        group = self.stratum(event)
        successes, failures = self.counts[(event.learner_id, group)]
        return group, successes, failures

    def predict(self, event: TransferResponseEvent) -> float:
        group, successes, failures = self.features(event)
        p = self.parameters.get(group, PFAParameters())
        difficulty = self.difficulties.get(event.item_id, 0.0)
        return float(expit(p.beta + p.gamma * successes + p.rho * failures - difficulty))

    def observe(self, event: TransferResponseEvent) -> float:
        prediction = self.predict(event)
        self.counts[(event.learner_id, self.stratum(event))][0 if event.correct else 1] += 1
        self.last_sequence[event.learner_id] = event.sequence
        return prediction

    @classmethod
    def fit(cls, training, *, pooled=False, difficulties=None, penalty=1.0):
        """Fit ridge-regularized logistic coefficients on pre-response feature rows."""
        if not isfinite(penalty) or penalty <= 0:
            raise ValueError("Expected a positive finite regularization penalty")
        history = cls(pooled=pooled, difficulties=difficulties)
        rows = defaultdict(list)
        for event in training:
            group, successes, failures = history.features(event)
            rows[group].append(([1, successes, failures], event.correct,
                                history.difficulties.get(event.item_id, 0.0)))
            history.observe(event)
        if not rows:
            raise ValueError("Training requires response events")
        parameters = {}
        for group, examples in rows.items():
            x, y, offsets = (np.asarray(v, dtype=float) for v in zip(*examples))

            def objective(coef):
                logits = x @ coef - offsets
                loss = np.sum(np.logaddexp(0, logits) - y * logits)
                grad = x.T @ (expit(logits) - y)
                return loss + penalty * (coef @ coef) / 2, grad + penalty * coef

            result = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B")
            if not result.success:
                raise ValueError(f"PFA fitting failed for {group}: {result.message}")
            parameters[group] = PFAParameters(*result.x)
        # Never carry training learner state into the held-out predictor.
        return cls(parameters, difficulties, pooled=pooled)


@dataclass(frozen=True)
class BKTParameters:
    prior: float = 0.25
    learn: float = 0.12
    guess: float = 0.2
    slip: float = 0.1

    def __post_init__(self):
        values = (self.prior, self.learn, self.guess, self.slip)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)
                   for v in values):
            raise ValueError("Use finite real BKT parameters")
        if not all(0.0 < v < 1.0 for v in (self.prior, self.guess, self.slip)):
            raise ValueError("Use a prior, guess, and slip strictly between zero and one")
        if not 0.0 <= self.learn <= 1.0:
            raise ValueError("Use a learning probability between zero and one")
        # P(correct | mastered) = 1 - slip must exceed P(correct | unmastered) = guess.
        # Otherwise a correct response would lower the inferred mastery.
        if not (self.guess + self.slip < 1.0 and self.guess < 1.0 - self.slip):
            raise ValueError("Guess plus slip must stay below one")


class BKT:
    def __init__(self, parameters: dict[tuple[str, Context], BKTParameters] | None = None):
        self.parameters = dict(parameters or {})
        self.mastery = {}
        self.last_sequence = {}

    def observe(self, event: TransferResponseEvent) -> float:
        if event.sequence <= self.last_sequence.get(event.learner_id, -1):
            raise ValueError("Responses must advance in strict learner sequence")
        group = (event.concept_id, event.context)
        key = (event.learner_id, *group)
        p = self.parameters.get(group, BKTParameters())
        prior = self.mastery.get(key, p.prior)
        prediction = prior * (1.0 - p.slip) + (1.0 - prior) * p.guess
        # Joint likelihood of the observed response with each mastery state. An incorrect
        # response is scored from slip and 1 - guess directly: 1 - prediction rounds to zero
        # once mastery reaches one and slip is tiny, although that response is still possible.
        if event.correct:
            mastered, unmastered = prior * (1.0 - p.slip), (1.0 - prior) * p.guess
        else:
            mastered, unmastered = prior * p.slip, (1.0 - prior) * (1.0 - p.guess)
        evidence = mastered + unmastered
        if not (isfinite(evidence) and evidence > 0.0):
            raise ValueError("BKT response likelihood must be positive and finite")
        posterior = mastered / evidence
        self.mastery[key] = posterior + (1.0 - posterior) * p.learn
        self.last_sequence[event.learner_id] = event.sequence
        return prediction


def counterbalance(learner_ids, seed: int) -> dict[str, DiagnosticBatteryOrder]:
    ids = sorted(learner_ids)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Counterbalancing requires at least two unique learners")
    orders = {}
    for index, learner in enumerate(ids):
        assignment = RandomizedAssignment(learner_id=learner, roster_size=len(ids),
                                          roster_index=index, seed=seed)
        orders[learner] = DiagnosticBatteryOrder(design="randomized_counterbalanced",
            order=assignment.assigned_order, assignment=assignment)
    return orders


def battery_schedule(pair_ids, order: DiagnosticBatteryOrder):
    pairs = tuple(pair_ids)
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("Prespecify distinct matched pairs")
    contexts = ("F", "N") if order.first_context == "F" else ("N", "F")
    return [(pair, context) for context in contexts for pair in pairs]


def observed_battery_gap(events, order: DiagnosticBatteryOrder, weights: dict[str, float]):
    """One learner, one battery. Weights are fixed before either response block."""
    events = list(events)
    if not weights or any(not isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("Each prespecified pair needs a positive finite weight")
    if not isclose(sum(weights.values()), 1.0):
        raise ValueError("Pair weights must sum to one")
    if len(events) != 2 * len(weights) or len({(e.learner_id, e.battery_id) for e in events}) != 1:
        raise ValueError("Expected one complete learner battery")
    if order.assignment and order.assignment.learner_id != events[0].learner_id:
        raise ValueError("Order allocation belongs to a different learner")
    sequences = [e.sequence for e in events]
    if sequences != sorted(set(sequences)):
        raise ValueError("Expected distinct chronological responses")
    for block, context in zip((events[:len(weights)], events[len(weights):]),
                              (order.first_context, "N" if order.first_context == "F" else "F")):
        if {e.pair_id for e in block} != set(weights) or any(e.context != context for e in block):
            raise ValueError("Observed responses violate the assigned order or matched battery")
    if len({(e.pair_id, e.concept_id) for e in events}) != len(weights):
        raise ValueError("Near and Far pairs must share a concept")
    if len({e.item_id for e in events}) != len(events):
        raise ValueError("The battery requires distinct Near and Far items")

    scores = {"N": 0.0, "F": 0.0}
    intervals = {"N": [0.0, 0.0], "F": [0.0, 0.0]}
    # One Bernoulli observation per cell. Simultaneous exact marginal intervals
    # remain conservative under dependence between the matched responses.
    tail = 0.05 / (2 * len(events))
    for event in events:
        w = weights[event.pair_id]
        scores[event.context] += w * event.correct
        lo, hi = (tail, 1.0) if event.correct else (0.0, 1 - tail)
        intervals[event.context][0] += w * lo
        intervals[event.context][1] += w * hi
    intervals["Delta_transfer"] = [intervals["N"][0] - intervals["F"][1],
                                   intervals["N"][1] - intervals["F"][0]]
    return {"provenance": "observed_battery_gap", **scores,
            "Delta_transfer": scores["N"] - scores["F"], "ci95": intervals,
            "interval_method": "Bonferroni simultaneous Clopper-Pearson per item",
            "order": order.order, "pair_weights": dict(weights)}
