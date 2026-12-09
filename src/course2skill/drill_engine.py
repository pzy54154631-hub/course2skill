"""Uncued public case administration and independent, human-anchored rubric scoring."""

from collections.abc import Mapping

from .graph_engine import GraphEngine
from .schemas import DiagnosticBatteryOrder, RUBRIC_DIMENSIONS
from .transfer_models import battery_schedule


# Observable behaviors for each reference case. A human rater marks
# evidence in the learner's unaided explanation, without uploading that text.
OBSERVATIONS = {
    "pair_ab_peeking_01": {
        "concept_selection": ("recognizes_optional_stopping", "recognizes_assignment_imbalance"),
        "assumption_diagnosis": ("explains_fixed_horizon_violation", "explains_allocation_risk"),
        "method_adaptation": ("audits_assignment_counts", "uses_valid_stopping_rule"),
        "verification": ("holds_release_and_checks_logs", "checks_unit_and_restart_power"),
    },
    "pair_svd_leakage_01": {
        "concept_selection": ("recognizes_preprocessing_leakage", "recognizes_collinearity"),
        "assumption_diagnosis": ("explains_held_out_influence", "explains_unstable_inverse"),
        "method_adaptation": ("fits_transforms_inside_training_folds", "removes_or_regularizes_redundancy"),
        "verification": ("checks_out_of_fold_auc", "checks_conditioning_and_coefficient_stability"),
    },
    "pair_grad_tail_01": {
        "concept_selection": ("recognizes_scale_sensitive_curvature", "recognizes_local_taylor_limit"),
        "assumption_diagnosis": ("explains_step_size_instability", "explains_large_shock_breakdown"),
        "method_adaptation": ("stabilizes_training_steps", "uses_nonlocal_stress_simulation"),
        "verification": ("checks_gradient_norms_and_lr_sweep", "backtests_tail_losses"),
    },
    "pair_bayes_threshold_01": {
        "concept_selection": ("counts_live_true_and_false_alerts", "compares_expected_action_costs"),
        "assumption_diagnosis": ("distinguishes_catch_rate_from_precision", "questions_merchant_calibration"),
        "method_adaptation": ("derives_loss_threshold", "compares_alert_risk_to_threshold"),
        "verification": ("checks_mature_group_calibration", "compares_later_dollar_losses"),
    },
    "pair_mle_censoring_01": {
        "concept_selection": ("models_time_to_cancellation", "recognizes_right_censoring"),
        "assumption_diagnosis": ("explains_completed_spell_selection", "questions_constant_hazard"),
        "method_adaptation": ("uses_event_and_survival_contributions", "allows_hazard_to_vary_at_renewals"),
        "verification": ("audits_event_flags_and_durations", "checks_later_survival_curve_at_renewals"),
    },
    "pair_shift_temporal_01": {
        "concept_selection": ("links_complexity_to_future_error", "identifies_forecast_origin"),
        "assumption_diagnosis": ("explains_overlapping_targets", "distinguishes_mix_and_within_group_shift"),
        "method_adaptation": ("replays_cutoffs_with_mature_labels", "compares_capacity_controls_on_forward_windows"),
        "verification": ("checks_baseline_on_later_block", "tracks_mix_and_within_group_errors"),
    },
}


class DrillSession:
    """Advance after the learner commits a response. Keep response text local to the learner."""

    def __init__(self, graph: GraphEngine, pair_ids, order: DiagnosticBatteryOrder | None = None):
        self._graph = graph
        self._schedule = battery_schedule(pair_ids, order or DiagnosticBatteryOrder())
        if any(pair not in graph.pairs for pair, _ in self._schedule):
            raise ValueError("Unknown public diagnostic pair")
        self._position = 0

    def prompt(self):
        if self._position == len(self._schedule):
            return None
        pair_id, context = self._schedule[self._position]
        key = "far_item_uncued" if context == "F" else "near_item"
        return {"position": self._position, "context": context,
                "prompt": self._graph.pairs[pair_id][key]["prompt_en"]}

    def commit(self, position: int):
        if position != self._position or self.prompt() is None:
            raise ValueError("Commit the currently administered item exactly once")
        self._position += 1
        return self.prompt()

    def _require_complete(self, pair_id):
        if self.prompt() is not None or (pair_id, "F") not in self._schedule:
            raise ValueError("Complete this diagnostic battery before feedback")

    def assessor_guide(self, pair_id):
        self._require_complete(pair_id)
        return self._graph.pairs[pair_id]["far_item_uncued"]["rubric"].copy()

    def score_observations(self, pair_id: str, observed):
        """Score a rater's checked behaviors, one point per supported criterion."""
        self._require_complete(pair_id)
        criteria = OBSERVATIONS[pair_id]
        checked = set(observed)
        if checked.difference(*criteria.values()):
            raise ValueError("Unknown observation for this case")
        ratings = {dim: len(checked.intersection(labels)) for dim, labels in criteria.items()}
        return self.feedback(pair_id, ratings)

    def feedback(self, pair_id: str, ratings: Mapping[str, int]):
        """A rater compares the response to each dimension's case-specific anchor.

        0 = absent or incorrect, 1 = partly supported, 2 = all elements supported.
        Feedback is released only after the full diagnostic has been administered.
        """
        self._require_complete(pair_id)
        if set(ratings) != set(RUBRIC_DIMENSIONS) or any(
            type(v) is not int or not 0 <= v <= 2 for v in ratings.values()
        ):
            raise ValueError("Rate each of the four dimensions separately from 0 to 2")
        pair = self._graph.pairs[pair_id]
        edge = self._graph.edges[pair["skill_family"]]
        followups = {
            "concept_selection": "Which framework explains the observations, and why?",
            "assumption_diagnosis": "Which condition would have to hold for your inference to work?",
            "method_adaptation": "How would your decision change if that condition failed?",
            "verification": "Which check would convince you that the revised approach works?",
        }
        rubric = pair["far_item_uncued"]["rubric"]
        return {"scoring_method": "human_anchored_ordinal",
                "dimensions": {key: {"score": ratings[key], "anchor": rubric[key],
                                     "follow_up": followups[key]} for key in RUBRIC_DIMENSIONS},
                "near_key_points": pair["near_item"]["key_points"],
                "assumption_delta": [d.model_dump() for d in edge.assumption_delta],
                "evidence": [e.model_dump() for e in edge.evidence]}
