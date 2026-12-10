"""Reproducible conference ablation runner for DeltaTransfer-Bench and Sequential EVSI.

Produces checked-in JSON and Markdown reports under ``eval/reports/conference_ablation.*``
strictly tagged as synthetic simulation and executable counterfactual evaluation
(never real-student pilot data).
"""

from __future__ import annotations

import json
from pathlib import Path

from course2skill.active_evsi import run_evsi_policy_ablation
from course2skill.counterfactual_lab import benchmark_reference_agents

HERE = Path(__file__).resolve().parent
REPORT_DIR = HERE / "reports"
JSON_PATH = REPORT_DIR / "conference_ablation.json"
MD_PATH = REPORT_DIR / "conference_ablation.md"


def run_ablation(*, severity: float = 1.0, seed: int = 42) -> dict:
    """Run both executable 48-task DeltaTransfer-Bench and 2,500-episode Sequential EVSI ablations."""
    counterfactual = benchmark_reference_agents(severity=severity, seed=seed)
    evsi = run_evsi_policy_ablation()
    return {
        "schema_version": "1.0.0",
        "provenance": "synthetic_ablation_and_executable_simulator",
        "epistemic_notice": (
            "All figures come from deterministic executable mathematical simulators (48 counterfactual "
            "tasks across 12 multi-major pathways) and synthetic learner ablation trajectories (2,500 "
            "paired episodes across 5 seeds). No real-student outcomes or employment forecasts are claimed."
        ),
        "counterfactual_benchmark": counterfactual,
        "sequential_evsi_ablation": evsi,
    }


def render_markdown(payload: dict) -> str:
    """Render publication-ready Markdown and LaTeX tables from the unified ablation payload."""
    cf = payload["counterfactual_benchmark"]
    evsi = payload["sequential_evsi_ablation"]
    lines = [
        "# DeltaTransfer-Bench & Sequential EVSI Conference Ablation Report",
        "",
        f"> **Provenance:** `{payload['provenance']}` — {payload['epistemic_notice']}",
        "",
        "## 1. DeltaTransfer-Bench: 48-Task Executable Counterfactual Evaluation (5 Majors × 12 Pathways × 4 Levels)",
        "",
        f"Seed `{cf['seed']}`, mutation severity `{cf['severity']}`, total executable tasks: `{cf['task_count']}`.",
        "",
        "| Reference Policy | L0 Clean | L1 Single | L2 Compound | L3 Specificity | $\\Delta_{\\text{CF}} \\downarrow$ | Abduction F1 | Repair Rate | Mean Process Reward |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in cf["agents"].items():
        lines.append(
            f"| `{name}` | {row['L0_score']:.3f} | {row['L1_score']:.3f} | {row['L2_score']:.3f} | "
            f"{row['L3_specificity']:.3f} | {row['delta_cf']:+.3f} | {row['abduction_f1']:.3f} | "
            f"{row['intervention_repair_rate']:.3f} | {row['mean_process_reward']:.3f} |"
        )

    lines += [
        "",
        "### Per-Discipline Breakdown (`delta_transfer_neurosymbolic` vs `textbook_baseline`)",
        "",
        "| Discipline | Textbook L0 | Textbook Mutated (L1/L2) | Textbook $\\Delta_{\\text{CF}}$ | Neuro-Symbolic Mutated | Neuro-Symbolic L3 Spec. | Neuro-Symbolic $\\Delta_{\\text{CF}}$ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for disc, block in cf["per_discipline"].items():
        tb = block["textbook_baseline"]
        ns = block["delta_transfer_neurosymbolic"]
        lines.append(
            f"| `{disc}` | {tb['L0_score']:.3f} | {tb['mean_mutated_score']:.3f} | {tb['delta_cf']:+.3f} | "
            f"{ns['mean_mutated_score']:.3f} | {ns['L3_specificity']:.3f} | {ns['delta_cf']:+.3f} |"
        )

    lines += [
        "",
        "## 2. Sequential Loss-Aware Bayesian EVSI Ablation (2,500 Paired Synthetic Episodes, 5 Seeds)",
        "",
        f"Oracle-tuned entropy stopping threshold: `{evsi['entropy_threshold_tuning']['selected_threshold_bits']:.2f} bits`.",
        "",
        "| Diagnostic Policy | Mean Total Risk [95% CI] | Exact Model Risk | Terminal Loss | Probe Cost | Probes Used | Misdiagnosis Rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in evsi["policies_ranked_by_mean_total_risk"]:
        p = evsi["policies"][name]
        lo, hi = p["total_risk_ci95"]
        lines.append(
            f"| `{name}` | {p['mean_total_risk']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{p['model_exact']['expected_total_risk']:.3f} | {p['mean_terminal_loss']:.3f} | "
            f"{p['mean_probe_cost']:.3f} | {p['mean_probes_used']:.2f} | {p['misdiagnosis_rate']:.3f} |"
        )

    lines += [
        "",
        "### Paired Comparisons (`evsi_2step_lookahead` minus baseline; negative = lower risk)",
        "",
        "| Comparison | Mean Risk Diff [95% CI] | Risk Reduction (%) | Probes Saved | Wilcoxon p-value | Rank Direction |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for comp_name, row in evsi["paired_comparisons"].items():
        lo, hi = row["paired_bootstrap_ci95"]
        lines.append(
            f"| `{comp_name}` | {row['mean_risk_difference']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"{row['risk_reduction_pct']:+.2f}% | {row['probes_saved']:+.2f} | "
            f"{row['wilcoxon_p_value']:.3e} | `{row['wilcoxon_rank_direction']}` |"
        )

    lines += [
        "",
        "### Loss-Asymmetry Sensitivity Sweep (1,000 Paired Episodes per Ratio)",
        "",
        "| Asymmetry Ratio $r$ | 2-Step EVSI Risk | Default Entropy Risk | Exact Gain vs Default | Oracle-Tuned Entropy Risk | Exact Gain vs Tuned |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in evsi["loss_asymmetry_sweep"]["rows"]:
        lines.append(
            f"| {row['asymmetry_ratio']:.1f} | {row['evsi_2step_lookahead_mean_total_risk']:.3f} | "
            f"{row['entropy_greedy_mean_total_risk']:.3f} | {row['model_exact_evsi_advantage_abs']:+.3f} | "
            f"{row['entropy_greedy_tuned_mean_total_risk']:.3f} | "
            f"{row['model_exact_evsi_advantage_vs_tuned_abs']:+.3f} |"
        )

    ms = evsi["misspecification_stress_test"]["summary"]
    lines += [
        "",
        "### Model-Misspecification & Prior-Shift Stress Test (Exact True-Model Risk)",
        "",
        "| Perturbation $\\delta$ | `evsi_2step_lookahead` | `evsi_1step_myopic` | `entropy_greedy_tuned` | `near_first_fixed` | 2-Step Misdiagnosis | 1-Step Misdiagnosis |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for idx, shift in enumerate(ms["shifts"]):
        ex = ms["true_model_exact_expected_total_risk"]
        md = ms["true_model_exact_misdiagnosis_probability"]
        lines.append(
            f"| {shift:.2f} | {ex['evsi_2step_lookahead'][idx]:.3f} | {ex['evsi_1step_myopic'][idx]:.3f} | "
            f"{ex['entropy_greedy_tuned'][idx]:.3f} | {ex['near_first_fixed'][idx]:.3f} | "
            f"{md['evsi_2step_lookahead'][idx]:.3f} | {md['evsi_1step_myopic'][idx]:.3f} |"
        )

    lines += [
        "",
        "### Methodological Limitations",
        "",
        *[f"- {item}" for item in evsi["limitations"]],
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    payload = run_ablation()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    md = render_markdown(payload)
    MD_PATH.write_text(md, encoding="utf-8", newline="\n")
    print(f"Wrote {JSON_PATH} and {MD_PATH}")


if __name__ == "__main__":
    main()
