# DeltaTransfer-Bench & Sequential EVSI Conference Ablation Report

> **Provenance:** `synthetic_ablation_and_executable_simulator` — All figures come from deterministic executable mathematical simulators (48 counterfactual tasks across 12 multi-major pathways) and synthetic learner ablation trajectories (2,500 paired episodes across 5 seeds). No real-student outcomes or employment forecasts are claimed.

## 1. DeltaTransfer-Bench: 48-Task Executable Counterfactual Evaluation (5 Majors × 12 Pathways × 4 Levels)

Seed `42`, mutation severity `1.0`, total executable tasks: `48`.

| Reference Policy | L0 Clean | L1 Single | L2 Compound | L3 Specificity | $\Delta_{\text{CF}} \downarrow$ | Abduction F1 | Repair Rate | Mean Process Reward |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `textbook_baseline` | 1.000 | 0.283 | 0.350 | 1.000 | +0.683 | 0.500 | 0.000 | 0.658 |
| `over_cautious_heuristic` | 0.283 | 0.998 | 0.636 | 0.000 | -0.534 | 0.417 | 0.667 | 0.550 |
| `surface_cue_heuristic` | 1.000 | 0.939 | 0.636 | 0.667 | +0.212 | 0.812 | 0.625 | 0.834 |
| `delta_transfer_neurosymbolic` | 1.000 | 0.998 | 0.999 | 1.000 | +0.001 | 1.000 | 1.000 | 0.999 |

### Per-Discipline Breakdown (`delta_transfer_neurosymbolic` vs `textbook_baseline`)

| Discipline | Textbook L0 | Textbook Mutated (L1/L2) | Textbook $\Delta_{\text{CF}}$ | Neuro-Symbolic Mutated | Neuro-Symbolic L3 Spec. | Neuro-Symbolic $\Delta_{\text{CF}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ds_math` | 1.000 | 0.317 | +0.683 | 0.999 | 1.000 | +0.001 |
| `cs_swe` | 1.000 | 0.317 | +0.683 | 1.000 | 1.000 | +0.000 |
| `econ_fin` | 1.000 | 0.317 | +0.683 | 0.996 | 1.000 | +0.004 |
| `ece_eng` | 1.000 | 0.317 | +0.683 | 1.000 | 1.000 | +0.000 |
| `bio_health` | 1.000 | 0.317 | +0.683 | 1.000 | 1.000 | +0.000 |

## 2. Sequential Loss-Aware Bayesian EVSI Ablation (2,500 Paired Synthetic Episodes, 5 Seeds)

Oracle-tuned entropy stopping threshold: `1.30 bits`.

| Diagnostic Policy | Mean Total Risk [95% CI] | Exact Model Risk | Terminal Loss | Probe Cost | Probes Used | Misdiagnosis Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `evsi_2step_lookahead` | 0.543 [0.519, 0.567] | 0.537 | 0.376 | 0.167 | 1.93 | 0.280 |
| `entropy_greedy_tuned` | 0.551 [0.526, 0.575] | 0.547 | 0.471 | 0.080 | 1.00 | 0.378 |
| `evsi_1step_myopic` | 0.551 [0.526, 0.575] | 0.547 | 0.471 | 0.080 | 1.00 | 0.378 |
| `near_first_fixed` | 0.656 [0.630, 0.681] | 0.639 | 0.456 | 0.200 | 2.00 | 0.324 |
| `always_drill_heuristic` | 0.700 [0.675, 0.726] | 0.695 | 0.700 | 0.000 | 0.00 | 0.552 |
| `random_probe` | 0.758 [0.732, 0.786] | 0.744 | 0.538 | 0.220 | 2.00 | 0.398 |
| `entropy_greedy` | 0.789 [0.765, 0.812] | 0.773 | 0.343 | 0.445 | 3.88 | 0.243 |

### Paired Comparisons (`evsi_2step_lookahead` minus baseline; negative = lower risk)

| Comparison | Mean Risk Diff [95% CI] | Risk Reduction (%) | Probes Saved | Wilcoxon p-value | Rank Direction |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `evsi_2step_lookahead_vs_entropy_greedy` | -0.2459 [-0.2652, -0.2270] | +31.18% | +1.95 | 1.430e-200 | `lower_risk` |
| `evsi_2step_lookahead_vs_entropy_greedy_tuned` | -0.0079 [-0.0256, +0.0100] | +1.43% | -0.93 | 2.133e-30 | `higher_risk` |
| `evsi_2step_lookahead_vs_near_first_fixed` | -0.1131 [-0.1363, -0.0889] | +17.24% | +0.07 | 6.470e-92 | `lower_risk` |
| `evsi_2step_lookahead_vs_always_drill_heuristic` | -0.1574 [-0.1934, -0.1234] | +22.48% | -1.93 | 5.968e-03 | `lower_risk` |
| `evsi_2step_lookahead_vs_evsi_1step_myopic` | -0.0079 [-0.0256, +0.0100] | +1.43% | -0.93 | 2.133e-30 | `higher_risk` |
| `evsi_2step_lookahead_vs_random_probe` | -0.2154 [-0.2475, -0.1854] | +28.41% | +0.07 | 2.809e-81 | `lower_risk` |

### Loss-Asymmetry Sensitivity Sweep (1,000 Paired Episodes per Ratio)

| Asymmetry Ratio $r$ | 2-Step EVSI Risk | Default Entropy Risk | Exact Gain vs Default | Oracle-Tuned Entropy Risk | Exact Gain vs Tuned |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.527 | 0.732 | +0.217 | 0.591 | +0.052 |
| 1.5 | 0.516 | 0.743 | +0.237 | 0.537 | +0.009 |
| 2.0 | 0.501 | 0.750 | +0.267 | 0.501 | +0.000 |
| 3.0 | 0.457 | 0.745 | +0.305 | 0.457 | +0.000 |

### Model-Misspecification & Prior-Shift Stress Test (Exact True-Model Risk)

| Perturbation $\delta$ | `evsi_2step_lookahead` | `evsi_1step_myopic` | `entropy_greedy_tuned` | `near_first_fixed` | 2-Step Misdiagnosis | 1-Step Misdiagnosis |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.537 | 0.547 | 0.547 | 0.639 | 0.275 | 0.378 |
| 0.05 | 0.619 | 0.624 | 0.624 | 0.706 | 0.335 | 0.436 |
| 0.10 | 0.697 | 0.697 | 0.697 | 0.763 | 0.394 | 0.492 |
| 0.15 | 0.770 | 0.765 | 0.765 | 0.812 | 0.451 | 0.546 |

### Methodological Limitations

- In the policy table, the paired comparisons and the loss-asymmetry sweep, learners answer from the same response model the policies assume. Only the misspecification stress test departs from it, and it covers one structured family of perturbations.
- Total risk is the objective the EVSI policies minimize. Their lower total risk is expected; the benchmark measures the size of the gap for these design assumptions.
- entropy_greedy stops at a fixed 0.65 bits. entropy_greedy_tuned searches a finite grid of thresholds with exact knowledge of the generating model; a finer grid or a different stopping rule could change its results.
- Pass probabilities, probe costs and decision losses are design assumptions, not estimates from learners.
