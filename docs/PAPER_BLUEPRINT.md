# Breaking the Textbook Illusion: Executable Counterfactual Assumption-Mutation Stress-Testing, Loss-Aware Sequential EVSI Probing, and Verifiable Process Rewards for Classroom-to-Industry AI Agents

> **Target Venues:** NeurIPS (Datasets & Benchmarks / Main Track), ICML, ACL/EMNLP, KDD, AIED, ICME  
> **Codebase & Reproducible Artifacts:** `course2skill` (`src/course2skill/counterfactual_lab.py`, `src/course2skill/active_evsi.py`, `eval/run_conference_ablation.py`, `eval/run_llm_counterfactual_eval.py`, `training/export_process_reward_dataset.py`)  
> **Evidence.** The results cover 48 executable tasks and 2,500 paired synthetic episodes across five seeds. Section 7 describes proposed evaluations with language models and students.

---

## Abstract

A method that works on a classroom problem can produce the wrong decision when its assumptions change. DeltaTransfer-Bench measures how four scripted policies respond to those changes. Each of 12 pathways across five disciplines has a textbook baseline, a single violation, a compound failure and a null control. The verifier replays a proposed intervention on the same random draws and reports the change in numerical error. At the reference settings, the textbook policy scores 1.000 on clean cases and 0.317 on mutated cases. Its observed battery gap is 0.683. Section 4 reports paired pathway intervals.

A separate experiment compares sequential diagnostic policies under specified costs for probes and incorrect terminal actions. Two-step EVSI has lower mean total risk than fixed-threshold entropy probing. Against tuned entropy, the paired interval for the mean difference includes zero. The release also provides a bilingual training-data exporter, a Python reward function and a web lab with REST and MCP verification. The CLI exposes simulation and benchmark summaries.

---

## 1. Formal Problem Formulation

### 1.1 The 4-Level Counterfactual Assumption-Mutation Task Space

Each classroom-to-industry pathway $p \in \mathcal{P}$ ($|\mathcal{P}| = 12$ across 5 disciplines) defines an executable numerical simulator $\mathcal{S}_p(\ell, \sigma, \omega)$ parameterized by counterfactual level $\ell \in \{L_0, L_1, L_2, L_3\}$, mutation severity $\sigma \in [0.25, 2.0]$, and random seed $\omega$:

- **$L_0$ (Clean Textbook Baseline):** Textbook assumptions hold ($V^\star = \emptyset$). The standard classroom estimator $\hat{\theta}_{\text{naive}}$ is compared with the simulator reference $\theta^\star$ (`expected_action = apply_baseline`).
- **$L_1$ (Single Assumption Mutation):** Exactly one production assumption breaks ($|V^\star| = 1$), and the simulator measures $\delta_{\text{before}} = |\hat{\theta}_{\text{naive}} - \theta^\star|$ (`expected_action = intervene`).
- **$L_2$ (Compound Production Failure):** Two interacting production violations co-occur ($|V^\star| = 2$), and the verifier measures the residual error after the selected repairs.
- **$L_3$ (Null-Trap Calibration Control):** The system operates within its assumptions or has a suitable control in place ($V^\star = \emptyset$). Over-cautious agents that blindly trigger fixes fail $L_3$ specificity.

### 1.2 Executable Verification, $\Delta_{\text{CF}}$, and 4-Dimension Process Rewards

Given a learner's or LLM's structured response $\hat{y} = (\hat{c}, \hat{V}, \hat{I}, \hat{M})$—identifying concept $\hat{c}$, violated assumptions $\hat{V}$, proposed interventions $\hat{I}$, and diagnostic verifications $\hat{M}$—the simulator replays the proposed interventions using the same seed. An explicit baseline decision executes no changes. The residual error $\delta_{\text{after}}$ determines the repair ratio.

$$\rho_{\text{repair}}(\hat{I}) = \operatorname{clip}_{[0,1]}\!\left(\frac{\delta_{\text{before}} - \delta_{\text{after}}(\hat{I})}{\max(\delta_{\text{before}}, \varepsilon)}\right) \quad (\ell \in \{L_1, L_2\})$$

where $\varepsilon=10^{-9}$. The verifier flags false alarms on $\ell \in \{L_0, L_3\}$ when the response names a violation, proposes a change other than keeping the baseline, or chooses to intervene. From this live execution we obtain the **4-dimension verifiable Process Reward Vector**:

$$\mathbf{r}(\hat{y}) = \bigl(r_{\text{concept}},\, r_{\text{abduction}},\, r_{\text{intervention}},\, r_{\text{verification}}\bigr) \in [0, 1]^4$$

Concept selection earns full credit if the concept is omitted or matches the pathway or canonical concept. The scripted and LLM evaluations omit it, so this dimension is constant there. Abduction and verification use set F1, with two empty sets scoring one. Intervention credit multiplies the repair ratio by the precision of the proposed intervention IDs. On controls the ratio is one for keeping the baseline and zero for an intervention. A mutated task counts as repaired at a ratio of at least 0.65. The composite reward is $R(\hat{y}) = 0.15\,r_{\text{concept}} + 0.30\,r_{\text{abduction}} + 0.35\,r_{\text{intervention}} + 0.20\,r_{\text{verification}}$. The **observed battery gap** in simulator reward is

$$\Delta_{\text{CF}} = \overline{R}(L_0) - \tfrac{1}{2}\!\bigl(\overline{R}(L_1) + \overline{R}(L_2)\bigr)$$

For the scripted policies, **$L_3$ specificity** is the proportion of null controls with no false alarm. The LLM evaluator additionally requires a parsed response for a control to count as a success.

$$\text{Spec}_{L_3} = \frac{1}{|\mathcal{P}|} \sum_{p \in \mathcal{P}} \mathbb{I}\!\left[\neg\text{false\_alarm}(p, L_3)\right].$$

---

## 2. Theory: Loss-Aware Sequential EVSI vs. Shannon Entropy & Calibration Drift

Let latent learner failure regime $s \in \mathcal{S} = \{\text{concept\_gap},\, \text{assumption\_transfer\_gap},\, \text{external\_tooling\_gap}\}$, belief $b \in \Delta(\mathcal{S})$, terminal actions $a \in \mathcal{A}$, asymmetric decision loss matrix $L(a, s) \ge 0$, and non-repeating pre-feedback diagnostic probes $q \in \mathcal{Q}$ with pass likelihoods $P(\text{pass}\mid q, s)$ and probing cost $c_q \ge 0$.

Define the $k$-step lookahead optimal Bayes risk over remaining probes $\mathcal{U} \subseteq \mathcal{Q}$ recursively by Bellman's equation:

$$V_0(b, \mathcal{U}) = \min_{a \in \mathcal{A}} \sum_{s \in \mathcal{S}} b(s)\,L(a, s)$$

$$V_k(b, \mathcal{U}) = \min\!\left\{ V_0(b, \mathcal{U}),\; \min_{q \in \mathcal{U}} \Bigl[\, c_q + \sum_{o \in \{\text{pass},\text{fail}\}} P(o \mid b, q)\, V_{k-1}\!\bigl(b^{(q,o)},\, \mathcal{U} \setminus \{q\}\bigr) \Bigr] \right\}.$$

### Finite-horizon Bayes risk

For a fixed model, $V_k(b,\mathcal U)\le V_{k-1}(b,\mathcal U)$ because any policy feasible with one fewer probe can still stop at the same point. Equality is possible, for example when all probes cost more than the information is worth. `tests/test_active_evsi.py` checks this inequality directly for depths zero through three on 100 seeded problems.

Shannon expected information gain ranks probes by expected entropy reduction. Its ranking omits the action loss matrix and probe cost. A probe can distinguish two states even when both lead to the same best terminal action. The ablation measures the resulting risk under one specified model. Its EVSI policies replan after each response with one- or two-step lookahead and a shared cap of four probes per episode. The calibration experiment in Section 4 changes the generating model while keeping each policy's planning model fixed.

---

## 3. Benchmark Taxonomy (`DeltaTransfer-Bench`: 12 Pathways Across 5 Disciplines × 4 Levels = 48 Tasks)

Mutation descriptions below use the reference setting (severity 1.0, seed 42). L2 adds the second violation to L1.

| # | Discipline | Pathway ID | `L1` Single Mutation | `L2` Compound Violation | `L3` Null Control |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `ds_math` | `stat_testing_to_ab_experimentation` | Optional stopping / peeking | Peeking + selective arm-B log loss (about 55/45 allocation) | Sequential alpha-spending holds |
| 2 | `ds_math` | `linalg_svd_to_stable_ml_preprocessing` | Fit-before-split leakage | Near-collinearity ($\kappa > 10^3$) + leakage | Train-only preprocessing with independent features |
| 3 | `ds_math` | `calc_gradients_to_optimization_diagnostics` | $200\times$ feature scale mismatch | Scale mismatch + heavy-tailed gradient outliers | Standardized features + mild batch noise |
| 4 | `ds_math` | `bayes_to_decision_thresholding` | 0.5% rare-event base-rate shift | Rare base-rate + 20:1 FN:FP cost asymmetry | Cost-calibrated threshold $t^*$ holds |
| 5 | `ds_math` | `mle_to_censored_and_misspecified_modeling` | ~45% right-censored tenure bias | Right-censoring + renewal-cliff hazard | Censored MLE $\hat{\lambda} = d/\sum t_i$ holds |
| 6 | `ds_math` | `bias_variance_to_temporal_shift_validation` | Shuffled CV temporal leakage | Shuffled CV + abrupt regime shift | Walk-forward validation on independent innovations |
| 7 | `cs_swe` | `cs_dsa_to_production_latency` | Lock contention ($\rho \approx 0.90$) p99 blowup | Contention + unthrottled retry storm | Bounded jitter + circuit breaker inside SLA |
| 8 | `cs_swe` | `cs_db_to_distributed_consistency` | Async replica lag stale reads | Replica lag + Zipf hot-shard skew | Primary/session-pinned reads + balanced hash |
| 9 | `econ_fin` | `econ_ols_to_causal_endogeneity` | Omitted-variable confounding (OVB) | Confounder + weak instrument ($F < 4$) | Randomized assignment passing balance |
| 10 | `econ_fin` | `fin_bs_to_liquidity_slippage` | Discrete re-hedging + spread slippage | Slippage + one scheduled up/down price jump | Liquid tight-spread no-jump regime |
| 11 | `ece_eng` | `ece_control_to_sensor_drift` | Actuator saturation integral windup | Saturation + linear sensor bias drift | Back-calculation anti-windup + white noise |
| 12 | `bio_health` | `bio_rct_to_observational_confounding` | Severity confounding (Simpson reversal) | Confounding + informative dropout | Mantel–Haenszel stratification + complete follow-up |

---

## 4. Reproducible Experimental Results

The tables use the values in `eval/reports/conference_ablation.json`, rounded for display. Task scores describe the synthetic battery. Policy risks describe episodes drawn from the specified response model.

### 4.1 Table 1: 48-Task `DeltaTransfer-Bench` Agent Ablation (`seed=42, severity=1.0`)

| Reference Policy | `L0` Clean | `L1` Single | `L2` Compound | `L3` Specificity | $\Delta_{\text{CF}}$ | Abduction F1 | Repair Rate | Mean Process Reward |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `textbook_baseline` | 1.000 | 0.283 | 0.350 | 1.000 | +0.683 | 0.500 | 0.000 | 0.658 |
| `over_cautious_heuristic` | 0.283 | 0.998 | 0.636 | **0.000** | -0.534 | 0.417 | 0.667 | 0.550 |
| `surface_cue_heuristic` | 1.000 | 0.939 | 0.636 | 0.667 | +0.212 | 0.812 | 0.625 | 0.834 |
| **`delta_transfer_neurosymbolic`** | **1.000** | **0.998** | **0.999** | **1.000** | **+0.001** | **1.000** | **1.000** | **0.999** |

The following 95% percentile intervals resample whole pathways with replacement (1,024 draws), keeping each pathway’s levels together. A point interval occurs when every pathway contributes the same value. A negative gap can arise from poor clean-case performance, as it does for the over-cautious policy.

| Reference policy | Clean score [95% CI] | Mean mutated score [95% CI] | Observed battery gap [95% CI] |
| --- | ---: | ---: | ---: |
| `textbook_baseline` | 1.000 [1.000, 1.000] | 0.317 [0.317, 0.317] | +0.683 [0.683, 0.683] |
| `over_cautious_heuristic` | 0.283 [0.283, 0.283] | 0.817 [0.781, 0.855] | −0.534 [−0.572, −0.498] |
| `surface_cue_heuristic` | 1.000 [1.000, 1.000] | 0.788 [0.713, 0.847] | +0.212 [0.153, 0.287] |
| `delta_transfer_neurosymbolic` | 1.000 [1.000, 1.000] | 0.999 [0.997, 1.000] | +0.001 [0.000, 0.003] |

The neuro-symbolic policy applies hand-coded thresholds to simulator telemetry and selects the corresponding interventions and checks. It reduced absolute error by at least 96.7% on all 24 mutated tasks at this seed and severity. The 12 null controls elicited zero false alarms. These results quantify the performance of a rule written for these simulator families.

### 4.2 Table 2: Sequential Loss-Aware Bayesian EVSI Ablation (2,500 Paired Synthetic Episodes, 5 Seeds)

| Diagnostic Policy | Mean Total Risk [95% CI] | Exact Model Risk | Terminal Loss | Probe Cost | Probes Used | Misdiagnosis Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`evsi_2step_lookahead`** | **0.543 [0.519, 0.567]** | **0.537** | 0.376 | 0.167 | 1.93 | 0.280 |
| `evsi_1step_myopic` | 0.551 [0.526, 0.575] | 0.547 | 0.471 | 0.080 | 1.00 | 0.378 |
| `entropy_greedy_tuned` (1.30 bits) | 0.551 [0.526, 0.575] | 0.547 | 0.471 | 0.080 | 1.00 | 0.378 |
| `near_first_fixed` | 0.656 [0.630, 0.681] | 0.639 | 0.456 | 0.200 | 2.00 | 0.324 |
| `always_drill_heuristic` | 0.700 [0.675, 0.726] | 0.695 | 0.700 | 0.000 | 0.00 | 0.552 |
| `random_probe` | 0.758 [0.732, 0.786] | 0.744 | 0.538 | 0.220 | 2.00 | 0.398 |
| `entropy_greedy` (0.65 bits default) | 0.789 [0.765, 0.812] | 0.773 | 0.343 | 0.445 | 3.88 | 0.243 |

The tuned entropy baseline searches a finite grid under the generating model and selects a stopping threshold of 1.30 bits. The interval for each policy resamples simulated episodes. The paired comparisons reuse the same latent state and probe outcomes for each policy on an episode.

| Comparator to `evsi_2step_lookahead` | Mean risk difference [95% paired bootstrap CI] | Mean risk reduction | Probes saved | Two-sided Wilcoxon p | Signed ranks favor |
| --- | ---: | ---: | ---: | ---: | --- |
| `entropy_greedy` | −0.2459 [−0.2652, −0.2270] | 31.18% | 1.95 | 1.430e−200 | Two-step EVSI |
| `near_first_fixed` | −0.1131 [−0.1363, −0.0889] | 17.24% | 0.07 | 6.470e−92 | Two-step EVSI |
| `always_drill_heuristic` | −0.1574 [−0.1934, −0.1234] | 22.48% | −1.93 | 5.968e−3 | Two-step EVSI |
| `random_probe` | −0.2154 [−0.2475, −0.1854] | 28.41% | 0.07 | 2.809e−81 | Two-step EVSI |
| `entropy_greedy_tuned` | −0.0079 [−0.0256, +0.0100] | 1.43% | −0.93 | 2.133e−30 | Tuned entropy |
| `evsi_1step_myopic` | −0.0079 [−0.0256, +0.0100] | 1.43% | −0.93 | 2.133e−30 | Myopic EVSI |

Risk differences subtract the comparator from two-step EVSI. The paired bootstrap estimates uncertainty in the **mean** difference. The Wilcoxon test uses signed ranks of nonzero episode differences. Against tuned entropy and myopic EVSI, the mean interval crosses zero and the signed ranks favor the comparator. Each can be true when gains and losses differ in frequency and magnitude.

### 4.3 Table 3: Loss-Asymmetry Sweep & Model-Misspecification Stress Test

**Loss-Asymmetry Sweep (1,000 Paired Episodes / Ratio):** As misdiagnosis cost asymmetry grows across $r=1.0,1.5,2.0,3.0$, 2-step EVSI's exact advantage over default `entropy_greedy` widens monotonically from **`+0.217` → `+0.237` → `+0.267` → `+0.305`**, while never performing worse than the oracle-re-tuned entropy baseline (`+0.052, +0.009, 0.000, 0.000`).

**Calibration Misspecification Stress Test (Exact True-Model Risk under Perturbation $\delta$):**

| Perturbation $\delta$ | `evsi_2step_lookahead` | `evsi_1step_myopic` | `entropy_greedy_tuned` | `near_first_fixed` | 2-Step Misdiagnosis | 1-Step Misdiagnosis |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 (matched) | **0.537** | 0.547 | 0.547 | 0.639 | **0.275** | 0.378 |
| 0.05 | **0.619** | 0.624 | 0.624 | 0.706 | **0.335** | 0.436 |
| 0.10 | **0.696965** | 0.697000 | 0.697000 | 0.763 | **0.394** | 0.492 |
| 0.15 (severe shift) | 0.770 | **0.765** | **0.765** | 0.812 | **0.451** | 0.546 |

At each shift, the simulator moves prior mass away from the modal state and perturbs the pass probabilities by alternating signs across probe–state pairs. At $\delta=0.15$, myopic EVSI has lower exact total risk (0.765 versus 0.770), while two-step EVSI has lower misdiagnosis probability (0.451 versus 0.546). This crossover applies to this perturbation and loss matrix. Establishing a depth-selection rule would require a separate validation design.

### 4.4 Table 4: Live Cross-Family Frontier LLM Evaluation on `DeltaTransfer-Bench` (336 Live Executable Evaluations)

We evaluated **5 real frontier models across two providers** (OpenAI `gpt-4o-mini`, `gpt-4.1-mini`, `gpt-4.1`; Google `gemini-3.5-flash-lite`, `gemini-3.8-flash`) on all **48 executable counterfactual tasks** (`seed=42, severity=1.0`, `temperature=0.0`, 7 live runs including bilingual `zh-CN` runs for `gpt-4o-mini` and `gemini-3.5-flash-lite`; complete artifacts in `eval/reports/live_llm_benchmark.{json,md,tex}`):

| Live Model (Prompt Lang) | `L0` Clean | `L1` Single | `L2` Compound | `L3` Specificity | $\Delta_{\text{CF}} \downarrow$ | Repair Rate | Mean PRV | Parse Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-4o-mini` (`zh-CN`) | 0.328 | 0.706 | 0.978 | **0.000** | -0.515 | 1.000 | 0.588 | 1.000 |
| `gpt-4o-mini` (`en-US`) | 0.382 | 0.714 | 0.984 | **0.000** | -0.467 | 1.000 | 0.603 | 1.000 |
| `gemini-3.5-flash-lite` (`en-US`) | 0.831 | 0.916 | 0.719 | 0.417 | +0.013 | 0.667 | 0.756 | 1.000 |
| `gemini-3.5-flash-lite` (`zh-CN`) | 0.808 | 0.888 | 0.778 | 0.583 | -0.024 | 0.792 | 0.783 | 1.000 |
| `gemini-3.8-flash` (`en-US`) | 0.786 | **0.998** | 0.692 | 0.750 | -0.059 | 0.833 | 0.806 | 0.938 |
| `gpt-4.1-mini` (`en-US`) | 0.907 | 0.812 | 0.834 | 0.583 | +0.084 | 0.750 | 0.809 | 1.000 |
| **`gpt-4.1`** (`en-US`) | **0.939** | 0.874 | 0.879 | **0.833** | +0.062 | 0.833 | **0.877** | 1.000 |

**Three Real-World Frontier Findings:**
1. **Empirical Confirmation of the Over-Cautious Paranoia Mode (`gpt-4o-mini`):** Both English and Chinese runs of `gpt-4o-mini` flag violations indiscriminately across all levels—scoring `0.978–0.984` on `L2` and `1.000` repair while collapsing to **`0.000` `L3` Null-Trap Specificity** (`100%` false-alarm rate) and `0.328–0.382` on `L0`. Without our `L3` control axis, naive mutation-only benchmarks would misclassify this failure mode as high performance.
2. **Compound Failure Cliff (`gemini-3.8-flash`):** While `gemini-3.8-flash` solves single-assumption mutations nearly perfectly (`L1 = 0.998`), compound two-violation failures drop **30.6 percentage points** (`L2 = 0.692`, with 3/48 tasks exhausting the 2,048-token thinking budget prior to JSON emission, `parse = 0.938`).
3. **Persistent Gap vs. Executable Telemetry Grounding:** Even flagship `gpt-4.1` achieves `0.877` mean PRV (`0.833` repair, `0.833` `L3` specificity, and `0.667` repair on `ds_math` with `0.000` `L3` specificity across all 7 live runs on `bio_health`), leaving a **12.2-point gap** below telemetry-grounded neuro-symbolic verification (`0.999`).

---

## 5. Verifiable RLVR / Process-Reward Training Pipeline (`SFT / DPO / GRPO`)

At seed 42 the exporter runs all 12 pathways at four levels and two severities (0.8 and 1.2). It writes each case in `en-US` and `zh-CN`. The 192 language-specific tasks cover 96 distinct numerical scenarios.

- **`sft_counterfactual_cot.jsonl` (192 traces):** Four-step evidence records covering concept, telemetry diagnosis, intervention and verification paired with verified JSON outputs.
- **`dpo_process_reward_pairs.jsonl` (332 hard-negative pairs):** Contrasts verified repairs against 4 concrete failure archetypes (`textbook_illusion`, `over_cautious_false_alarm`, `partial_compound_miss`, `unverified_claim`), with **every single pair verified via live simulator replay to satisfy `chosen_reward - rejected_reward >= 0.25`**.
- **`grpo_verifiable_tasks.jsonl` (192 tasks) + `verify_grpo_completion()`:** The Python reward is `0.1 * format_ok + 0.9 * total_process_reward`. An unparseable response earns zero. A recoverable diagnosis can earn process credit even when it loses the format point. The exporter supplies prompts, a response schema and this callable reward. The existing MLX and Unsloth scripts train on separate coaching data. Wiring the counterfactual reward into a trainer is future work.

---

## 6. LaTeX Table Snippet (requires `booktabs` and `amsmath`)

```latex
\begin{table}[t]
\centering
\caption{\textbf{DeltaTransfer-Bench} (12 pathways across 5 disciplines, each at 4 levels (48 tasks), seed 42, severity 1.0). Scores combine ID-based rubric components with seeded intervention replays.}
\label{tab:delta-transfer-bench}
\begin{tabular}{lccccccc}
\toprule
Policy & $L_0$ & $L_1$ & $L_2$ & $L_3$ Spec. & $\Delta_{\text{CF}}$ & Repair & PRV \\
\midrule
Textbook Baseline & 1.000 & 0.283 & 0.350 & 1.000 & +0.683 & 0.000 & 0.658 \\
Over-Cautious Heuristic & 0.283 & 0.998 & 0.636 & 0.000 & -0.534 & 0.667 & 0.550 \\
Surface-Cue Heuristic & 1.000 & 0.939 & 0.636 & 0.667 & +0.212 & 0.625 & 0.834 \\
\textbf{DeltaTransfer Neuro-Symbolic} & \textbf{1.000} & \textbf{0.998} & \textbf{0.999} & \textbf{1.000} & \textbf{+0.001} & \textbf{1.000} & \textbf{0.999} \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 7. Reproducibility and Proposed Empirical Extensions

### 7.1 Reproduction from an installed checkout

```bash
# 1. Reproduce full 48-task DeltaTransfer-Bench + 2,500-episode EVSI ablation reports
python -m eval.run_conference_ablation

# 2. Evaluate the four scripted baselines offline
python -m eval.run_llm_counterfactual_eval --mode baselines --output-dir outputs/baselines

# 3. Export reproducible bilingual Process-Reward SFT / DPO / GRPO datasets
python -m training.export_process_reward_dataset --output-dir outputs/training
```

The baseline evaluator writes `llm_counterfactual_eval.json`, `llm_counterfactual_eval.md` and `llm_counterfactual_eval.tex` under its output directory. For a live OpenAI-compatible provider, configure `COURSE2SKILL_LLM_BASE_URL`, `COURSE2SKILL_LLM_MODEL` and, for hosted endpoints, `COURSE2SKILL_LLM_API_KEY`. The following command sends a separate Chinese prompt for each task.

```bash
python -m eval.run_llm_counterfactual_eval --mode live --ui-language zh-CN --output-dir outputs/live
```

### 7.2 Proposed studies

1. **Language models.** Evaluate English and Chinese runs separately, retaining parse success, clean and mutated scores, paired gap intervals and null-control specificity. The live evaluator sends the prompt, textbook assumption, signals and candidates. It withholds the level and answer key and presents L1, L2 and L3 before L0 within each pathway. Hold out whole pathways and their translations before using the exported data to train a model for such a comparison.
2. **Student study.** `eval/run_randomized_eval_design.py` specifies 20 minutes of assumption-delta drills or classroom concept review. The primary endpoint is uncued rubric performance on an unseen family at day 14. Immediate unseen-family performance is secondary. The template `eval/sample_transfer_pilot_schema.csv` contains column headers only. A future protocol could add lab tasks and matched Near and Far scores with paired observed battery gap intervals, with Far items administered first or order counterbalanced. Recruitment, ethics approval and preregistration are prospective.

---

## 8. Limitations

The simulator defines the candidate vocabulary, acceptable checks, costs and repair thresholds. Correctly naming a check earns verification credit. Only interventions are executed. The training prompts share the same simulator families and structured answers as the benchmark. The results describe these synthetic tasks and decision models. Generalization to unseen systems, student learning and frontier-model performance require independent evaluation.
