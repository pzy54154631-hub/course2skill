# Course2Skill — v1.0 Deep Engineering, Far-Transfer Modeling & Evaluation Specification

> **Repository:** `course2skill` (Stage 3 of the 3-Repo Open-Source Ecosystem: `TransferFit` → `SyllabusGuard` → `Course2Skill`)
> **Tagline:** Classroom-to-Industry Far-Transfer Graph, Assumption-Delta Drills & Technical Communication Lab for US STEM/DS Undergraduates (with Pluggable International Recruiting Overlays)
> **Core Research Question (APPM / Data Science):**
> *How large is the observed classroom-to-industry far-transfer gap ($\Delta_{\text{transfer}}$) across core undergraduate STEM/DS concepts, and do explicit assumption-delta far-transfer drills improve uncued applied diagnosis beyond time-matched classroom concept review?*
> **Physical Noninterference Principle:** `Course2Skill` operates strictly on **public, independently sourced industry scenarios and coarse canonical concept IDs**. It **never** ingests graded homework, course assignment files, student submissions, or classroom BKT mastery scores—making Course-to-Career noninterference an architectural and physical guarantee.

---

## 1. Repository Layout

```text
course2skill/
├── pyproject.toml
├── AGENTS.md
├── CLAUDE.md
├── PROJECT_SPEC.md
├── schemas/
│   ├── transfer_graph.schema.json            # Strict schema for CourseConcept -> IndustrySkill -> TargetRole + assumption_delta[]
│   └── public_concept_handoff.schema.json    # Strict allowlist mirror for optional import from SyllabusGuard
├── community/
│   ├── transfer_graph/
│   │   └── appm_ds_skills.json               # 6 flagship APPM/DS far-transfer families with 5-tuple assumption_delta[]
│   └── overlays/
│       └── intl_us_recruiting.json           # Already created: Optional International Overlay (Aug-Oct calendar, CPT/OPT Q&A, STAR/outreach)
├── src/
│   └── course2skill/
│       ├── __init__.py
│       ├── evidence.py                       # Shared EvidenceRecord & DecisionTrace contract
│       ├── schemas.py                        # Pydantic models: TransferEdge, AssumptionDelta, TransferResponseEvent, PublicConceptHandoff
│       ├── graph_engine.py                   # Loads & validates CourseConcept -> IndustrySkill -> TargetRole graph + syllabus-topic mapper
│       ├── transfer_models.py                # Context-specific Near (N) vs Far (F) PFA/BKT + observed battery transfer gap Delta_transfer
│       ├── evsi.py                           # EVSI pre-feedback probe selector (near concept probe vs far assumption-delta probe vs terminal external-gap action)
│       ├── drill_engine.py                   # Uncued Far-Transfer Socratic Case Drills (4-dim rubric: concept_selection, assumption_diagnosis, method_adaptation, verification)
│       ├── comm_coach.py                     # 3 universal templates (Tech Interview Follow-Up, Decision-First Stakeholder, Standup/PR Disagreement) + pluggable Intl Overlay
│       ├── llm_client.py                     # OpenAI-compatible client (OpenAI/DeepSeek/Gemini/Ollama) + Deterministic Offline Demo Engine
│       ├── api.py                            # FastAPI REST API + static Web SPA host
│       ├── mcp_server.py                     # Stdio JSON-RPC 2.0 MCP Server (lookup_assumption_deltas, run_far_transfer_probe, compute_transfer_gap)
│       └── cli.py                            # Typer CLI: map-course, drill, evaluate-gap, serve, mcp
├── web/                                      # Clean zero-build SPA ("Explore Graph -> Diagnose Transfer Gap -> Practice Interview/Workplace")
│   ├── index.html
│   ├── styles.css
│   └── app.js                                # Interactive Transfer Graph Explorer, Assumption-Delta Cards, Uncued Drill Sandbox, Near/Far Gap Plot, Intl Overlay Toggle
├── eval/
│   ├── datasets/
│   │   ├── transfer_diagnostic_pairs.json    # 6 matched classroom and applied pairs across 6 APPM/DS skill families
│   │   └── synthetic_transfer_logs.json      # Held-out learner trajectories for Near/Far PFA vs single-context baseline benchmark
│   ├── run_transfer_benchmark.py             # Compares single-context PFA vs context-specific Near/Far PFA; reports Delta_transfer CIs & order-effect checks
│   ├── run_randomized_eval_design.py         # Power calculation + randomized drill-vs-concept-review analysis pipeline (zero fake pilot data!)
│   └── sample_transfer_pilot_schema.csv      # Template schema for future real-student randomized transfer study
├── tests/
│   ├── test_graph_engine.py
│   ├── test_transfer_models.py
│   ├── test_evsi_selector.py
│   ├── test_drill_and_comm_coach.py
│   ├── test_public_handoff_isolation.py      # Rejects homework/grades/BKT mastery/traits/GPA/visa fields strictly
│   ├── test_mcp_server.py
│   └── test_api.py
├── .github/workflows/ci.yml
├── CONTRIBUTING.md                           # Guide for students/engineers to PR new CourseConcept -> IndustrySkill edges (CS, Econ, EE, etc.)
├── LICENSE                                   # MIT
├── README.md                                 # English-first README targeting ALL US STEM/DS undergrads + Model Card
└── README.zh-CN.md
```

---

## 2. Core Mathematical, Cognitive & Product Specifications

### 2.1 Testable Curriculum-to-Industry Transfer Graph (`graph_engine.py`)

Grounded in the classic **Barnett & Ceci (2002) Near/Far Transfer Taxonomy**—defining *far transfer* by explicit structural shifts in **context, representation, and required strategy**, not merely slapping an industry cover story onto a textbook problem:

- **Graph Structure:** `CourseConcept` $\to$ `IndustrySkill` $\to$ `TargetRole`
  - Every edge carries explicit 5-tuple **`assumption_delta[]`**:
    `(textbook_assumption, production_violation, detection_method, consequence, justified_response)`
  - Every edge carries `transfer_type` (`near | far`), `diagnostic_pair_ids[]`, cited `evidence[]`, and `status` (`proposed | expert_reviewed | empirically_tested`).
  - Explicitly distinguishes **role relevance** from **employment readiness** (never outputs fake "78% job-ready" scores!).
- **Six flagship APPM/DS skill families** are defined in `community/transfer_graph/appm_ds_skills.json`.
  1. **Hypothesis Testing & Power (`STAT 3100/3400`) $\to$ Online Experimentation Diagnosis (`DS`)**: fixed-horizon i.i.d. $\to$ peeking, SRM (Sample Ratio Mismatch), clustered users; distinguishing invalid inference from underpowered experiments.
  2. **SVD, Conditioning & Projection (`APPM 2360`) $\to$ Stable Estimation & Leakage-Safe Preprocessing (`DS / MLE`)**: exact full-rank static matrices $\to$ near-collinearity/condition number & fit-before-split PCA/scaler data leakage.
  3. **Multivariable Gradients & Taylor Error (`APPM 1350/2350`) $\to$ Optimization Stability & Heavy-Tail Diagnostics (`MLE / Quant`)**: globally smooth deterministic functions $\to$ high-variance stochastic gradients, unscaled features & local linearization breakdown under market/tail shocks.
  4. **Bayes’ Rule → Cost-Sensitive Fraud Decisions.** Reconstruct alert precision at live prevalence and choose a blocking threshold from the costs of false blocks and missed fraud.
  5. **Maximum Likelihood Estimation → Survival Modeling.** Include active subscriptions in the likelihood and check the fitted hazard against renewal-day cancellations.
  6. **Bias–Variance Tradeoff → Time-Series Validation.** Compare model capacity at historical forecast origins with mature outcomes and check performance after demand shifts.
- **External Skill Gap Detection:** When an `IndustrySkill` lists evidenced `external_prerequisites[]` outside standard math/stat syllabi (e.g., SQL event aggregation, `scikit-learn` Pipeline cross-validation), `Course2Skill` surfaces them transparently as external prerequisites rather than pretending coursework covers them.

### 2.2 Measuring the Classroom-to-Industry Transfer Gap ($\Delta_{\text{transfer}}$)

- **Context-Specific PFA / BKT (`transfer_models.py`):** Maintain separate Near ($h = N$, classroom) and Far ($h = F$, uncued industry/interview) competency states:
  $$\operatorname{logit} p_{ij} = \beta_{c,h} + \gamma_{c,h} S_{ic,h} + \rho_{c,h} F_{ic,h} - b_j, \qquad h \in \{N, F\}$$
  - Counts $S_{ic,h}, F_{ic,h}$ include **prior responses only** (strict temporal split, zero lookahead).
  - **NEVER initialize Far mastery ($F$) from Near classroom mastery ($N$)!** Any cross-context coupling must be empirically tested against held-out data.
- **Battery-Specific Observed Transfer Gap:** For prespecified matched item families where **Far uncued items are administered BEFORE Near textbook items** (or in randomized counterbalanced order so textbook phrasing does not cue the intended method!):
  $$\Delta_{\text{transfer}, i} = \sum_j w_j \big[p_i(N_j) - p_i(F_j)\big]$$
  - Always report **uncertainty intervals AND both absolute Near ($N$) and Far ($F$) performance** (a shrinking gap alone proves nothing if classroom performance deteriorates!).
  - Until item difficulties $b_j$ are empirically calibrated via an anchored design, label this metric strictly as an **observed battery transfer gap**.
- **4-Dimension Applied Rubric (Scored Independently):**
  1. `concept_selection` — recognizing which mathematical framework applies without textbook cues;
  2. `assumption_diagnosis` — pinpointing which textbook assumption broke in production;
  3. `method_adaptation` — proposing a statistically valid production remedy;
  4. `verification` — stating concrete diagnostic checks/tests before shipping.

### 2.3 EVSI Bottleneck Probe Selector (`evsi.py` — Shared Spine Across All 3 Repos)

$$\operatorname{EVSI}(d) = \min_a \mathbb{E}_b L(a, z) - \mathbb{E}_o\!\left[\min_a \mathbb{E}_{b \mid o, d} L(a, z)\right] - c(d)$$

- Candidate **information-gathering probes $d$**: a pre-feedback classroom concept probe ($N$) vs an assumption-delta far-transfer probe ($F$).
- Candidate **terminal actions $a$**: targeted concept review, targeted assumption-delta drill, or recommending an external prerequisite resource when an evidenced gap lies outside the curriculum graph (never confusing a terminal recommendation with information acquisition, and never fabricating external training effect sizes).

### 2.4 Universal Communication Coach + Pluggable International Recruiting Overlay (`comm_coach.py`)

- **Curb-Cut Universal Core (Usable by ALL US Undergrads in English-only mode):**
  1. **Technical Interview Follow-Up Drill:** Socratic deep-dive testing whether the student can defend assumptions under live interviewer pushback.
  2. **Decision-First Non-Technical Stakeholder Explanation.** Lead with a decision, such as delaying a dashboard launch until the revenue tile counts refunds correctly.
  3. **Workplace Standup & PR Review / Polite Disagreement.** Explain a blocker, identify its owner, and ground a code-review comment in a concrete check. Users choose directness and formality. Technical standards stay the same across overlays.
- **Optional Pluggable International Overlay (`community/overlays/intl_us_recruiting.json`):**
  - Modifies communication/language support ONLY—**never alters technical competence standards**.
  - Covers: ① **Aug–Oct compressed US recruiting-calendar radar** (alerting newly arrived international/transfer students 9–10 months ahead of summer internships); ② **DSO-anchored CPT / 12+24-month STEM OPT recruiter communication drills** (explicit non-legal-advice disclaimer, linking to official USCIS/ISSS resources); ③ **High-context $\to$ individual-impact STAR framing & US cold-outreach/coffee-chat templates**; ④ Optional bilingual terminology toggles.

### 2.5 Physical Noninterference & Strict Public Handoff (`public_concept_handoff.schema.json`)

- Optionally imports ONLY a tiny allowlisted JSON payload from `SyllabusGuard`:
  `schema_version`, `created_at`, `concept_ids[]`, `ui_language`, `bilingual_mode`, `target_roles[]`, `international_overlay_enabled`.
- **Hard-rejects (`additionalProperties: false`):** homework prompts, syllabus text, student submissions, grades, BKT mastery states, Big Five traits, GPA, finances, visa status, or school lists.

---

## 3. Evaluation & Verification Criteria

1. `pytest -q` passes 100% across all 7 test modules (graph schema & 5-tuple completeness, Near/Far PFA temporal split & no-leakage invariants, EVSI non-negativity before probe cost, 4-dimension rubric separation, strict allowlist rejection of homework/grades/BKT/traits, MCP stdio JSON-RPC, FastAPI REST API).
2. `python -m eval.run_transfer_benchmark` runs cleanly offline comparing single-context PFA vs context-specific Near/Far PFA on synthetic learner trajectories, emitting held-out Log-Loss, Brier Score, calibration, and learner-level CIs.
3. `eval/run_randomized_eval_design.py` provides a clean randomized trial analysis & power-calculation harness (transfer drills vs time-matched concept review on unseen item families & delayed retention) with **zero fabricated pilot results**.
4. FastAPI server (`uvicorn course2skill.api:app`) boots cleanly and serves the interactive Web SPA.

### Synthetic benchmark reference

The models train on 80 simulated learners and predict 480 responses across 6 pairs for 40 held-out learners. Prediction metrics use day 12. Observed battery scores use first exposure on day 10, with 95% learner-bootstrap intervals. The simulator includes a near-first cueing effect.

| Model | Log-Loss | Brier Score | ECE (10 bins) |
| :--- | ---: | ---: | ---: |
| Pooled Single-Context PFA | 0.6451 | 0.2268 | **0.0219** |
| **Context-Specific Near/Far PFA** | **0.5531** | **0.1844** | 0.0354 |

| Administration order | Near | Far | Observed battery gap (Near − Far) |
| :--- | :---: | :---: | :---: |
| All learners | 0.704 [0.633, 0.775] | 0.325 [0.258, 0.392] | 0.379 [0.292, 0.463] |
| `far_first` (uncued) | 0.708 [0.608, 0.808] | 0.292 [0.192, 0.400] | 0.417 [0.308, 0.517] |
| `near_first` (cued) | 0.700 [0.592, 0.792] | 0.358 [0.258, 0.459] | 0.342 [0.192, 0.467] |
