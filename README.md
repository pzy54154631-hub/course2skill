# Course2Skill

[![CI](https://github.com/pzy54154631-hub/course2skill/actions/workflows/ci.yml/badge.svg)](https://github.com/pzy54154631-hub/course2skill/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/pzy54154631-hub/course2skill)](https://github.com/pzy54154631-hub/course2skill/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

> **Stage 3 of the 3-Repo Open-Source Suite ([TransferFit](https://github.com/pzy54154631-hub/transferfit) → [SyllabusGuard](https://github.com/pzy54154631-hub/syllabusguard) → `Course2Skill`)**  
> Explore how a college course changes on the job, then turn that gap into interview practice or a project draft. Built for students preparing for roles in China, the US and global teams.
> [中文文档 (README.zh-CN.md)](./README.zh-CN.md) · [Contributing](./CONTRIBUTING.md) · [Roadmap](./ROADMAP.md) · [MIT License](./LICENSE)

## 5-Major Coverage · Live Career Artifacts · 1-Click Deploy · Install as Downstream Agent Skill / MCP

Pick a course in **Career studio**, inspect the assumption that fails in production, and open the artifact workspace. Generate an interview prep card, an editable resume STAR draft, or a seven-day plan. Copy the Markdown or download it for rehearsal. English and 中文 work offline. A configured LLM can tailor the outline and select evidence from your own short project summary.

| Discipline | Example classroom → workplace path |
| --- | --- |
| DS / Math | Hypothesis testing → interpreting an experiment stopped early |
| CS / Software | Data structures → tail latency under contention. Databases → stale replica reads |
| Economics / Finance | Econometrics → policy endogeneity. Black–Scholes → execution slippage |
| ECE / Engineering | Feedback control → sensor drift and actuator saturation |
| Bio / Health | Biostatistics → confounding and missing follow-up |

The catalog has twelve practice families. The matched diagnostic battery and synthetic benchmark cover the six APPM/DS families. Query `GET /api/graph/multi-major?discipline=cs_swe`, or post `{"label":"计量经济学","discipline":"all"}` to `/api/graph/map-course`. Read `transfer_families` for career paths. Omitting the discipline preserves existing diagnostic matches for courses with a public crosswalk.

### Research-Grounded Agent Upgrades (DeltaTransfer-Bench & Lab · AWM · Critic · ICME 2026 `Auto-Slides`)

- **Executable 48-Task Counterfactual Assumption-Mutation Lab (`DeltaTransfer-Bench`, `src/course2skill/counterfactual_lab.py`):** 5 disciplines × 12 pathways × 4 counterfactual levels (`L0` Clean Textbook, `L1` Single Assumption Violation, `L2` Compound Production Failure, `L3` Null-Trap Calibration Control) running real deterministic numerical/algorithmic simulations (~13 ms total on CPU) with live intervention re-execution verification, zero LLM-judge bias, **Counterfactual Transfer Gap ($\Delta_{\text{CF}}$)**, `L3` Specificity, and a **4-dimension verifiable Process-Reward Vector**. Integrated into **Tab 4: Counterfactual Lab** (`POST /api/lab/simulate` with server-side pre-submission answer-key withholding, `POST /api/lab/evaluate`, MCP tools, and CLI).
- **Multi-Step Loss-Aware Sequential Bayesian EVSI & 2,500-Episode Ablation (`src/course2skill/active_evsi.py`, `eval/run_conference_ablation.py`):** Exact 1-step and 2-step Bellman lookahead EVSI over `[concept_gap, assumption_transfer_gap, external_tooling_gap]` compared against 5 baselines (including an oracle-tuned Shannon-entropy threshold baseline), plus loss-asymmetry sweeps and calibration-misspecification stress tests (`eval/reports/conference_ablation.{json,md}`).
- **48-Task LLM Evaluator & Verifiable RLVR / Process-Reward Exporter (`eval/run_llm_counterfactual_eval.py`, `training/export_process_reward_dataset.py`):** Plug-and-play benchmark harness outputting `pdflatex`-verified `booktabs` LaTeX tables for any OpenAI-compatible LLM, plus reproducible bilingual dataset export (**192 SFT traces, 332 hard-negative DPO pairs with $\ge 0.25$ verified reward margin, and 192 GRPO/RLVR tasks** with deterministic Python verifier hooks). See [docs/PAPER_BLUEPRINT.md](./docs/PAPER_BLUEPRINT.md).
- **Tab 5: Career Copilot, JD Gap Analyzer & SQLite Workspaces (`src/course2skill/autonomous_agent.py`, `jd_analyzer.py`, `workspace_store.py`):** One goal in English or 中文 runs up to eight registered tools in a turn and streams each step to the page (`POST /api/agent/stream`, with `POST /api/agent/chat` as the non-streaming form). The JD gap analyzer (`POST /api/agent/jd-gap`) compares a public posting with the twelve pathways and your own bullets, keeping `[your metric]` wherever no result was measured. Named workspaces keep turns, tool traces, reports and learned workflows in SQLite. See [Career Copilot, JD gap analyzer and workspaces](#career-copilot-jd-gap-analyzer-and-workspaces).
- **Agent Workflow Memory (AWM — ICML 2025, `src/course2skill/workflow_memory.py`):** Online induction, retrieval, reuse, and 1-click **`SKILL.md`** export of parameterized career-coaching workflows (4 seeded + up to 20 learned recipes, with zero diagnostic-answer contamination; `GET /api/agent/workflows`, `GET /api/agent/workflows/{id}/skill`).
- **Senior-Engineer Quality Critic (`src/course2skill/quality_critic.py`):** Reviews every generated Career Artifact, 4-dim Debrief, and Roleplay turn across 4 hiring-bar criteria (production specificity, structure & actionability, open-source grounding, and epistemic/metric honesty), auto-refining weak drafts and surfacing the transparent scorecard in Career Studio.
- **ICME 2026 `Auto-Slides` 4-Slide PMRC Teaching & Interview Pitch Deck (`src/course2skill/slide_deck.py`):** Switches Career Studio's right pane between Markdown Documents and a **4-Slide PMRC "Classroom → Production" Deck** (`Problem → Mechanism & Assumption Delta → Benchmark Proof → STAR Pitch & 7-Day Plan`, `POST /api/agent/slides/generate`), with an **Interactive Natural-Language ReAct Slide Editor** (`POST /api/agent/slides/refine`, EN & 中文, respecting the 409 active-battery drill lock) and 1-click **Marp Markdown (`.md`)** and **LaTeX Beamer (`.tex`)** export.

### Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

[Deploy a GitHub repository on Railway](https://railway.com/new/github)

On Render, select this repository if the button opens the repository picker. On Railway, choose **Deploy from GitHub repo** and generate a public domain after the health check passes. Both use the included Dockerfile and `/api/health`. Keep one worker and one replica because diagnostic sessions are in process memory.

```sh
docker build -t course2skill .
docker run --rm -p 8000:8000 -v course2skill-data:/data course2skill
```

The image sets `COURSE2SKILL_DB_PATH=/data/workspaces.sqlite3` and owns `/data` as its non-root user (uid 10001). Mount a volume there, as above, and Copilot workspaces, turns, JD reports and learned workflows return after a container restart. Without a volume they last as long as the container. A bind mount must be writable by uid 10001. If the file cannot be opened, the server logs a warning, keeps workspaces in memory, and the Career copilot tab and `GET /api/workspaces` (`"persistent": false`) say so. Diagnostic batteries and practice sessions stay in process memory either way.

Open `http://localhost:8000`. For live generation, choose a provider in **AI Coach Settings**, or copy [.env.example](.env.example) to `.env` and add `--env-file .env` before the image name. Use a provider model ID available to your account. Leave `COURSE2SKILL_DB_PATH` commented out in `.env` unless you want another path: an empty value overrides the image default and switches storage back to memory.

### Install the skill or MCP server

Install the checkout with `python -m pip install .`, then copy [course2skill-career-bridge](skills/course2skill-career-bridge/) into your agent's skills directory. For Claude Desktop, Cursor, Claude Code or Antigravity, merge [mcp.json](skills/course2skill-career-bridge/mcp.json) into the client's MCP settings and point its command at the installed Python interpreter. The career profile runs `python -m course2skill.mcp_server --career`. It adds artifact generation and interactive stakeholder turns to the original tool set.

```sh
course2skill map-course "Control Systems" --discipline ece_eng
course2skill artifact ece_control_to_sensor_drift interview_prep --target-market us
```

## Research Question

*How large is the observed classroom-to-industry far-transfer gap ($\Delta_{\text{transfer}}$) across core undergraduate STEM/DS concepts, and do explicit assumption-delta far-transfer drills improve uncued applied diagnosis beyond time-matched classroom concept review?*

## Key Architectural Properties (60-Second Reviewer Overview)

1. **Barnett & Ceci (2002) Far-Transfer Graph (`graph_engine.py`, `community/transfer_graph/appm_ds_skills.json`)**
   - Maps `CourseConcept` → `IndustrySkill` → `TargetRole` with explicit 5-tuple **`assumption_delta[]`** (`textbook_assumption`, `production_violation`, `detection_method`, `consequence`, `justified_response`), explicit `external_prerequisites[]` outside standard syllabi, and independent 4-dimension rubrics (`concept_selection`, `assumption_diagnosis`, `method_adaptation`, `verification`).
   - Distinguishes **role relevance** from **employment readiness**—never emits fabricated `"job_readiness_percent"` or `"employment_probability"` scores.
   - The graph covers six flagship APPM/DS skill families.
     1. *Hypothesis Testing & Power* → *Online Experimentation Diagnosis* (peeking, SRM, clustered interference);
     2. *SVD, Conditioning & Projection* → *Stable Estimation & Leakage-Safe Preprocessing* (collinearity, fit-before-split PCA/scaler leakage);
     3. *Multivariable Gradients & Taylor Error* → *Optimization Stability & Heavy-Tail Diagnostics* (feature scale mismatch, local linearization breakdown).
     4. *Bayes’ Rule* → *Cost-Sensitive Fraud Decisions* (live alert precision, asymmetric costs).
     5. *Maximum Likelihood Estimation* → *Survival Modeling* (ongoing subscriptions, renewal-day hazards).
     6. *Bias–Variance Tradeoff* → *Time-Series Validation* (model capacity, overlapping forecast windows, changing demand).
2. **Context-Specific Near/Far PFA & Honest Transfer Gap Measurement (`transfer_models.py`)**
   - Maintains separate Near ($h = N$, classroom) and Far ($h = F$, uncued industry/interview) competency states using strictly prior responses (zero lookahead):
     $$\operatorname{logit} p_{ij} = \beta_{c,h} + \gamma_{c,h} S_{ic,h} + \rho_{c,h} F_{ic,h} - b_j, \qquad h \in \{N, F\}$$
   - **Never initializes Far mastery from Near classroom mastery.** Optional BKT enforces $G + S < 1$ at construction.
   - Enforces **server-owned Far-before-Near** (or prospectively assigned counterbalanced) diagnostic batteries—freezing pair IDs and equal weights before releasing the first prompt, tracking mid-battery exposure dynamically, and always reporting **both absolute Near and Far scores** alongside the observed battery gap $\Delta_{\text{transfer}}$ and 95% intervals (`observed_battery_gap`).
3. **Constrained EVSI Probe Selector (`evsi.py`)**
   - Strictly separates **information-gathering probes** (pre-feedback Near concept probe vs Far assumption-delta probe) from **terminal actions** (targeted review, assumption-delta drill, or external prerequisite recommendation)—never fabricating external training effect sizes.
4. **Universal Communication Coach + Pluggable International Overlay (`comm_coach.py`)**
   - English-first default serves **all** US STEM/DS undergraduates across 3 core workplace/interview drills: Technical Interview Follow-Up, Decision-First Stakeholder Explanation, and Workplace Standup / PR Disagreement (user-selected directness & formality; never grades accent or "native-ness").
   - Optional **International Recruiting Overlay** (`community/overlays/intl_us_recruiting.json`) adapts recruiting-calendar radar (Aug–Oct peak window), STAR ownership framing, cold outreach, and conditional DSO-anchored CPT / 12-month OPT + 24-month STEM OPT Q&A with a separate mandatory **non-legal-advice + DSO/ISSS confirmation disclaimer**—modifying support context only, never altering technical competence standards.
5. **Physical Noninterference & Public Vocabulary Registry (`schemas/public_concept_handoff.schema.json`)**
   - Optionally imports ONLY registered canonical public `concept_ids[]` and UI/role preferences from the companion **`syllabusguard`** repository (`additionalProperties: false`). Hard-rejects (`HTTP 422`, zero-echo errors) arbitrary unregistered tokens as well as homework prompts, syllabi, student submissions, grades, classroom BKT mastery priors, Big Five traits, GPA, finances, or visa status.

## Reproducible Offline Evaluation Results

### Synthetic Near/Far Transfer Benchmark (`python -m eval.run_transfer_benchmark`)
The models trained on 80 synthetic learners. They predicted 480 responses across 6 pairs for 40 held-out learners before observing feedback.

| Model | Log-Loss | Brier Score | ECE (10 bins) |
| :--- | ---: | ---: | ---: |
| Pooled Single-Context PFA | 0.6451 | 0.2268 | **0.0219** |
| **Context-Specific Near/Far PFA** | **0.5531** | **0.1844** | 0.0354 |

First-exposure observed battery scores (provenance: `observed_battery_gap`, 95% learner-bootstrap intervals):

| Administration Order | Near Score | Far Score | Observed Gap (Near − Far) |
| :--- | :---: | :---: | :---: |
| All learners | 0.704 [0.633, 0.775] | 0.325 [0.258, 0.392] | 0.379 [0.292, 0.463] |
| `far_first` (uncued) | 0.708 [0.608, 0.808] | 0.292 [0.192, 0.400] | 0.417 [0.308, 0.517] |
| `near_first` (cued) | 0.700 [0.592, 0.792] | 0.358 [0.258, 0.459] | 0.342 [0.192, 0.467] |

See [eval/reports/transfer_benchmark.md](./eval/reports/transfer_benchmark.md). The randomized trial harness (`python -m eval.run_randomized_eval_design` + `eval/sample_transfer_pilot_schema.csv`) ships with **zero fabricated pilot participants** (power analysis for standardized effect $d = 0.5$, 80% power, 15% attrition recommends 76 randomized learners per arm).

## Zero-API Quickstart

```bash
# Install editable package with test dependencies (includes FastAPI, Uvicorn, Typer in core deps)
pip install -e ".[test]"

# 1. Launch FastAPI server + zero-build Web SPA (English-first default, offline ready)
uvicorn course2skill.api:app --reload
# Open http://127.0.0.1:8000 to explore the Transfer Graph, Assumption-Delta Cards,
# server-enforced Far-before-Near diagnostic battery, EVSI probe selector, Communication Coach,
# Counterfactual Lab, Career Copilot with the JD gap analyzer (step 5), optional International
# Overlay, and strict SyllabusGuard Public Concept Handoff import.

# 2. Run CLI or Stdio JSON-RPC 2.0 MCP Server
course2skill --help
python -m course2skill.mcp_server

# 3. Verify the test suite (760+ tests; the web client tests need Node.js) and reproducible evaluations
pytest -q
python -m eval.run_transfer_benchmark
python -m eval.run_randomized_eval_design
```

## Adaptive coach

Select **Offline Coach Agent** in the top bar to configure a provider for this tab. The default coach runs locally. For a server-wide provider, set `COURSE2SKILL_BASE_URL`, `COURSE2SKILL_MODEL`, and `COURSE2SKILL_API_KEY`. A loopback Ollama or vLLM endpoint can run without a key. The model must support OpenAI-compatible chat completions with function tools.

After scoring a Far case, select **Debrief this scored case** to discuss a fresh practice diagnosis. The graph explorer also supports explicit cued practice, which records exposure for later batteries. Rubric coverage describes language found in the practice response. The original diagnostic answer stays in the tab and its rater marks remain independent.

In **Practice interview and workplace**, choose a scenario and stakeholder. Live mode sends the practice conversation to the configured provider. Per-tab credentials stay in session storage and travel in the request headers. Course2Skill never stores provider credentials, and it keeps practice text out of server-side storage unless a request names a Copilot workspace (see below).

The endpoints are `POST /api/agent/debrief`, `POST /api/agent/roleplay`, `GET /api/agent/status`, and `POST /api/agent/test-connection`. For a per-request provider, supply `X-LLM-Base-URL`, `X-LLM-Model`, and `X-LLM-API-Key` together. Send `X-LLM-Mode: offline` to use the contextual coach with a live server default.

## Career Copilot, JD gap analyzer and workspaces

In the web client, open **Career copilot** (step 5). The left column is the streamed conversation: planned steps, one card per tool call, the critic scorecard, the reply, and attachments to copy or download. The right column is the JD and resume gap analyzer. Save a named workspace first to keep turns and reports. The page requests the workspace list only when this tab is opened, and the tab follows the interface language and color theme.

`POST /api/agent/chat` takes a student goal in English or Chinese and runs up to eight tool calls in one turn: `map_course_to_pathways`, `inspect_assumption_deltas`, `match_open_source_benchmarks`, `analyze_jd_and_resume_gap`, `simulate_counterfactual_stress_test`, `recommend_sequential_evsi_probe`, `generate_career_artifact` and `generate_pmrc_slide_deck`. With a live provider the model selects tools through OpenAI-compatible `tool_calls` for at most five rounds. Without one, or when the provider fails or returns malformed tool arguments, a deterministic planner selects them, and `telemetry.mode` reports `offline_planner`, `live_llm` or `offline_fallback` with a `fallback_reason`. Provider calls retry at most twice, with jittered exponential backoff, on HTTP 429, 502, 503 and 504 and on timeouts. Other statuses are never retried. Each reply passes the four-criterion critic, and the tool sequence is saved as a reusable workflow.

`POST /api/agent/stream` returns the same turn as server-sent events in the order `plan`, `tool_call` and `tool_result` per step, `critic`, `workflow`, `delta`, `deliverables`, `done`. The `delta` events carry the finished reply in chunks. Progress during a turn arrives per tool step. A request refused before the turn starts gets an ordinary JSON response (409, 404 or 422). If the turn fails after the stream has opened, the last event is `error` with a `status` (409 when a battery opened mid-turn, 404 when the workspace was deleted, 503 when workspace storage failed, otherwise 500) and a `detail`, and no `done` follows. A turn is saved to its workspace as one unit: the message and the reply are written together or not at all.

`POST /api/agent/jd-gap` compares a public job description (`jd_text`, up to 10,000 characters) with optional `completed_courses` and `project_bullets` (a list, or up to 6,000 characters of text). It returns one to three matched pathways with their assumption deltas, tooling the posting names or implies, open-source practice benchmarks, STAR rewrites of each bullet, a seven-day sprint for `target_market` `cn`, `us` or `global`, and a Markdown report. A bullet without a measured number keeps a `[your metric]` placeholder. The report states no hiring, pay or readiness figures, and it carries the DSO/ISSS notice whenever work authorization appears. The same analyzer is the MCP tool `analyze_jd_and_resume_gap` in the `--career` profile.

All three endpoints return HTTP 409 while the session has a Far-before-Near battery with uncommitted items or unscored cases. A stress test run by the Copilot withholds its answer key until `POST /api/lab/evaluate` or `verify_counterfactual_diagnosis` is called.

Workspaces keep Copilot turns and JD reports: `GET /api/workspaces`, `POST /api/workspaces`, `GET /api/workspaces/{workspace_id}` and `DELETE /api/workspaces/{workspace_id}`. Pass `workspace_id` to the chat, stream or JD endpoints to save the message, reply, tool trace, deliverables and report there. The pasted job description itself is not stored. Storage is in memory by default. Set `COURSE2SKILL_DB_PATH`, or run `course2skill serve --db-path career.db`, to keep workspaces and learned workflows in a local SQLite file across restarts. The Docker image sets it to `/data/workspaces.sqlite3`. The workspace list is not scoped to a visitor, so it suits a local single-user server. Add access control before exposing these endpoints on a shared deployment.

```bash
course2skill copilot "I took Data Structures. Prep me for backend interviews and build a 7-day plan."
course2skill copilot "对照这份岗位描述分析我的项目" --ui-language zh-CN --target-market cn --jd-file jd.txt --db-path career.db
```

## Classroom and recruiting bridge

Select the concepts you have just studied or import public concept IDs from SyllabusGuard. Open a path for assumption cards and related open-source tasks, or go straight to the diagnostic to preserve an uncued attempt. The task library supports category and family filters. Its links include upstream licensing notes.

The language selector switches the interface between English and Chinese. Glossary and recruiting preferences are independent. In interview practice, enable **China domestic campus recruiting** for the campus calendar and four domestic scenarios. The provider drawer includes DeepSeek, DashScope Qwen, Moonshot Kimi and Zhipu GLM. Server deployments can set `COURSE2SKILL_PRESET` to `deepseek`, `qwen`, `kimi` or `glm` with a provider key.

The offline exporter and Apple Silicon and CUDA adapter recipes are in the [training guide](training/README.md).

## Model Card & Limitations

- **Intended Use:** Helping STEM/DS undergraduates identify and practice assumption violations separating textbook problems from production data science, ML engineering, and quantitative analytics.
- **Not an Employment Predictor or Legal Advisor:** Role mappings reflect documented skill relevance, never job-offer probabilities. Any CPT/OPT communication template in the optional International Overlay is educational only—always confirm immigration eligibility with your campus DSO/ISSS and official USCIS guidance.
- **Observed Battery Gap vs Anchored Latent Scale:** Until item difficulties $b_j$ are calibrated on an empirical anchored study, $\Delta_{\text{transfer}}$ is strictly reported as an `observed_battery_gap`. Viewing a skill family's Assumption-Delta cards, Near prompts, or rater guide before committing a Far response dynamically classifies that observation as cued rather than uncued.
- **Synthetic Benchmark Scope:** Current PFA benchmark curves validate estimator separation on synthetic trajectories with a planted cueing effect; real-world intervention efficacy awaits prospective randomized enrollment using `eval/run_randomized_eval_design.py`.
