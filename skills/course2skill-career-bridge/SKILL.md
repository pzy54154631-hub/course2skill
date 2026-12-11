---
name: course2skill-career-bridge
description: Map English or Chinese college course titles to production failure modes across five majors. Use for interview preparation, evidence-based resume STAR drafts, seven-day practice plans, and stakeholder mock interviews.
compatibility: "[claude-code, cursor, codex, gemini-cli, antigravity, openclaw]"
---

# Course2Skill career bridge

Use the interpreter with Course2Skill installed (`python -m pip install .` from the checkout). Start the stdio server with `python -m course2skill.mcp_server --career`. The included [MCP configuration](mcp.json) selects this profile. Merge its server entry into the host’s MCP settings. For desktop launchers, set `command` to the absolute path of the installed environment’s Python interpreter.

1. Call `map_course_to_skills` with a public title and discipline, for example `{"label":"计量经济学","discipline":"econ_fin"}`. Use `all` for discovery. Other disciplines are `ds_math`, `cs_swe`, `ece_eng` and `bio_health`. Inspect `transfer_families`. Report an empty match honestly. For multiple matches, use the student’s target role and project to select the relevant path.
2. Explain the selected five-part assumption change and name the external skills the course leaves open. Keep role relevance distinct from measured performance. The six DS/math families also have Far-before-Near diagnostic cases. During a battery, defer coaching for its unscored families and stay in the same server session.
3. Call `generate_career_artifact` with the returned `family_id`, its `discipline`, an `artifact_type` (`interview_prep`, `resume_star`, or `study_plan_7day`), `target_market` (`cn`, `us`, or `global`) and `ui_language` (`zh-CN` or `en-US`). Display the returned Markdown. For a STAR draft, use only a student's own brief project description in `user_project_notes`. Leave unverified results as placeholders. Never send graded work, grades, solutions, syllabus attachments or mastery priors.
4. For a mock interview, call `stakeholder_mock_interview` with a public scenario, persona and the student's new answer. For example, use `cn_project_depth_defense` and `hiring_manager` for a China project review, or `logging_schema_migration` and `product_manager` for a stakeholder tradeoff. Pass up to twelve prior user/assistant turns in `history`. Retain any returned DSO notice.
5. To compare a posting with the student's experience, call `analyze_jd_and_resume_gap` with the public `jd_text` (up to 10,000 characters) and, optionally, `completed_courses`, the student's own `project_bullets`, `target_market` and `ui_language`. It returns up to three matched pathways with their assumption changes, tooling the posting names or implies, open-source practice benchmarks, STAR rewrites, a seven-day sprint and a Markdown report. Keep every `[your metric]` placeholder until the student supplies a number they measured. The report gives no hiring, pay or readiness figure, so add none.

## Counterfactual stress test and sequential EVSI (DeltaTransfer-Bench)

Three more tools in the same `--career` profile run seeded numerical simulators and a design-assumption decision model. Their numbers are simulator output. They are not learner, hiring or employment outcomes, so never present them as a measured skill level.

1. `simulate_counterfactual_scenario` runs one of the 48 executable tasks: a `family_id` from any of the 12 pathways at `level` `L0` (clean textbook), `L1` (single violation), `L2` (compound failure) or `L3` (null control), with `severity` from 0.25 to 2.0 and a `seed`. It returns the telemetry in `ground_truth.diagnostic_signals`, the `textbook_naive_estimate`, the `production_ground_truth`, their `failure_delta`, and the candidate violations, interventions and verification checks. For example: `{"family_id":"cs_dsa_to_production_latency","level":"L2","severity":1.0}`. The server withholds the answer key and bilingual explanations until the student submits a diagnosis through `verify_counterfactual_diagnosis`.
2. `verify_counterfactual_diagnosis` replays the student's proposal inside the simulator on the same random draws. Pass the same `family_id`, `level`, `severity` and `seed`, plus `detected_violations`, `proposed_interventions` and `verification_checks` chosen from that run's candidate IDs, and an `action_decision` (`auto`, `apply_baseline` or `intervene`). It returns `error_before`, `error_after`, `repair_ratio`, `false_alarm` (an intervention on a run with no violation, as in `L3`), and `process_rewards` with four dimensions: `concept_selection`, `assumption_abduction`, `intervention_repair` and `executable_verification`, combined in `total_process_reward`. Review the expected action, active violations, recommended interventions and checks, and bilingual explanation alongside the replay result.
3. `run_sequential_evsi_step` advances a Bayesian posterior over `concept_gap`, `assumption_transfer_gap` and `external_tooling_gap`. Call it with `{}` for the design prior. After each pass or fail probe, send the returned `history` back with `last_probe_id` and `last_outcome`. It compares a loss-aware two-step EVSI policy (`evsi_recommendation`) with a Shannon entropy greedy rule (`entropy_recommendation`) and sets `policies_disagree` with a rationale when they differ. `asymmetry_ratio` (1.0 to 4.0) sets how many times costlier a wrong action is on an assumption-transfer gap than on a tooling gap, with the mean penalty held fixed. Pass probabilities, probe costs and losses are design assumptions. A terminal action is a recommendation to try, with no claimed learning effect.

Running either simulator tool on a pathway names its assumptions and repairs. While a Far-before-Near battery is open in the session, both return an error until its items are committed and its case on that pathway is scored, or the battery is closed. Afterwards the server records the run as cued exposure for that family.

## CLI

```sh
course2skill map-course "Operating Systems" --discipline cs_swe
course2skill artifact cs_db_to_distributed_consistency interview_prep --target-market global
course2skill artifact cs_db_to_distributed_consistency resume_star --project-notes "Built a cache for a catalog service"
course2skill artifact cs_db_to_distributed_consistency study_plan_7day --ui-language zh-CN
course2skill lab simulate cs_dsa_to_production_latency --level L1 --severity 1.0
course2skill lab simulate ece_control_to_sensor_drift --level L3 --seed 7 --ui-language zh-CN
course2skill lab benchmark
course2skill copilot "I took Data Structures. Prep me for backend interviews and build a 7-day plan."
```

`lab simulate` prints one simulator run as JSON. `lab benchmark` prints the compact summary of the reproducible ablation report (48 simulator tasks and 2,500 paired synthetic episodes, provenance `synthetic_ablation_and_executable_simulator`). Its reference policies are scripted rules on simulator telemetry, not learners or language models. The Counterfactual lab tab of `course2skill serve` shows the same simulator, belief steps and summary interactively.

`copilot` plans and runs several of these tools for one goal and prints the reply. Add `--jd-file` for a posting, `--json` for the full turn, and `--db-path` to keep the turn in a local SQLite workspace.

For an interactive stakeholder conversation without MCP, run `course2skill serve` and use the Practice tab. Offline generation is the default. A configured live provider receives the submitted practice text.

Open **Career copilot** (step 5) for a streamed multi-tool conversation or a bilingual JD and resume gap report. Create a named workspace before sending a turn or analyzing a posting to save the results. Set `COURSE2SKILL_DB_PATH` to a SQLite file before starting the server to load saved conversations, tool traces and Markdown reports across restarts. The Docker image already sets it to `/data/workspaces.sqlite3`, so mounting a volume at `/data` is enough.
