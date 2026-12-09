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

## CLI

```sh
course2skill map-course "Operating Systems" --discipline cs_swe
course2skill artifact cs_db_to_distributed_consistency interview_prep --target-market global
course2skill artifact cs_db_to_distributed_consistency resume_star --project-notes "Built a cache for a catalog service"
course2skill artifact cs_db_to_distributed_consistency study_plan_7day --ui-language zh-CN
```

For an interactive stakeholder conversation without MCP, run `course2skill serve` and use the Practice tab. Offline generation is the default. A configured live provider receives the submitted practice text.
