# Agent Instructions — `course2skill`

This file governs all autonomous engineering, modeling, review, and self-optimization work inside `course2skill/` (for Antigravity, Codex, and Claude Code).

## 1. Mission & Non-Negotiable Epistemic / Noninterference Rules
- Read `PROJECT_SPEC.md` completely before editing code.
- **Physical Noninterference:** `course2skill` MUST NEVER accept or store graded homework text, assignment solutions, syllabus attachments, grades, or classroom BKT mastery priors. Enforce `schemas/public_concept_handoff.schema.json` (`additionalProperties: false`) strictly.
- **Honest Transfer Measurement:**
  - **NEVER** output fabricated `"78% job-ready"` scores or claim role relevance equals employment readiness.
  - **NEVER** initialize Far-Transfer (Industry/Applied) mastery from Near-Transfer (Classroom) mastery.
  - Always report **both absolute Near and Far scores** alongside the observed battery transfer gap ($\Delta_{\text{transfer}}$) and uncertainty intervals; label uncalibrated comparisons explicitly as **observed battery gaps**.
  - Enforce counterbalanced / Far-before-Near order control in diagnostics so textbook prompts do not cue the intended method.
- **Universal Core + Pluggable International Overlay:** Default English-only mode must serve ALL US undergrads seamlessly. International overlays modify support/communication context ONLY—never technical competence standards—and never grade accent or "native-ness". Any CPT/OPT recruiter Q&A template MUST carry an explicit non-legal-advice + DSO confirmation notice.
- **EVSI Clarity:** Terminal actions (practice drills, external prerequisite recommendations) are NOT information acquisition probes; do not invent effectiveness numbers for external resources.
- Keep the repo clean and production-ready: no AI-generated banners in UI/README and no fabricated pilot data.

## 2. Mandatory Verification Gates (All Must Pass Before Marking Done)
1. Validate all JSON files against `schemas/*.schema.json`.
2. `pytest -q` passes 100% across all 7 test modules.
3. `python -m eval.run_transfer_benchmark` runs cleanly offline and emits reproducible JSON + Markdown reports.
4. `course2skill.api:app` boots cleanly and passes FastAPI `TestClient` + MCP stdio JSON-RPC integration tests.
