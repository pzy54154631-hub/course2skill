# Contributing to Course2Skill

Thank you for helping students bridge undergraduate STEM coursework and real-world industry diagnostics!

## Adding New `CourseConcept -> IndustrySkill` Edges

Open a PR adding or extending files under `community/transfer_graph/` (e.g., CS systems, Econometrics, Electrical Engineering, Bioinformatics):

1. Validate strictly against `schemas/transfer_graph.schema.json` (`additionalProperties: false`).
2. Ground every edge in the **Barnett & Ceci (2002)** taxonomy (`transfer_type: "near" | "far"`), specifying structural context/representation shifts rather than superficial industry cover stories.
3. Provide complete 5-tuple **`assumption_delta[]`** entries:
   - `textbook_assumption`
   - `production_violation`
   - `detection_method`
   - `consequence`
   - `justified_response`
4. List honest `external_prerequisites[]` outside standard course syllabi (e.g., SQL pipelines, CI debugging) and all 4 rubric dimensions (`concept_selection`, `assumption_diagnosis`, `method_adaptation`, `verification`).
5. Pair each new skill family with matched Near vs Uncued Far items in `eval/datasets/transfer_diagnostic_pairs.json` so Far-before-Near order control can be tested.

## Pluggable Context Overlays (`community/overlays/`)

- Overlays (such as `intl_us_recruiting.json`) may adapt recruiting calendars, workplace communication contexts, and optional bilingual terminology ONLY—never lower or alter technical competence standards, and never grade accent or "native-ness".
- Any work-authorization communication template (CPT/OPT) MUST include an explicit **non-legal-advice + DSO/ISSS confirmation** disclaimer.

## Physical Noninterference & Epistemic Rules (PR Requirements)

- **Never ingest graded homework, syllabi, submissions, grades, or classroom BKT mastery priors.** Keep `schemas/public_concept_handoff.schema.json` strictly allowlisted (`additionalProperties: false`).
- **Never initialize Far mastery from Near mastery**, and never output fabricated "job-readiness %" or employment probability numbers.

## Local Verification Before Opening a PR

Requirements: Python >= 3.11.

```bash
# 1. Install editable package with test dependencies
pip install -e ".[test]"

# 2. Validate transfer graph & handoff schemas and run all 7 test suites
pytest -q

# 3. Run reproducible offline transfer benchmark & RCT design harness
python -m eval.run_transfer_benchmark
python -m eval.run_randomized_eval_design
```
