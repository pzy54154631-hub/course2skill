"""Practice catalog. Only the canonical graph supplies scored diagnostic pairs."""
import re
from functools import lru_cache

from jsonschema import Draft202012Validator, FormatChecker

from .graph_engine import COURSE_CONCEPTS_ZH, DATA_ROOT, GraphEngine, _label, read_json


def _localized(en, zh):
    return {"en": en, "zh": zh}


@lru_cache(maxsize=1)
def engine() -> GraphEngine:
    return GraphEngine()


@lru_cache(maxsize=1)
def families(engine: GraphEngine) -> dict[str, dict]:
    data = read_json(DATA_ROOT / "community/transfer_graph/multi_major_skills.json")
    schema = read_json(DATA_ROOT / "schemas/multi_major_skills.schema.json")
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(data)
    catalog = read_json(DATA_ROOT / "community/benchmarks/open_source_transfer_tasks.json")
    task_schema = read_json(DATA_ROOT / "schemas/open_source_transfer_tasks.schema.json")
    Draft202012Validator(task_schema, format_checker=FormatChecker()).validate(catalog)
    tasks = {t["id"]: t for t in catalog["tasks"]}
    result = {}
    for edge in engine.edges.values():
        companion = data["canonical_practice"][edge.edge_id]
        deltas = [{key: _localized(value, zh[key]) for key, value in delta.model_dump().items()}
                  for delta, zh in zip(edge.assumption_delta, companion["delta_zh"], strict=True)]
        gaps = [_localized(en, zh) for en, zh in zip(edge.industry_skill.external_prerequisites,
                                                      companion["gaps_zh"], strict=True)]
        courses = [*edge.course_concept.canonical_courses,
                   *(label for label in COURSE_CONCEPTS_ZH if any(
                       edge.edge_id in (engine.concept_edges(topic) or ())
                       for topic in COURSE_CONCEPTS_ZH[label]))]
        result[edge.edge_id] = {"family_id": edge.edge_id, "discipline": "ds_math",
            "title": companion["title"], "courses": courses, "resume_measure": companion["resume_measure"],
            "target_roles": [r.role_family for r in edge.target_roles], "assumption_delta": deltas,
            "external_skill_gaps": gaps, "interview_prompts": companion["interview_prompts"],
            "practice_tasks": [{"name": tasks[key]["name"], "url": tasks[key]["url"],
                                "exercise": tasks[key]["how_to_use_with_course2skill"]}
                               for key in companion["task_ids"]]}
    for family in data["skill_families"]:
        if family["family_id"] in result:
            raise ValueError("Duplicate career family")
        result[family["family_id"]] = family
    return result


def matching_families(catalog, label, diagnostic_ids):
    query = _label(label)
    matches = [f for f in catalog.values() if f["family_id"] in diagnostic_ids or
               query in {_label(s) for s in [f["family_id"], *f["courses"]]}]
    # A named new course takes precedence over a supporting math crosswalk.
    return sorted(matches, key=lambda f: f["discipline"] == "ds_math")


def course_families(label, discipline=None):
    """Career families for one public course title, code, topic or concept ID."""
    eng = engine()
    diagnostic = {match["edge_id"] for match in eng.map_course(label)}
    found = matching_families(families(eng), label, diagnostic)
    return [f for f in found if discipline in (None, "all", f["discipline"])]


def mentioned_courses(text, limit=6):
    """Public course titles named inside free text, longest title first."""
    labels = {course for family in families(engine()).values() for course in family["courses"]}
    labels.update(COURSE_CONCEPTS_ZH)
    prose, words = text.casefold(), f" {_label(text)} "
    found = []
    for label in sorted(labels, key=lambda value: (-len(value), value)):
        if label.isascii():
            key = f" {_label(label)} "
            if key not in words:
                continue
            words = words.replace(key, " | ")
        else:
            key = label.casefold()
            # 算法岗 and 算法工程师 name a role, not the algorithms course.
            at = next((m.start() for m in re.finditer(re.escape(key), prose)
                       if not (label == "算法" and prose[m.end():m.end() + 3].startswith(("岗", "工程师")))), None)
            if at is None:
                continue
            prose = prose.replace(key, "|")
        found.append(label)
    return found[:limit]
