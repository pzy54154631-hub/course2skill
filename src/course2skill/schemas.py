"""Validated public contracts. Response histories belong to Course2Skill alone."""

import re
from functools import lru_cache
from random import Random
from typing import Annotated, Literal, get_args

from jsonschema import FormatChecker
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from .evidence import EvidenceRecord

Context = Literal["N", "F"]
OrderTag = Literal["far_first", "near_first"]
RubricDimension = Literal["concept_selection", "assumption_diagnosis", "method_adaptation", "verification"]
RUBRIC_DIMENSIONS = get_args(RubricDimension)
ConceptID = Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]
Role = Literal["data_scientist", "ml_engineer", "quant_analyst", "software_engineer",
               "research_assistant", "undecided"]
Text = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


# Marked classroom artifacts. The free-text channels are for fresh public-case practice.
_CLASSROOM_RECORD = re.compile(
    r"\b(?:graded homework|homework[ _](?:prompt|solution|text)|assignment[ _](?:solution|text)|"
    r"syllabus[ _](?:attachment|text)|(?:classroom[ _])?bkt[ _](?:mastery|prior)|"
    r"(?:homework|syllabus|grades?|gpa)\s*[:=])|"
    r"(?:已批改作业|作业(?:原文|题目|答案)|课程大纲附件|课堂掌握度先验)|"
    r"(?:作业|成绩|绩点|教学大纲|课程大纲|BKT掌握度)\s*[:：=]", re.I)


def _practice_text(value: str) -> str:
    # Reject marked classroom artifacts here, including in conversation history, before
    # any provider call.
    if _CLASSROOM_RECORD.search(value):
        raise ValueError("Submit only your own new practice response to the public scenario")
    return value


def _public_posting(value: str) -> str:
    if _CLASSROOM_RECORD.search(value):
        raise ValueError("Paste only the public job description, without homework, grade or GPA records")
    return value


PracticeText = Annotated[str, Field(min_length=1, max_length=4000, pattern=r"\S"), AfterValidator(_practice_text)]
BilingualMode = Literal["en_only", "en_with_zh_glossary", "bilingual_bridge"]


class PracticeTurn(StrictModel):
    role: Literal["user", "assistant"]
    content: PracticeText


Discipline = Literal["all", "ds_math", "cs_swe", "econ_fin", "ece_eng", "bio_health"]


class ArtifactRequest(StrictModel):
    workflow_id: Text | None = Field(default=None, max_length=80)
    family_id: Text = Field(max_length=100)
    discipline: Discipline = "all"
    artifact_type: Literal["interview_prep", "resume_star", "study_plan_7day"]
    target_market: Literal["cn", "us", "global"] = "global"
    user_project_notes: PracticeText | None = None
    battery_id: Text | None = None
    active_unscored_families: list[Text] = Field(default_factory=list, max_length=256)
    ui_language: Literal["zh-CN", "en-US"] = "en-US"


Market = Literal["cn", "us", "global"]
Language = Literal["en-US", "zh-CN"]
JD_TEXT_LIMIT = 10000
BULLET_TEXT_LIMIT = 6000
JobDescription = Annotated[str, Field(min_length=1, max_length=JD_TEXT_LIMIT, pattern=r"\S"),
                           AfterValidator(_public_posting)]
ShortLabel = Annotated[str, Field(min_length=1, max_length=200, pattern=r"\S"), AfterValidator(_practice_text)]
ProjectBullet = Annotated[str, Field(min_length=1, max_length=1500, pattern=r"\S"), AfterValidator(_practice_text)]
ProjectBullets = Annotated[str, Field(min_length=1, max_length=BULLET_TEXT_LIMIT, pattern=r"\S"),
                           AfterValidator(_practice_text)]
CopilotText = Annotated[str, Field(min_length=1, max_length=12000, pattern=r"\S"), AfterValidator(_practice_text)]
WorkspaceRef = Annotated[str, Field(pattern=r"^ws_[A-Za-z0-9_-]{8,64}$")]


class WorkspaceCreate(StrictModel):
    """A named place where one student keeps Copilot turns and JD gap reports."""
    title: Annotated[str, Field(min_length=1, max_length=120, pattern=r"\S"),
                     AfterValidator(_practice_text)] = "Career workspace"
    discipline: Discipline = "all"
    target_market: Market = "global"
    target_role: Annotated[str, Field(max_length=120), AfterValidator(_practice_text)] = ""
    ui_language: Language = "en-US"


class JDGapRequest(StrictModel):
    """A public job description, with optional course titles and the student's own bullets."""
    jd_text: JobDescription = Field(description="Public job description in English or Chinese.")
    completed_courses: list[ShortLabel] = Field(
        default_factory=list, max_length=24, description="Public course titles or codes. Never grades.")
    project_bullets: list[ProjectBullet] | ProjectBullets | None = Field(
        default=None, description="The student's own resume or project bullets, as a list or as "
                                  "text with one bullet per line.")
    target_market: Market = "global"
    ui_language: Language = "en-US"
    workspace_id: WorkspaceRef | None = Field(
        default=None, description="Save the report to this workspace.")
    battery_id: Text | None = None
    active_unscored_families: list[Text] = Field(default_factory=list, max_length=256)

    @model_validator(mode="after")
    def bounded_bullets(self):
        bullets = self.project_bullets
        if isinstance(bullets, list) and (len(bullets) > 24 or sum(map(len, bullets)) > BULLET_TEXT_LIMIT):
            raise ValueError("Send at most 24 project bullets and 6,000 characters in total")
        return self


class CopilotTurn(StrictModel):
    role: Literal["user", "assistant"]
    content: CopilotText


class CopilotRequest(StrictModel):
    """One goal for the autonomous career copilot."""
    message: PracticeText
    history: list[CopilotTurn] = Field(default_factory=list, max_length=12)
    discipline: Discipline = "all"
    target_market: Market = "global"
    ui_language: Language = "en-US"
    workspace_id: WorkspaceRef | None = Field(
        default=None, description="Save this turn to the workspace and continue from its history.")
    jd_text: JobDescription | None = None
    project_notes: PracticeText | None = Field(
        default=None, description="The student's own project summary or resume bullets.")
    battery_id: Text | None = None
    active_unscored_families: list[Text] = Field(default_factory=list, max_length=256)


class SlideDeckRequest(StrictModel):
    family_id: Text = Field(max_length=100)
    target_market: Literal["global", "cn", "us"] = "global"
    ui_language: Literal["en-US", "zh-CN"] = "en-US"
    project_notes: PracticeText | None = None
    battery_id: Text | None = None


class SlideDeckRefineRequest(StrictModel):
    deck: dict
    instruction: PracticeText
    slide_index: int | None = Field(default=None, ge=1, le=4)
    ui_language: Literal["en-US", "zh-CN"] = "en-US"
    battery_id: Text | None = None


LabLevel = Literal["L0", "L1", "L2", "L3"]
LabChoice = Annotated[str, Field(min_length=1, max_length=100)]


class LabSimulateRequest(StrictModel):
    """One seeded run of a counterfactual pathway simulator."""
    family_id: Text = Field(max_length=100)
    level: LabLevel = "L1"
    severity: float = Field(1.0, ge=0.25, le=2.0)
    seed: int = Field(42, ge=0, le=100000)
    ui_language: Literal["en-US", "zh-CN"] = "en-US"
    battery_id: Text | None = None


class LabEvaluateRequest(StrictModel):
    """A diagnosis and repair to replay on the same seeded run."""
    family_id: Text = Field(max_length=100)
    level: LabLevel
    detected_violations: list[LabChoice] = Field(max_length=16)
    proposed_interventions: list[LabChoice] = Field(max_length=16)
    verification_checks: list[LabChoice] = Field(max_length=16)
    action_decision: Literal["auto", "apply_baseline", "intervene"] = "auto"
    concept_identified: str | None = Field(default=None, max_length=100)
    severity: float = Field(1.0, ge=0.25, le=2.0)
    seed: int = Field(42, ge=0, le=100000)
    ui_language: Literal["en-US", "zh-CN"] = "en-US"
    battery_id: Text | None = None


LabState = Literal["concept_gap", "assumption_transfer_gap", "external_tooling_gap"]
Probability = Annotated[float, Field(ge=0, le=1)]


class LabProbeTurn(StrictModel):
    probe_id: LabChoice
    outcome: Literal["pass", "fail"]
    # The client can replay a complete turn returned by the server.
    step: int | None = None
    outcome_probability: Probability | None = None
    belief_after: dict[LabState, Probability] | None = None
    entropy_bits_after: float | None = None


class LabEVSIStepRequest(StrictModel):
    """One stateless turn of the sequential probe selector."""
    belief: dict[LabState, Probability] | None = Field(
        default=None, description="Belief after `history`, keyed by latent state. Omit to update "
                                  "the default prior through `history`.")
    history: list[LabProbeTurn] = Field(
        default_factory=list, max_length=10,
        description="Answered probes in order, each with probe_id and a pass or fail outcome.")
    last_probe_id: str | None = Field(default=None, max_length=100)
    last_outcome: Literal["pass", "fail"] | None = None
    depth: int = Field(2, ge=1, le=2)
    asymmetry_ratio: float | None = Field(
        1.5, ge=1.0, le=4.0,
        description="Loss asymmetry of the one-parameter family. Null selects the default loss matrix.")
    ui_language: Literal["en-US", "zh-CN"] = "en-US"


class DebriefRequest(StrictModel):
    workflow_id: Text | None = Field(default=None, max_length=80)
    family_id: Text
    user_diagnosis: PracticeText
    battery_id: Text | None = None
    scored_case_handle: Text | None = None
    active_unscored_families: list[Text] = Field(default_factory=list, max_length=256)
    cued_practice: bool = False
    ui_language: Literal["zh-CN", "en-US"] = "en-US"
    bilingual_mode: BilingualMode = "en_only"
    history: list[PracticeTurn] = Field(default_factory=list, max_length=12)


class RoleplayRequest(StrictModel):
    workflow_id: Text | None = Field(default=None, max_length=80)
    scenario_id: Literal["metric_definition_discrepancy", "logging_schema_migration",
                         "batch_feature_backfill", "cpt_opt_timeline", "cn_metric_discrepancy",
                         "cn_project_depth_defense", "cn_backfill_sla_tradeoff", "cn_internship_timeline"]
    persona: Literal["staff_ds", "hiring_manager", "product_manager"]
    user_message: PracticeText
    directness: Literal["direct", "gentle"] = "direct"
    formality: Literal["formal", "conversational"] = "conversational"
    ui_language: Literal["zh-CN", "en-US"] = "en-US"
    international_overlay: bool = False
    history: list[PracticeTurn] = Field(default_factory=list, max_length=12)


class AssumptionDelta(StrictModel):
    textbook_assumption: Text
    production_violation: Text
    detection_method: Text
    consequence: Text
    justified_response: Text


class CourseConcept(StrictModel):
    id: Text
    canonical_courses: list[Text] = Field(min_length=1)
    topic: Text


class IndustrySkill(StrictModel):
    id: Text
    observable_task: Text
    external_prerequisites: list[Text]
    rubric_dimensions: list[RubricDimension]

    @field_validator("rubric_dimensions")
    @classmethod
    def complete_rubric(cls, values):
        if sorted(values) != sorted(RUBRIC_DIMENSIONS):
            raise ValueError("Each of the four rubric dimensions must appear exactly once")
        return values


class TargetRole(StrictModel):
    role_family: Text
    seniority: Text
    domain: Text


class SkillFamilyEdge(StrictModel):
    edge_id: Text
    transfer_type: Literal["near", "far"]
    status: Literal["proposed", "expert_reviewed", "empirically_tested"]
    course_concept: CourseConcept
    industry_skill: IndustrySkill
    target_roles: list[TargetRole] = Field(min_length=1)
    assumption_delta: list[AssumptionDelta] = Field(min_length=1)
    evidence: list[EvidenceRecord] = Field(min_length=1)
    diagnostic_pair_ids: list[Text] = Field(default_factory=list)


class TransferGraph(StrictModel):
    schema_version: Text
    taxonomy_reference: Text
    disclaimer: Text
    skill_families: list[SkillFamilyEdge] = Field(min_length=1)


class RegisteredConcept(StrictModel):
    id: ConceptID
    source: Literal["course2skill_transfer_graph", "syllabusguard_glossary"]
    source_catalog: Text
    skill_families: list[Text]
    rationale: Text

    @field_validator("skill_families")
    @classmethod
    def distinct_families(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("List each skill family once")
        return values


class PublicConceptRegistry(StrictModel):
    """Versioned list of every concept ID a handoff may carry, with its skill families."""
    schema_version: Literal["1.0.0"]
    registry_id: Text
    registry_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: Text
    crosswalk_status: Literal["proposed", "maintainer_reviewed"]
    crosswalk_note: Text
    concepts: list[RegisteredConcept] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_ids(self):
        if len({concept.id for concept in self.concepts}) != len(self.concepts):
            raise ValueError("Register each public concept ID once")
        return self

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(concept.id for concept in self.concepts)

    def skill_families(self, concept_id: str) -> list[str] | None:
        """Crosswalked edges of a registered concept. None marks an unregistered ID."""
        for concept in self.concepts:
            if concept.id == concept_id:
                return list(concept.skill_families)
        return None


class PublicConceptHandoff(StrictModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    schema_version: Literal["1.0.0"]
    created_at: str = Field(json_schema_extra={"format": "date-time"})
    concept_ids: list[ConceptID]
    ui_language: Literal["en-US", "zh-CN"]
    bilingual_mode: Literal["en_only", "en_with_zh_glossary", "bilingual_bridge"]
    target_roles: list[Role] = Field(default_factory=list)
    international_overlay_enabled: bool = False

    @field_validator("created_at")
    @classmethod
    def rfc3339_timestamp(cls, value):
        if not FormatChecker().conforms(value, "date-time"):
            raise ValueError("Expected an RFC 3339 date-time with offset")
        return value

    @field_validator("concept_ids")
    @classmethod
    def registered_public_concepts(cls, values):
        # Imported here because the registry loader itself depends on this module.
        from .graph_engine import public_concept_registry

        if not set(values) <= set(public_concept_registry().ids):
            raise ValueError("Expected concept IDs from the public concept registry")
        return values


@lru_cache(maxsize=16)
def _randomized_orders(size: int, seed: int) -> tuple[OrderTag, ...]:
    """Assign a locked, sorted roster evenly to both sequences."""
    shuffled = list(range(size))
    rng = Random(seed)
    rng.shuffle(shuffled)
    start = rng.randrange(2)
    orders = ["far_first"] * size
    for i, index in enumerate(shuffled):
        orders[index] = ("far_first", "near_first")[(i + start) % 2]
    return tuple(orders)


class RandomizedAssignment(StrictModel):
    model_config = ConfigDict(frozen=True)
    learner_id: Text
    roster_size: int = Field(ge=2, le=100000)
    roster_index: int = Field(ge=0)
    seed: int

    @property
    def assigned_order(self) -> OrderTag:
        if self.roster_index >= self.roster_size:
            raise ValueError("Learner index outside the prospective roster")
        return _randomized_orders(self.roster_size, self.seed)[self.roster_index]


class DiagnosticBatteryOrder(StrictModel):
    model_config = ConfigDict(frozen=True)
    design: Literal["far_before_near", "randomized_counterbalanced"] = "far_before_near"
    order: OrderTag = "far_first"
    assignment: RandomizedAssignment | None = None

    @model_validator(mode="after")
    def valid_arm(self):
        if self.design == "randomized_counterbalanced":
            if self.assignment is None or self.assignment.assigned_order != self.order:
                raise ValueError("Expected the learner's prospective randomized allocation")
        elif self.order != "far_first" or self.assignment is not None:
            raise ValueError("Near-first requires prospective randomized counterbalancing")
        return self

    @property
    def first_context(self) -> Context:
        return "F" if self.order == "far_first" else "N"


class TransferResponseEvent(StrictModel):
    learner_id: Text
    battery_id: Text
    sequence: int = Field(ge=0)
    pair_id: Text
    concept_id: ConceptID
    item_id: Text
    context: Context
    correct: bool
