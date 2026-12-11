"""Transport-neutral operations shared by the REST API, the MCP server, and the CLI.

Diagnostic functions work on public graph data and rater marks only. Separate
coach requests process voluntarily submitted practice text in memory. A
diagnostic battery lives in process memory as public IDs, an order, and commitment
marks, so its protocol record cannot be rewritten by the caller.
"""

import logging
import os
import re
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import Field, StrictBool, ValidationError, model_validator

from . import active_evsi, career_graph, coach_agent, counterfactual_lab, jd_analyzer, slide_deck
from .career_graph import engine
from .comm_coach import AUTHORIZATION_NOTICE, CORE, coach, load_overlay
from .drill_engine import OBSERVATIONS, DrillSession
from .evsi import STATES, Action, Probe, ProbeDesign, select_probe
from .graph_engine import DATA_ROOT, read_json
from .llm_client import ProviderError
from .schemas import (
    Context, DiagnosticBatteryOrder, PublicConceptHandoff, RandomizedAssignment, StrictModel, Text,
    TransferResponseEvent, DebriefRequest, ArtifactRequest, Discipline, SlideDeckRequest, SlideDeckRefineRequest,
    LabEvaluateRequest, LabEVSIStepRequest, LabSimulateRequest, CopilotRequest, JDGapRequest, WorkspaceCreate,
)
from .transfer_models import PFA, battery_schedule, observed_battery_gap
from .workflow_memory import WorkflowMemory, export_skill_markdown, workflow_payload
from .workspace_store import MEMORY, WorkspaceNotFound, WorkspaceStore

OVERLAY_PATH = DATA_ROOT / "community/overlays/intl_us_recruiting.json"
HANDOFF_SCHEMA = read_json(DATA_ROOT / "schemas/public_concept_handoff.schema.json")
_HANDOFF_CONTRACT = Draft202012Validator(HANDOFF_SCHEMA, format_checker=FormatChecker())

ROLE_RELEVANCE_NOTE = ("Role relevance shows where a skill is used. It does not estimate hiring "
                       "outcomes, and employment readiness is not assessed.")
RESPONSE_HANDLING = ("Written responses stay with the learner. Send only the committed contexts "
                     "and a rater's marks.")
RATING_SCALE = "0 = absent or incorrect, 1 = partly supported, 2 = all elements supported"
COACH_TITLES = {
    "technical_interview": "Technical Interview Follow-Up",
    "stakeholder": "Decision-First Stakeholder Explanation",
    "workplace": "Workplace Standup and PR Review",
}
PROBE_CONTEXT = {Probe.NEAR.value: "N", Probe.FAR.value: "F"}
PROSPECTIVE = "prospective_frozen_battery"
RETROSPECTIVE = "caller_supplied_retrospective"
BATTERY_CAPACITY = 2048
ROSTER_CAPACITY = 256
CASE_CAPACITY = 65536
CASE_HANDLE = re.compile(r"case_[0-9a-f]{12}")


# ---------------------------------------------------------------- request contracts

class ExposureHistory(StrictModel):
    """What the learner has already been shown, reported at the moment of a commitment."""
    assumption_delta_cards: list[Text] = Field(
        default_factory=list, max_length=256,
        description="Skill family edge IDs whose assumption-delta cards were opened.")
    near_items: list[Text] = Field(
        default_factory=list, max_length=256,
        description="Public pair IDs, or case IDs from any battery, whose Near item was shown "
                    "earlier. A case ID this server can no longer match counts against every "
                    "Far commitment.")
    feedback_guides: list[Text] = Field(
        default_factory=list, max_length=256,
        description="Public pair IDs, or case IDs from any battery, whose rater guide or "
                    "feedback was shown earlier.")
    near_history_truncated: StrictBool = Field(
        default=False,
        description="True when client storage pruned an earlier unmatched Near handle.")
    feedback_history_truncated: StrictBool = Field(
        default=False,
        description="True when client storage pruned an earlier unmatched feedback-guide handle.")


class RosterRequest(StrictModel):
    roster_size: int = Field(ge=2, le=100000, description="Learners to counterbalance.")


class BatteryStart(StrictModel):
    pair_ids: list[Text] | None = Field(
        default=None, min_length=1, max_length=256,
        description="Public pair IDs to freeze, for an administrator who already holds them. "
                    "Defaults to every case.")
    skill_families: list[Text] | None = Field(
        default=None, min_length=1, max_length=256,
        description="Skill family edge IDs whose cases to freeze, in place of pair_ids.")
    roster_id: Text | None = Field(
        default=None, description="Server roster for a randomized counterbalanced order.")
    roster_index: int | None = Field(
        default=None, ge=0, description="This learner's slot in that roster.")

    @model_validator(mode="after")
    def one_selection_and_roster_slot(self):
        if self.pair_ids is not None and self.skill_families is not None:
            raise ValueError("Select cases by pair_ids or by skill_families, not both")
        if (self.roster_id is None) != (self.roster_index is None):
            raise ValueError("Send roster_id and roster_index together")
        return self


class BatteryCommit(StrictModel):
    battery_id: Text
    position: int = Field(ge=0, description="Position of the item being committed.")
    exposure_history: ExposureHistory = Field(default_factory=ExposureHistory)


class DrillProgress(StrictModel):
    battery_id: Text = Field(description="Server-issued battery whose current step is wanted.")


class DrillEvaluation(StrictModel):
    battery_id: Text = Field(description="Server-issued battery with every item committed.")
    pair_id: Text = Field(
        description="This battery's case ID, or the public pair ID, whose Far case is scored.")
    observations: list[Text] | None = Field(
        default=None, max_length=64, description="Checklist behaviors a rater saw in the Far response.")
    ratings: dict[str, int] | None = Field(
        default=None, description=f"One rating per rubric dimension. {RATING_SCALE}.")

    @model_validator(mode="after")
    def one_scoring_route(self):
        if (self.observations is None) == (self.ratings is None):
            raise ValueError("Send either a rater's checked observations or ratings")
        return self


class FarProbeRequest(StrictModel):
    """One tool, four steps: start, read the current step, commit, or score."""
    battery_id: Text | None = Field(
        default=None, description="Omit to start a new battery. The reply carries its ID.")
    pair_ids: list[Text] | None = Field(
        default=None, min_length=1, max_length=256,
        description="Public pair IDs to freeze when starting. Defaults to every case.")
    skill_families: list[Text] | None = Field(
        default=None, min_length=1, max_length=256,
        description="Skill family edge IDs whose cases to freeze when starting, in place of "
                    "pair_ids.")
    commit_position: int | None = Field(
        default=None, ge=0, description="Record the learner's commitment to the current item.")
    exposure_history: ExposureHistory | None = Field(
        default=None, description="Sent with a commitment: what the learner had already seen.")
    pair_id: Text | None = Field(default=None, description="Case to score once the battery is complete.")
    observations: list[Text] | None = Field(default=None, max_length=64)
    ratings: dict[str, int] | None = Field(default=None, description=RATING_SCALE)


class PairMarks(StrictModel):
    far_correct: bool
    near_correct: bool


class GapRequest(StrictModel):
    battery_id: Text | None = Field(
        default=None, description="Server-issued battery. Its frozen pairs, order, and weights apply.")
    marks: dict[str, PairMarks] | None = Field(
        default=None, description="With battery_id: a rater's marks keyed by that battery's "
                                  "case IDs or by public pair IDs.")
    events: list[TransferResponseEvent] | None = Field(
        default=None, min_length=2,
        description="Without battery_id: one learner's complete battery in chronological order. "
                    f"The result is labeled {RETROSPECTIVE}.")
    order: DiagnosticBatteryOrder | None = Field(
        default=None, description="Retrospective route only. Declared order of the events.")
    pair_weights: dict[str, float] | None = Field(
        default=None, description="Retrospective route only. Weights summing to one. Defaults to equal.")

    @model_validator(mode="after")
    def one_route(self):
        frozen = self.battery_id is not None or self.marks is not None
        supplied = (self.events is not None or self.order is not None
                    or self.pair_weights is not None)
        if frozen and supplied:
            raise ValueError("A frozen battery supplies its own pairs, order, and weights. "
                             "Send battery_id with marks, or events alone")
        if frozen and (self.battery_id is None or self.marks is None):
            raise ValueError("Send battery_id together with marks")
        if not frozen and self.events is None:
            raise ValueError("Send battery_id with marks, or events for a retrospective calculation")
        return self


class StateValues(StrictModel):
    concept_gap: float
    transfer_gap: float
    external_gap: float

    def ordered(self) -> tuple[float, ...]:
        return tuple(getattr(self, state) for state in STATES)


class ProbeSpec(StrictModel):
    probe: Literal[tuple(p.value for p in Probe)]
    pass_given_state: StateValues = Field(
        description="Probability of an unaided pass under each latent gap.")
    cost: float = Field(description="Cost of the probe in the same units as the losses.")


class EVSIRequest(StrictModel):
    belief: StateValues = Field(description="Prior over the three latent gaps, summing to one.")
    losses: dict[Literal[tuple(a.value for a in Action)], StateValues] = Field(
        description="Loss of choosing each terminal action under each latent gap.")
    probes: list[ProbeSpec] = Field(description="Candidate pre-feedback Near and Far probes.")
    edge_id: str | None = Field(
        default=None, description="Skill family whose evidenced external prerequisites apply.")


class CoachRequest(StrictModel):
    template: Literal[tuple(CORE)]
    directness: Literal["direct", "gentle"] = "direct"
    formality: Literal["formal", "conversational"] = "conversational"
    overlay_enabled: bool = Field(
        default=False, description="Attach the optional international recruiting overlay.")


class CourseQuery(StrictModel):
    label: Text = Field(max_length=200, description="Course code, coarse topic, or canonical concept ID.")
    discipline: Discipline | None = None


class DeltaQuery(StrictModel):
    query: str | None = Field(
        default=None, description="Course code, topic, concept ID, edge ID, or industry skill ID. "
                                  "Omit to list every skill family.")


# ---------------------------------------------------------------- transfer graph

def _family(edge) -> dict:
    data = edge.model_dump()
    # Pair IDs name their method and their family. Published here they would label every
    # diagnostic case before its Far commitment, so only the count leaves the server.
    data["diagnostic_case_count"] = len(data.pop("diagnostic_pair_ids"))
    data["concept_id"] = edge.course_concept.id
    data["role_relevance"] = data.pop("target_roles")
    data["external_skill_gaps"] = list(edge.industry_skill.external_prerequisites)
    data["employment_readiness"] = "unassessed"
    return data


def graph() -> dict:
    eng = engine()
    return {"sources": [g.model_dump(exclude={"skill_families"}) for g in eng.graphs],
            "structure": ["course_concept", "industry_skill", "role_relevance"],
            "role_relevance_note": ROLE_RELEVANCE_NOTE,
            "skill_families": [_family(edge) for edge in eng.edges.values()]}


def multi_major(discipline: Discipline = "all") -> dict:
    catalog = career_graph.families(engine())
    return {"skill_families": [f for f in catalog.values()
                               if discipline in ("all", f["discipline"])]}


def map_course(label: str, discipline: Discipline | None = None) -> dict:
    eng = engine()
    legacy = [{**_family(eng.edges[m["edge_id"]]),
               **{k: v for k, v in m.items() if k != "diagnostic_pair_ids"}}
              for m in eng.map_course(label)]
    found = career_graph.matching_families(career_graph.families(eng), label,
                                           {m["edge_id"] for m in legacy})
    found = [f for f in found if discipline in (None, "all", f["discipline"])]
    # Old clients use matches to select a diagnostic. New clients request a
    # discipline (including all), or use transfer_families for the practice view.
    career = [{**f, "edge_id": f["family_id"]} for f in found]
    return {"query": label, "role_relevance_note": ROLE_RELEVANCE_NOTE,
            "matches": legacy if legacy and discipline is None else career,
            "transfer_families": found}


def lookup_assumption_deltas(query: str | None = None) -> dict:
    eng = engine()
    if query is None or not query.strip():
        edges = list(eng.edges.values())
    else:
        wanted = {match["edge_id"] for match in eng.map_course(query)}
        edges = [edge for edge in eng.edges.values() if edge.edge_id in wanted
                 or query.strip() in (edge.edge_id, edge.industry_skill.id)]
    return {"query": query, "matches": [{
        "edge_id": edge.edge_id, "concept_id": edge.course_concept.id,
        "industry_skill_id": edge.industry_skill.id, "transfer_type": edge.transfer_type,
        "status": edge.status,
        "assumption_delta": [delta.model_dump() for delta in edge.assumption_delta],
        "external_skill_gaps": list(edge.industry_skill.external_prerequisites),
        "evidence": [record.model_dump() for record in edge.evidence]} for edge in edges]}


# ---------------------------------------------------------------- diagnostic battery

def _order_view(order: DiagnosticBatteryOrder) -> dict:
    return {"design": order.design, "order": order.order, "first_context": order.first_context}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class _Roster:
    size: int
    seed: int
    started: set[int] = field(default_factory=set)


@dataclass
class _CoachSession:
    workflows: WorkflowMemory = field(default_factory=WorkflowMemory)
    debrief_families: set[str] = field(default_factory=set)
    live_roleplay: bool = False


@dataclass
class _Battery:
    battery_id: str
    learner_id: str
    pair_ids: tuple[str, ...]
    weights: dict[str, float]
    order: DiagnosticBatteryOrder
    frozen_at: str
    session: DrillSession
    schedule: list[tuple[str, Context]]
    # Pair ID to the random case ID minted for this battery alone. Pair IDs name their
    # method, so only these handles are shown until every item is committed.
    cases: dict[str, str]
    commitments: list[dict] = field(default_factory=list)
    scored: set[str] = field(default_factory=set)
    coach_owner: str | None = None
    coach_active: bool = True

    def pair(self, identifier: str) -> str:
        """Resolve one of this battery's case IDs or a public pair ID. Nothing is echoed."""
        for pair_id, case in self.cases.items():
            if case == identifier:
                return pair_id
        if identifier not in engine().pairs:
            raise ValueError("Unknown public diagnostic case")
        return identifier


class BatteryStore:
    """Server-owned protocol records, held in this process only.

    A record holds public IDs, the frozen order and weights, and one entry per
    commitment. The oldest records are dropped once capacity is reached. Case IDs
    are kept apart from their batteries so that a later battery can still match
    an exposure reported under an earlier battery's handle.
    """

    def __init__(self, capacity: int = BATTERY_CAPACITY, roster_capacity: int = ROSTER_CAPACITY,
                 case_capacity: int = CASE_CAPACITY):
        self.lock = threading.RLock()
        self.capacity, self.roster_capacity = capacity, roster_capacity
        self.case_capacity = case_capacity
        self.batteries: OrderedDict[str, _Battery] = OrderedDict()
        self.rosters: OrderedDict[str, _Roster] = OrderedDict()
        self.cases: OrderedDict[str, str] = OrderedDict()
        self.coach_sessions: OrderedDict[str, _CoachSession] = OrderedDict()

    def mint_cases(self, pair_ids) -> dict[str, str]:
        """One fresh random handle per pair. No function of a pair ID enters a handle."""
        minted = {}
        for pair_id in pair_ids:
            case = f"case_{secrets.token_hex(6)}"
            while case in self.cases:
                case = f"case_{secrets.token_hex(6)}"
            self.keep(self.cases, case, pair_id, self.case_capacity)
            minted[pair_id] = case
        return minted

    def keep(self, table: OrderedDict, key: str, record, capacity: int) -> None:
        table[key] = record
        while len(table) > capacity:
            table.popitem(last=False)

    def battery(self, battery_id: str) -> _Battery:
        record = self.batteries.get(battery_id)
        if record is None:
            raise ValueError("Unknown or expired battery")
        return record


_STORE = BatteryStore()


def diagnostic_pairs() -> dict:
    """Administration catalog: counts only. No case ID, prompt, concept, or family."""
    count = len(engine().pairs)
    return {
        "case_count": count, "items_per_case": 2, "total_items": 2 * count,
        "case_ids": "minted_at_random_for_each_battery",
        "case_order": "drawn_at_random_for_each_battery",
        "order": {**_order_view(DiagnosticBatteryOrder()),
                  "rule": "Every uncued Far case is administered before any Near item. "
                          "Near-first requires a slot in a server-drawn counterbalanced roster."},
        "prompt_release": "one_item_per_recorded_commitment",
        "label_release": "after_full_battery",
        "feedback_release": "after_full_battery",
        "start": "POST /api/battery/start"}


def battery_roster(request: RosterRequest) -> dict:
    """Draw a counterbalanced allocation on the server. The seed never leaves it."""
    roster_id = "roster_" + secrets.token_urlsafe(12)
    with _STORE.lock:
        _STORE.keep(_STORE.rosters, roster_id, _Roster(request.roster_size, secrets.randbits(62)),
                    _STORE.roster_capacity)
    return {"roster_id": roster_id, "roster_size": request.roster_size,
            "design": "randomized_counterbalanced",
            "allocation": "The server drew this allocation when the roster was created. Each "
                          "roster index starts one battery, and its arm is disclosed at that start."}


def _selected_pairs(request: BatteryStart) -> list[str]:
    eng = engine()
    if request.pair_ids is not None:
        if not set(request.pair_ids) <= set(eng.pairs):
            raise ValueError("Unknown public diagnostic case")
        return list(request.pair_ids)
    if request.skill_families is not None:
        families = set(request.skill_families)
        if not families <= set(eng.edges):
            raise ValueError("Unknown skill family")
        return [pair_id for pair_id, pair in eng.pairs.items() if pair["skill_family"] in families]
    return list(eng.pairs)


def battery_start(request: BatteryStart, coach_owner: str | None = None) -> dict:
    """Freeze pairs, equal weights, and order, then release the first prompt only.

    The server draws the case order and mints the case IDs afresh for each battery,
    so neither a position nor a handle identifies a pair, concept, or skill family.
    """
    eng = engine()
    drawn = _selected_pairs(request)
    secrets.SystemRandom().shuffle(drawn)
    pair_ids = tuple(drawn)
    battery_id = "battery_" + secrets.token_urlsafe(16)
    with _STORE.lock:
        roster = None
        order, learner_id = DiagnosticBatteryOrder(), battery_id
        if request.roster_id is not None:
            roster = _STORE.rosters.get(request.roster_id)
            if roster is None or request.roster_index >= roster.size:
                raise ValueError("Unknown roster or roster index")
            if request.roster_index in roster.started:
                raise ValueError("This roster index already started its battery")
            learner_id = f"{request.roster_id}:{request.roster_index}"
            assignment = RandomizedAssignment(learner_id=learner_id, roster_size=roster.size,
                                              roster_index=request.roster_index, seed=roster.seed)
            order = DiagnosticBatteryOrder(design="randomized_counterbalanced",
                                           order=assignment.assigned_order, assignment=assignment)
        schedule = battery_schedule(pair_ids, order)
        battery = _Battery(
            battery_id=battery_id, learner_id=learner_id, pair_ids=pair_ids,
            weights=dict.fromkeys(pair_ids, 1 / len(pair_ids)), order=order, frozen_at=_now(),
            session=DrillSession(eng, pair_ids, order), schedule=schedule,
            cases=_STORE.mint_cases(pair_ids), coach_owner=coach_owner)
        if roster is not None:
            roster.started.add(request.roster_index)
        _STORE.keep(_STORE.batteries, battery_id, battery, _STORE.capacity)
        return _battery_view(battery)


def _seen(identifiers: list[str]) -> tuple[set[str], bool]:
    """Pairs named by a reported history, and whether a case ID could not be matched.

    Call with the store lock held. A well-formed case ID with no record here came from a
    battery this process no longer holds, so the pair it stood for cannot be ruled out.
    """
    pairs, unmatched = set(), False
    for identifier in identifiers:
        if identifier in engine().pairs:
            pairs.add(identifier)
        elif CASE_HANDLE.fullmatch(identifier) is None:
            raise ValueError("Exposure history must name public diagnostic cases")
        elif identifier in _STORE.cases:
            pairs.add(_STORE.cases[identifier])
        else:
            unmatched = True
    return pairs, unmatched


def _exposure(commitment: dict) -> dict:
    sources = commitment["exposure_sources"]
    classification = "prior_exposure_recorded" if sources else "no_exposure_recorded"
    if "unverified_coach_session" in sources:
        classification = "unverified_coach_session"
    return {"classification": classification,
            "sources": list(sources), "classified_at": "far_commitment"}


def _battery_view(battery: _Battery) -> dict:
    """The current step. Labels and guides appear only once every item is committed."""
    eng = engine()
    base = {"battery_id": battery.battery_id, "protocol_status": PROSPECTIVE,
            "frozen_at": battery.frozen_at,
            "pair_ids": [battery.cases[pair_id] for pair_id in battery.pair_ids],
            "weights": {battery.cases[pair_id]: w for pair_id, w in battery.weights.items()},
            "order": _order_view(battery.order), "total_items": len(battery.schedule),
            "committed_items": len(battery.commitments), "feedback_release": "after_full_battery"}
    item = battery.session.prompt()
    if item is not None:
        pair_id, _ = battery.schedule[item["position"]]
        return {"stage": "administer", **base,
                "item": {**item, "case_id": battery.cases[pair_id]},
                "response_handling": RESPONSE_HANDLING}
    far = {c["pair_id"]: c for c in battery.commitments if c["context"] == "F"}
    return {"stage": "rate", **base, "rating_scale": RATING_SCALE, "cases": [{
        "case_id": battery.cases[pair_id], "pair_id": pair_id,
        "skill_family": eng.pairs[pair_id]["skill_family"],
        "concept_id": eng.pairs[pair_id]["concept_id"],
        "items": {"F": eng.pairs[pair_id]["far_item_uncued"]["item_id"],
                  "N": eng.pairs[pair_id]["near_item"]["item_id"]},
        "far_exposure": _exposure(far[pair_id]),
        "assessor_guide": battery.session.assessor_guide(pair_id),
        "observation_checklist": ({dim: list(labels) for dim, labels in OBSERVATIONS[pair_id].items()}
                                  if pair_id in OBSERVATIONS else None)}
        for pair_id in battery.pair_ids]}


def battery_commit(request: BatteryCommit, coach_owner: str | None = None) -> dict:
    """Record one commitment, then release the next item or the rater's guides.

    A Far commitment is classified against the exposure history as of this call:
    a matching assumption-delta card, Near item, or feedback guide seen earlier
    marks that observation as exposed for good. So does an earlier Near item or
    guide reported under a case ID that can no longer be matched to a pair.
    """
    eng = engine()
    history = request.exposure_history
    if not set(history.assumption_delta_cards) <= set(eng.edges):
        raise ValueError("Exposure history must name public skill families")
    with _STORE.lock:
        seen_near, unmatched_near = _seen(history.near_items)
        seen_guides, unmatched_guides = _seen(history.feedback_guides)
        unmatched_near = unmatched_near or history.near_history_truncated
        unmatched_guides = unmatched_guides or history.feedback_history_truncated
        battery = _STORE.battery(request.battery_id)
        if not battery.coach_active:
            raise ValueError("This diagnostic battery was closed")
        item = battery.session.prompt()
        if item is None or item["position"] != request.position:
            raise ValueError("Commit the currently administered item exactly once")
        pair_id, context = battery.schedule[request.position]
        commitment = {"position": request.position, "pair_id": pair_id, "context": context,
                      "committed_at": _now()}
        if context == "F":
            released = {c["pair_id"] for c in battery.commitments if c["context"] == "N"}
            session = _STORE.coach_sessions.get(battery.coach_owner)
            commitment["exposure_sources"] = [name for name, seen in (
                ("assumption_delta_card",
                 eng.pairs[pair_id]["skill_family"] in history.assumption_delta_cards),
                ("near_item", pair_id in seen_near or pair_id in released),
                ("feedback_guide", pair_id in seen_guides),
                ("unverified_coach_session", battery.coach_owner is not None and
                 (coach_owner != battery.coach_owner or session is None)),
                ("coach_debrief", session and eng.pairs[pair_id]["skill_family"] in session.debrief_families),
                ("live_roleplay", session and session.live_roleplay),
                ("unidentified_near_item", unmatched_near),
                ("unidentified_feedback_guide", unmatched_guides)) if seen]
        battery.session.commit(request.position)
        battery.commitments.append(commitment)
        return _battery_view(battery)


def drill_next(request: DrillProgress) -> dict:
    """The battery's current step, read from the server record. Nothing advances."""
    with _STORE.lock:
        return _battery_view(_STORE.battery(request.battery_id))


def drill_evaluate(request: DrillEvaluation) -> dict:
    """Score one uncued Far case on four independent dimensions after the full battery."""
    with _STORE.lock:
        battery = _STORE.battery(request.battery_id)
        pair_id = battery.pair(request.pair_id)
        if request.ratings is not None:
            feedback = battery.session.feedback(pair_id, request.ratings)
        else:
            battery.session.assessor_guide(pair_id)  # Reject early or unscheduled feedback first.
            if pair_id not in OBSERVATIONS:
                raise ValueError("This case has no observation checklist. Send ratings instead")
            feedback = battery.session.score_observations(pair_id, request.observations)
        battery.scored.add(pair_id)
        return {"stage": "feedback", "battery_id": battery.battery_id, "protocol_status": PROSPECTIVE,
                "pair_id": pair_id, "case_id": battery.cases[pair_id], "context": "F",
                "order": _order_view(battery.order), "rating_scale": RATING_SCALE, **feedback}


def far_transfer_probe(request: FarProbeRequest, owner: str | None = None) -> dict:
    """Start a battery, read its current step, record a commitment, or score a case."""
    marks = request.observations is not None or request.ratings is not None
    if request.battery_id is None:
        if marks or request.commit_position is not None or request.pair_id is not None \
                or request.exposure_history is not None:
            raise ValueError("Start a battery first. Its battery_id binds every later step")
        return battery_start(BatteryStart(pair_ids=request.pair_ids,
                                          skill_families=request.skill_families), owner)
    if request.pair_ids is not None or request.skill_families is not None:
        raise ValueError("The cases of a battery are frozen when it starts")
    if request.commit_position is not None:
        if marks or request.pair_id is not None:
            raise ValueError("Commit an item or score a case, one step per call")
        return battery_commit(BatteryCommit(
            battery_id=request.battery_id, position=request.commit_position,
            exposure_history=request.exposure_history or ExposureHistory()), owner)
    if request.exposure_history is not None:
        raise ValueError("Exposure history accompanies a commitment")
    if request.pair_id is not None or marks:
        if request.pair_id is None:
            raise ValueError("Name the case to score")
        return drill_evaluate(DrillEvaluation(
            battery_id=request.battery_id, pair_id=request.pair_id,
            observations=request.observations, ratings=request.ratings))
    return drill_next(DrillProgress(battery_id=request.battery_id))


# ---------------------------------------------------------------- Near/Far measurement

def _pfa_report(events: list[TransferResponseEvent]) -> dict:
    # Separate Near and Far states. A Far-only replay must reproduce every Far prediction.
    model, far_only = PFA(), PFA()
    trajectory = []
    for event in events:
        prediction = model.observe(event)
        if event.context == "F" and far_only.observe(event) != prediction:
            raise ArithmeticError("Far prediction depended on Near history")
        trajectory.append({"sequence": event.sequence, "pair_id": event.pair_id,
                           "context": event.context, "p_correct_before_response": prediction})
    forecast = {}
    for event in events:
        upcoming = event.model_copy(update={"sequence": events[-1].sequence + 1})
        forecast.setdefault(event.concept_id, {})[event.context] = model.predict(upcoming)
    return {"model": "context_specific_pfa", "parameters": "uncalibrated_defaults",
            "far_initialized_from_near": False, "context_isolation_check": "passed",
            "pre_response_predictions": trajectory, "next_response": forecast}


def _gap_report(events, order: DiagnosticBatteryOrder, weights: dict[str, float]) -> dict:
    gap = observed_battery_gap(events, order, weights)
    return {**gap, "label": "Observed Battery Gap",
            "calibration": "Item difficulties are uncalibrated. Read Delta_transfer as an observed "
                           "battery gap alongside both absolute scores, never as a readiness estimate.",
            "pfa": _pfa_report(events)}


def _frozen_gap(battery_id: str, marks: dict[str, PairMarks]) -> dict:
    """Score a server-administered battery. Pairs, order, and weights come from its record."""
    eng = engine()
    with _STORE.lock:
        battery = _STORE.battery(battery_id)
        if battery.session.prompt() is not None:
            raise ValueError("Complete this diagnostic battery before computing its gap")
        resolved = {battery.pair(key): value for key, value in marks.items()}
        if len(resolved) != len(marks) or set(resolved) != set(battery.pair_ids):
            raise ValueError("Send one pair of marks for each case frozen in this battery")
        commitments = [dict(c) for c in battery.commitments]
        order, weights, learner_id = battery.order, dict(battery.weights), battery.learner_id
        frozen_at, pair_ids = battery.frozen_at, list(battery.pair_ids)

    events = []
    for commitment in commitments:
        pair, context = eng.pairs[commitment["pair_id"]], commitment["context"]
        mark = resolved[commitment["pair_id"]]
        events.append(TransferResponseEvent(
            learner_id=learner_id, battery_id=battery_id, sequence=commitment["position"],
            pair_id=commitment["pair_id"], concept_id=pair["concept_id"],
            item_id=pair["far_item_uncued" if context == "F" else "near_item"]["item_id"],
            context=context, correct=mark.far_correct if context == "F" else mark.near_correct))
    far = [{"pair_id": c["pair_id"], "position": c["position"], "committed_at": c["committed_at"],
            **_exposure(c)} for c in commitments if c["context"] == "F"]
    exposed = sum(1 for entry in far if entry["sources"])
    unverified = any(entry["classification"] == "unverified_coach_session" for entry in far)
    return {**_gap_report(events, order, weights), "protocol_status": PROSPECTIVE,
            "battery": {"battery_id": battery_id, "frozen_at": frozen_at, "pair_ids": pair_ids,
                        "pair_weights": weights, "weights_rule": "equal, frozen before the first prompt"},
            "order_control": {**_order_view(order), "check": "passed", "prospective": True,
                              "rule": "The server froze the pairs, weights, and order before the "
                                      "first prompt and released one item per recorded commitment."},
            "far_observations": far,
            "far_exposure": {
                "classification": ("unverified_coach_session" if unverified else
                                   "prior_exposure_recorded" if exposed else "no_exposure_recorded"),
                "far_score_label": ("unverified_coach_session" if unverified else
                                    "cued_practice" if exposed else "uncued"),
                "exposed_observations": exposed, "far_observations": len(far),
                "basis": "Views reported with each Far commitment, plus the server's own record "
                         "of earlier Near items and coaching. A view the server cannot match to a "
                         "case counts as exposure. Session mismatches are recorded separately."}}


def _retrospective_gap(request: GapRequest) -> dict:
    """Arithmetic on caller-supplied events. Nothing about their administration is verified."""
    eng = engine()
    events = request.events
    for event in events:
        pair = eng.pairs.get(event.pair_id)
        key = "far_item_uncued" if event.context == "F" else "near_item"
        if (pair is None or pair["concept_id"] != event.concept_id
                or pair[key]["item_id"] != event.item_id):
            raise ValueError("Events must reference public diagnostic pairs and their matched items")
    order = request.order or DiagnosticBatteryOrder()
    pairs = list(dict.fromkeys(event.pair_id for event in events))
    weights = request.pair_weights or dict.fromkeys(pairs, 1 / len(pairs))
    return {**_gap_report(events, order, weights), "protocol_status": RETROSPECTIVE,
            "order_control": {**_order_view(order), "check": "not_verified", "prospective": False,
                              "rule": "The submitted sequence matches the declared order. The server "
                                      "did not administer this battery, so its order, pair "
                                      "selection, and weights are caller-supplied."},
            "far_exposure": {"classification": "not_recorded", "far_score_label": "exposure_unknown",
                             "basis": "No server-recorded commitments exist for these events."}}


def transfer_gap(request: GapRequest) -> dict:
    if request.battery_id is not None:
        return _frozen_gap(request.battery_id, request.marks)
    return _retrospective_gap(request)


# ---------------------------------------------------------------- EVSI

def evsi_select(request: EVSIRequest) -> dict:
    edge = None
    if request.edge_id is not None:
        edge = engine().edges.get(request.edge_id)
        if edge is None:
            raise ValueError("Unknown skill family")
    losses = {Action(name): values.ordered() for name, values in request.losses.items()}
    belief = request.belief.ordered()
    result = select_probe(belief, losses, [
        ProbeDesign(Probe(spec.probe), spec.pass_given_state.ordered(), spec.cost)
        for spec in request.probes], edge=edge)

    acquire = result["decision_type"] == "probe"
    ranked = sorted(result["probes"].items(), key=lambda kv: kv[1]["net_evsi"], reverse=True)
    probes = [{"rank": rank, "probe": name, "context": PROBE_CONTEXT[name], **estimate,
               "selected": acquire and result["decision"] == name}
              for rank, (name, estimate) in enumerate(ranked, start=1)]
    actions = []
    for action, costs in losses.items():
        eligible = action != Action.RESOURCE or bool(result["external_prerequisites"])
        actions.append({
            "action": action.value, "eligible": eligible,
            "expected_loss": sum(p * c for p, c in zip(belief, costs)) if eligible else None,
            "lowest_loss_now": action.value == result["current_terminal_action"],
            "selected": not acquire and result["decision"] == action.value})
    return {**result, "states": list(STATES), "information_probes": probes,
            "terminal_actions": actions,
            "resource_effectiveness": "not_measured",
            "note": "Probes acquire information before feedback. Terminal actions end the "
                    "decision and are never ranked as probes."}


# ---------------------------------------------------------------- communication

class DebriefLocked(ValueError):
    def __init__(self, message="Finish submitting this diagnostic item first so uncued scoring stays uncontaminated"):
        super().__init__(message)


def establish_coach_session(cookie: str | None) -> str:
    with _STORE.lock:
        if cookie in _STORE.coach_sessions:
            _STORE.coach_sessions.move_to_end(cookie)
            return cookie
        owner = secrets.token_hex(24)
        _STORE.keep(_STORE.coach_sessions, owner, _CoachSession(workflows=_restored_memory()),
                    _STORE.capacity)
        return owner


def has_uncommitted_far(owner: str) -> bool:
    with _STORE.lock:
        return any(b.coach_active and b.coach_owner == owner and
                   any(context == "F" for _, context in b.schedule[len(b.commitments):])
                   for b in _STORE.batteries.values())


def reserve_live_roleplay(owner: str) -> bool:
    """Record prospective exposure atomically with permission to release provider prose."""
    with _STORE.lock:
        session = _STORE.coach_sessions.get(owner)
        if session is None or has_uncommitted_far(owner):
            return False
        session.live_roleplay = True
        return True


def close_coach_battery(request: DrillProgress, owner: str):
    """The browser discarded this battery. Its original commitments remain immutable."""
    with _STORE.lock:
        record = _STORE.battery(request.battery_id)
        if record.coach_owner != owner:
            raise ValueError("Unknown battery for this session")
        record.coach_active = False
        return {"closed": True}


def _check_family_lock(family_id, owner, battery=None):
    for b in _STORE.batteries.values():
        if b is not battery and not (owner and b.coach_owner == owner and b.coach_active):
            continue
        if any(p not in b.scored and engine().pairs[p]["skill_family"] == family_id for p in b.pair_ids):
            raise DebriefLocked()


def workflow_memory(owner):
    with _STORE.lock:
        session = _STORE.coach_sessions.get(owner)
        if session is None:
            raise DebriefLocked("Refresh your practice session and try again")
        return session.workflows


def workflow_skill(owner, workflow_id):
    row = workflow_memory(owner).get(workflow_id)
    return {"workflow_id": row.id, "filename": "SKILL.md", "markdown": export_skill_markdown(row)}


def _plan(memory, request, discipline, market, kind):
    candidates = memory.retrieve("", discipline, market, kind, top_k=24)
    if request.workflow_id:
        for workflow in candidates:
            if workflow.id == request.workflow_id:
                return workflow
        raise ValueError("Workflow does not match the selected practice context")
    return candidates[0]


def _remember(result, memory, plan, discipline, market, kind, tools):
    induced = memory.induce_from_execution(discipline, market, kind, tools, used_id=plan.id)
    persist_workflows(memory, plan.id, induced.id)
    # Keep volatile counters in the catalog, so repeating an offline export is deterministic.
    return {**result, "workflow_used": {"id": plan.id, "name_en": plan.name_en, "name_zh": plan.name_zh,
                                        "source": plan.source}, "workflow_induced": induced.id}


def _has_protected_answer(text, scored_pair=None):
    prose = " ".join(text.casefold().split())
    items = (pair["far_item_uncued"] for pair in engine().pairs.values() if pair is not scored_pair)
    return any(" ".join(anchor.casefold().split()) in prose for item in items
               for anchor in (item["prompt_en"], *item["rubric"].values()))


has_protected_answer = _has_protected_answer


def _check_slide_lock(owner, battery_id):
    with _STORE.lock:
        supplied = _STORE.battery(battery_id) if battery_id else None
        for battery in _STORE.batteries.values():
            if (battery is supplied or battery.coach_owner == owner) and battery.coach_active:
                if len(battery.commitments) < len(battery.schedule):
                    raise DebriefLocked()


def _release_slides(deck, owner, battery_id):
    result = {"deck": deck, "marp_markdown": slide_deck.render_marp_markdown(deck),
              "beamer_latex": slide_deck.render_beamer_latex(deck)}
    with _STORE.lock:
        _check_slide_lock(owner, battery_id)
        session = _STORE.coach_sessions.get(owner)
        if session is None:
            raise DebriefLocked("Refresh your practice session and try again")
        session.debrief_families.add(deck["family_id"])
    return result


def agent_slide_deck(request: SlideDeckRequest, owner: str, client_factory):
    _check_slide_lock(owner, request.battery_id)
    if request.project_notes and _has_protected_answer(request.project_notes):
        raise ValueError("Use a fresh project summary for this deck")
    deck = slide_deck.build_career_slide_deck(**request.model_dump(exclude={"battery_id"}))
    return _release_slides(deck, owner, request.battery_id)


def agent_slide_deck_refine(request: SlideDeckRefineRequest, owner: str, client_factory):
    _check_slide_lock(owner, request.battery_id)
    notes = request.deck.get("project_notes")
    if _has_protected_answer(request.instruction) or (isinstance(notes, str) and _has_protected_answer(notes)):
        raise ValueError("Use a fresh project summary or slide instruction")
    deck = slide_deck.refine_career_slide_deck(**request.model_dump(exclude={"battery_id"}),
                                               client=client_factory())
    return _release_slides(deck, owner, request.battery_id)


def agent_artifact(request: ArtifactRequest, owner: str, client_factory):
    family = career_graph.families(engine()).get(request.family_id)
    if not family or request.discipline not in ("all", family["discipline"]):
        raise ValueError("Unknown family for this discipline")
    with _STORE.lock:
        if request.family_id in request.active_unscored_families:
            raise DebriefLocked()
        battery = _STORE.battery(request.battery_id) if request.battery_id else None
        _check_family_lock(request.family_id, owner, battery)
    if request.user_project_notes and _has_protected_answer(request.user_project_notes):
        raise ValueError("Use a fresh project summary for this artifact")
    discipline = family["discipline"]
    market = "any" if request.target_market == "global" else request.target_market
    memory = workflow_memory(owner)
    plan = _plan(memory, request, discipline, market, request.artifact_type)
    executed = ["read_career_family"]
    result = coach_agent.career_artifact(request, family, client_factory(), plan, executed)
    with _STORE.lock:
        _check_family_lock(request.family_id, owner, battery)
        session = _STORE.coach_sessions.get(owner)
        if session is None:
            raise DebriefLocked("Refresh your practice session and try again")
        session.debrief_families.add(request.family_id)
    return _remember(result, memory, plan, discipline, market, request.artifact_type, executed)


def agent_debrief(request: DebriefRequest, owner: str | None, client_factory):
    eng = engine()
    edge = eng.edges.get(request.family_id)
    if edge is None:
        raise ValueError("Unknown skill family")
    with _STORE.lock:
        if edge.edge_id in request.active_unscored_families:
            raise DebriefLocked()
        battery = _STORE.battery(request.battery_id) if request.battery_id else None
        session = _STORE.coach_sessions.get(owner)
        if request.cued_practice and not session and not (battery and request.scored_case_handle):
            raise DebriefLocked("Establish your coach session at /api/agent/status and use its session cookie")
        _check_family_lock(edge.edge_id, owner, battery)
        scored_pair = None
        if request.scored_case_handle:
            if battery:
                scored_pair = next((eng.pairs[p] for p in battery.scored
                                    if battery.cases[p] == request.scored_case_handle
                                    and eng.pairs[p]["skill_family"] == edge.edge_id), None)
            if scored_pair is None:
                raise ValueError("The scored case must match this battery and family")
        elif not request.cued_practice:
            raise ValueError("Supply the scored battery and case handle or explicitly start cued practice")
        memory = workflow_memory(owner)
        plan = _plan(memory, request, "ds_math", "any", "debrief")
        client = client_factory()
        # Record before release, under the same lock as Far commitments and starts.
        if session:
            session.debrief_families.add(edge.edge_id)
    result = coach_agent.debrief_diagnosis(request, client, edge, scored_pair,
                                          protected=lambda: has_uncommitted_far(owner), workflow=plan)
    if client.base_url:
        # A provider can repeat a held-out answer from memory or from caller-supplied history.
        if _has_protected_answer(result["reply"] + " " + result["socratic_follow_up"], scored_pair):
            raise ProviderError("Provider returned a protected diagnostic answer")
    result = coach_agent.critique_coaching_response(result, request, career_graph.families(eng)[edge.edge_id])
    sequence = [entry["tool"] for entry in result["tool_trace"]]
    return _remember(result, memory, plan, "ds_math", "any", "debrief", [*sequence, "critique_coaching_response"])


def agent_roleplay(request, owner, client_factory):
    memory = workflow_memory(owner)
    market = "cn" if request.scenario_id in coach_agent.CN_DRILLS else "us" if request.scenario_id == coach_agent.AUTH_SCENARIO else "any"
    plan = _plan(memory, request, "all", market, "roleplay")
    result = coach_agent.roleplay_turn(request, client_factory(), lambda: has_uncommitted_far(owner),
                                      lambda: reserve_live_roleplay(owner), workflow=plan)
    side = result["coaching_feedback"]
    prose = "\n".join([result["stakeholder_reply"], side["sharper_phrasing"], *side["strengths"], *side["clarity_checks"]])
    if _has_protected_answer(prose):
        raise ProviderError("Provider returned a protected diagnostic answer")
    sequence = [entry["tool"] for entry in result["tool_trace"]]
    return _remember(result, memory, plan, "all", market, "roleplay", [*sequence, "critique_coaching_response"])


def comm_coach(request: CoachRequest) -> dict:
    practice = coach(request.template, directness=request.directness,
                     formality=request.formality, overlay_enabled=request.overlay_enabled)
    return {"template": request.template, "title": COACH_TITLES[request.template], **practice,
            "assessment_scope": "Feedback covers structure, evidence, and clarity. Accent and "
                                "native-ness are never graded.",
            "legal_notice": AUTHORIZATION_NOTICE if request.overlay_enabled else None}


def coach_templates() -> dict:
    return {"templates": [{"template": key, "title": COACH_TITLES[key], "task": CORE[key][0]}
                          for key in CORE],
            "directness": ["direct", "gentle"], "formality": ["formal", "conversational"],
            "scenarios": [{"id": name, "brief": brief[0],
                           "legal_notice": AUTHORIZATION_NOTICE if name == coach_agent.AUTH_SCENARIO else None}
                          for name, brief in coach_agent.SCENARIOS.items() if name not in coach_agent.CN_DRILLS]}


CN_OVERLAY_ID = "cn_tech_quant_recruiting"


def recruiting_overlay(overlay_id: str) -> dict:
    if overlay_id == CN_OVERLAY_ID:
        return coach_agent.CN_OVERLAY
    if overlay_id == "intl_us_recruiting":
        return intl_overlay()
    raise KeyError(overlay_id)


def overlay_catalog() -> dict:
    return {"overlays": [{"overlay_id": key, "title": recruiting_overlay(key)["title"]}
                         for key in ("intl_us_recruiting", CN_OVERLAY_ID)]}


def open_source_tasks(category: str | None, family_id: str | None) -> dict:
    catalog = read_json(DATA_ROOT / "community/benchmarks/open_source_transfer_tasks.json")
    return {"tasks": [row for row in catalog["tasks"]
                      if (category is None or row["category"] == category)
                      and (family_id is None or family_id in row["mapped_family_ids"]
                           or family_id in row["mapped_task_ids"])]}


def intl_overlay() -> dict:
    """The community overlay file, with the notice attached to each authorization answer."""
    raw = read_json(OVERLAY_PATH)
    rendered = load_overlay(OVERLAY_PATH)
    return {"schema_version": raw["schema_version"], "overlay_id": raw["overlay_id"],
            "title": raw["title"], "legal_disclaimer": raw["legal_disclaimer"],
            "legal_notice": rendered["legal_notice"],
            "scope": "Communication and planning support only. Technical standards are unchanged.",
            "recruiting_calendar_radar": rendered["calendar"],
            "communication_drills": rendered["communication_drills"]}


# ---------------------------------------------------------------- workspace persistence

DB_PATH_ENV = "COURSE2SKILL_DB_PATH"
UNSCORED_BATTERY = "Score or close your diagnostic battery first so uncued scoring stays uncontaminated"
_WORKSPACES: WorkspaceStore | None = None
_SHARED_MEMORY: WorkflowMemory | None = None
_WORKSPACES_LOCK = threading.RLock()
_LOG = logging.getLogger("course2skill")


def configure_workspace_store(db_path=None) -> WorkspaceStore:
    """Open the workspace database and close the previous one.

    Without a path the store follows COURSE2SKILL_DB_PATH, and stays in memory when that
    is unset. Reopening the same file restores its workspaces and learned workflows.
    """
    global _WORKSPACES, _SHARED_MEMORY
    store = WorkspaceStore(db_path if db_path is not None else (os.getenv(DB_PATH_ENV) or MEMORY))
    with _WORKSPACES_LOCK:
        previous, _WORKSPACES, _SHARED_MEMORY = _WORKSPACES, store, None
    if previous is not None:
        previous.close()
    return store


def workspace_store() -> WorkspaceStore:
    """The open store. A serving process that cannot open its configured file uses memory.

    Practice sessions read this store too, so an unwritable volume would otherwise fail the
    diagnostic, lab and coaching endpoints while the health check stays green. The workspace
    list reports `persistent: false` in that case. `configure_workspace_store` stays strict.
    """
    global _WORKSPACES
    with _WORKSPACES_LOCK:
        if _WORKSPACES is None:
            path = os.getenv(DB_PATH_ENV) or MEMORY
            try:
                _WORKSPACES = WorkspaceStore(path)
            except ValueError:
                _LOG.warning("Cannot open %s=%s. Workspaces stay in memory and end with this process.",
                             DB_PATH_ENV, path)
                _WORKSPACES = WorkspaceStore()
        return _WORKSPACES


def _restored_memory() -> WorkflowMemory:
    """Seeded workflows, plus the learned ones when the database is durable.

    An in-memory database keeps each practice session's learned workflows to itself.
    """
    memory = WorkflowMemory()
    store = workspace_store()
    if store.persistent:
        memory.restore(row["payload"] for row in store.list_learned_workflows())
    return memory


def copilot_memory(owner) -> WorkflowMemory:
    """The session's workflow memory, or a process-wide one for a caller without a session."""
    global _SHARED_MEMORY
    with _STORE.lock:
        session = _STORE.coach_sessions.get(owner)
        if session is not None:
            return session.workflows
    with _WORKSPACES_LOCK:
        if _SHARED_MEMORY is None:
            _SHARED_MEMORY = _restored_memory()
        return _SHARED_MEMORY


def persist_workflows(memory: WorkflowMemory, *workflow_ids) -> None:
    """Mirror learned workflows to the workspace database. Seeded ones ship with the code."""
    store = workspace_store()
    for workflow_id in dict.fromkeys(workflow_ids):
        try:
            row = memory.get(workflow_id)
        except KeyError:
            continue
        if row.source == "online_induced":
            store.upsert_learned_workflow(row.id, workflow_payload(row))


def forget_workflow(owner, workflow_id) -> None:
    workflow_memory(owner).delete(workflow_id)
    workspace_store().delete_learned_workflow(workflow_id)


def workspace_list() -> dict:
    store = workspace_store()
    return {"workspaces": store.list_workspaces(), "persistent": store.persistent}


def workspace_create(request: WorkspaceCreate) -> dict:
    return {"workspace": workspace_store().create_workspace(**request.model_dump())}


def workspace_detail(workspace_id: str) -> dict:
    store = workspace_store()
    return {"workspace": store.get_workspace(workspace_id), "turns": store.list_turns(workspace_id),
            "jd_reports": store.list_jd_reports(workspace_id)}


def workspace_delete(workspace_id: str) -> dict:
    workspace_store().delete_workspace(workspace_id)
    return {"deleted": workspace_id}


# ---------------------------------------------------------------- copilot and JD analysis

def check_agent_lock(owner, battery_id=None, active_unscored_families=()):
    """The Copilot and the JD analysis can name any pathway's assumptions and repairs.

    Both wait while the session, or the battery named in the request, still has an
    uncommitted diagnostic item or an unscored case.
    """
    with _STORE.lock:
        supplied = _STORE.battery(battery_id) if battery_id else None
        if active_unscored_families:
            raise DebriefLocked(UNSCORED_BATTERY)
        for battery in _STORE.batteries.values():
            if not battery.coach_active or not (
                    battery is supplied or (owner and battery.coach_owner == owner)):
                continue
            if len(battery.commitments) < len(battery.schedule):
                raise DebriefLocked()
            if set(battery.pair_ids) - battery.scored:
                raise DebriefLocked(UNSCORED_BATTERY)


def release_agent_families(family_ids, owner, battery_id=None, active_unscored_families=()):
    """Check the lock at release and record the exposure against later Far commitments."""
    with _STORE.lock:
        check_agent_lock(owner, battery_id, active_unscored_families)
        session = _STORE.coach_sessions.get(owner)
        if session is not None:
            session.debrief_families.update(f for f in family_ids if f in engine().edges)


def agent_jd_gap(request: JDGapRequest, owner: str | None, client_factory) -> dict:
    """Analyze a public job description against the graph and the student's own bullets."""
    check_agent_lock(owner, request.battery_id, request.active_unscored_families)
    if any(_has_protected_answer(bullet) for bullet in jd_analyzer.split_bullets(request.project_bullets)):
        raise ValueError("Use fresh project bullets for this report")
    store = workspace_store()
    if request.workspace_id:
        store.get_workspace(request.workspace_id)
    report = jd_analyzer.analyze_jd_and_resume(
        jd_text=request.jd_text, completed_courses=request.completed_courses,
        project_bullets=request.project_bullets, target_market=request.target_market,
        ui_language=request.ui_language, client=client_factory())
    matched = [pathway["family_id"] for pathway in report["matched_pathways"]]
    release_agent_families(matched, owner, request.battery_id, request.active_unscored_families)
    report_id = None
    if request.workspace_id:
        # The posting itself is not stored. The report quotes only the student's own bullets.
        report_id = store.save_jd_report(
            request.workspace_id, title=report["title"], target_market=request.target_market,
            matched_families=matched, markdown=report["markdown"])["report_id"]
    return {**report, "workspace_id": request.workspace_id, "report_id": report_id}


def copilot_arguments(request: CopilotRequest) -> dict:
    """Keyword arguments for the Copilot. A workspace supplies the settings a request leaves unset."""
    arguments = request.model_dump()
    if request.workspace_id:
        workspace = workspace_store().get_workspace(request.workspace_id)
        for key in ("discipline", "target_market", "ui_language"):
            if key not in request.model_fields_set:
                arguments[key] = workspace[key]
    return arguments


# ---------------------------------------------------------------- counterfactual lab

ABLATION_REPORT = DATA_ROOT / "eval/reports/conference_ablation.json"
ABLATION_PROVENANCE = "synthetic_ablation_and_executable_simulator"
ABLATION_NOTICE = ("All figures come from deterministic executable simulators and simulated learners. "
                   "No human learner outcomes or employment forecasts are measured or implied.")


def lab_scenarios(discipline: Discipline | None = None) -> dict:
    """The simulator catalog: one entry per pathway with its candidate choices."""
    scenarios = counterfactual_lab.list_scenarios(None if discipline == "all" else discipline)
    return {"provenance": counterfactual_lab.PROVENANCE, "levels": counterfactual_lab.LEVEL_METADATA,
            "task_count": len(scenarios) * len(counterfactual_lab.LEVELS), "scenarios": scenarios}


def _lab_scenario(family_id: str) -> dict:
    try:
        return counterfactual_lab.get_scenario(family_id)
    except ValueError:  # The engine's message repeats the submitted ID.
        raise ValueError("Unknown counterfactual pathway") from None


def _check_lab_lock(family_id, owner, battery_id):
    """A lab run names a pathway's assumptions, violations and repairs.

    It waits while the session, or the battery named in the request, still has an
    uncommitted diagnostic item or an unscored case on the same pathway.
    """
    with _STORE.lock:
        supplied = _STORE.battery(battery_id) if battery_id else None
        for battery in _STORE.batteries.values():
            if not battery.coach_active or not (
                    battery is supplied or (owner and battery.coach_owner == owner)):
                continue
            if len(battery.commitments) < len(battery.schedule) or any(
                    pair not in battery.scored and engine().pairs[pair]["skill_family"] == family_id
                    for pair in battery.pair_ids):
                raise DebriefLocked()


def _release_lab(result, family_id, owner, battery_id):
    """Check the lock at release and record the exposure against later Far commitments."""
    with _STORE.lock:
        _check_lab_lock(family_id, owner, battery_id)
        session = _STORE.coach_sessions.get(owner)
        if session is not None:
            session.debrief_families.add(family_id)
    return result


def lab_simulate(request: LabSimulateRequest, owner: str | None = None) -> dict:
    """Run one seeded pathway simulation and return its telemetry and candidate choices."""
    _lab_scenario(request.family_id)
    result = counterfactual_lab.simulate_scenario(
        request.family_id, request.level, severity=request.severity, seed=request.seed,
        ui_language=request.ui_language)
    public = _pick(result, "provenance", "family_id", "discipline", "level", "level_label",
                   "severity", "seed", "title", "prompt_en", "prompt_zh", "textbook_assumption_en",
                   "textbook_assumption_zh", "textbook_formula_latex", "candidate_violations",
                   "candidate_interventions", "candidate_verifications")
    public["ground_truth"] = _pick(result["ground_truth"], "metric_name_en", "metric_name_zh",
                                   "metric_unit", "textbook_naive_estimate", "production_ground_truth",
                                   "failure_delta", "failure_severity_band", "diagnostic_signals")
    return _release_lab(public, request.family_id, owner, request.battery_id)


def lab_evaluate(request: LabEvaluateRequest, owner: str | None = None) -> dict:
    """Replay the proposed repair on the same seeded run and score the four process dimensions."""
    scenario = _lab_scenario(request.family_id)
    for chosen, candidates in ((request.detected_violations, "available_violations"),
                               (request.proposed_interventions, "available_interventions"),
                               (request.verification_checks, "verification_metrics")):
        if not set(chosen) <= {option["id"] for option in scenario[candidates]}:
            raise ValueError("Choose violations, interventions and checks from this pathway's candidates")
    result = counterfactual_lab.evaluate_counterfactual_response(
        request.family_id, request.level, detected_violations=request.detected_violations,
        proposed_interventions=request.proposed_interventions,
        verification_checks=request.verification_checks, action_decision=request.action_decision,
        concept_identified=request.concept_identified, severity=request.severity, seed=request.seed,
        ui_language=request.ui_language, include_reference=True)
    return _release_lab(result, request.family_id, owner, request.battery_id)


def lab_evsi_step(request: LabEVSIStepRequest) -> dict:
    """Advance the three-state posterior one turn and compare the two probe policies."""
    history = [{"step": i, "probe_id": turn.probe_id, "outcome": turn.outcome}
               for i, turn in enumerate(request.history, start=1)]
    matrix = (active_evsi.DEFAULT_LOSS_MATRIX if request.asymmetry_ratio is None
              else active_evsi.asymmetric_loss_matrix(request.asymmetry_ratio))
    result = active_evsi.run_evsi_step(
        belief=request.belief, history=history, last_probe_id=request.last_probe_id,
        last_outcome=request.last_outcome, depth=request.depth, loss_matrix=matrix,
        ui_language=request.ui_language)
    return {**result, "asymmetry_ratio": request.asymmetry_ratio,
            "loss_matrix": {action: list(row) for action, row in matrix.items()}}


@lru_cache(maxsize=1)
def _computed_ablation() -> dict:
    """Both benchmarks at their default seeds, for an install without the stored report."""
    return {"provenance": ABLATION_PROVENANCE, "epistemic_notice": ABLATION_NOTICE,
            "counterfactual_benchmark": counterfactual_lab.benchmark_reference_agents(),
            "sequential_evsi_ablation": active_evsi.run_evsi_policy_ablation()}


def _pick(row: dict, *keys: str) -> dict:
    return {key: row[key] for key in keys}


def _ablation_summary(report: dict, source: str) -> dict:
    bench, evsi = report["counterfactual_benchmark"], report["sequential_evsi_ablation"]
    stress = evsi["misspecification_stress_test"]
    return {
        "provenance": report["provenance"], "source": source,
        "epistemic_notice": report["epistemic_notice"],
        "counterfactual_benchmark": {
            **_pick(bench, "provenance", "seed", "severity", "task_count", "gap_description"),
            "pathway_count": len({row["family_id"] for row in bench["per_task"]}),
            "discipline_count": len(bench["per_discipline"]),
            "agents": {name: _pick(
                row, "L0_score", "L1_score", "L2_score", "mean_mutated_score", "L3_specificity",
                "delta_cf", "abduction_f1", "intervention_repair_rate", "mean_process_reward",
                "pathway_bootstrap_ci95") for name, row in bench["agents"].items()},
            "per_discipline": {discipline: {name: _pick(
                row, "L0_score", "mean_mutated_score", "L3_specificity", "delta_cf")
                for name, row in block.items()} for discipline, block in bench["per_discipline"].items()},
        },
        "sequential_evsi_ablation": {
            **_pick(evsi, "provenance", "data_notice", "policies_ranked_by_mean_total_risk",
                    "comparison_definition", "limitations"),
            **_pick(evsi["config"], "episodes", "seeds", "max_probes", "entropy_threshold_bits",
                    "entropy_greedy_tuned_threshold_bits"),
            "policies": {name: {
                **_pick(row, "mean_total_risk", "total_risk_ci95", "mean_terminal_loss",
                        "mean_probe_cost", "mean_probes_used", "misdiagnosis_rate"),
                "model_exact_expected_total_risk": row["model_exact"]["expected_total_risk"]}
                for name, row in evsi["policies"].items()},
            "paired_comparisons": {name: _pick(
                row, "mean_risk_difference", "paired_bootstrap_ci95", "risk_reduction_pct",
                "probes_saved", "wilcoxon_p_value", "wilcoxon_rank_direction")
                for name, row in evsi["paired_comparisons"].items()},
            "loss_asymmetry_sweep": [_pick(
                row, "asymmetry_ratio", "episodes", "evsi_2step_lookahead_mean_total_risk",
                "entropy_greedy_mean_total_risk", "entropy_greedy_tuned_mean_total_risk",
                "model_exact_evsi_advantage_abs", "model_exact_evsi_advantage_vs_tuned_abs")
                for row in evsi["loss_asymmetry_sweep"]["rows"]],
            "misspecification_stress_test": {
                **_pick(stress, "provenance", "perturbation_definition"),
                "episodes_per_shift": stress["config"]["episodes_per_shift"],
                **_pick(stress["summary"], "shifts", "true_model_exact_expected_total_risk",
                        "true_model_exact_misdiagnosis_probability",
                        "lowest_true_model_exact_risk_policy",
                        "evsi_2step_lookahead_misspecification_regret")},
        },
    }


def lab_benchmark_summary() -> dict:
    """Headline rows of the conference ablation, without its per-task records.

    The stored report is used when it is present and complete. Otherwise both benchmarks
    are recomputed at their default seeds, which reproduces the same figures.
    """
    try:
        return _ablation_summary(read_json(ABLATION_REPORT), "eval/reports/conference_ablation.json")
    except (OSError, ValueError, KeyError, TypeError):
        return _ablation_summary(_computed_ablation(), "computed_on_request")


# ---------------------------------------------------------------- public concept handoff

class HandoffRejected(ValueError):
    """Carries field names and violated rules. Submitted values are never echoed."""

    def __init__(self, rejected_fields: list[str], errors: list[dict]):
        super().__init__("Public concept handoff rejected")
        self.detail = {
            "error": "public_concept_handoff_rejected", "rejected_fields": rejected_fields,
            "errors": errors, "allowed_fields": list(HANDOFF_SCHEMA["properties"]),
            "concept_registry": _registry_view(), "stored": False,
            "message": "Rejected before any processing. Only the public allowlist and registered "
                       "public concept IDs are accepted, and nothing from this request was kept."}


def _registry_view() -> dict:
    registry = engine().registry
    return {"registry_id": registry.registry_id, "registry_version": registry.registry_version,
            "crosswalk_status": registry.crosswalk_status, "concept_count": len(registry.ids)}


def _pointer(path) -> str:
    return "/" + "/".join(str(part) for part in path)


def _handoff_rule(error) -> str:
    """Name the violated rule. The wire schema's ID list is the public concept registry."""
    path = list(error.absolute_path)
    if error.validator == "enum" and len(path) == 2 and path[0] == "concept_ids":
        return "public_concept_registry"
    return str(error.validator)


def import_handoff(payload) -> dict:
    eng = engine()
    allowed = HANDOFF_SCHEMA["properties"]
    rejected = sorted(set(payload) - set(allowed)) if isinstance(payload, dict) else []
    errors = sorted(({"path": _pointer(e.absolute_path), "rule": _handoff_rule(e)}
                     for e in _HANDOFF_CONTRACT.iter_errors(payload)),
                    key=lambda e: (e["path"], e["rule"]))
    if not errors:
        # The wire schema lists the registered IDs. The shipped registry stays the authority.
        registered = set(eng.registry.ids)
        errors = [{"path": f"/concept_ids/{index}", "rule": "public_concept_registry"}
                  for index, concept_id in enumerate(payload["concept_ids"])
                  if concept_id not in registered]
    handoff = None
    if not errors:
        try:
            handoff = PublicConceptHandoff.model_validate(payload)
        except ValidationError as exc:
            errors = [{"path": _pointer(e["loc"]), "rule": e["type"]} for e in exc.errors()]
    if errors:
        raise HandoffRejected(rejected, errors)

    mapped = [{"concept_id": concept_id, "edge_ids": eng.concept_edges(concept_id)}
              for concept_id in handoff.concept_ids]
    return {"status": "accepted", "stored": False, "handoff": handoff.model_dump(),
            # Lets a client tell an explicit false from an omitted optional preference.
            "supplied_fields": [name for name in allowed if name in handoff.model_fields_set],
            "allowed_fields": list(allowed), "concept_registry": _registry_view(),
            "concepts": [entry for entry in mapped if entry["edge_ids"]],
            "unmapped_concept_ids": [e["concept_id"] for e in mapped if not e["edge_ids"]]}
