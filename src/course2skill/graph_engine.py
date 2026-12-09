"""Resolve public course labels and graph-backed diagnostic pairs."""

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from .schemas import PublicConceptRegistry, SkillFamilyEdge, TransferGraph

_CHECKOUT = Path(__file__).resolve().parents[2]
DATA_ROOT = (_CHECKOUT if (_CHECKOUT / "schemas/transfer_graph.schema.json").is_file()
             else Path(sys.prefix) / "share/course2skill")
PAIR_PATH = DATA_ROOT / "eval/datasets/transfer_diagnostic_pairs.json"
REGISTRY_PATH = DATA_ROOT / "community/concept_registry/public_concept_registry.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_graph(path: Path) -> TransferGraph:
    data = read_json(path)
    schema = read_json(DATA_ROOT / "schemas/transfer_graph.schema.json")
    Draft202012Validator(schema).validate(data)
    return TransferGraph.model_validate(data)


def load_registry(path: Path = REGISTRY_PATH) -> PublicConceptRegistry:
    return PublicConceptRegistry.model_validate(read_json(path))


@lru_cache(maxsize=1)
def public_concept_registry() -> PublicConceptRegistry:
    """The shipped registry. Handoff validation checks membership against it."""
    return load_registry()


def _label(value: str) -> str:
    # Match complete words and normalize course codes such as APPM-2360.
    words = re.sub(r"([a-z])(?=\d)", r"\1 ", value.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", words))


class GraphEngine:
    def __init__(self, directory: Path = DATA_ROOT / "community/transfer_graph",
                 pair_path: Path = PAIR_PATH, registry_path: Path = REGISTRY_PATH):
        paths = sorted(directory.glob("*.json"))
        if not paths:
            raise ValueError("No transfer graphs found")
        self.graphs = [load_graph(path) for path in paths]
        self.edges: dict[str, SkillFamilyEdge] = {}
        for graph in self.graphs:
            for edge in graph.skill_families:
                if edge.edge_id in self.edges:
                    raise ValueError(f"Duplicate edge {edge.edge_id}")
                self.edges[edge.edge_id] = edge

        self.pairs = {}
        for pair in read_json(pair_path)["pairs"]:
            key = pair["pair_id"]
            edge = self.edges.get(pair["skill_family"])
            if key in self.pairs or edge is None or pair["concept_id"] != edge.course_concept.id:
                raise ValueError(f"Duplicate or unlinked diagnostic pair {key}")
            if set(pair["far_item_uncued"]["rubric"]) != set(edge.industry_skill.rubric_dimensions):
                raise ValueError(f"Incomplete diagnostic rubric for {key}")
            self.pairs[key] = pair

        for edge in self.edges.values():
            linked = [k for k, p in self.pairs.items() if p["skill_family"] == edge.edge_id]
            if not linked:
                raise ValueError(f"Missing diagnostic pair for {edge.edge_id}")
            if edge.diagnostic_pair_ids and set(edge.diagnostic_pair_ids) != set(linked):
                raise ValueError(f"Diagnostic pair links disagree for {edge.edge_id}")
            edge.diagnostic_pair_ids = linked

        self.registry = load_registry(registry_path)
        for concept in self.registry.concepts:
            if not set(concept.skill_families) <= set(self.edges):
                raise ValueError(f"Concept crosswalk names an unknown skill family for {concept.id}")
        for edge in self.edges.values():
            if edge.edge_id not in (self.registry.skill_families(edge.course_concept.id) or ()):
                raise ValueError(f"Course concept of {edge.edge_id} is missing from the public registry")

    def concept_edges(self, concept_id: str) -> list[str] | None:
        """Graph-ordered skill families for a registered public concept ID.

        An empty list is a registered concept without a local edge. None is an
        identifier outside the registry.
        """
        crosswalk = self.registry.skill_families(concept_id)
        if crosswalk is None:
            return None
        return [edge_id for edge_id in self.edges if edge_id in crosswalk]

    def map_course(self, label: str) -> list[dict]:
        """Match a coarse topic, course code, or concept ID. Return all relevant edges."""
        query = _label(label)
        if not query:
            return []
        # A registered public concept ID also resolves through the reviewed crosswalk.
        crosswalk = self.registry.skill_families(label.strip()) or ()
        matches = []
        for edge in self.edges.values():
            concept = edge.course_concept
            names = {_label(s) for s in [concept.id, *concept.canonical_courses]}
            if (query in names or f" {query} " in f" {_label(concept.topic)} "
                    or edge.edge_id in crosswalk):
                matches.append({
                    "edge_id": edge.edge_id, "concept_id": concept.id,
                    "industry_skill": edge.industry_skill.model_dump(),
                    "role_relevance": [r.model_dump() for r in edge.target_roles],
                    "employment_readiness": "unassessed",
                    "external_skill_gaps": edge.industry_skill.external_prerequisites.copy(),
                    "status": edge.status, "diagnostic_pair_ids": edge.diagnostic_pair_ids.copy(),
                    "evidence": [record.model_dump() for record in edge.evidence],
                })
        return matches
