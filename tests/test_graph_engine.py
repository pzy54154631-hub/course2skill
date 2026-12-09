import json
from copy import deepcopy

import pytest
from jsonschema import ValidationError as SchemaError
from pydantic import ValidationError

from course2skill import graph_engine
from course2skill.graph_engine import (
    DATA_ROOT, REGISTRY_PATH, GraphEngine, load_graph, load_registry, read_json,
)
from course2skill.schemas import RUBRIC_DIMENSIONS

GRAPH = DATA_ROOT / "community/transfer_graph/appm_ds_skills.json"


@pytest.mark.parametrize(("query", "count"), [
    ("STAT3400", 2), ("appm-2360", 1), ("hypothesis_testing_power", 1),
    ("Taylor Error Bounds", 1), ("SVD", 1), ("ion", 0), ("unmapped", 0), ("", 0)])
def test_lookup(query, count):
    engine = GraphEngine()
    hits = engine.map_course(query)
    assert len(hits) == count
    for hit in hits:
        edge = engine.edges[hit["edge_id"]]
        assert hit["role_relevance"] and hit["employment_readiness"] == "unassessed"
        assert hit["external_skill_gaps"] == edge.industry_skill.external_prerequisites
        assert hit["diagnostic_pair_ids"] == [p for p in engine.pairs
                                               if engine.pairs[p]["skill_family"] == edge.edge_id]
        assert hit["industry_skill"]["id"] == edge.industry_skill.id
        assert hit["evidence"] and len(edge.assumption_delta[0].model_dump()) == 5


@pytest.mark.parametrize("mutation", ["extra", "empty_delta", "four_tuple", "duplicate_dimension"])
def test_graph_rejects_structural_and_semantic_errors(monkeypatch, mutation):
    data = read_json(GRAPH)
    edge = data["skill_families"][0]
    if mutation == "extra":
        edge["unrecognized"] = 1
    elif mutation == "four_tuple":
        del edge["assumption_delta"][0]["consequence"]
    elif mutation == "empty_delta":
        edge["assumption_delta"] = []
    else:
        edge["industry_skill"]["rubric_dimensions"] = [RUBRIC_DIMENSIONS[0]] * 4
    monkeypatch.setattr(graph_engine, "read_json", lambda p: deepcopy(data) if p == GRAPH else read_json(p))
    with pytest.raises((SchemaError, ValidationError)):
        load_graph(GRAPH)


FLAGSHIP = {"hypothesis_testing_power": "stat_testing_to_ab_experimentation",
            "svd_conditioning_projection": "linalg_svd_to_stable_ml_preprocessing",
            "gradients_taylor_approximation": "calc_gradients_to_optimization_diagnostics"}
CROSSWALK = {
    "stat_testing_to_ab_experimentation": ["p_value", "confidence_interval", "central_limit_theorem"],
    "linalg_svd_to_stable_ml_preprocessing": [
        "eigenvalues_pca", "multicollinearity", "orthogonality_projection", "linear_independence",
        "rank_nullity", "bias_variance"],
    "calc_gradients_to_optimization_diagnostics": ["chain_rule_multivariable", "taylor_remainder"]}
UNMAPPED = ["epsilon_delta", "office_hours_etiquette", "phase_plane_stability", "bayes_theorem", "mle"]


def test_public_concept_registry_holds_exactly_the_nineteen_canonical_ids():
    engine = GraphEngine()
    registry = engine.registry
    glossary = [c for ids in CROSSWALK.values() for c in ids] + UNMAPPED
    assert len(registry.ids) == 19 and set(registry.ids) == set(FLAGSHIP) | set(glossary)
    assert registry.registry_version == "1.0.0" and registry.crosswalk_status == "maintainer_reviewed"
    by_source = {c.id: c.source for c in registry.concepts}
    assert {i for i, s in by_source.items() if s == "course2skill_transfer_graph"} == set(FLAGSHIP)
    assert {i for i, s in by_source.items() if s == "syllabusguard_glossary"} == set(glossary)
    assert len(glossary) == 16

    for concept_id, edge_id in FLAGSHIP.items():
        assert engine.concept_edges(concept_id) == [edge_id]
        assert engine.edges[edge_id].course_concept.id == concept_id
    for edge_id, concept_ids in CROSSWALK.items():
        for concept_id in concept_ids:
            assert engine.concept_edges(concept_id) == [edge_id]
            assert [hit["edge_id"] for hit in engine.map_course(concept_id)] == [edge_id]
    for concept_id in UNMAPPED:                  # Registered, with no local edge yet.
        assert engine.concept_edges(concept_id) == []
    for token in ("homework_prompt_123", "secret_token", "P_VALUE", ""):
        assert engine.concept_edges(token) is None   # Not a public concept at all.
    assert all(concept.rationale for concept in registry.concepts)


@pytest.mark.parametrize("mutation", ["unknown_edge", "duplicate_id", "missing_flagship", "extra_key",
                                      "bad_shape"])
def test_registry_rejects_inconsistent_crosswalks(tmp_path, mutation):
    data = read_json(REGISTRY_PATH)
    if mutation == "unknown_edge":
        data["concepts"][5]["skill_families"] = ["made_up_family"]
    elif mutation == "duplicate_id":
        data["concepts"].append(deepcopy(data["concepts"][4]))
    elif mutation == "missing_flagship":
        del data["concepts"][0]
    elif mutation == "extra_key":
        data["concepts"][4]["mastery_prior"] = 0.4
    else:
        data["concepts"][4]["id"] = "Homework 3"
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises((ValueError, ValidationError)):
        GraphEngine(registry_path=path)
    assert load_registry().ids == GraphEngine().registry.ids


def test_unlinked_pair_rejected(monkeypatch):
    data = read_json(graph_engine.PAIR_PATH)
    data["pairs"][0]["concept_id"] = "other"
    monkeypatch.setattr(graph_engine, "read_json", lambda p: data if p == graph_engine.PAIR_PATH else read_json(p))
    with pytest.raises(ValueError, match="unlinked"):
        GraphEngine()
