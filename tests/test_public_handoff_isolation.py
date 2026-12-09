import pytest
from jsonschema import Draft202012Validator, FormatChecker
from pydantic import ValidationError

from course2skill.graph_engine import DATA_ROOT, public_concept_registry, read_json
from course2skill.schemas import PublicConceptHandoff

CONTRACT = Draft202012Validator(read_json(DATA_ROOT / "schemas/public_concept_handoff.schema.json"),
                                format_checker=FormatChecker())
PUBLIC = dict(schema_version="1.0.0", created_at="2026-01-01T12:00:00Z",
              concept_ids=["svd_conditioning_projection"], ui_language="en-US", bilingual_mode="en_only")


@pytest.mark.parametrize("field", (
    "homework assignment_text syllabus_text submission grades bkt_mastery mastery_prior p_l0 p_lt "
    "gpa traits big_five self_regulation archetype budget finances visa visa_status school_list "
    "simulation_results unknown_field").split())
def test_private_and_unknown_fields_rejected(field):
    data = {**PUBLIC, field: "private"}
    assert not CONTRACT.is_valid(data)
    with pytest.raises(ValidationError):
        PublicConceptHandoff.model_validate(data)


@pytest.mark.parametrize("overrides", [
    {}, {"target_roles": ["undecided"], "international_overlay_enabled": True}, {"concept_ids": []},
    {"concept_ids": [{"homework": "private"}]}, {"concept_ids": ["text with spaces"]},
    {"target_roles": [3]}, {"target_roles": None}, {"international_overlay_enabled": 1},
    {"created_at": 1700000000}, {"created_at": "2026-01-01T12:00:00"}, {"schema_version": "2"}])
def test_matches_published_wire_schema(overrides):
    data = {**PUBLIC, **overrides}
    if CONTRACT.is_valid(data):
        assert PublicConceptHandoff.model_validate(data).model_dump(exclude_unset=True) == data
    else:
        with pytest.raises(ValidationError):
            PublicConceptHandoff.model_validate(data)


@pytest.mark.parametrize("token", ["homework_prompt_123", "secret_token", "organic_chemistry"])
def test_unregistered_identifier_shaped_token_rejected_without_echo(token):
    data = {**PUBLIC, "concept_ids": ["p_value", token]}
    # The published wire schema lists the registered IDs, so a client validating against it
    # refuses the same token the service refuses.
    violations = list(CONTRACT.iter_errors(data))
    assert [(list(e.absolute_path), e.validator) for e in violations] == [(["concept_ids", 1], "enum")]
    with pytest.raises(ValidationError) as caught:
        PublicConceptHandoff.model_validate(data)
    # The model's own message and the fields a transport reports carry no submitted value.
    assert token not in str(caught.value)
    assert token not in repr(caught.value.errors(include_input=False, include_context=False))


def test_wire_schema_lists_exactly_the_registered_public_concepts():
    listed = CONTRACT.schema["properties"]["concept_ids"]["items"]["enum"]
    registered = public_concept_registry().ids
    assert len(listed) == len(set(listed)) == 19
    assert set(listed) == set(registered)
    # Every registered ID passes the wire schema and the model. Nothing else does.
    everything = {**PUBLIC, "concept_ids": list(registered)}
    assert CONTRACT.is_valid(everything)
    assert PublicConceptHandoff.model_validate(everything).concept_ids == list(registered)
    for near_miss in ("p_values", "P_VALUE", "pair_ab_peeking_01", ""):
        assert not CONTRACT.is_valid({**PUBLIC, "concept_ids": [near_miss]})


def test_registered_syllabusguard_ids_validate():
    ids = ["p_value", "eigenvalues_pca", "taylor_remainder", "bayes_theorem"]
    assert PublicConceptHandoff.model_validate({**PUBLIC, "concept_ids": ids}).concept_ids == ids


def test_handoff_schema_metadata_matches_public_contract():
    assert CONTRACT.schema["$id"] == "https://edu-oss.local/schemas/public_concept_handoff.schema.json"
    assert CONTRACT.schema["title"] == "Public Concept Handoff Schema (SyllabusGuard -> Course2Skill)"
    assert CONTRACT.schema["description"] == (
        "Byte-identical structural mirror enforcing physical noninterference between SyllabusGuard and Course2Skill. "
        "Accepts ONLY coarse canonical concept IDs and user presentation/role preferences; rejects homework text, "
        "syllabi, grades, classroom BKT mastery priors, personality traits, GPA, budget, and visa records.")


def test_exact_allowlist_and_required_properties():
    schema = PublicConceptHandoff.model_json_schema()
    for key in ("properties", "required"):
        assert set(schema[key]) == set(CONTRACT.schema[key])
    assert schema["additionalProperties"] is False
