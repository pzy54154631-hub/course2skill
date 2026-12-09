import hashlib
import inspect
import json
import re
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest
from typer.testing import CliRunner

from course2skill import services
from course2skill.api import app
from course2skill.cli import app as cli
from course2skill.drill_engine import OBSERVATIONS
from course2skill.graph_engine import DATA_ROOT, GraphEngine, read_json
from course2skill.mcp_server import TOOLS
from course2skill.schemas import RUBRIC_DIMENSIONS

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

client = TestClient(app)
GRAPH = GraphEngine()
PAIR = "pair_ab_peeking_01"
DELTA_KEYS = {"textbook_assumption", "production_violation", "detection_method", "consequence",
              "justified_response"}
# Assembled at run time so this file never contains the banned metric names itself.
BANNED = ["job_readiness" + "_percent", "employment" + "_probability", "job" + "-ready",
          "Generated" + " by", "prohibited_solutions" + "_emitted"]
PUBLIC = dict(schema_version="1.0.0", created_at="2026-01-01T12:00:00Z",
              concept_ids=["svd_conditioning_projection"], ui_language="en-US", bilingual_mode="en_only")
FORBIDDEN = ("homework assignment_text syllabus_text submission grades bkt_mastery mastery_prior "
             "p_l0 p_lt gpa traits budget visa").split()
HANDLE = re.compile(r"case_[0-9a-f]{12}")
OFFLINE = "Start the server with uvicorn course2skill.api:app and open http://127.0.0.1:8000"
TRANSFERFIT = "This looks like a TransferFit study profile; import it in SyllabusGuard instead."


def states(concept, transfer, external):
    return {"concept_gap": concept, "transfer_gap": transfer, "external_gap": external}


LOSSES = {"targeted_concept_review": states(0, 1, 1),
          "targeted_assumption_delta_drill": states(1, 0, 1),
          "external_prerequisite_resource": states(1, 1, 0)}


def battery(outcomes, first="F"):
    """Events for one learner. outcomes maps pair_id to (far_correct, near_correct)."""
    events = []
    for context in (first, "N" if first == "F" else "F"):
        for pair_id, (far, near) in outcomes.items():
            pair = GRAPH.pairs[pair_id]
            item = pair["far_item_uncued" if context == "F" else "near_item"]["item_id"]
            events.append(dict(learner_id="L1", battery_id="b1", sequence=len(events),
                               pair_id=pair_id, concept_id=pair["concept_id"], item_id=item,
                               context=context, correct=far if context == "F" else near))
    return events


def pair_shown(step):
    """The pair behind an administered item, read off its released prompt.

    The server draws the case order for each battery, so a test learns it the way a
    rater would: from the prompt on screen, never from a position or a case ID.
    """
    key = "far_item_uncued" if step["item"]["context"] == "F" else "near_item"
    return next(pair_id for pair_id, pair in GRAPH.pairs.items()
                if pair[key]["prompt_en"] == step["item"]["prompt"])


def run_battery(pair_ids=None, exposure=None, roster=None, start=None):
    """Administer a server-owned battery to its rating stage. Returns its ID and every step.

    exposure is one history sent with every commitment, or a function of the step
    being committed.
    """
    body = {**({} if pair_ids is None else {"pair_ids": pair_ids}), **(roster or {}), **(start or {})}
    step = client.post("/api/battery/start", json=body).json()
    steps = [step]
    while step["stage"] == "administer":
        commit = {"battery_id": step["battery_id"], "position": step["item"]["position"]}
        if exposure is not None:
            commit["exposure_history"] = exposure(step) if callable(exposure) else exposure
        step = client.post("/api/battery/commit", json=commit).json()
        steps.append(step)
    return step["battery_id"], steps


def far_sources(gap):
    return {o["pair_id"]: o["sources"] for o in gap["far_observations"]}


def marks(outcomes):
    return {pair_id: {"far_correct": far, "near_correct": near}
            for pair_id, (far, near) in outcomes.items()}


def frozen_gap(battery_id, outcomes):
    return client.post("/api/transfer/gap", json={"battery_id": battery_id, "marks": marks(outcomes)})


def leaks(value, payload) -> bool:
    return json.dumps(value)[1:-1] in json.dumps(payload)


def withheld(pair_id):
    """Everything about a pair that stays back until its release point."""
    pair = GRAPH.pairs[pair_id]
    return [pair_id, pair["concept_id"], pair["skill_family"], pair["near_item"]["item_id"],
            pair["far_item_uncued"]["item_id"], pair["near_item"]["prompt_en"],
            pair["far_item_uncued"]["prompt_en"], pair["near_item"]["key_points"][0],
            *pair["far_item_uncued"]["rubric"].values()]


@pytest.fixture(scope="module")
def finished():
    """One completed single-pair battery shared by the scoring tests."""
    return run_battery([PAIR])[0]


def test_health_and_static_spa():
    health = client.get("/health").json()
    assert health == {"status": "ok", "version": "0.1.0", "skill_families": len(GRAPH.edges),
                      "diagnostic_pairs": len(GRAPH.pairs), "web_client": True}
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "Course2Skill" in page.text and 'lang="en"' in page.text
    assert "Observed Battery Gap" in page.text
    for asset, kind in [("styles.css", "text/css"), ("app.js", "javascript")]:
        response = client.get(f"/{asset}")
        assert response.status_code == 200 and kind in response.headers["content-type"]
    assert client.get("/api/unknown").status_code == 404


def test_web_assets_default_to_english_and_avoid_banned_claims():
    html = (DATA_ROOT / "web/index.html").read_text(encoding="utf-8")
    script = (DATA_ROOT / "web/app.js").read_text(encoding="utf-8")
    styles = (DATA_ROOT / "web/styles.css").read_text(encoding="utf-8")
    for text in (html, script, styles):
        assert not [phrase for phrase in BANNED if phrase.lower() in text.lower()]
    # Both optional modes start switched off.
    for toggle in ("toggle-overlay", "toggle-bilingual"):
        tag = next(line for line in html.splitlines() if f'id="{toggle}"' in line)
        assert "checked" not in tag
    assert "overlay: false" in script
    for term in ("Explore graph", "Diagnose transfer gap", "Practice interview"):
        assert term in html


def test_graph_exposes_validated_edges_without_readiness_scores():
    response = client.get("/api/graph")
    data = response.json()
    assert "Barnett & Ceci" in data["sources"][0]["taxonomy_reference"]
    assert [f["edge_id"] for f in data["skill_families"]] == list(GRAPH.edges)
    for family in data["skill_families"]:
        assert family["transfer_type"] in ("near", "far")
        assert family["course_concept"]["id"] == family["concept_id"]
        assert family["assumption_delta"]
        assert all(set(delta) == DELTA_KEYS for delta in family["assumption_delta"])
        assert family["external_skill_gaps"] == family["industry_skill"]["external_prerequisites"]
        assert family["role_relevance"] and family["employment_readiness"] == "unassessed"
        # A count of diagnostic cases, never the pair IDs that would label them.
        assert family["evidence"] and family["diagnostic_case_count"] == 1
        assert "diagnostic_pair_ids" not in family
    assert not [phrase for phrase in BANNED if phrase.lower() in response.text.lower()]
    assert "%" not in json.dumps([f["role_relevance"] for f in data["skill_families"]])


@pytest.mark.parametrize("label, edge", [
    ("APPM-2360", "linalg_svd_to_stable_ml_preprocessing"),
    ("stat 3100", "stat_testing_to_ab_experimentation"),
    ("gradients_taylor_approximation", "calc_gradients_to_optimization_diagnostics")])
def test_map_course(label, edge):
    data = client.get("/api/graph/map-course", params={"label": label}).json()
    match = next(m for m in data["matches"] if m["edge_id"] == edge)
    assert all(set(delta) == DELTA_KEYS for delta in match["assumption_delta"])
    assert match["external_skill_gaps"] and match["role_relevance"]
    assert match["employment_readiness"] == "unassessed"
    assert "diagnostic_pair_ids" not in match and match["diagnostic_case_count"] == 1
    assert "not" in data["role_relevance_note"]


def test_map_course_unknown_label_and_missing_query():
    assert client.get("/api/graph/map-course", params={"label": "art history"}).json()["matches"] == []
    assert client.get("/api/graph/map-course").status_code == 422


# ---------------------------------------------------------------- server-owned battery

def test_diagnostic_catalog_lists_counts_and_no_case_handle():
    data = client.get("/api/diagnostic-pairs").json()
    count = len(GRAPH.pairs)
    assert (data["case_count"], data["items_per_case"], data["total_items"]) == (count, 2, 2 * count)
    # No slot, handle, or list a case could be read off: IDs and order exist per battery only.
    assert "cases" not in data and not HANDLE.search(json.dumps(data))
    assert data["case_ids"] == "minted_at_random_for_each_battery"
    assert data["case_order"] == "drawn_at_random_for_each_battery"
    assert data["order"]["design"] == "far_before_near" and data["order"]["first_context"] == "F"
    assert data["prompt_release"] == "one_item_per_recorded_commitment"
    assert data["feedback_release"] == "after_full_battery"
    # No prompt, concept, skill family, pair name, item, key point, or rubric up front.
    for pair_id in GRAPH.pairs:
        assert not [value for value in withheld(pair_id) if leaks(value, data)]
    assert not {"pairs", "schedule", "design_notes"} & set(data)


def test_battery_releases_one_prompt_per_recorded_commitment():
    pair_ids = list(GRAPH.pairs)
    count = len(pair_ids)
    start = client.post("/api/battery/start", json={})
    step = start.json()
    battery_id = step["battery_id"]
    assert start.status_code == 200 and step["stage"] == "administer"
    assert step["protocol_status"] == "prospective_frozen_battery"
    assert step["order"] == {"design": "far_before_near", "order": "far_first", "first_context": "F"}
    # Pairs and equal weights are frozen before the first prompt, under this battery's handles.
    handles = step["pair_ids"]
    assert len(set(handles)) == count and all(HANDLE.fullmatch(h) for h in handles)
    assert list(step["weights"]) == handles and set(step["weights"].values()) == {1 / count}
    assert (step["total_items"], step["committed_items"]) == (2 * count, 0)

    seen, administered = [], []
    for position in range(2 * count):
        context, key = ("F", "far_item_uncued") if position < count else ("N", "near_item")
        pair_id = pair_shown(step)
        administered.append(pair_id)
        assert step["item"] == {"position": position, "context": context,
                                "case_id": handles[position % count],
                                "prompt": GRAPH.pairs[pair_id][key]["prompt_en"]}
        seen.append(step["item"]["prompt"])
        # Only prompts already released appear. Labels, later prompts, and guides stay back.
        for other in pair_ids:
            hidden = [value for value in withheld(other) if value not in seen]
            assert not [value for value in hidden if leaks(value, step)]
        assert "assessor_guide" not in json.dumps(step) and "cases" not in step

        # Reading the current step never advances it.
        assert client.post("/api/drill/next", json={"battery_id": battery_id}).json() == step
        # Feedback and the gap wait for the server's own record of a complete battery.
        early = client.post("/api/drill/evaluate", json={
            "battery_id": battery_id, "pair_id": pair_id, "observations": []})
        assert early.status_code == 422
        assert frozen_gap(battery_id, dict.fromkeys(pair_ids, (True, True))).status_code == 422
        # Skipping ahead is refused, and each position commits exactly once.
        for wrong in (position + 1, position - 1):
            if wrong >= 0:
                refused = client.post("/api/battery/commit",
                                      json={"battery_id": battery_id, "position": wrong})
                assert refused.status_code == 422
        step = client.post("/api/battery/commit",
                           json={"battery_id": battery_id, "position": position}).json()
        assert step["committed_items"] == position + 1

    # Each block covers every pair once, in the one order the server drew for this battery.
    assert administered[:count] == administered[count:]
    assert sorted(administered[:count]) == sorted(pair_ids)
    assert step["stage"] == "rate" and [c["pair_id"] for c in step["cases"]] == administered[:count]
    assert [c["case_id"] for c in step["cases"]] == handles
    for case in step["cases"]:
        pair = GRAPH.pairs[case["pair_id"]]
        assert case["concept_id"] == pair["concept_id"] and case["skill_family"] == pair["skill_family"]
        assert case["assessor_guide"] == pair["far_item_uncued"]["rubric"]
        assert case["observation_checklist"] == {
            k: list(v) for k, v in OBSERVATIONS[case["pair_id"]].items()}
        assert case["items"] == {"F": pair["far_item_uncued"]["item_id"],
                                 "N": pair["near_item"]["item_id"]}
    done = client.post("/api/battery/commit", json={"battery_id": battery_id, "position": 0})
    assert done.status_code == 422


def test_caller_declared_history_cannot_unlock_prompts_or_guides():
    # A correctly ordered context list used to be enough. It is no longer part of the contract.
    for path, body in (
            ("/api/drill/next", {"pair_ids": [PAIR], "administered_contexts": ["F", "N"]}),
            ("/api/drill/next", {"pair_ids": [PAIR]}),
            ("/api/drill/evaluate", {"pair_id": PAIR, "administered_contexts": ["F", "N"],
                                     "observations": []}),
            ("/api/battery/commit", {"battery_id": "SENTINEL-BATTERY", "position": 0}),
            ("/api/drill/next", {"battery_id": "SENTINEL-BATTERY"}),
            ("/api/drill/evaluate", {"battery_id": "SENTINEL-BATTERY", "pair_id": PAIR,
                                     "observations": []})):
        response = client.post(path, json=body)
        assert response.status_code == 422
        assert "assessor_guide" not in response.text and "SENTINEL" not in response.text
        assert GRAPH.pairs[PAIR]["near_item"]["prompt_en"][:30] not in response.text

    battery_id = client.post("/api/battery/start", json={"pair_ids": [PAIR]}).json()["battery_id"]
    declared = client.post("/api/battery/commit", json={
        "battery_id": battery_id, "position": 0, "administered_contexts": ["F", "N"]})
    assert declared.status_code == 422
    family = GRAPH.pairs[PAIR]["skill_family"]
    for bad in ({"pair_ids": []}, {"pair_ids": ["unknown_pair"]}, {"pair_ids": [PAIR, PAIR]},
                {"pair_ids": [PAIR], "order": {"design": "far_before_near", "order": "near_first"}},
                {"pair_ids": [PAIR], "weights": {PAIR: 1.0}}, {"roster_id": "roster_x"},
                {"roster_id": "roster_unknown", "roster_index": 0},
                {"skill_families": []}, {"skill_families": ["unknown_family"]},
                {"skill_families": [PAIR]}, {"pair_ids": [PAIR], "skill_families": [family]}):
        refused = client.post("/api/battery/start", json=bad)
        assert refused.status_code == 422 and "unknown_" not in refused.text


def test_battery_scoped_by_skill_family_freezes_that_familys_cases():
    families = list(GRAPH.edges)
    battery_id, steps = run_battery(start={"skill_families": families[:1]})
    assert steps[0]["total_items"] == 2 and len(steps[0]["pair_ids"]) == 1
    # The selection is not echoed back: the first step names no family, concept, or pair.
    scoped = next(pair_id for pair_id, pair in GRAPH.pairs.items()
                  if pair["skill_family"] == families[0])
    assert not [value for value in withheld(scoped)
                if value != steps[0]["item"]["prompt"] and leaks(value, steps[0])]
    assert [case["skill_family"] for case in steps[-1]["cases"]] == families[:1]
    _, both = run_battery(start={"skill_families": families[1:]})
    assert sorted(case["skill_family"] for case in both[-1]["cases"]) == sorted(families[1:])


def all_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from all_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from all_strings(item)
    elif isinstance(value, str):
        yield value


def test_public_payloads_cannot_map_a_case_to_its_pair_concept_or_family_before_commitment():
    pairs, count = GRAPH.pairs, len(GRAPH.pairs)
    labels = {label for edge in GRAPH.edges.values()
              for label in (edge.edge_id, edge.course_concept.id, edge.industry_skill.id,
                            *edge.course_concept.canonical_courses)} | set(GRAPH.registry.ids)

    def open_surfaces():
        """Every read-only payload a browser can fetch without committing anything."""
        fixed = ("/api/graph", "/api/diagnostic-pairs", "/health", "/api/comm/templates",
                 "/api/overlays/intl")
        return [client.get(path).json() for path in fixed] + [
            client.get("/api/graph/map-course", params={"label": label}).json()
            for label in sorted(labels)]

    before = open_surfaces()
    # 1. The open payloads name no pair and no item, and hold nothing shaped like a case ID.
    for surface in before:
        strings = list(all_strings(surface))
        assert not [s for s in strings if HANDLE.search(s)]
        assert "diagnostic_pair_ids" not in strings and "case_id" not in strings
        for pair_id, pair in pairs.items():
            hidden = (pair_id, pair["near_item"]["item_id"], pair["far_item_uncued"]["item_id"],
                      pair["near_item"]["prompt_en"], pair["far_item_uncued"]["prompt_en"])
            assert not [value for value in hidden if any(value in s for s in strings)]

    # 2. Twelve full batteries. Until its last commitment, each step carries only prompts
    #    already released, and no handle is repeated within or across batteries.
    runs = [run_battery() for _ in range(12)]
    handles = [handle for _, steps in runs for handle in steps[0]["pair_ids"]]
    assert len(handles) == len(set(handles)) == 12 * count
    assert all(HANDLE.fullmatch(handle) for handle in handles)
    for _, steps in runs:
        released = []
        for step in steps[:-1]:
            released.append(step["item"]["prompt"])
            assert step["item"]["case_id"] in steps[0]["pair_ids"]
            for pair_id in pairs:
                assert not [value for value in withheld(pair_id)
                            if value not in released and leaks(value, step)]

    # 3. No handle is a function of public names. Each one is checked against every
    #    guaranteed digest of every public ID, alone and salted with what the battery
    #    shows, and against the hash the catalog used to publish.
    names = {name for pair_id, pair in pairs.items() for name in (
        pair_id, pair["concept_id"], pair["skill_family"], pair["near_item"]["item_id"],
        pair["far_item_uncued"]["item_id"])}
    algorithms = sorted(a for a in hashlib.algorithms_guaranteed if not a.startswith("shake"))
    for battery_id, steps in runs:
        salted = names | {f"{salt}{sep}{name}" for name in names for sep in ("", ":", "|")
                          for salt in (battery_id, steps[0]["frozen_at"])}
        digests = "|".join(hashlib.new(a, value.encode("utf-8")).hexdigest()
                           for a in algorithms for value in sorted(salted))
        assert not [h for h in steps[0]["pair_ids"] if h.removeprefix("case_") in digests]
    legacy = {"case_" + hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:10] for pair_id in pairs}
    assert not legacy & set(handles)
    assert "hashlib" not in inspect.getsource(services) and not hasattr(services, "case_id")

    # 4. Neither the handle nor the position predicts the pair. The labels released after
    #    each battery show the server drew more than one order, so "the case at position i
    #    belongs to the i-th family of /api/graph" is wrong for some battery.
    revealed = {case["case_id"]: case["pair_id"] for _, steps in runs for case in steps[-1]["cases"]}
    assert set(revealed) == set(handles)
    orders = {tuple(case["pair_id"] for case in steps[-1]["cases"]) for _, steps in runs}
    assert len(orders) > 1 and all(sorted(order) == sorted(pairs) for order in orders)
    graph_order = [family["edge_id"] for family in before[0]["skill_families"]]
    guesses = [[pairs[case["pair_id"]]["skill_family"] for case in steps[-1]["cases"]] == graph_order
               for _, steps in runs]
    assert not all(guesses)

    # 5. A handle is bound to its own battery. Another battery's handle, the retired
    #    deterministic hash, or a handle used as a start selector opens nothing.
    (first_id, first), (_, second) = runs[:2]
    mine = first[0]["pair_ids"]
    assert client.post("/api/drill/evaluate", json={
        "battery_id": first_id, "pair_id": mine[0], "observations": []}).status_code == 200
    for stale in (second[0]["pair_ids"][0], sorted(legacy)[0]):
        assert client.post("/api/drill/evaluate", json={
            "battery_id": first_id, "pair_id": stale, "observations": []}).status_code == 422
        swapped = {key: {"far_correct": True, "near_correct": True} for key in (stale, *mine[1:])}
        assert client.post("/api/transfer/gap", json={
            "battery_id": first_id, "marks": swapped}).status_code == 422
        refused = client.post("/api/battery/start", json={"pair_ids": [stale]})
        assert refused.status_code == 422 and stale not in refused.text

    # 6. Starting and finishing batteries changes nothing a later visitor can fetch.
    assert open_surfaces() == before


def test_counterbalanced_order_comes_from_a_server_roster():
    roster = client.post("/api/battery/roster", json={"roster_size": 4})
    roster_id = roster.json()["roster_id"]
    assert roster.status_code == 200 and "seed" not in roster.text
    arms = {}
    for index in range(4):
        battery_id, steps = run_battery([PAIR], roster={"roster_id": roster_id, "roster_index": index})
        order = steps[0]["order"]
        assert order["design"] == "randomized_counterbalanced" and "seed" not in json.dumps(steps)
        # The first released item follows the server's allocation, not a caller's claim.
        assert steps[0]["item"]["context"] == order["first_context"]
        arms.setdefault(order["order"], []).append(battery_id)
    assert {arm: len(ids) for arm, ids in arms.items()} == {"far_first": 2, "near_first": 2}

    near_first = frozen_gap(arms["near_first"][0], {PAIR: (True, True)}).json()
    assert near_first["protocol_status"] == "prospective_frozen_battery"
    assert near_first["order_control"] == {**near_first["order_control"], "order": "near_first",
                                           "check": "passed", "prospective": True}
    # The Near item was released first, so this Far score is never called uncued.
    assert near_first["far_observations"][0]["sources"] == ["near_item"]
    assert near_first["far_exposure"]["far_score_label"] == "cued_practice"
    far_first = frozen_gap(arms["far_first"][0], {PAIR: (True, True)}).json()
    assert far_first["far_exposure"]["far_score_label"] == "uncued"

    for slot in ({"roster_index": 0}, {"roster_index": 4}, {"roster_index": -1}):
        reused = client.post("/api/battery/start", json={"roster_id": roster_id, **slot})
        assert reused.status_code == 422
    for bad in ({"roster_size": 1}, {"roster_size": 4, "seed": 9}, {}):
        assert client.post("/api/battery/roster", json=bad).status_code == 422


@pytest.mark.parametrize("dimension", RUBRIC_DIMENSIONS)
def test_drill_evaluate_scores_each_dimension_independently(finished, dimension):
    body = {"battery_id": finished, "pair_id": PAIR,
            "observations": list(OBSERVATIONS[PAIR][dimension])}
    data = client.post("/api/drill/evaluate", json=body).json()
    assert data["stage"] == "feedback" and data["context"] == "F"
    assert data["protocol_status"] == "prospective_frozen_battery"
    assert data["scoring_method"] == "human_anchored_ordinal"
    assert list(data["dimensions"]) == list(RUBRIC_DIMENSIONS)
    scores = {name: entry["score"] for name, entry in data["dimensions"].items()}
    assert scores == {name: 2 if name == dimension else 0 for name in RUBRIC_DIMENSIONS}
    assert "total" not in data and "score" not in data
    assert data["near_key_points"] and data["evidence"]
    assert all(set(delta) == DELTA_KEYS for delta in data["assumption_delta"])


def test_drill_evaluate_accepts_ratings_and_guards_the_protocol(finished):
    ratings = dict(zip(RUBRIC_DIMENSIONS, (2, 1, 0, 1)))
    body = {"battery_id": finished, "pair_id": PAIR, "ratings": ratings}
    data = client.post("/api/drill/evaluate", json=body).json()
    assert {k: v["score"] for k, v in data["dimensions"].items()} == ratings
    by_case = client.post("/api/drill/evaluate", json={**body, "pair_id": data["case_id"]}).json()
    assert by_case == data

    unfinished = client.post("/api/battery/start", json={"pair_ids": [PAIR]}).json()["battery_id"]
    client.post("/api/battery/commit", json={"battery_id": unfinished, "position": 0})
    for change in ({"battery_id": unfinished},                   # Feedback before the Near item.
                   {"ratings": {"concept_selection": 2}},        # Incomplete rubric.
                   {"ratings": {**ratings, "verification": 3}},
                   {"ratings": None},                            # No marks at all.
                   {"observations": []},                         # Both routes at once.
                   {"pair_id": "pair_svd_leakage_01"},           # Outside the battery.
                   {"response_text": "My answer stays local"}):  # Response text is refused.
        assert client.post("/api/drill/evaluate", json={**body, **change}).status_code == 422
    unknown = {"battery_id": finished, "pair_id": PAIR, "observations": ["made_up"]}
    assert client.post("/api/drill/evaluate", json=unknown).status_code == 422


def test_validation_errors_do_not_echo_submitted_values(finished):
    body = {"battery_id": finished, "pair_id": PAIR, "observations": [],
            "response_text": "PRIVATE-ANSWER-TEXT"}
    response = client.post("/api/drill/evaluate", json=body)
    assert response.status_code == 422 and "PRIVATE-ANSWER-TEXT" not in response.text
    assert response.json()["detail"][0]["loc"] == ["body", "response_text"]
    for path, body in (
            ("/api/drill/evaluate", {"battery_id": finished, "pair_id": "PRIVATE-PAIR-TEXT",
                                     "observations": []}),
            ("/api/battery/start", {"pair_ids": ["PRIVATE-PAIR-TEXT"]}),
            ("/api/battery/commit", {"battery_id": finished, "position": 0, "exposure_history": {
                "assumption_delta_cards": ["PRIVATE-PAIR-TEXT"]}}),
            ("/api/transfer/gap", {"battery_id": finished, "marks": {
                "PRIVATE-PAIR-TEXT": {"far_correct": True, "near_correct": True}}})):
        response = client.post(path, json=body)
        assert response.status_code == 422 and "PRIVATE" not in response.text


# ---------------------------------------------------------------- Near/Far measurement

def test_transfer_gap_reports_absolute_scores_intervals_and_provenance():
    outcomes = {"pair_ab_peeking_01": (False, True), "pair_svd_leakage_01": (True, True),
                "pair_grad_tail_01": (False, False), "pair_bayes_threshold_01": (True, False),
                "pair_mle_censoring_01": (False, True), "pair_shift_temporal_01": (False, True)}
    battery_id, steps = run_battery()
    response = frozen_gap(battery_id, outcomes)
    data = response.json()
    assert response.status_code == 200
    assert data["provenance"] == "observed_battery_gap" and data["label"] == "Observed Battery Gap"
    assert data["protocol_status"] == "prospective_frozen_battery"
    assert data["N"] == pytest.approx(2 / 3) and data["F"] == pytest.approx(1 / 3)
    assert data["Delta_transfer"] == pytest.approx(data["N"] - data["F"])
    for key in ("N", "F", "Delta_transfer"):
        low, high = data["ci95"][key]
        assert low < data[key] < high
    assert data["interval_method"] and "uncalibrated" in data["calibration"]
    # Pairs, order, and equal weights are read from the frozen record.
    assert data["pair_weights"] == dict.fromkeys(outcomes, 1 / len(outcomes)) == data["battery"]["pair_weights"]
    # The frozen record lists the pairs in the order the server drew and administered.
    assert data["battery"] == {**data["battery"], "battery_id": battery_id,
                               "pair_ids": [case["pair_id"] for case in steps[-1]["cases"]]}
    assert sorted(data["battery"]["pair_ids"]) == sorted(GRAPH.pairs)
    assert data["order_control"] == {**data["order_control"], "design": "far_before_near",
                                     "order": "far_first", "first_context": "F", "check": "passed",
                                     "prospective": True}
    assert [p["context"] for p in data["pfa"]["pre_response_predictions"]] == ["F"] * 6 + ["N"] * 6
    assert not [phrase for phrase in BANNED if phrase.lower() in response.text.lower()]
    assert "%" not in response.text

    assert steps[0]["frozen_at"] == data["battery"]["frozen_at"]
    by_case = {case["case_id"]: marks(outcomes)[case["pair_id"]] for case in steps[-1]["cases"]}
    again = client.post("/api/transfer/gap", json={"battery_id": battery_id, "marks": by_case}).json()
    assert again == data


def test_retrospective_gap_is_labeled_caller_supplied_and_never_passes_order_control():
    outcomes = {"pair_ab_peeking_01": (False, True), "pair_svd_leakage_01": (True, True),
                "pair_grad_tail_01": (False, False)}
    data = client.post("/api/transfer/gap", json={"events": battery(outcomes)}).json()
    assert data["provenance"] == "observed_battery_gap"
    assert data["protocol_status"] == "caller_supplied_retrospective"
    assert data["order_control"]["check"] == "not_verified"
    assert data["order_control"]["prospective"] is False
    assert "passed" not in data["order_control"].values()
    assert data["far_exposure"]["far_score_label"] == "exposure_unknown"
    assert "battery" not in data and "far_observations" not in data
    assert data["N"] == pytest.approx(2 / 3) and data["F"] == pytest.approx(1 / 3)

    weighted = client.post("/api/transfer/gap", json={
        "events": battery(outcomes),
        "pair_weights": {"pair_ab_peeking_01": 0.5, "pair_svd_leakage_01": 0.25,
                         "pair_grad_tail_01": 0.25}}).json()
    assert (weighted["N"], weighted["F"], weighted["Delta_transfer"]) == (0.75, 0.25, 0.5)
    assert weighted["protocol_status"] == "caller_supplied_retrospective"


def test_frozen_battery_cannot_be_reweighted_or_reselected_after_outcomes():
    first, second = "pair_ab_peeking_01", "pair_svd_leakage_01"
    outcomes = {first: (False, True), second: (True, False)}   # Gaps of +1 and -1.
    battery_id, _ = run_battery([first, second])
    frozen = frozen_gap(battery_id, outcomes).json()
    assert frozen["Delta_transfer"] == 0 and frozen["pair_weights"] == {first: 0.5, second: 0.5}

    events = battery(outcomes)
    for tilt in ({first: 0.99, second: 0.01}, {first: 0.01, second: 0.99}):
        # A frozen battery refuses weights, events, or a declared order.
        for body in ({"battery_id": battery_id, "marks": marks(outcomes), "pair_weights": tilt},
                     {"battery_id": battery_id, "events": events, "pair_weights": tilt},
                     {"battery_id": battery_id, "marks": marks(outcomes),
                      "order": {"design": "far_before_near", "order": "far_first"}}):
            assert client.post("/api/transfer/gap", json=body).status_code == 422
        # The same tilt sent without a battery is computed but never certified.
        tilted = client.post("/api/transfer/gap", json={"events": events, "pair_weights": tilt}).json()
        assert abs(tilted["Delta_transfer"]) == pytest.approx(0.98)
        assert tilted["protocol_status"] == "caller_supplied_retrospective"
        assert tilted["order_control"]["check"] == "not_verified"
    # Nor can the scored pairs be narrowed or widened afterwards.
    for partial in ({first: outcomes[first]}, {**outcomes, "pair_grad_tail_01": (True, True)}, {}):
        assert frozen_gap(battery_id, partial).status_code == 422
    for body in ({"battery_id": battery_id}, {"marks": marks(outcomes)}, {}):
        assert client.post("/api/transfer/gap", json=body).status_code == 422


def test_exposure_is_classified_for_each_far_observation_at_its_commitment():
    pair_ids = list(GRAPH.pairs)
    family = {pair_id: GRAPH.pairs[pair_id]["skill_family"] for pair_id in pair_ids}
    outcomes = dict.fromkeys(pair_ids, (True, True))

    clean_id, clean_steps = run_battery()
    clean = frozen_gap(clean_id, outcomes).json()
    assert clean["far_exposure"]["far_score_label"] == "uncued"
    assert [o["classification"] for o in clean["far_observations"]] == ["no_exposure_recorded"] * len(pair_ids)

    # A card is opened in the middle of a battery, after the first Far commitment. It belongs
    # to the case administered second. The first case's cards are opened during the Near
    # block, which is too late to cue its Far response.
    administered = []

    def history(step):
        administered.append(pair_shown(step))
        position = step["item"]["position"]
        if position == 0:
            return {}
        late = [family[administered[0]]] if position >= len(pair_ids) else []
        return {"assumption_delta_cards": [family[administered[1]], *late]}

    battery_id, steps = run_battery(exposure=history)
    second = administered[1]
    assert {case["pair_id"]: case["far_exposure"]["classification"] for case in steps[-1]["cases"]} == {
        pair: "prior_exposure_recorded" if pair == second else "no_exposure_recorded" for pair in pair_ids}
    mid = frozen_gap(battery_id, outcomes).json()
    assert far_sources(mid) == {pair: ["assumption_delta_card"] if pair == second else [] for pair in pair_ids}
    assert [o["pair_id"] for o in mid["far_observations"]] == administered[:len(pair_ids)]
    assert all(o["classified_at"] == "far_commitment" for o in mid["far_observations"])
    assert mid["far_exposure"] == {**mid["far_exposure"], "far_score_label": "cued_practice",
                                   "classification": "prior_exposure_recorded",
                                   "exposed_observations": 1, "far_observations": len(pair_ids)}

    # A repeat run: the Near items and one feedback guide of the earlier battery were shown.
    # They are reported under that battery's case IDs, which this battery does not share.
    earlier = {case["pair_id"]: case["case_id"] for case in clean_steps[-1]["cases"]}
    guided = pair_ids[0]
    repeat_id, repeat_steps = run_battery(exposure={
        "near_items": list(earlier.values()), "feedback_guides": [earlier[guided]]})
    assert not set(earlier.values()) & set(repeat_steps[0]["pair_ids"])
    repeat = frozen_gap(repeat_id, outcomes).json()
    assert far_sources(repeat) == {pair_id: ["near_item", "feedback_guide"] if pair_id == guided
                                   else ["near_item"] for pair_id in pair_ids}
    assert repeat["far_exposure"]["far_score_label"] == "cued_practice"
    assert "uncued" not in json.dumps(repeat["far_exposure"])
    # The same views reported under public pair IDs classify identically.
    named_id, _ = run_battery(exposure={"near_items": pair_ids, "feedback_guides": [guided]})
    assert far_sources(frozen_gap(named_id, outcomes).json()) == far_sources(repeat)

    # Exposure to an unrelated family leaves a single-pair battery uncued.
    other_id, _ = run_battery([pair_ids[0]], exposure={"assumption_delta_cards": [family[pair_ids[2]]]})
    other = frozen_gap(other_id, {pair_ids[0]: (True, True)}).json()
    assert other["far_exposure"]["far_score_label"] == "uncued"
    # So does an earlier Near item of another pair, reported under its old case ID.
    unrelated_id, _ = run_battery([pair_ids[0]], exposure={"near_items": [earlier[pair_ids[2]]]})
    unrelated = frozen_gap(unrelated_id, {pair_ids[0]: (True, True)}).json()
    assert unrelated["far_exposure"]["far_score_label"] == "uncued"

    open_id = client.post("/api/battery/start", json={}).json()["battery_id"]
    # Neither a retired deterministic hash nor a free-form name passes as a case ID.
    for bad in ({"assumption_delta_cards": ["unknown_family"]}, {"near_items": ["unknown_case"]},
                {"feedback_guides": ["unknown_case"]}, {"homework": ["text"]},
                {"near_items": ["case_0123456789"]}, {"near_items": ["case_0123456789AB"]},
                {"feedback_guides": ["case_0123456789abc"]}):
        refused = client.post("/api/battery/commit", json={
            "battery_id": open_id, "position": 0, "exposure_history": bad})
        assert refused.status_code == 422 and "unknown_" not in refused.text
        assert "case_0123456789" not in refused.text


def test_an_earlier_view_under_an_unmatched_case_id_never_yields_an_uncued_score():
    pair_ids = list(GRAPH.pairs)
    outcomes = dict.fromkeys(pair_ids, (True, True))
    # A well-formed case ID this process holds no record of: its battery was dropped, or it
    # was issued before a restart. The pair it stood for cannot be ruled out.
    lost = "case_" + "0" * 12
    assert lost not in services._STORE.cases
    for field, source in (("near_items", "unidentified_near_item"),
                          ("feedback_guides", "unidentified_feedback_guide")):
        battery_id, steps = run_battery(exposure={field: [lost]})
        assert {case["far_exposure"]["classification"] for case in steps[-1]["cases"]} == {
            "prior_exposure_recorded"}
        gap = frozen_gap(battery_id, outcomes).json()
        assert far_sources(gap) == dict.fromkeys(pair_ids, [source])
        assert gap["far_exposure"] == {**gap["far_exposure"], "far_score_label": "cued_practice",
                                       "exposed_observations": len(pair_ids)}
        assert "cannot match" in gap["far_exposure"]["basis"]
    # Matched and unmatched reports combine without hiding either.
    _, known = run_battery([pair_ids[0]])
    handle = known[-1]["cases"][0]["case_id"]
    mixed_id, _ = run_battery(exposure={"near_items": [handle, lost]})
    mixed = far_sources(frozen_gap(mixed_id, outcomes).json())
    assert mixed == {pair_id: (["near_item"] if pair_id == pair_ids[0] else [])
                     + ["unidentified_near_item"] for pair_id in pair_ids}


def test_far_state_never_depends_on_near_responses():
    def far_view(near_correct):
        outcomes = {pair_id: (i == 0, near_correct) for i, pair_id in enumerate(GRAPH.pairs)}
        pfa = client.post("/api/transfer/gap", json={"events": battery(outcomes)}).json()["pfa"]
        before = [p["p_correct_before_response"] for p in pfa["pre_response_predictions"]
                  if p["context"] == "F"]
        return pfa, before, {c: p["F"] for c, p in pfa["next_response"].items()}, \
            {c: p["N"] for c, p in pfa["next_response"].items()}

    strong, strong_before, strong_far, strong_near = far_view(True)
    weak, weak_before, weak_far, weak_near = far_view(False)
    assert strong["model"] == "context_specific_pfa"
    assert strong["far_initialized_from_near"] is False
    assert strong["context_isolation_check"] == "passed"
    # Far predictions start cold and ignore every Near outcome.
    assert strong_before == weak_before == [0.5] * len(GRAPH.pairs)
    assert strong_far == weak_far
    assert all(strong_near[c] > weak_near[c] for c in strong_near)
    first, *rest = strong_far.values()
    assert first > 0.5 and all(value < 0.5 for value in rest)


def test_transfer_gap_enforces_order_control_and_public_items():
    outcomes = {pair_id: (True, True) for pair_id in GRAPH.pairs}
    near_first = client.post("/api/transfer/gap", json={"events": battery(outcomes, first="N")})
    assert near_first.status_code == 422 and "order" in near_first.json()["detail"]

    events = battery(outcomes)
    count = len(outcomes)
    alternating = [event for pair in zip(events[:count], events[count:]) for event in pair]
    interleaved = [dict(e, sequence=i) for i, e in enumerate(alternating)]
    assert client.post("/api/transfer/gap", json={"events": interleaved}).status_code == 422
    assert client.post("/api/transfer/gap", json={"events": events[:-1]}).status_code == 422
    assert client.post("/api/transfer/gap", json={
        "events": events, "pair_weights": dict.fromkeys(GRAPH.pairs, 0.5)}).status_code == 422
    for field, value in (("item_id", "private_homework_item"), ("pair_id", "unlisted_pair"),
                         ("concept_id", "other_concept"), ("correct", "yes")):
        tampered = [dict(events[0], **{field: value}), *events[1:]]
        assert client.post("/api/transfer/gap", json={"events": tampered}).status_code == 422
    leaked = [dict(events[0], bkt_mastery=0.9), *events[1:]]
    assert client.post("/api/transfer/gap", json={"events": leaked}).status_code == 422

    # A caller-supplied seed and roster index is arithmetic, not a prospective allocation.
    assignment = {"learner_id": "L1", "roster_size": 2, "roster_index": 0, "seed": 9}
    orders = [client.post("/api/transfer/gap", json={
        "events": battery(outcomes, first=first),
        "order": {"design": "randomized_counterbalanced", "order": tag, "assignment": assignment}})
        for first, tag in (("N", "near_first"), ("F", "far_first"))]
    assert sorted(r.status_code for r in orders) == [200, 422]
    accepted = next(r.json() for r in orders if r.status_code == 200)
    assert accepted["order_control"]["design"] == "randomized_counterbalanced"
    assert accepted["protocol_status"] == "caller_supplied_retrospective"
    assert accepted["order_control"]["check"] == "not_verified"


# ---------------------------------------------------------------- EVSI

def test_evsi_ranks_probes_apart_from_terminal_actions():
    body = {"belief": states(0.5, 0.5, 0), "losses": LOSSES, "probes": [
        {"probe": "classroom_concept_probe", "pass_given_state": states(0.4, 0.4, 0.4), "cost": 0.02},
        {"probe": "assumption_delta_probe", "pass_given_state": states(1, 0, 0), "cost": 0.1}]}
    data = client.post("/api/evsi/select", json=body).json()
    assert data["decision_type"] == "probe" and data["decision"] == "assumption_delta_probe"
    probes, actions = data["information_probes"], data["terminal_actions"]
    assert [(p["rank"], p["probe"], p["context"]) for p in probes] == [
        (1, "assumption_delta_probe", "F"), (2, "classroom_concept_probe", "N")]
    assert probes[0]["gross_evsi"] == 0.5 and probes[0]["net_evsi"] == pytest.approx(0.4)
    assert probes[1]["gross_evsi"] == pytest.approx(0) and probes[0]["selected"]
    assert all(p["gross_evsi"] >= 0 for p in probes)
    assert {a["action"] for a in actions} == set(LOSSES)
    assert not {p["probe"] for p in probes} & {a["action"] for a in actions}
    assert not any(a["selected"] for a in actions)
    resource = next(a for a in actions if a["action"] == "external_prerequisite_resource")
    assert resource["eligible"] is False and resource["expected_loss"] is None
    assert data["resources"] == [] and data["resource_effectiveness"] == "not_measured"


def test_evsi_terminal_resource_requires_graph_evidence():
    body = {"belief": states(0, 0, 1), "losses": LOSSES, "edge_id": "stat_testing_to_ab_experimentation",
            "probes": [{"probe": "classroom_concept_probe", "pass_given_state": states(0, 0, 0),
                        "cost": 1}]}
    data = client.post("/api/evsi/select", json=body).json()
    assert data["decision_type"] == "terminal_action"
    assert data["decision"] == "external_prerequisite_resource"
    edge = GRAPH.edges["stat_testing_to_ab_experimentation"]
    assert [r["prerequisite"] for r in data["resources"]] == edge.industry_skill.external_prerequisites
    assert set(data["resources"][0]) == {"prerequisite", "resource"}
    selected = [a for a in data["terminal_actions"] if a["selected"]]
    assert [a["action"] for a in selected] == ["external_prerequisite_resource"]
    assert not any(p["selected"] for p in data["information_probes"])
    assert data["information_probes"][0]["net_evsi"] == -1

    without_edge = client.post("/api/evsi/select", json={k: v for k, v in body.items()
                                                         if k != "edge_id"}).json()
    assert without_edge["decision"] != "external_prerequisite_resource"

    for change in ({"belief": states(0.5, 0.5, 0.5)}, {"edge_id": "missing_edge"},
                   {"losses": {"classroom_concept_probe": states(0, 1, 1)}},
                   {"losses": {"targeted_concept_review": states(0, 1, 1)}},
                   {"probes": [{"probe": "targeted_concept_review",
                                "pass_given_state": states(1, 1, 1), "cost": 0}]},
                   {"probes": body["probes"] * 2}):
        assert client.post("/api/evsi/select", json={**body, **change}).status_code == 422


# ---------------------------------------------------------------- communication

def test_comm_templates_and_style_options():
    listing = client.get("/api/comm/templates").json()
    assert [t["template"] for t in listing["templates"]] == [
        "technical_interview", "stakeholder", "workplace"]
    for entry in listing["templates"]:
        base = client.post("/api/comm/coach", json={"template": entry["template"]}).json()
        styled = client.post("/api/comm/coach", json={
            "template": entry["template"], "directness": "gentle", "formality": "formal"}).json()
        assert base["title"] == entry["title"] and base["language"] == "en-US"
        assert base["overlay"] is None and base["legal_notice"] is None
        assert styled["opening"] != base["opening"] and styled["closing"] != base["closing"]
        assert "never graded" in base["assessment_scope"]
        assert not {"accent_score", "fluency_score", "score"} & set(base)
    for bad in ({"template": "accent_grading"}, {"template": "workplace", "directness": "blunt"},
                {"template": "workplace", "formality": "native"}, {"template": "workplace", "overlay_enabled": 1}):
        assert client.post("/api/comm/coach", json=bad).status_code == 422


@pytest.mark.parametrize("template", ["technical_interview", "stakeholder", "workplace"])
def test_overlay_changes_support_only_and_carries_dso_notice(template):
    base = client.post("/api/comm/coach", json={"template": template}).json()
    enhanced = client.post("/api/comm/coach",
                           json={"template": template, "overlay_enabled": True}).json()
    overlay = enhanced["overlay"]
    assert "DSO/ISSS" in enhanced["legal_notice"] and "not legal" in enhanced["legal_notice"]
    for key in ("overlay", "legal_notice"):
        base.pop(key), enhanced.pop(key)
    assert base == enhanced
    qa = next(d for d in overlay["communication_drills"] if d["id"] == "cpt_stem_opt_recruiter_qa")
    for text in (qa["legal_notice"], overlay["legal_notice"]):
        assert "DSO/ISSS" in text and "not legal" in text
    # The notice travels beside the sentence a student says, never inside it.
    assert "not legal" not in qa["calibrated_template"] and "advice" not in qa["calibrated_template"]
    assert qa["official_resource"].startswith("https://www.uscis.gov/")
    # Every answer that mentions work authorization carries the notice.
    for drill in overlay["communication_drills"]:
        text = json.dumps(drill).upper()
        if any(word in text for word in ("CPT", "OPT", "WORK AUTHORIZATION")):
            assert "DSO/ISSS" in drill["legal_notice"]


def test_intl_overlay_endpoint():
    data = client.get("/api/overlays/intl").json()
    raw = read_json(DATA_ROOT / "community/overlays/intl_us_recruiting.json")
    for key in ("schema_version", "overlay_id", "title", "legal_disclaimer", "recruiting_calendar_radar"):
        assert data[key] == raw[key]
    assert "August" in data["recruiting_calendar_radar"][0]["window"]
    assert [d["id"] for d in data["communication_drills"]] == [
        d["id"] for d in raw["communication_drills"]]
    assert "DSO/ISSS" in data["legal_notice"] and "not legal" in data["legal_notice"]
    assert "Technical standards are unchanged" in data["scope"]
    qa, source = data["communication_drills"][0], raw["communication_drills"][0]
    # The community file renders as written, with its own notice as a separate field.
    assert qa["calibrated_template"] == source["calibrated_template"]
    assert qa["legal_notice"] == source["legal_notice"]
    assert "DSO/ISSS" in qa["legal_notice"] and "not legal" in qa["legal_notice"]
    assert "not legal" not in qa["calibrated_template"]
    practice = {d["id"]: d for d in data["communication_drills"][1:]}
    assert set(practice) == {"modest_to_star_ownership", "cold_outreach_coffee_chat",
                             "technical_project_scope_tradeoff"}
    assert all(d["after_example"] and "legal_notice" not in d for d in practice.values())


def test_cpt_opt_template_is_conditional_and_does_not_double_count():
    raw = read_json(DATA_ROOT / "community/overlays/intl_us_recruiting.json")
    template = raw["communication_drills"][0]["calibrated_template"]
    assert "36 months" not in template and "do not require" not in template
    assert "up to 12 months of standard OPT" in template
    assert "24-month STEM OPT extension" in template
    # Each authorization is stated as a condition, and sponsorship as its consequence.
    assert template.startswith("If my university's DSO authorizes F-1 CPT")
    assert "if my applications are approved" in template
    assert "if my STEM degree and employer qualify" in template
    assert "I would not need H-1B sponsorship to work during those authorized periods" in template
    assert raw["communication_drills"][0]["legal_notice"]


# ---------------------------------------------------------------- public concept handoff

def test_handoff_import_accepts_the_public_allowlist():
    payload = {**PUBLIC, "concept_ids": ["svd_conditioning_projection", "epsilon_delta"],
               "target_roles": ["ml_engineer"], "international_overlay_enabled": True}
    response = client.post("/api/handoff/import", json=payload)
    data = response.json()
    assert response.status_code == 200 and data["status"] == "accepted" and data["stored"] is False
    assert data["handoff"] == payload and data["supplied_fields"] == list(payload)
    assert data["concepts"] == [{"concept_id": "svd_conditioning_projection",
                                 "edge_ids": ["linalg_svd_to_stable_ml_preprocessing"]}]
    # A registered public concept without a local edge is accepted and reported as unmapped.
    assert data["unmapped_concept_ids"] == ["epsilon_delta"]
    assert data["concept_registry"] == {
        "registry_id": "course2skill_public_concept_ids", "registry_version": "1.0.0",
        "crosswalk_status": "maintainer_reviewed", "concept_count": 19}
    schema = read_json(DATA_ROOT / "schemas/public_concept_handoff.schema.json")
    assert schema["additionalProperties"] is False
    assert data["allowed_fields"] == list(schema["properties"])
    # An omitted optional preference is distinguishable from an explicit false.
    omitted = client.post("/api/handoff/import", json=PUBLIC).json()
    assert "international_overlay_enabled" not in omitted["supplied_fields"]
    assert omitted["handoff"]["international_overlay_enabled"] is False


def test_syllabusguard_glossary_ids_map_through_the_reviewed_crosswalk():
    payload = {**PUBLIC, "concept_ids": ["p_value", "eigenvalues_pca", "taylor_remainder", "bayes_theorem"]}
    data = client.post("/api/handoff/import", json=payload).json()
    assert data["concepts"] == [
        {"concept_id": "p_value", "edge_ids": ["stat_testing_to_ab_experimentation"]},
        {"concept_id": "eigenvalues_pca", "edge_ids": ["linalg_svd_to_stable_ml_preprocessing"]},
        {"concept_id": "taylor_remainder", "edge_ids": ["calc_gradients_to_optimization_diagnostics"]},
        {"concept_id": "bayes_theorem", "edge_ids": ["bayes_to_decision_thresholding"]}]
    assert data["unmapped_concept_ids"] == []

    every = client.post("/api/handoff/import",
                        json={**PUBLIC, "concept_ids": list(GRAPH.registry.ids)}).json()
    assert len(every["concepts"]) == 16 and every["unmapped_concept_ids"] == [
        "epsilon_delta", "office_hours_etiquette", "phase_plane_stability"]
    mapped = client.get("/api/graph/map-course", params={"label": "p_value"}).json()["matches"]
    assert [match["edge_id"] for match in mapped] == ["stat_testing_to_ab_experimentation"]


def test_actual_syllabusguard_export_is_accepted_end_to_end():
    glossaries = pytest.importorskip("syllabusguard.glossaries")
    tutor_agent = pytest.importorskip("syllabusguard.tutor_agent")
    policy_parser = pytest.importorskip("syllabusguard.policy_parser")
    sender_ids = set(glossaries.concept_ids())
    registered = {c.id for c in GRAPH.registry.concepts if c.source == "syllabusguard_glossary"}
    assert sender_ids == registered and len(sender_ids) == 16

    exporter = tutor_agent.TutorAgent(policy_parser.parse_text("", document_id="public-handoff"),
                                      "public-handoff")
    ids = ["p_value", "eigenvalues_pca", "taylor_remainder", "bayes_theorem"]
    exported = exporter.export_concepts(ids, target_roles=["data_scientist"])
    response = client.post("/api/handoff/import", json=exported)
    data = response.json()
    assert response.status_code == 200, response.text
    assert [c["concept_id"] for c in data["concepts"]] == ids
    assert data["unmapped_concept_ids"] == []
    # Every ID the sender can export is registered here, so none is refused.
    full = client.post("/api/handoff/import", json=exporter.export_concepts(sorted(sender_ids)))
    assert full.status_code == 200 and len(full.json()["concepts"]) == 13


@pytest.mark.parametrize("token", ["homework_prompt_123", "secret_token", "organic_chemistry",
                                   "pair_ab_peeking_01", "p_values"])
def test_handoff_import_rejects_unregistered_identifier_shaped_tokens(token):
    payload = {**PUBLIC, "concept_ids": ["p_value", token, "bayes_theorem"]}
    response = client.post("/api/handoff/import", json=payload)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "public_concept_handoff_rejected" and detail["stored"] is False
    assert detail["errors"] == [{"path": "/concept_ids/1", "rule": "public_concept_registry"}]
    assert detail["rejected_fields"] == [] and detail["concept_registry"]["concept_count"] == 19
    # The rejected token never comes back, in any part of the response.
    assert token not in response.text


@pytest.mark.parametrize("field", FORBIDDEN + ["big_five", "finances", "visa_status", "school_list",
                                               "unknown_field"])
def test_handoff_import_rejects_forbidden_fields(field):
    response = client.post("/api/handoff/import", json={**PUBLIC, field: "PRIVATE-VALUE"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "public_concept_handoff_rejected" and detail["stored"] is False
    assert detail["rejected_fields"] == [field]
    assert {"path": "/", "rule": "additionalProperties"} in detail["errors"]
    assert "PRIVATE-VALUE" not in response.text


@pytest.mark.parametrize("payload", [
    {k: v for k, v in PUBLIC.items() if k != "created_at"},
    {**PUBLIC, "schema_version": "2"}, {**PUBLIC, "created_at": "2026-01-01T12:00:00"},
    {**PUBLIC, "concept_ids": ["Homework 3 full text"]}, {**PUBLIC, "concept_ids": [{"grades": "A"}]},
    {**PUBLIC, "target_roles": ["astronaut"]}, {**PUBLIC, "international_overlay_enabled": 1},
    {**PUBLIC, "ui_language": "fr-FR"}, [PUBLIC], "homework"])
def test_handoff_import_rejects_contract_violations(payload):
    response = client.post("/api/handoff/import", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]["errors"]
    assert "Homework 3 full text" not in response.text


@pytest.mark.parametrize("body", [b"{not json", b"null", b""])
def test_handoff_import_rejects_malformed_or_empty_bodies(body):
    response = client.post("/api/handoff/import", content=body,
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422


# ---------------------------------------------------------------- web client

def test_web_copy_names_syllabusguard_and_guides_an_offline_visitor():
    html = (DATA_ROOT / "web/index.html").read_text(encoding="utf-8")
    script = (DATA_ROOT / "web/app.js").read_text(encoding="utf-8")
    assert OFFLINE in html and OFFLINE in script and 'id="offline-banner"' in html
    assert "location.protocol === 'file:'" in script
    # TransferFit exports no concept handoff, so it is not named as a source.
    assert "TransferFit" not in html and "SyllabusGuard can pass along" in html
    assert TRANSFERFIT in script
    assert "TransferFit" not in " ".join(tool.description for tool in TOOLS.values())
    # The client holds no prompts and declares no history: the server releases each item.
    assert "administered_contexts" not in script and "/api/battery/commit" in script
    # Nor does it hold pair IDs or a case catalog before the server releases the labels.
    assert "diagnostic_pair_ids" not in script and "pair_ids" not in script
    for pair_id in GRAPH.pairs:
        assert pair_id not in script
    for pair in GRAPH.pairs.values():
        assert pair["near_item"]["prompt_en"][:30] not in script


@pytest.fixture(scope="module")
def web_client(tmp_path_factory):
    """Run web/app.js against a minimal DOM and a scripted API under Node.js."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to run the web client")
    # The explorer, EVSI, and overlay scenario runs on what the real API serves.
    live = tmp_path_factory.mktemp("web") / "live.json"
    live.write_text(json.dumps({"graph": client.get("/api/graph").json(),
                                "overlay": client.get("/api/overlays/intl").json()}), encoding="utf-8")

    def run(protocol="http:"):
        harness = Path(__file__).with_name("web_harness.js")
        done = subprocess.run([node, str(harness), str(DATA_ROOT / "web/app.js"), protocol, str(live)],
                              capture_output=True, timeout=60)
        assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
        return json.loads(done.stdout)

    return {"served": run(), "from_disk": run("file:")}


def test_web_client_sends_exposure_history_with_every_commitment(web_client):
    out = web_client["served"]
    none = {"assumption_delta_cards": [], "near_items": [], "feedback_guides": []}
    assert out["commit_fields"] == ["battery_id", "exposure_history", "position"]
    assert out["start_bodies"] == [{}, {}]
    first, second, third, fourth = out["first_battery"]
    assert first == none and out["idle_warning_at_start"] is False
    # A card opened after the first commitment is in the very next commitment's history.
    assert second == {**none, "assumption_delta_cards": ["fam_b"]}
    # Until the labels are released, a Near item is known only by this battery's case ID.
    handles = out["first_battery_handles"]
    assert all(HANDLE.fullmatch(h) for h in handles)
    assert third["near_items"] == handles[:1] and fourth["near_items"] == handles
    assert out["stored_mid_battery"] == {"cards": ["fam_b"], "near": handles, "guides": []}
    assert out["stage_after_first"] == "rate"
    # Once the battery is complete its views are filed under the released pair IDs, which
    # any later battery can match, and its own case IDs are retired.
    assert out["stored_history"] == {"cards": ["fam_b"], "near": ["pair_a", "pair_b"],
                                     "guides": ["pair_a", "pair_b"]}
    assert out["idle_warning"] is True
    assert out["repeat_first_commit"] == {"assumption_delta_cards": ["fam_b"],
                                          "near_items": ["pair_a", "pair_b"],
                                          "feedback_guides": ["pair_a", "pair_b"]}
    # A family-scoped battery is requested by family: the client never holds a pair ID.
    assert out["scoped_start_body"] == {"skill_families": ["fam_a"]}
    assert out["commit_buttons"] == 1


def test_web_exposure_is_shared_across_tabs_and_never_overwritten(web_client):
    out = web_client["served"]["two_tabs"]
    none = {"assumption_delta_cards": [], "near_items": [], "feedback_guides": []}
    assert out["storage_listeners"] == [1, 1]
    # Tab 2 opened a card while tab 1 was mid-battery. No storage event reached tab 1.
    assert out["events_held_back"] is True
    assert out["tab2_entry"] == {"cards": ["fam_b"], "near": [], "guides": []}
    # Tab 1's next Far commitment still names that family: storage is read again at commit.
    assert out["tab1_commits"] == [none, {**none, "assumption_delta_cards": ["fam_b"]}]
    # Tab 1's own writes extend the shared record and keep tab 2's entry in every one.
    assert out["tab1_writes"] == 2 and out["every_later_write_keeps_tab2_entry"] is True
    assert out["after_tab1_near_item"] == {"cards": ["fam_b"], "near": [out["tab1_handle"]], "guides": []}
    assert out["after_tab1_card"] == {"cards": ["fam_b", "fam_a"], "near": [out["tab1_handle"]],
                                      "guides": []}
    # Both tabs report the same union, whichever of them recorded an entry.
    assert out["tab1_view"] == out["tab2_view"] == {
        "assumption_delta_cards": ["fam_b", "fam_a"], "near_items": [out["tab1_handle"]],
        "feedback_guides": []}


def test_web_storage_event_updates_an_idle_tab_at_once(web_client):
    out = web_client["served"]["storage_event"]
    assert out["notice_before"] is False and out["notice_before_delivery"] is False
    # The event alone raises the cued-practice notice: nothing was clicked in that tab.
    assert out["notice_after_delivery"] is True
    assert out["notice_after_unrelated_key"] is False and out["notice_after_clear_event"] is True
    assert out["first_commit"]["assumption_delta_cards"] == ["fam_a"]
    # A tab's own views return to a store that something else emptied.
    assert out["restored_after_wipe"] == {"cards": ["fam_a"], "near": [], "guides": []}
    script = (DATA_ROOT / "web/app.js").read_text(encoding="utf-8")
    assert "window.addEventListener('storage'" in script and "loadExposure" not in script


def test_web_gap_panel_never_calls_an_exposed_far_score_uncued(web_client):
    out = web_client["served"]
    assert set(out["gap_request"]) == {"battery_id", "marks"}
    cued, uncued = out["cued_gap_text"], out["uncued_gap_text"]
    assert "Far (applied, cued practice)" in cued and "Practice run, not an uncued measurement" in cued
    assert "Far (uncued applied)" not in cued and "Far · uncued applied" not in cued
    assert "Fam a skill: seen its assumption-delta cards" in cued
    assert "Far (uncued applied)" in uncued and "Practice run" not in uncued
    assert "prospective_frozen_battery" in cued and "Order control passed" in cued


def test_web_handoff_preferences_apply_in_both_directions(web_client):
    out = web_client["served"]
    # English-only turns bilingual terms off. An explicit false turns the overlay off.
    assert out["after_english_only_and_overlay_false"] == {"bilingual": False, "overlay": False}
    # An omitted overlay field leaves the current setting alone.
    assert out["after_bilingual_and_overlay_omitted"] == {"bilingual": True, "overlay": True}
    assert out["after_overlay_true"] == {"bilingual": False, "overlay": True}


def test_web_handoff_keeps_ui_language_apart_from_bilingual_terms(web_client):
    out = web_client["served"]
    assert out["ui_language_at_start_of_import"] == "en-US"
    # ui_language zh-CN with bilingual_mode en_only: Bilingual terms stay off, or go off.
    for start in ("zh_ui_english_only_from_on", "zh_ui_english_only_from_off"):
        result = out[start]
        assert (result["bilingual"], result["body_class"]) == (False, False)
        assert result["ui_language"] == "zh-CN"
        assert "bilingual terms off" in result["reported"]
        assert "Interface language in the handoff: zh-CN" in result["reported"]
    # The terms follow bilingual_mode alone, under either interface language.
    for name, language in (("zh_ui_with_glossary", "zh-CN"), ("en_ui_with_glossary", "en-US")):
        assert (out[name]["bilingual"], out[name]["body_class"]) == (True, True)
        assert out[name]["ui_language"] == language and "bilingual terms on" in out[name]["reported"]
    assert out["en_ui_english_only"] == {**out["en_ui_english_only"], "bilingual": False,
                                         "ui_language": "en-US"}
    script = (DATA_ROOT / "web/app.js").read_text(encoding="utf-8")
    assert "handoff.bilingual_mode !== 'en_only';" in script
    assert "ui_language === 'zh-CN'" not in script
    assert TRANSFERFIT in out["transferfit_rejection_text"]
    assert TRANSFERFIT not in out["other_rejection_text"]
    assert "Not a registered public concept ID" in out["other_rejection_text"]


def test_web_client_shows_the_start_command_when_the_server_is_unreachable(web_client):
    out = web_client["served"]
    assert out["offline_at_start"] is False
    assert out["offline_after_fetch_failure"] and out["generic_banner_hidden"]
    assert out["offline_cleared_after_success"]
    # Opened from disk: the banner shows and no request is attempted.
    assert web_client["from_disk"] == {"offline_at_start": True, "calls_at_start": []}


# ---------------------------------------------------------------- CLI

def test_cli_map_course_and_evaluate_gap(tmp_path):
    runner = CliRunner()
    mapped = runner.invoke(cli, ["map-course", "APPM 2360"])
    assert mapped.exit_code == 0
    assert json.loads(mapped.stdout) == client.get(
        "/api/graph/map-course", params={"label": "APPM 2360"}).json()

    request = {"events": battery({PAIR: (False, True)})}
    path = tmp_path / "battery.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    gap = runner.invoke(cli, ["evaluate-gap", str(path)])
    assert gap.exit_code == 0
    assert json.loads(gap.stdout) == client.post("/api/transfer/gap", json=request).json()
    # An offline file of events is a retrospective calculation and says so.
    assert json.loads(gap.stdout)["protocol_status"] == "caller_supplied_retrospective"

    path.write_text(json.dumps({"events": battery({PAIR: (False, True)}, first="N")}), encoding="utf-8")
    assert runner.invoke(cli, ["evaluate-gap", str(path)]).exit_code == 2
    listed = runner.invoke(cli, ["--help"]).stdout
    assert all(name in listed for name in ("map-course", "drill", "evaluate-gap", "serve", "mcp"))


def test_cli_drill_runs_far_before_near():
    # Two commits, then eight checklist answers: yes for both concept-selection behaviors.
    answers = "\n\n" + "y\ny\n" + "n\n" * 6
    result = CliRunner().invoke(cli, ["drill", "--pair-id", PAIR], input=answers)
    assert result.exit_code == 0, result.output
    out = result.stdout
    assert out.index("Applied case") < out.index("Textbook item") < out.index("Battery complete")
    assert out.index(GRAPH.pairs[PAIR]["far_item_uncued"]["prompt_en"][:40]) < out.index(
        GRAPH.pairs[PAIR]["near_item"]["prompt_en"][:40])
    assert "concept_selection: 2/2" in out and "verification: 0/2" in out
    assert CliRunner().invoke(cli, ["drill", "--pair-id", "missing"]).exit_code == 2


def test_overlapping_tab_writes_and_truncated_near_history_never_report_uncued(web_client):
    r3 = web_client["served"]["r3_exposure"]
    assert r3["overlapping_commit_cards"] == ["fam_a", "fam_b"]
    assert r3["overflow_near_count"] == 240
    assert r3["overflow_near_truncated"] is True

    # Server conservatively classifies truncated Near history as prior_exposure_recorded.
    started = client.post("/api/battery/start", json={"skill_families": ["stat_testing_to_ab_experimentation"]}).json()
    bid = started["battery_id"]
    step = client.post("/api/battery/commit", json={
        "battery_id": bid,
        "position": 0,
        "exposure_history": {"near_history_truncated": True},
    }).json()
    step = client.post("/api/battery/commit", json={"battery_id": bid, "position": 1}).json()
    assert step["cases"][0]["far_exposure"]["classification"] == "prior_exposure_recorded"
    assert "unidentified_near_item" in step["cases"][0]["far_exposure"]["sources"]


# ---------------------------------------------------------------- web client: transfer lab

def test_web_theme_toggle_is_saved_shared_and_kept_apart_from_exposure(web_client):
    out = web_client["served"]["theme"]
    # No saved choice: nothing is stamped on <html>, so the operating-system setting applies.
    assert out["at_start"] == {"attr": None, "label": "Light theme", "saved": None}
    assert out["system_dark"] == {"attr": None, "label": "Dark theme", "saved": None}
    # An explicit choice is saved and stamped, and it wins over the system setting both ways.
    assert out["after_first_click"] == {"attr": "dark", "label": "Dark theme", "saved": "dark"}
    assert out["after_second_click"] == {"attr": "light", "label": "Light theme", "saved": "light"}
    assert out["light_over_system_dark"] == {"attr": "light", "label": "Light theme"}
    # Another tab opens with the saved choice and follows a later change by storage event.
    assert out["second_tab_at_start"] == "dark" and out["second_tab_before_event"] == "dark"
    assert out["second_tab_after_event"] == {"attr": "light", "label": "Light theme"}
    # The theme has its own key. It is not exposure, and it does not switch on bilingual terms.
    assert out["exposure_keys"] == [] and out["bilingual_after_theme"] is False
    assert out["exposure_history"] == {"assumption_delta_cards": [], "near_items": [], "feedback_guides": []}

    html = (DATA_ROOT / "web/index.html").read_text(encoding="utf-8")
    styles = (DATA_ROOT / "web/styles.css").read_text(encoding="utf-8")
    assert 'id="toggle-theme"' in html and "course2skill.theme" in html
    # The dark values are declared for the system setting and for the toggle, and must agree.
    blocks = [re.search(re.escape(selector) + r" \{(.*?)\}", styles, re.S).group(1).split()
              for selector in (':root:not([data-theme="light"])', ':root[data-theme="dark"]')]
    assert blocks[0] == blocks[1] and "color-scheme:" in blocks[0]


def test_web_explorer_filters_reach_all_six_families_without_recording_exposure(web_client):
    out = web_client["served"]["flagship"]
    edges = list(GRAPH.edges)
    assert out["all_families"] == edges == out["after_reset"] and len(edges) == 6
    # Role pills come from the graph. Each shows exactly the families that list the role.
    labels = ["All Roles", "Data Scientist", "ML Engineer", "Quant Analyst", "Applied Statistician"]
    assert [pill.startswith(label) for pill, label in zip(out["role_pills"], labels)] == [True] * 5
    assert len(out["role_pills"]) == 5
    for role, shown in out["by_role"].items():
        assert shown and shown == [edge_id for edge_id, edge in GRAPH.edges.items()
                                   if any(r.role_family == role for r in edge.target_roles)]
    assert {edge_id for shown in out["by_role"].values() for edge_id in shown} == set(edges)
    assert out["quick_pills"] == ["APPM 2360", "STAT 3100", "STAT 4520", "Bayes", "MLE", "Time Series"]
    assert out["by_quick"] == {
        "APPM 2360": ["linalg_svd_to_stable_ml_preprocessing"],
        "STAT 3100": ["stat_testing_to_ab_experimentation", "bayes_to_decision_thresholding"],
        "STAT 4520": ["mle_to_censored_and_misspecified_modeling"],
        "Bayes": ["bayes_to_decision_thresholding"],
        "MLE": ["mle_to_censored_and_misspecified_modeling"],
        "Time Series": ["bias_variance_to_temporal_shift_validation"]}
    # A course-code pill shows the same paths the server maps for that code.
    for code in ("APPM 2360", "STAT 3100", "STAT 4520"):
        mapped = client.get("/api/graph/map-course", params={"label": code}).json()["matches"]
        assert out["by_quick"][code] == [match["edge_id"] for match in mapped]
    # Every family, skill, and role has a Chinese term, and each skill node shows its status.
    assert out["missing_zh"] == []
    skills = [text for kind, text in out["node_text"] if kind == "skill"]
    assert len(skills) == 6 and all("Proposed" in text for text in skills)
    assert [kind for kind, _ in out["node_text"]].count("role") == 4
    assert all("lit" in name for name in out["hover_classes"][:2])
    assert all("dim" in name for name in out["hover_classes"][2:])
    # Filtering and hovering request nothing and store nothing. Opening the cards is exposure.
    assert out["explorer_was_quiet"] is True

    detail, first = out["detail_text"], GRAPH.edges[edges[0]]
    for label in ("Textbook Ideal", "Production Violation", "Detection Method", "Consequence",
                  "Justified Production Response", "External Skill Gaps",
                  "Practice this family (cued)", "练习此技能族（有提示）"):
        assert label in detail
    for delta in first.assumption_delta:
        assert all(getattr(delta, key) in detail for key in DELTA_KEYS)
    assert all(gap in detail for gap in first.industry_skill.external_prerequisites)
    assert out["cards_recorded"] == [edges[0]]
    # The button promises an uncued prompt. The score label stays the server's, and says so.
    assert "the server will report this family\u2019s applied score as cued practice" in detail
    assert out["test_yourself"] == {"scope": edges[0], "hash": "diagnose", "notice_visible": True}


def test_web_gap_chart_shows_both_scores_the_gap_and_each_cases_exposure(web_client):
    cued, uncued = web_client["served"]["cued_gap_text"], web_client["served"]["uncued_gap_text"]
    for text in (cued, uncued):
        assert "Near vs Far absolute scores" in text and "Observed Battery Gap" in text
        assert "\u0394 1.00" in text and "1.00 [0.00, 1.00]" in text and "[-1.00, 1.00]" in text
        # One row per case, drawn from the marks that were sent.
        assert "Near correct" in text and "Far not yet" in text and "Far correct" in text
    # The exposure badge on each case follows the server's record for that case.
    assert "Cued practice" in cued and "No prior exposure recorded" in cued
    assert "Cued practice" not in uncued and "No prior exposure recorded" in uncued


def test_web_synthetic_preview_matches_the_benchmark_and_touches_nothing(web_client):
    out = web_client["served"]["flagship"]
    report = read_json(DATA_ROOT / "eval/reports/transfer_benchmark.json")
    preview = out["synthetic_preview"]
    assert preview["learners"] == report["held_out_learners"]
    assert preview["pairs"] == len(report["diagnostic_pairs"]) == 6
    assert preview["interval_method"] == report["battery"]["interval_method"]
    assert (DATA_ROOT / preview["source"]).is_file()
    sources = {"all": report["battery"], **report["by_order"]}
    assert [group["key"] for group in preview["groups"]] == list(sources)
    for group in preview["groups"]:
        source = sources[group["key"]]
        assert group["learners"] == source["learners"]
        for measure in ("N", "F", "Delta_transfer"):
            assert group[measure] == pytest.approx([source[measure], *source["ci95"][measure]], abs=5.1e-4)

    text = out["preview_text"]
    assert all(number in text for number in ("0.704", "0.325", "0.379"))
    assert "Synthetic benchmark" in text and "simulated" in text and "Observed Battery Gap" in text
    assert {g["key"]: g["label"] for g in preview["groups"]} == {
        "all": "Simulated applied (pooled)", "far_first": "Simulated applied (far-first · uncued)",
        "near_first": "Simulated applied (near-first · cued)"}
    assert all(g["label"] in text for g in preview["groups"])
    assert "uncued" not in text.replace("Simulated applied (far-first · uncued)", "").lower()
    assert "%" not in text.replace("95%", "")
    # It draws constants: no request, no storage write, and the real panel is left alone.
    assert out["preview_before"] == "" == out["preview_after_hide"]
    assert out["preview_was_quiet"] is True and out["preview_box_open"] is True
    assert out["gap_panel_during_preview"].startswith("Complete a battery")
    html = (DATA_ROOT / "web/index.html").read_text(encoding="utf-8")
    assert "Methodology Preview (Synthetic Benchmark)" in html
    assert "Run Guided Illustrative Gap Preview" in html


def test_web_live_evsi_chart_agrees_with_the_server(web_client):
    out = web_client["served"]["flagship"]
    cases = {case["name"]: case for case in out["evsi"]}
    assert len(cases) == 6 and out["evsi_calls"] == 0
    for case in cases.values():
        response = client.post("/api/evsi/select", json=case["request"])
        assert response.status_code == 200, response.text
        server, local = response.json(), case["estimate"]
        assert (local["decision_type"], local["decision"]) == (server["decision_type"], server["decision"])
        assert local["current_terminal_action"] == server["current_terminal_action"]
        assert local["prior_risk"] == pytest.approx(server["prior_risk"], abs=1e-12)
        assert [p["probe"] for p in local["probes"]] == list(server["probes"])
        for probe in local["probes"]:
            for key in ("gross_evsi", "cost", "net_evsi"):
                assert probe[key] == pytest.approx(server["probes"][probe["probe"]][key], abs=1e-12)
        # The verdict flips exactly when no probe is worth its cost.
        acting = server["decision_type"] == "terminal_action"
        assert ("Act now (probe not worth its cost)" in case["verdict"]) is acting
        assert ("Gather evidence first" in case["verdict"]) is not acting
        assert "Net value of each probe" in case["chart"] and case["verdict"] in case["chart"]
    assert cases["defaults"]["estimate"]["decision_type"] == "probe"
    assert cases["free_probes"]["estimate"]["decision_type"] == "probe"
    assert cases["costly_probes"]["estimate"]["decision_type"] == "terminal_action"
    assert "Not worth its cost" in cases["costly_probes"]["chart"]
    # An external resource is offered only for a family with an evidenced prerequisite.
    assert cases["external_gap_with_family"]["request"]["edge_id"] in GRAPH.edges
    assert cases["external_gap_with_family"]["estimate"]["decision"] == "external_prerequisite_resource"
    # Moving one prior rescales the other two, so the three always sum to one.
    assert out["belief_after_slider"]["outputs"] == ["0.60", "0.20", "0.20"]
    for shares in (out["belief_after_slider"]["shares"], out["belief_after_extreme"],
                   out["belief_after_recovery"]):
        assert sum(shares) == pytest.approx(1) and all(0 <= share <= 1 for share in shares)
    assert out["evsi_invalid_input"].startswith("Enter numbers")


def test_web_coach_and_overlay_keep_notes_local_and_the_notice_apart(web_client):
    out = web_client["served"]["flagship"]
    never_graded = "Accent & native-ness are NEVER graded"
    for label in ("Before", "After", "Self-check rubric", "Structure", "Decision-first lead",
                  "Quantified evidence", "Assumption defense", "Copy Template", never_graded):
        assert label in out["coach_text"]
    # Rehearsal notes survive a re-render and are never part of a request.
    assert out["coach_notes_kept"] == "private rehearsal draft" and out["notes_sent"] is False
    assert out["coach_request_fields"] == ["directness", "formality", "overlay_enabled", "template"]
    assert out["coach_copied"] == out["coach_template"] and "[assumption]" in out["coach_copied"]
    fallback = out["coach_copy_fallback"]
    assert fallback["notes"] == "private rehearsal draft\n" + out["coach_template"]
    assert "the template was added to your rehearsal notes" in fallback["status"]
    assert out["self_check_items"] == 4 and out["self_check_progress"] == "1 of 4 checked"
    assert out["self_check_was_quiet"] is True

    drills = client.get("/api/overlays/intl").json()["communication_drills"]
    assert len(out["overlay_cards"]) == len(drills) == 4
    for card, drill in zip(out["overlay_cards"], drills):
        assert card["sides"] == ["ba-side before", "ba-side after"]
        assert (drill.get("after_example") or drill["calibrated_template"]) in card["text"]
        assert never_graded in card["text"] and "Copy Template" in card["text"]
        if "legal_notice" in drill:
            (notice,) = card["notice"]
            assert drill["legal_notice"] in notice and "Not legal advice" in notice and "DSO/ISSS" in notice
        else:
            assert card["notice"] == []
    assert sum(1 for card in out["overlay_cards"] if card["notice"]) == 1
    qa = drills[0]
    expected = (qa["calibrated_template"] + "\n\n[Non-legal-advice notice — verify with your DSO/ISSS]\n"
                + qa["legal_notice"])
    assert out["overlay_copied"] == out["overlay_manual"] == expected
    assert "DSO/ISSS" in out["overlay_copy_status"]

    # The universal examples sit outside every diagnostic family, so they cue no applied case.
    script = (DATA_ROOT / "web/app.js").read_text(encoding="utf-8")
    examples = script[script.index("const COACH_EXAMPLES"):script.index("const SELF_CHECK")]
    assert all(f"  {template}: {{" in examples for template in services.COACH_TITLES)
    for cue in ("p-value", "peek", "sample ratio", "SRM", "PCA", "leak", "condition number",
                "gradient", "learning rate", "Bayes", "prior", "threshold", "censor", "likelihood",
                "survival", "time series", "rolling", "backtest", "drift"):
        assert cue.lower() not in examples.lower()
