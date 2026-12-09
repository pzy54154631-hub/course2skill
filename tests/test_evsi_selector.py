import pytest

from course2skill.evsi import Action, Probe, ProbeDesign, select_probe
from course2skill.graph_engine import GraphEngine

LOSS = {Action.REVIEW: (0, 1, 1), Action.DRILL: (1, 0, 1), Action.RESOURCE: (1, 1, 0)}


def test_exact_evsi_and_posterior_decisions():
    diagnostic = ProbeDesign(Probe.FAR, (1, 0, 0), 0.1)
    random = ProbeDesign(Probe.NEAR, (0.4, 0.4, 0.4), 0.02)
    result = select_probe((0.5, 0.5, 0), LOSS, [diagnostic, random])
    assert result["decision"] == Probe.FAR
    assert result["decision_type"] == "probe"
    assert result["resources"] == []
    estimate = result["probes"][Probe.FAR]
    assert estimate["gross_evsi"] == 0.5
    assert estimate["net_evsi"] == pytest.approx(0.4)
    assert estimate["outcomes"]["pass"]["terminal_action"] == Action.REVIEW
    assert estimate["outcomes"]["fail"]["terminal_action"] == Action.DRILL
    assert result["probes"][Probe.NEAR]["gross_evsi"] == pytest.approx(0)


def test_external_action_requires_graph_evidence_and_is_never_a_probe():
    probe = ProbeDesign(Probe.NEAR, (0, 0, 0), 1)
    edge = next(iter(GraphEngine().edges.values()))
    result = select_probe((0, 0, 1), LOSS, [probe], edge=edge)
    assert result["decision"] == Action.RESOURCE and result["external_prerequisites"]
    assert result["decision_type"] == "terminal_action"
    assert result["resources"][0]["prerequisite"] in edge.industry_skill.external_prerequisites
    assert result["trace"]["evidence"] == [e.model_dump() for e in edge.evidence]
    assert result["probes"][Probe.NEAR]["gross_evsi"] == 0
    assert result["probes"][Probe.NEAR]["net_evsi"] == -1
    assert select_probe((0, 0, 1), LOSS, [probe])["decision"] != Action.RESOURCE


@pytest.mark.parametrize("prior", [(0.1, 0.1, 0.1), (2, -1, 0), (1, 0), (float("nan"), 0, 0)])
def test_invalid_beliefs(prior):
    with pytest.raises(ValueError):
        select_probe(prior, LOSS, [])


def test_distinct_decision_domains():
    with pytest.raises(ValueError):
        ProbeDesign(Action.REVIEW, (1, 1, 1), 0)
    with pytest.raises(ValueError):
        select_probe((1, 0, 0), {Probe.FAR: (0, 1, 1)}, [])


def test_nonnegative_information_for_imperfect_probes():
    for prior in [(0.8, 0.1, 0.1), (0.4, 0.4, 0.2), (0, 1, 0)]:
        for q in [(0.8, 0.6, 0.55), (0.1, 0.5, 0.91), (0, 1, 0.5)]:
            result = select_probe(prior, LOSS, [ProbeDesign(Probe.FAR, q, 0.05)])
            assert result["probes"][Probe.FAR]["gross_evsi"] >= 0
