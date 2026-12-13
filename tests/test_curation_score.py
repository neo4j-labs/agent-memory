"""Hand-counted corroboration and equivalence, independent of either store."""

import pytest

from neo4j_agent_memory.write.curation import _inputs, equivalence, score


def fact(**fields):
    return {**dict(kind="fact", subject="Acme", predicate="delivers to", object="Lisbon",
                   entities={"e1": {"acme"}, "e2": {"lisbon", "lisboa"}}), **fields}


def test_equivalence_is_entity_based_and_respects_polarity():
    claim = equivalence(fact())
    assert claim is not None
    assert claim == equivalence(fact(subject="ACME Corporation", predicate="DELIVERS_TO", object=" Lisboa ",
                                     entities={"e2": {"lisboa"}, "e1": {"acme corporation"}}))
    assert claim != equivalence(fact(entities={"e1": {"acme"}}))
    assert claim != equivalence(fact(predicate="ships from"))
    assert claim != equivalence(fact(object="Porto"))
    assert claim != equivalence(fact(denial=True))
    assert equivalence(fact(object=" RED ")) == equivalence(fact(object="red"))
    assert equivalence(fact(object="")) is None
    assert equivalence(fact(kind="decision")) is None


@pytest.mark.parametrize("balance, expected", [(-1, .48), (0, .48), (.5, .58), (1, .68)])
def test_score(balance, expected):
    assert score(dict(agents=2, users=2, runs=2, verdict_balance=balance)) == pytest.approx(expected)
    assert score(dict(agents=9, users=12, runs=30, verdict_balance=1)) == pytest.approx(1)


def test_count_users_runs_and_agents_independently():
    a = dict(agent="a", run="first", user="sam", role="user")
    b = dict(agent="b", run="second", user="sam", role="assistant")
    c = dict(agent="a", run="third", user="lee", role="tool")
    votes = {"first": "failure", "third": "success"}
    items = [dict(id="one", agentId="a", sources=[a, a]), dict(id="two", agentId="b", sources=[b])]
    counts = _inputs(items, votes)
    assert counts["agents"] == 2 and counts["users"] == 1 and counts["runs"] == 2
    assert counts["trusted"] == 1 and counts["verdict_balance"] == -.5
    assert counts["support"][0]["verdicts"] == {"failure": 1}
    assert counts["support"][1]["verdicts"] == {"none": 1}
    counts = _inputs([*items, dict(id="three", agentId="a", sources=[a, c])], votes)
    assert counts["agents"] == 2 and counts["users"] == 2 and counts["runs"] == 3
    assert counts["trusted"] == 0 and counts["verdict_balance"] == 0
    assert _inputs([dict(id="forged", agentId="b", sources=[a])], votes)["trusted"] == 0
