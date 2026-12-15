"""Hand-counted corroboration and equivalence, independent of either store."""

import pytest

from neo4j_agent_memory import ConfigError, MemoryConfig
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


def test_explicit_support_counts_agents_but_no_run_evidence():
    items = [fact(id=agent, agentId=agent, bound=user, conversationId=agent)
             for agent, user in (("support", "alice"), ("research", "bob"))]
    counts = _inputs(items, {"support": "success", "research": "success"})
    assert counts["agents"] == 2 and score(counts) == pytest.approx(.35 * 2 / 3)
    assert counts["runs"] == counts["users"] == counts["trusted"] == counts["verdict_balance"] == 0
    assert all(not s["verdicts"] and not s["runs"] for s in counts["support"])


@pytest.mark.parametrize("name", ["max_auto_per_agent_per_day", "max_review_per_agent_per_day"])
def test_curation_caps_are_nonnegative_integers(name):
    key = f"curation.{name}"
    config = MemoryConfig()
    assert config.to_dict()[key] == 50
    assert config.with_values({key: 0}).to_dict()[key] == 0
    for value in (-1, 1.0, True, None):
        with pytest.raises(ConfigError, match=key):
            config.with_values({key: value})
