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


def test_redaction_version_is_a_nonempty_string():
    key = "curation.redact_version"
    assert MemoryConfig().to_dict()[key] == "1"
    for invalid in (None, 1, "", "  "):
        with pytest.raises(ConfigError, match=key):
            MemoryConfig().with_values({key: invalid})


async def test_score_configuration_and_verdict_changes_match_a_full_pass(store, config):
    from neo4j_agent_memory import engine
    from support.curation_scenarios import W, evidence, scripted

    memory = await scripted(store, config)
    await evidence(memory, "sam", "a")
    await memory.flush()
    assert not await memory.review.pending(W, kind="promotion")
    memory = await scripted(store, config, extra={"curation.review_at": .2})
    for verdict, expected in ((None, .24), ("success", .44), ("failure", .24)):
        if verdict:
            await memory.verdicts.record(W, conversation_id="run-a", value=verdict)
        await memory.flush()
        [row] = await memory.review.pending(W, kind="promotion")
        assert row.score == pytest.approx(expected)
        assert not (await memory.flush()).stage("curation").written
        assert not (await engine.run_stage(memory, "curation", W)).written
        assert await memory.review.pending(W, kind="promotion") == [row]
    memory = await scripted(store, config)
    await memory.flush()
    assert not await memory.review.pending(W, kind="promotion")


@pytest.mark.parametrize("review", [True, False])
async def test_only_cap_blocked_group_retries_after_utc_rollover(store, config, review):
    from datetime import timedelta

    from neo4j_agent_memory import Scope, engine, queries as Q
    from neo4j_agent_memory.write.curation import _quota_id
    from support.curation_scenarios import W, evidence, scripted
    from support.sync_cases import NOW

    now = NOW
    memory = await scripted(store, config, clock=lambda: now, extra={
        "curation.promote_at": .6, "curation.max_review_per_agent_per_day": 1,
        "curation.max_auto_per_agent_per_day": 1,
    })
    await store.write(Q.QUOTA_CHARGE, {"id": _quota_id(now, "a", review=review), "amount": 1, "limit": 1})
    if review:
        await memory.long_term.add_fact(Scope("sam", agent_id="a"), "Museum", "opens", "daily", level="agent")
    else:
        for agent in "ab":
            await evidence(memory, "user-" + agent, agent, verdict="success")
    await memory.flush()
    pending = await memory.review.pending(W, kind="promotion")
    if review:
        assert not pending
    else:
        assert pending[0].inputs["blocked"] == ["daily_cap"]
    assert not (await memory.flush()).stage("curation").written
    assert not (await engine.run_stage(memory, "curation", W)).written
    now += timedelta(days=1)
    result = (await memory.flush()).stage("curation")
    assert result.written == ({"proposals": 1} if review else {"proposals": 1, "promoted": 1})
    assert not (await engine.run_stage(memory, "curation", W)).written
    assert not (await memory.flush()).stage("curation").written


@pytest.mark.parametrize("runs,count", [(1, 1), (1, 1000), (1001, 1)])
async def test_evidence_verdict_projection(store, config, runs, count):
    from neo4j_agent_memory.write.curation import _evidence
    from support.verdict_projection import seeded

    m, ids = await seeded(store, config, runs=runs, count=count)
    items = {key: dict(id=key, agentId="a") for key in ("first", "second")}
    with m.store.projection(ids):
        values = await _evidence(m, items)
    assert values == dict.fromkeys(ids, "success")
    counts = _inputs(list(items.values()), values)
    assert counts["runs"] == runs and counts["verdict_balance"] == 1
    assert [s["verdicts"] for s in counts["support"]] == [{"success": runs}] * 2


async def test_evidence_and_recount_match_history(store, config):
    from neo4j_agent_memory.namespaces.verdicts import choose
    from neo4j_agent_memory.write.curation import _evidence, recount
    from support.verdict_projection import mixed_histories

    m, records = await mixed_histories(store, config)
    expected = {cid: v.value if (v := choose(entries)) else None for cid, entries in records.items()}
    items = {key: dict(id=key, agentId="a") for key in ("first", "second")}
    with m.store.projection(records, returned=[cid for cid in records if records[cid]]):
        values = await _evidence(m, items)
    assert values == expected
    original = _inputs(list(items.values()), expected)
    with m.store.projection(records, returned=[cid for cid in records if records[cid]]):
        _, counts = await recount(m, list(items))
    assert counts == original and score(counts) == score(original)
    # Each fixture message shares the run id. Neither exclusion may reach the verdict lookup.
    run, message = list(records)[-2:]
    surviving = [cid for cid in records if cid not in (run, message)]
    for item in items.values():
        item["sources"] = [s for s in item["sources"] if s["run"] in surviving]
    with m.store.projection(surviving, returned=[cid for cid in surviving if records[cid]]):
        kept, counts = await recount(m, list(items), excluding_runs=[run], excluding_message=message)
    assert kept == list(items)
    assert counts == _inputs(list(items.values()), expected)
