"""Deterministic scale fixture. Use the library's portable snapshot writers for bulk data."""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import timedelta
from itertools import islice

from neo4j_agent_memory import Scope, forgetting, keys, queries as Q
from neo4j_agent_memory.schema import v2

A = Scope.agent("A")
W = Scope.workspace()
AGENTS = "ABCDEFGHIJ"
WIDTH = 1536
USERS = ("u1", "u2", "u3")


async def _write(store, statement, rows):
    # Bound both Python residency and the size of a transaction with two vectors per node.
    stream = iter(rows)
    while page := list(islice(stream, 256)):
        await store.write(statement, {"rows": page})


async def _nodes(store, label, rows, *extra):
    key = Q.snapshot_key(label)
    await _write(store, Q.snapshot_nodes_write(label, extra),
                 (dict(key=row[key], props=row) for row in rows))


async def _links(store, source, kind, target, edges):
    await _write(store, Q.snapshot_relationships_write(source, target),
                 (dict(source=a, type=kind, target=b, props=props) for a, b, props in edges))


def _identity(key, now):
    return dict(id=key, identifier=keys.derived_id("memory", key), rev=keys.derived_id("rev", key),
                revAt=now, parentRevs=[])


async def _runs(memory, runs, now):
    store = memory.store
    revisions = {}
    for agent in AGENTS:
        await memory.agents.create(W, agent, name=f"Agent {agent}", criteria=["Verified"],
                                   expected_tools=["lookup"])
        revisions[agent] = (await memory.agents.criteria(W, agent)).id

    def timing(i):
        started = now.replace(hour=0, minute=0, second=0) - timedelta(days=i % 365)
        return dict(startedAt=started, completedAt=started + timedelta(seconds=30),
                    task=f"Verify shipment {i}", success=i % 5 != 0)

    def owner(i):
        user, agent = runs[i]
        return dict(space="user:" + user, agentId=agent, conversationId=f"run{i}")

    def messages():
        for i, (user, _) in enumerate(runs):
            for j in range(10):
                text = f"Check parcel {i} update {j}"
                at = timing(i)["startedAt"] + timedelta(seconds=j)
                yield dict(id=f"m{i}-{j}", **owner(i), userId=user, index=j,
                           role="user" if j % 2 == 0 else "assistant", content=text,
                           createdAt=at, ingestedAt=at, embedding=memory.embedder.embed_query(text))

    def tool_calls():
        for i in range(len(runs)):
            for j in range(2):
                failed = j == 0 and i % 5 == 0
                empty = j == 0 and i % 10 == 1
                yield dict(id=f"call{i}-{j}", **owner(i), stepId=f"step{i}-{j}", toolName="lookup",
                           input="{}", output="{}" if empty else '{"found":true}', durationMs=10,
                           status="failure" if failed else "success", createdAt=timing(i)["startedAt"])

    def verdicts():
        for i in range(0, len(runs), 2):
            agent = runs[i][1]
            props = dict(id=f"v{i}", createdAt=timing(i)["completedAt"], value="failure", score=0.0)
            if agent:
                props.update(source="judge", criteriaRevisionId=revisions[agent],
                             criteria=json.dumps([dict(criterion="Verified", met=False, note="Missing proof")]))
            else:
                props.update(source="human")
            yield props

    ids = range(len(runs))
    await _nodes(store, "Conversation", (
        dict(id=f"run{i}", sessionId=f"run{i}", userId=user, space="user:" + user, agentId=agent,
             **timing(i), createdAt=timing(i)["startedAt"], updatedAt=timing(i)["completedAt"], durationMs=30000)
        for i, (user, agent) in enumerate(runs)))
    await _nodes(store, "Message", messages())
    await _nodes(store, "ReasoningTrace", (
        dict(id=f"trace{i}", **owner(i), userId=runs[i][0], **timing(i),
             taskEmbedding=memory.embedder.embed_query(timing(i)["task"])) for i in ids))
    await _nodes(store, "AgentStep", (
        dict(id=f"step{i}-{j}", **owner(i), traceId=f"trace{i}", stepNumber=j + 1, actionTaken="lookup",
             createdAt=timing(i)["startedAt"], embedding=memory.embedder.embed_query(f"lookup {i} {j}"))
        for i in ids for j in range(3)))
    await _nodes(store, "Tool", [dict(toolName="lookup", name="lookup", createdAt=now, lastUsedAt=now)])
    await _nodes(store, "ToolCall", tool_calls())
    await _nodes(store, "Verdict", verdicts())
    await _links(store, "Conversation", "HAS_MESSAGE", "Message",
                 ((f"run{i}", f"m{i}-{j}", {}) for i in ids for j in range(10)))
    await _links(store, "Conversation", "HAS_TRACE", "ReasoningTrace",
                 ((f"run{i}", f"trace{i}", {}) for i in ids))
    await _links(store, "ReasoningTrace", "HAS_STEP", "AgentStep",
                 ((f"trace{i}", f"step{i}-{j}", {"order": j + 1}) for i in ids for j in range(3)))
    await _links(store, "Conversation", "HAS_STEP", "AgentStep",
                 ((f"run{i}", f"step{i}-{j}", {}) for i in ids for j in range(3)))
    await _links(store, "AgentStep", "USED_TOOL", "ToolCall",
                 ((f"step{i}-{j}", f"call{i}-{j}", {}) for i in ids for j in range(2)))
    await _links(store, "ToolCall", "INSTANCE_OF", "Tool",
                 ((f"call{i}-{j}", "lookup", {}) for i in ids for j in range(2)))
    await _links(store, "Conversation", "HAS_VERDICT", "Verdict",
                 ((f"run{i}", f"v{i}", {}) for i in range(0, len(runs), 2)))
    await memory.run_sets.create(A, name="Recent", conversation_ids=[f"run{i}" for i in range(20)])


async def _memories(memory, n, runs, now):
    store = memory.store
    embed = memory.embedder.embed_query
    # Dense workspace vectors exercise the large-file path even with a bag-of-words embedder.
    vectors = [embed(" ".join(f"token{i}-{j}" for j in range(WIDTH))) for i in range(64)]

    def facts():
        for i in range(120 * n):
            if i < 60 * n:
                user = runs[i % len(runs)][0]
                fields = dict(space="user:" + user, userId=user)
                if i < 3:
                    fields.update(conversationId=f"run{i}", messageIndex=0)
            elif i < 100 * n:
                agent = AGENTS[(i - 60 * n) // (4 * n)]
                fields = dict(space="agent:" + agent, agentId=agent)
                if i < 60 * n + 3:
                    fields.update(conversationId=f"run{i - 60 * n}", boundUserId="u0", messageIndex=0)
            elif i < 110 * n:
                team = f"team{i % 3}"
                fields = dict(space="team:" + team, teamId=team, forUserId="u1")
            else:
                fields = dict(space="org:", curated=True, promotedFrom="A", promotedAt=now)
            yield dict(**_identity(f"fact{i}", now), **fields, kind="fact", subject=f"Parcel {i}",
                       predicate="has", object=f"Code {i}", text=f"Parcel {i} has code {i}", saidAt=now,
                       embedding=vectors[i % len(vectors)])

    def entities():
        for i in range(50 * n):
            user = "" if i < 30 * n else runs[i][0]
            name = f"Depot {i}"
            key = keys.entity_key(Scope(user), "place", name, level="personal" if user else "workspace")
            yield dict(**_identity(f"e{i}", now), space="user:" + user if user else "org:", userId=user or None,
                       key=key, name=name, type="place", normName=keys.normalise_name(name), createdAt=now,
                       updatedAt=now, embedding=vectors[i % len(vectors)], nameEmbedding=vectors[-1 - i % len(vectors)])

    def pairs():
        for i in range(20 * n):
            a, b = f"e{i}", f"e{i + 1}"
            yield a, b, dict(itemId=keys.review_item_id(a, b), createdAt=now, confidence=.9,
                             status="pending" if i < 5 * n else "rejected")

    await _nodes(store, "Statement", facts(), "Fact")
    await _links(store, "Statement", "EXTRACTED_FROM", "Message",
                 ((f"fact{start + i}", f"m{i}-0", {}) for start in (0, 60 * n) for i in range(3)))
    await _nodes(store, "Entity", entities())
    await _links(store, "Entity", "SAME_AS", "Entity", pairs())
    await _nodes(store, "Skill", [dict(**_identity("lookup", now), space="agent:A", agentId="A",
                                       status="draft", name="Lookup", latestVersionId="version",
                                       createdAt=now, embedding=embed("Lookup"))])
    await _nodes(store, "SkillVersion", [dict(id="version", space="agent:A", agentId="A", skillId="lookup",
                                               version=1, distilledAt=now)])
    await _links(store, "Skill", "HAS_VERSION", "SkillVersion", [("lookup", "version", {})])
    for label in ("Observation", "Reflection"):
        await _nodes(store, label, [dict(**_identity(label, now), space="agent:A", agentId="A",
                                         createdAt=now, content="Parcel checked", embedding=embed(label))])


async def seed(memory, n, now):
    """One unit for smoke, one hundred for full. Preserve the three-user slice in both."""
    erased = [f"erased{i}" for i in range(1 if n == 1 else 5)]
    for user in erased:
        await memory.long_term.add_fact(Scope(user), "Test", "has", user, level="personal")
        await memory.forget(Scope(user))
    assert set(await forgetting.erasures(memory, erased)) == set(erased)

    # u0 is the unique heaviest user, even after forgetting one conversation.
    active = 5 if n == 1 else 195
    heavy = 13 if n == 1 else 100
    others = [AGENTS[1 + i % 9] for i in range(25 * n)]
    random.Random(512).shuffle(others)
    agents = ["A"] * (20 * n) + others + [""] * (5 * n)
    runs = [("u0" if i < heavy else f"u{1 + (i - heavy) % (active - 1)}", agent)
            for i, agent in enumerate(agents)]
    await _runs(memory, runs, now)
    await _memories(memory, n, runs, now)

    # Let the real stage establish current proposal and cursor records. Half the proposals
    # already have a human rejection when the measured queue and full pass run.
    first = await memory.flush()
    assert first.complete and first.stage("curation").written["proposals"] == 10 * n
    await memory.store.write(
        "MATCH (p:Proposal) WITH p ORDER BY p.itemId LIMIT $limit "
        "SET p.status='rejected', p.decidedAt=$at, p.decidedBy='reviewer'", {"limit": 5 * n, "at": now})
    counts = await memory.counts(W)
    expected = dict(Conversation=50 * n, Message=500 * n, ReasoningTrace=50 * n, AgentStep=150 * n, ToolCall=100 * n,
                    Verdict=25 * n, Statement=120 * n, Fact=120 * n, Entity=50 * n, Proposal=10 * n, Agent=10,
                    CriteriaRevision=10, Tombstone=len(erased), Skill=1, RunSet=1, Observation=1, Reflection=1)
    assert {k: counts.by_label.get(k) for k in expected} == expected, counts
    for index in v2.SPACE_VECTORS.values():
        [row] = await memory.store.read(
            f"MATCH (n:{index.label}) WHERE size(n.{index.properties[0]})=$width RETURN count(n) AS n",
            {"width": WIDTH})
        assert row["n"] == expected[index.label], (index.name, row)

    async def groups(label, value):
        rows = await memory.store.read(f"MATCH (n:{label}) RETURN {value} AS k, count(n) AS total", {})
        return {row["k"]: row["total"] for row in rows}

    by_user = await groups("Conversation", "n.userId")
    assert by_user == Counter(user for user, _ in runs)
    assert max(by_user, key=by_user.get) == "u0"
    assert await groups("Conversation", "n.agentId") == Counter(agents)
    assert await groups("Statement", "split(n.space, ':')[0]") == dict(user=60 * n, agent=40 * n, team=10 * n, org=10 * n)
    assert await groups("Statement", "coalesce(n.curated,false)") == {True: 10 * n, False: 110 * n}
    assert set(await groups("Statement", "n.teamId")) == {None, "team0", "team1", "team2"}
    assert await groups("Entity", "split(n.space, ':')[0]") == dict(user=20 * n, org=30 * n)
    assert await groups("ToolCall", "n.status") == dict(failure=10 * n, success=90 * n)
    assert (await groups("ToolCall", "n.output"))["{}"] == 5 * n
    assert await groups("Proposal", "n.status") == dict(proposed=5 * n, rejected=5 * n)
    assert await memory.review.counts(W) == dict(pending=5 * n, rejected=15 * n, confirmed=0, auto_merged=0)
    stats = await memory.runs.stats(A)
    assert stats.runs == stats.completed == 20 * n and stats.judged == 10 * n
    assert stats.average_steps == 3 and stats.average_tool_calls == 2

    return dict(users=active + len(erased), erased_users=len(erased), agents=10, teams=3,
                runs=len(runs), agent_a_runs=stats.runs, unassigned_runs=agents.count(""), heaviest_runs=heavy,
                messages=500 * n, traces=50 * n, steps=150 * n, tool_calls=100 * n, failed_calls=10 * n,
                empty_answers=5 * n, verdicts=25 * n, statements=120 * n, personal_statements=60 * n,
                agent_statements=40 * n, team_statements=10 * n, curated_statements=10 * n, entities=50 * n,
                workspace_entities=30 * n, personal_entities=20 * n, pairs=20 * n, pending_pairs=5 * n,
                open_proposals=5 * n, rejected_proposals=5 * n, vector_width=WIDTH)
