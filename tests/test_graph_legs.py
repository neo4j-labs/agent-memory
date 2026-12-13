"""Community retrieval and graph-expansion ranking in `Memory.context`: the local and global
community legs, the spread and PageRank legs, and how they feed the sections. GDS legs on Neo4j;
the rest on both backends. No model is called."""

from __future__ import annotations

import pytest

from conftest import open_neo4j
from graph_seed import CONFIG, T0, RecordingStore, entity, fact, say
from neo4j_agent_memory import ConfigError, Memory, Principal, Scope, SessionContext
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.spaces import grants_org_read, grants_user, grants_workspace
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.write import communities as C

READ = CONFIG.with_values({"context.assemble": True})
LOCAL = READ.with_values({"context.community_leg": True})
GLOBAL = READ.with_values({"context.communities": True, "context.token_budget": 4000})
SPREAD = READ.with_values({"context.spread_leg": True})
PAGERANK = READ.with_values({"context.pagerank_leg": True})
U = Scope("u1")


async def world(memory: Memory, user: str = "u1") -> dict[str, str]:
    """Three communities of u1: A (Ana, Bruno, Carla), B (Dmitri, Eva), C (Gus, Hal); the user's
    own entity; one message per member, of which only Ana's says "hiking"."""
    ids = {name: await entity(memory, user, name) for name in ("Ana", "Bruno", "Carla", "Dmitri", "Eva", "Gus", "Hal")}
    ids["user"] = await entity(memory, user, "user", "person")
    texts = {"Ana": "Ana went hiking in the hills, a note", "Bruno": "bought new boots", "Carla": "lunch was lovely",
             "Dmitri": "Dmitri plays chess, a note", "Eva": "rain all week", "Gus": "Gus repairs bikes, a note",
             "Hal": "the train was late"}
    for n, (name, text) in enumerate(texts.items()):
        ids[f"m:{name}"] = await say(memory, user, text, [ids[name], ids["user"]], at=T0.replace(minute=n),
                                     message_id=f"{user}-m-{name}")
    ids["m:hub"] = await say(memory, user, "a quiet afternoon", [ids["user"]], at=T0.replace(minute=30),
                             message_id=f"{user}-m-hub")
    found = await C.write_partition(memory, user, [[ids[n] for n in g] for g in (["Ana", "Bruno", "Carla"], ["Dmitri", "Eva"],
                                                                                 ["Gus", "Hal"])])
    for community, title in zip(found, ("Outdoor plans", "Games", "Repairs")):
        await memory.store.write("MATCH (c:Community {id: $id}) SET c.name = $title, c.summary = $title + ' with friends.'",
                                 {"id": community, "title": title})
    ids.update({"c:A": found[0], "c:B": found[1], "c:C": found[2]})
    return ids


def message_ids(context) -> list[str]:
    return [s for line in (context.section("excerpts").lines if context.section("excerpts") else ()) for s in line.sources]


def leg(context, kind: str, name: str):
    return next((r for r in context.legs if r.kind == kind and r.leg == name), None)


# --- Off ----------------------------------------------------------------------------------


async def test_graph_values_off_change_nothing(store):
    recording = RecordingStore(store)
    memory = Memory(recording, config=READ)
    await memory.setup()
    ids = await world(memory)
    recording.reset()
    off = await memory.context("hiking", U)
    reads = [call[1] for call in recording.calls]
    assert not any("Community" in c or "gds." in c for c in reads)
    assert all(r.leg not in ("community", "spread", "pagerank", "route") for r in off.legs)
    assert message_ids(off) == [ids["m:Ana"]]


# --- The local community leg -------------------------------------------------------------------------


async def test_local_leg_brings_in_other_members_messages(store):
    memory = Memory(store, config=LOCAL)
    await memory.setup()
    ids = await world(memory)
    context = await memory.context("hiking", U)
    assert leg(context, "message", "community").status == "ran"
    assert set(message_ids(context)) == {ids["m:Ana"], ids["m:Bruno"], ids["m:Carla"]}
    # The user's own entity is no seed and no member: the hub message stays out.
    assert ids["m:hub"] not in message_ids(context)


async def test_local_leg_statements(store):
    memory = Memory(store, config=LOCAL.with_values({"context.statements": True}))
    await memory.setup()
    ids = await world(memory)
    statement = await fact(memory, "u1", "Bruno prefers wool socks.", [ids["Bruno"]])
    context = await memory.context("hiking", U)
    assert leg(context, "statement", "community").status == "ran"
    assert statement in context.section("statements").sources


async def test_local_leg_skips_with_its_reason(store):
    memory = Memory(store, config=LOCAL)
    await memory.setup()
    ids = await world(memory)
    await store.write("MATCH (e:Entity {id: $id})-[r:IN_COMMUNITY]->() DELETE r", {"id": ids["Ana"]})
    context = await memory.context("hiking", U)
    assert leg(context, "message", "community").reason == "no seed entity is in a community"
    assert message_ids(context) == message_ids(await Memory(store, config=READ).context("hiking", U))
    nothing = await memory.context("zebra", U)
    assert leg(nothing, "message", "community").reason == "no hit mentions an entity"


async def test_local_leg_scope(store):
    memory = Memory(store, config=LOCAL)
    await memory.setup()
    ids = await world(memory)
    other = await world(memory, "u2")
    context = await memory.context("hiking", U)
    assert not set(message_ids(context)) & {v for k, v in other.items() if k.startswith("m:")}
    shared = await memory.context("hiking", Scope(""))
    assert leg(shared, "message", "community").reason == "a shared scope has no communities"
    # A conversation scope keeps only that conversation's messages.
    await say(memory, "u1", "Bruno in another conversation", [ids["Bruno"]], conversation="c-elsewhere")
    narrowed = await memory.context("hiking", Scope("u1", conversation_id="c-u1"))
    assert all(m.startswith("u1-m-") for m in message_ids(narrowed))


async def test_local_leg_reads_through_tombstones(store):
    memory = Memory(store, config=LOCAL)
    await memory.setup()
    ids = await world(memory)
    tomb = await entity(memory, "u1", "B.", mergedInto=ids["Bruno"])
    via = await say(memory, "u1", "socks arrived", [tomb], at=T0.replace(minute=40))
    # A stale IN_COMMUNITY on a tombstone is never followed.
    await store.write("MATCH (t:Entity {id: $t}), (c:Community {id: $c}) MERGE (t)-[:IN_COMMUNITY]->(c)",
                      {"t": tomb, "c": ids["c:B"]})
    context = await memory.context("hiking", U)
    assert via in message_ids(context)
    assert ids["m:Dmitri"] not in message_ids(context)


async def test_second_round_fusion(store):
    config = LOCAL.with_values({"context.fusion": "rrf", "context.max_items": 2})
    memory = Memory(store, config=config.with_values({"context.community_leg_weight": 0.0}))
    await memory.setup()
    ids = await world(memory)
    # Under rrf the leg's weight decides: at 0 the fulltext hit leads; at 5 the leg's two rows do.
    light = set(message_ids(await memory.context("hiking", U)))
    heavy = set(message_ids(await Memory(store, config=config.with_values({"context.community_leg_weight": 5.0})).context("hiking", U)))
    assert light == {ids["m:Ana"], ids["m:Bruno"]} and heavy == {ids["m:Bruno"], ids["m:Carla"]}
    # Under interleave the legs are merged rank by rank in the fixed order: fulltext, then community.
    merged = await Memory(store, config=LOCAL.with_values({"context.max_items": 2})).context("hiking", U)
    assert set(message_ids(merged)) == {ids["m:Ana"], ids["m:Carla"]}


# --- The global Communities section ------------------------------------------------------------------


async def test_router_broad_and_not_broad(store):
    memory = Memory(store, config=GLOBAL)
    await memory.setup()
    ids = await world(memory)
    broad = await memory.context("note", U)  # hits in A, B and C, one each
    route = leg(broad, "community", "route")
    assert route.status == "ran" and route.hits == 3 and route.reason.startswith("broad: 3 communities")
    section = broad.section("communities")
    assert [line.kind for line in section.lines] == ["community"] * 3
    assert section.lines[0].sources[0] in (ids["c:A"], ids["c:B"], ids["c:C"])
    assert [s.name for s in broad.sections][-2:] == ["communities", "excerpts"]
    narrow = await memory.context("hiking", U)
    route = leg(narrow, "community", "route")
    assert route.status == "skipped" and route.reason.startswith("not broad: 1 communities") and narrow.section("communities") is None
    none = await memory.context("zebra", U)
    assert leg(none, "community", "route").reason == "not broad: no hit in the pool is in a community"


async def test_route_always(store):
    memory = Memory(store, config=GLOBAL.with_values({"context.communities_route": "always", "context.communities_max": 2}))
    await memory.setup()
    await world(memory)
    assert len((await memory.context("hiking", U)).section("communities").lines) == 1
    untouched = await memory.context("zebra", U)  # no community touched: the largest summarised ones
    shown = [line.text.split(":")[0] for line in untouched.section("communities").lines]
    assert len(shown) == 2 and shown[0] == "[topic] Outdoor plans"


async def test_community_lines(store):
    memory = Memory(store, config=GLOBAL)
    await memory.setup()
    ids = await world(memory)
    await store.write("MATCH (e:Entity {id: $id}) SET e.mentionCount = 9", {"id": ids["Carla"]})
    line = next(l for l in (await memory.context("note", U)).section("communities").lines if l.sources[0] == ids["c:A"])
    assert line.text == "[topic] Outdoor plans: Outdoor plans with friends. Includes Carla, Ana, Bruno."
    assert line.sources == (ids["c:A"], ids["Carla"], ids["Ana"], ids["Bruno"]) and line.whole
    tight = await Memory(store, config=GLOBAL.with_values({"context.communities_share": 0.001})).context("note", U)
    assert tight.section("communities") is None


async def test_no_summaries_no_section(store):
    memory = Memory(store, config=GLOBAL)
    await memory.setup()
    await world(memory)
    await store.write("MATCH (c:Community) REMOVE c.summary, c.name", {})
    on = await memory.context("note", U)
    off = await Memory(store, config=READ.with_values({"context.token_budget": 4000})).context("note", U)
    assert on.section("communities") is None and on.text == off.text


async def test_same_context_on_both_backends(tmp_path):
    texts = []
    for open_store in (open_neo4j, lambda: RelateStore.open(tmp_path / "s.rl")):
        store = await open_store()
        try:
            memory = Memory(store, config=GLOBAL.with_values({"context.community_leg": True, "context.spread_leg": True}))
            await memory.setup()
            ids = await world(memory)
            context = await memory.context("note", U)
            reverse = {v: k for k, v in ids.items()}
            texts.append((context.text, [[reverse.get(s, s) for s in l.sources] for sec in context.sections for l in sec.lines]))
        finally:
            await store.close()
    assert texts[0] == texts[1]


async def test_no_gds_call_at_query_time(neo4j_store):
    recording = RecordingStore(neo4j_store)
    memory = Memory(recording, config=GLOBAL.with_values({"context.community_leg": True, "context.spread_leg": True}))
    await memory.setup()
    await world(memory)
    recording.reset()
    await memory.context("note", U)
    assert recording.gds == []


# --- Typed-edge spreading, both backends ---------------------------------------------------------------


async def test_gate(store):
    memory = Memory(store, config=SPREAD.with_values({"context.pagerank_leg": False}))
    await memory.setup()
    await world(memory)
    one = await memory.context("hiking", U)  # one hit's entity (Ana)
    assert leg(one, "message", "spread").reason == "the query names or reaches 1 entity; the expansion needs 2"
    two = await memory.context("Ana Dmitri", U)  # two anchors
    assert leg(two, "message", "spread").status == "ran"
    anchors_only = await Memory(store, config=SPREAD.with_values({"context.expansion_from_hits": 0})).context("hiking Ana", U)
    assert leg(anchors_only, "message", "spread").status == "skipped"


async def test_spread_scores(store):
    memory = Memory(store, config=SPREAD.with_values({"context.expansion_min_entities": 1}))
    await memory.setup()
    ids = await world(memory)
    await memory.long_term.add_relationship(U, ids["Ana"], ids["Eva"], "KNOWS")
    await memory.long_term.add_relationship(U, ids["Ana"], ids["user"], "KNOWS")  # the user is never a neighbour
    both = await say(memory, "u1", "Ana and Eva", [ids["Ana"], ids["Eva"]], at=T0.replace(minute=50))
    context = await memory.context("hiking", U)
    report = leg(context, "message", "spread")
    assert report.status == "ran"
    from neo4j_agent_memory import graph_legs

    read = graph_legs.GraphRead(memory, U, memory.config.context, [], [])
    read.anchors = [ids["Ana"]]
    rows, _ = await read._spread_leg("message")
    scores = {row["id"]: row["score"] for row in rows}
    # Ana's activation 1 over her 2 messages; Eva's 0.5 (decay / one neighbour) over her 2.
    assert scores == {both: pytest.approx(0.5 + 0.25), ids["m:Ana"]: pytest.approx(0.5), ids["m:Eva"]: pytest.approx(0.25)}
    assert ids["m:hub"] not in scores
    # A hub above spread_max_links spreads nothing.
    capped = graph_legs.GraphRead(Memory(store, config=SPREAD.with_values({"context.spread_max_links": 1})), U,
                                  SPREAD.with_values({"context.spread_max_links": 1}).context, [ids["Ana"]], [])
    assert (await capped._spread_leg("message"))[0] == []


async def test_spread_reads_through_tombstones_and_scope(store):
    memory = Memory(store, config=SPREAD.with_values({"context.expansion_min_entities": 1}))
    await memory.setup()
    ids = await world(memory)
    other = await world(memory, "u2")
    tomb = await entity(memory, "u1", "A.", mergedInto=ids["Ana"])
    via = await say(memory, "u1", "boots for A.", [tomb], at=T0.replace(minute=45))
    from neo4j_agent_memory import graph_legs

    read = graph_legs.GraphRead(memory, U, memory.config.context, [ids["Ana"]], [])
    rows, _ = await read._spread_leg("message")
    assert via in {row["id"] for row in rows}
    assert not {row["id"] for row in rows} & {v for k, v in other.items() if k.startswith("m:")}


async def test_statement_legs(store):
    memory = Memory(store, config=SPREAD.with_values({"context.expansion_min_entities": 1, "context.statements": True}))
    await memory.setup()
    ids = await world(memory)
    statement = await fact(memory, "u1", "Ana owns a tent.", [ids["Ana"]])
    context = await memory.context("hiking", U)
    assert leg(context, "statement", "spread").status == "ran"
    assert statement in context.section("statements").sources


# --- Seeded PageRank, Neo4j with GDS -------------------------------------------------------------------


async def test_pagerank_needs_gds(tmp_path):
    from test_analytics import NoGdsStore

    store = await RelateStore.open(tmp_path / "s.rl")
    recording = RecordingStore(store)
    memory = Memory(recording, config=PAGERANK)
    try:
        await memory.setup()
        recording.reset()
        for _ in range(2):
            with pytest.raises(ConfigError, match="context.pagerank_leg needs Graph Data Science.*context.spread_leg"):
                await memory.context("hiking", U)
        # The pending-forget guard precedes user reads; GDS is detected once per Memory before graph work.
        assert [call[1] for call in recording.calls] == [Q.FORGET_JOB, Q.Gds.VERSION, Q.FORGET_JOB]
    finally:
        await memory.close()
    with pytest.raises(ConfigError, match="context.pagerank_leg"):
        await Memory(NoGdsStore(), config=PAGERANK.with_values({"forget.batch_nodes": None})).context("hiking", U)


async def test_pagerank_ranks_near_the_seeds_and_drops_its_projection(neo4j_store):
    memory = Memory(neo4j_store, config=PAGERANK)
    await memory.setup()
    ids = await world(memory)
    both = await say(memory, "u1", "Ana and Dmitri", [ids["Ana"], ids["Dmitri"]], at=T0.replace(minute=50))
    context = await memory.context("Ana Dmitri", U)
    report = leg(context, "message", "pagerank")
    assert report.status == "ran" and report.hits > 0
    from neo4j_agent_memory import graph_legs

    read = graph_legs.GraphRead(memory, U, memory.config.context, [ids["Ana"], ids["Dmitri"]], [])
    rows, _ = await read._pagerank_leg("message")
    order = [row["id"] for row in rows]
    assert order[0] == both and ids["m:hub"] not in order  # reached only through the user's entity
    assert not [g for g in await neo4j_store.read(Q.GdsGraph.GRAPH_LIST, {}) if g["graphName"].startswith("nam-")]


async def test_pagerank_projection_is_the_users_graph_without_the_hub(neo4j_store):
    seen = []

    class Watching(RecordingStore):
        async def read(self, cypher, params):
            rows = await super().read(cypher, params)
            if cypher == Q.GdsGraph.PROJECT_USER_GRAPH:
                seen.extend(await self.inner.read(Q.GdsGraph.GRAPH_LIST, {}))
            return rows

        async def _read_bounded(self, cypher, params, timeout):  # the leg's GDS calls are bounded (10-salience-and-paths.md A2)
            rows = await super()._read_bounded(cypher, params, timeout)
            if cypher == Q.GdsGraph.PROJECT_USER_GRAPH:
                seen.extend(await self.inner.read(Q.GdsGraph.GRAPH_LIST, {}))
            return rows

    memory = Memory(Watching(neo4j_store), config=PAGERANK)
    await memory.setup()
    await world(memory)
    await world(memory, "u2")
    await memory.context("Ana Dmitri", U)
    users = await neo4j_store.read("MATCH (n:Statement|Entity|Message {userId: 'u1'}) WHERE NOT (n:Entity AND n.name = 'user') "
                                   "RETURN count(n) AS n", {})
    assert [g["nodeCount"] for g in seen if g["graphName"].startswith("nam-")] == [users[0]["n"]]
    # Communities never enter it: IN_COMMUNITY is not between projected labels.
    assert not [g for g in await neo4j_store.read(Q.GdsGraph.GRAPH_LIST, {}) if g["graphName"].startswith("nam-")]


async def test_pagerank_drops_its_projection_when_ranking_raises(neo4j_store):
    def fail(kind, payload):
        return kind == "read" and payload[0] == Q.GdsGraph.PAGERANK_STREAM

    memory = Memory(RecordingStore(neo4j_store, fail=fail), config=PAGERANK)
    await memory.setup()
    await world(memory)
    with pytest.raises(RuntimeError, match="injected"):
        await memory.context("Ana Dmitri", U)
    assert not [g for g in await neo4j_store.read(Q.GdsGraph.GRAPH_LIST, {}) if g["graphName"].startswith("nam-")]


async def test_pagerank_workspace_session_and_user_conversation(neo4j_store):
    memory = Memory(neo4j_store, config=PAGERANK.with_values({"agents.enabled": True}))
    await memory.setup()
    anchors = [await entity(memory, "u1", name) for name in ("Ana", "Dmitri")]
    # Only the graph links match this query. Fulltext cannot supply a missing PageRank hit.
    query = "Ana Dmitri"
    here = await say(memory, "u1", "bought boots", anchors, conversation="here")
    away = await say(memory, "u1", "packed lunch", anchors, conversation="away")
    other = await say(memory, "u2", "booked train", anchors, conversation="other")

    async def session_context(session_id, user, grants):
        session = memory.session(SessionContext(session_id, user, "", memory.origin, Principal("op", "human"), grants))
        return await session.context(query)

    # A workspace review session has its own ID, unrelated to the runs it can read.
    workspace = await memory.context(query, Scope.workspace())
    review = await session_context("review", "", grants_workspace())
    narrow = await session_context("here", "u1", grants_user("u1"))
    shared = await session_context("review", "", grants_org_read())
    for context, expected in [(workspace, {here, away, other}), (review, {here, away, other}),
                              (narrow, {here}), (shared, set())]:
        report = leg(context, "message", "pagerank")
        assert report.status == "ran" and report.hits == len(expected)
        assert set(message_ids(context)) == expected


async def test_pagerank_scope(neo4j_store):
    memory = Memory(neo4j_store, config=PAGERANK)
    await memory.setup()
    ids = await world(memory)
    other = await world(memory, "u2")
    elsewhere = await say(memory, "u1", "Ana elsewhere", [ids["Ana"]], conversation="c-elsewhere")
    context = await memory.context("Ana Dmitri", Scope("u1", conversation_id="c-u1"))
    found = set(message_ids(context))
    assert elsewhere not in found and not found & {v for k, v in other.items() if k.startswith("m:")}
    shared = await memory.context("Ana Dmitri", Scope(""))
    assert leg(shared, "message", "pagerank").reason == "a shared scope has no per-user graph"
