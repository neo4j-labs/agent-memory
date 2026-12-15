"""Undo of workspace relationship support copied by direct and confirmed merges."""

import pytest

from neo4j_agent_memory import Memory, Scope
from support.entity_merges import merge_pair, references


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("kind", ["KNOWS", "works with"])
async def test_unmerge_retires_only_copied_relationship_support(store, config, method, kind):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer", agent_id="a")
    add = memory.long_term.add_entity
    source = await add(owner, "Duplicate", "person")
    target = await add(owner, "Target", "person")
    other = await add(owner, "Other", "person")
    link = memory.long_term.add_relationship
    original = await link(writer, source.id, other.id, kind, properties={"note": "original"})
    incoming = await link(writer, other.id, source.id, kind, properties={"note": "copied"})
    # A write by the same agent and user on the destination is independent.
    destination = await link(writer, other.id, target.id, kind, properties={"note": "earlier"})
    support = ("MATCH (:Entity)<-[o:SUPPORTED_BY]-(c:EntityContribution)-[p:TARGETS]->(:Entity) "
               "RETURN c.entityId AS id, c.rev AS rev, o.note AS position, p.note AS note ORDER BY id")
    edges = ("MATCH (:Entity)-[r]->(:Entity) WHERE r.id IS NOT NULL RETURN r.id AS id, r.note AS note")
    before = await store.read(support, {})
    assert len(before) == 3
    await merge_pair(memory, source, target, method)
    merged = await store.read(support, {})
    copies = [r for r in merged if r not in before]
    assert len(merged) == 5 and {r["note"] for r in copies} == {"original", "copied"}
    assert all(r["position"] > 0 for r in merged)
    assert {r["id"]: r["note"] for r in await store.read(edges, {})}[destination.id] == "copied"
    later = Scope("later", agent_id="a")
    await link(later, other.id, target.id, kind, properties={"note": "latest"})
    await memory.review.unmerge(Scope.workspace(), source.id, by="reviewer")
    expected = {original.id: "original", incoming.id: "copied", destination.id: "latest"}
    assert {r["id"]: r["note"] for r in await store.read(edges, {})} == expected
    after = await store.read(support, {})
    assert [r for r in after if r["note"] != "latest"] == before
    assert {(r["id"], r["rev"], r["actor"]) for r in await references(store)} == {
        (r["id"], r["rev"], "reviewer") for r in copies}
    await memory.forget(Scope("later"))
    assert await store.read(support, {}) == before
    expected[destination.id] = "earlier"
    assert {r["id"]: r["note"] for r in await store.read(edges, {})} == expected
    await memory.forget(Scope("writer"))
    assert not await store.read(support, {})
    assert not await store.read("MATCH (c:EntityContribution {source:'relationship'}) RETURN c.id", {})
    assert not await store.read(edges, {})
    assert {(r["id"], r["rev"]) for r in await references(store)} == {
        (r["id"], r["rev"]) for r in [*copies, *after]}


async def test_unmerge_preserves_independent_relationship_messages(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner = Scope("owner")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    await memory.remember(Scope("v", "run"), [{"id": key, "role": "user", "content": key}
                                             for key in ("original", "later")])
    edge = await memory.long_term.add_relationship(Scope("u"), source.id, other.id, "KNOWS",
                                                    properties={"note": "private"})
    await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=['original']", {"id": edge.id})
    await merge_pair(memory, source, target, "confirm")
    await store.write("MATCH (:Entity {id:$id})-[r:KNOWS]->() SET r.sourceMessages=r.sourceMessages + 'later'",
                      {"id": target.id})
    await memory.review.unmerge(Scope.workspace(), source.id)
    query = ("MATCH (:Entity {id:$id})-[r:KNOWS]->() "
             "RETURN r.sourceMessages AS sources, r.note AS note, r.method AS method")
    assert await store.read(query, {"id": target.id}) == [dict(sources=["later"], note=None, method="llm")]
    assert await store.read(query, {"id": source.id}) == [dict(sources=["original"], note="private", method="explicit")]
    await memory.forget(Scope("u"))
    await memory.forget(owner)
    assert await store.read(query, {"id": target.id}) == [dict(sources=["later"], note=None, method="llm")]


async def test_unmerge_relationship_after_writer_erasure_removes_last_copied_message(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    edge = await memory.long_term.add_relationship(writer, source.id, other.id, "KNOWS", properties={"note": "private"})
    await memory.remember(Scope("v", "run"), [{"id": "m", "role": "user", "content": "evidence"}])
    await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=['m']", {"id": edge.id})
    await merge_pair(memory, source, target, "confirm")
    support = await store.read("MATCH (c:EntityContribution {forUserId:'writer'}) "
                               "RETURN c.entityId AS id, c.rev AS rev", {})
    assert len(support) == 2
    await memory.forget(writer)
    assert {(r["id"], r["rev"]) for r in await references(store)} == {(r["id"], r["rev"]) for r in support}
    assert not await store.read("MATCH (c:EntityContribution {source:'relationship'}) RETURN c.id", {})
    edges = ("MATCH (s:Entity)-[r:KNOWS]->() RETURN s.name AS name, r.sourceMessages AS sources, "
             "r.method AS method, r.note AS note ORDER BY name")
    original = dict(name="Source", sources=["m"], method="llm", note=None)
    assert await store.read(edges, {}) == [original, dict(original, name="Target")]
    await memory.review.unmerge(Scope.workspace(), source.id)
    assert await store.read(edges, {}) == [original]
    assert not await memory.long_term.get_related_entities(owner, target.id)
    assert [e.id for e in await memory.long_term.get_related_entities(owner, source.id)] == [other.id]


async def test_unmerge_retires_target_after_creator_erasure(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    edge = await memory.long_term.add_relationship(writer, source.id, other.id, "KNOWS", properties={"note": "keep"})
    await memory.long_term.merge_duplicate_entities(owner, source.id, target.id)
    await memory.forget(owner)
    await memory.review.unmerge(Scope.workspace(), source.id)
    assert await memory.long_term.get_entity_by_name(writer, "Target") is None
    assert (await memory.long_term.get_entity(writer, source.id)).merged_into is None
    assert await store.read("MATCH ()-[r:KNOWS]->() RETURN r.id AS id, r.note AS note", {}) == [
        {"id": edge.id, "note": "keep"}]
    assert {r["id"] for r in await references(store) if r["rev"] is None} == {target.identifier}
    await memory.forget(writer)
    assert not await store.read("MATCH (e:Entity) RETURN e.id", {})


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("middle_support", [False, True])
async def test_unmerge_relationship_keeps_repointed_member(store, config, method, middle_support):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    member, middle, target, other = [await memory.long_term.add_entity(owner, name, "person")
                                    for name in ("Member", "Middle", "Target", "Other")]
    link = memory.long_term.add_relationship
    if middle_support:
        await link(writer, other.id, member.id, "KNOWS", properties={"note": "member"})
        await link(writer, other.id, middle.id, "KNOWS", properties={"note": "middle"})
    else:
        await link(writer, member.id, other.id, "KNOWS", properties={"note": "member"})
    await merge_pair(memory, member, middle, method)
    support = ("MATCH (s:Entity)<-[:SUPPORTED_BY]-(c:EntityContribution)-[p:TARGETS]->(t:Entity) "
               "RETURN CASE WHEN s.name='Other' THEN t.name ELSE s.name END AS name, "
               "p.note AS note, c.entityId AS id, c.rev AS rev")
    copies = [r for r in await store.read(support, {}) if r["name"] == "Middle" and r["note"] == "member"]
    assert len(copies) == 1
    await merge_pair(memory, middle, target, method)
    copies.extend(r for r in await store.read(support, {}) if r["name"] == "Target")
    await memory.review.unmerge(Scope.workspace(), middle.id)
    assert (await memory.long_term.get_entity(owner, member.id)).merged_into == target.id
    assert [e.id for e in await memory.long_term.get_related_entities(owner, target.id)] == [other.id]
    edges = "MATCH (s:Entity)-[r:KNOWS]-(:Entity {name:'Other'}) RETURN s.name AS name, r.note AS note"
    expected = {"Member": "member", "Target": "member"}
    if middle_support:
        expected["Middle"] = "middle"
    for query in (edges, support):
        rows = await store.read(query, {})
        assert len(rows) == len(expected) and {r["name"]: r["note"] for r in rows} == expected
    await memory.review.unmerge(Scope.workspace(), member.id)
    del expected["Target"]
    for query in (edges, support):
        rows = await store.read(query, {})
        assert len(rows) == len(expected) and {r["name"]: r["note"] for r in rows} == expected
    assert {(r["id"], r["rev"]) for r in await references(store)} == {(r["id"], r["rev"]) for r in copies}


@pytest.mark.parametrize("method", ["direct", "confirm"])
async def test_unmerge_relationship_preserves_overlapping_messages(store, config, method):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner = Scope("owner")
    source, target, other = [await memory.long_term.add_entity(owner, name, "person")
                             for name in ("Source", "Target", "Other")]
    for entity in (source, target):
        edge = await memory.long_term.add_relationship(owner, entity.id, other.id, "KNOWS")
        messages = ["shared", "copied"] if entity == source else ["shared"]
        await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=$messages",
                          {"id": edge.id, "messages": messages})
    query = "MATCH (:Entity {id:$id})-[r:KNOWS]->() RETURN r.sourceMessages AS sources"
    await merge_pair(memory, source, target, method)
    expected = ["shared", "copied"] if method == "confirm" else ["shared"]
    assert await store.read(query, {"id": target.id}) == [{"sources": expected}]
    updated = await memory.long_term.add_relationship(owner, target.id, other.id, "KNOWS")
    assert "mergedMessages" not in updated.properties
    await memory.review.unmerge(Scope.workspace(), source.id)
    assert await store.read(query, {"id": target.id}) == [{"sources": ["shared"]}]
    assert await store.read(query, {"id": source.id}) == [{"sources": ["shared", "copied"]}]


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("undo_first", ["source", "target"])
async def test_unmerge_relationship_copied_at_both_ends(store, config, method, undo_first):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    s, t, o, p = [await memory.long_term.add_entity(owner, name, "person") for name in "STOP"]
    link = memory.long_term.add_relationship
    original = await link(writer, s.id, o.id, "KNOWS", properties={"note": "private"})
    await memory.remember(Scope("writer", "run"), [{"id": "m", "role": "user", "content": "evidence"}])
    await store.write("MATCH (m:Message {id:'m'}), (s:Entity)-[r:KNOWS {id:$id}]->(o:Entity) "
                      "SET r.sourceMessages=['m'] CREATE (m)-[:MENTIONS]->(s), (m)-[:MENTIONS]->(o)",
                      {"id": original.id})
    await link(writer, o.id, s.id, "works with", properties={"note": "private"})
    await link(owner, p.id, t.id, "works with", properties={"note": "independent"})
    edges = ("MATCH (a:Entity)-[r]->(b:Entity) WHERE r.id IS NOT NULL "
             "RETURN a.name + b.name AS ends, r.note AS note")
    support = ("MATCH (a:Entity)<-[o:SUPPORTED_BY]-(c:EntityContribution)-[v:TARGETS]->(b:Entity) "
               "RETURN a.name + b.name AS ends, v.note AS note, o.note AS position, c.entityId AS id, c.rev AS rev")
    before = await store.read(support, {})
    await merge_pair(memory, s, t, method)
    await merge_pair(memory, o, p, method)
    copies = [r for r in await store.read(support, {}) if r not in before]

    async def check(pairs):
        expected = {ends: "private" for pair in pairs for ends in (pair, pair[::-1])}
        rows = await store.read(support, {})
        assert len(rows) == len(expected) + 1 and all(r["position"] > 0 for r in rows)
        assert {r["ends"]: r["note"] for r in rows if r["note"] == "private"} == expected
        expected.setdefault("PT", "independent")
        assert {r["ends"]: r["note"] for r in await store.read(edges, {})} == expected
        messages = await store.read("MATCH (a:Entity)-[r:KNOWS]->(b:Entity) WHERE 'm' IN r.sourceMessages "
                                    "RETURN a.name + b.name AS ends", {})
        assert {r["ends"] for r in messages} == (set(pairs) if method == "confirm" else {"SO"})
        retired = {(r["id"], r["rev"]) for r in copies if r not in rows}
        assert {(r["id"], r["rev"]) for r in await references(store)} == retired

    await check(["SO", "SP", "TO", "TP"])
    first, last = (s, o) if undo_first == "source" else (o, s)
    await memory.review.unmerge(Scope.workspace(), first.id)
    await check(["SO", "SP" if first == s else "TO"])
    await memory.review.unmerge(Scope.workspace(), last.id)
    await check(["SO"])
    assert all(row in before for row in await store.read(support, {}))
    await memory.forget(writer)
    assert await store.read(edges, {}) == [{"ends": "PT", "note": "independent"}]
    assert await store.read(support, {}) == [r for r in before if r["note"] == "independent"]


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("missing", ["original", "copy", "both"])
async def test_unmerge_missing_relationships(store, config, method, missing):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    owner, writer = Scope("owner"), Scope("writer")
    source, target, other, peer, member = [await memory.long_term.add_entity(owner, name, "person")
                                           for name in ("Source", "Target", "Other", "Peer", "Member")]
    link = memory.long_term.add_relationship
    # The outgoing copy has no independent support. The incoming copy shares
    # a destination with a direct assignment and another member's evidence.
    original = await link(writer, source.id, other.id, "KNOWS", properties={"note": "private"})
    incoming = await link(writer, peer.id, source.id, "KNOWS", properties={"note": "private"})
    destination = await link(writer, peer.id, target.id, "KNOWS", properties={"note": "earlier", "direct": True})
    shared = await link(owner, peer.id, member.id, "KNOWS", properties={"note": "member"})
    for edge, messages in [(original, ["only"]), (incoming, ["prior", "overlap", "copied"]),
                           (destination, ["prior"]), (shared, ["overlap"])]:
        await store.write("MATCH ()-[r:KNOWS {id:$id}]->() SET r.sourceMessages=$messages",
                          {"id": edge.id, "messages": messages})
    await merge_pair(memory, member, target, method)
    support = ("MATCH (c:EntityContribution {source:'relationship'}) "
               "OPTIONAL MATCH (c)-[o:SUPPORTED_BY]->(s:Entity) OPTIONAL MATCH (c)-[p:TARGETS]->(t:Entity) "
               "RETURN c.id AS key, c.entityId AS id, c.rev AS rev, s.id AS start, t.id AS end, "
               "o.note AS position, p.note AS note ORDER BY key")
    before = await store.read(support, {})
    assert len(before) == 5
    await merge_pair(memory, source, target, method)
    copies = [r for r in await store.read(support, {}) if r not in before]
    assert len(copies) == 2 and all(r["note"] == "private" and r["position"] > 0 for r in copies)
    [outgoing] = [r for r in copies if r["start"] == target.id]
    removed = [] if missing == "copy" else [original.id, incoming.id]
    if missing != "original":
        removed.append(outgoing["id"])
    await store.write("MATCH ()-[r:KNOWS]->() WHERE r.id IN $ids DELETE r", {"ids": removed})

    await memory.review.unmerge(Scope.workspace(), source.id, by="reviewer")
    related = memory.long_term.get_related_entities
    assert [e.id for e in await related(owner, target.id)] == [peer.id]
    expected = {peer.id, other.id} if missing == "copy" else set()
    assert {e.id for e in await related(owner, source.id)} == expected
    assert await store.read(support, {}) == before
    assert await store.read("MATCH ()-[r:KNOWS {id:$id}]->() "
                            "RETURN r.note AS note, r.direct AS direct, r.sourceMessages AS messages",
                            {"id": destination.id}) == [
        dict(note="member", direct=True, messages=["prior", "overlap"] if method == "confirm" else ["prior"])]
    records = await references(store)
    assert len(records) == len(copies)
    assert {(r["id"], r["rev"], r["actor"]) for r in records} == {
        (r["id"], r["rev"], "reviewer") for r in copies}
