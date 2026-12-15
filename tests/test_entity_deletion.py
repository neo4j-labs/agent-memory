"""Scoped deletion repairs only the affected workspace entity merge group."""

import pytest

from neo4j_agent_memory import Memory, NotFoundError, Scope, VisibilityError
from support.entity_merges import deletion_pair, merge_pair, references
from support.recording import dump, unchanged
from test_w1_permissions import session
from test_write_extract import Embedder


W = Scope.workspace()


async def _stored(store, entity):
    [row] = await store.read(
        "MATCH (e:Entity {id:$id}) OPTIONAL MATCH (a:Alias)-[:ALIAS_OF]->(e) "
        "RETURN e.embedding AS vector, e.parentRevs AS parents, collect(a.norm) AS norms",
        {"id": entity.id})
    return row


@pytest.mark.parametrize("single", [False, True])
async def test_unmerge_then_forget_writer(store, config, single):
    settings = {"agents.enabled": True, "curation.direct_writes": True}
    if single:
        settings["forget.batch_nodes"] = 1
    embedder = Embedder()
    memory = Memory(store, embedder, config.with_values(settings))
    await memory.setup()
    source, target, revision, fact = await deletion_pair(memory, "confirm", "source")
    get = memory.long_term.get_entity_by_name
    merged = await get(W, source.name)
    assert merged.description == "PrivateBody" and embedder.texts[-1] == "Public Name: PrivateBody"
    assert (await _stored(store, merged))["norms"] == ["private name"]
    # A second spelling of the source was added to the live node after the merge.
    merged = await memory.long_term.add_entity(Scope(""), "PRIVATE NAME", "company")
    embedder.texts.clear()
    if single:
        memory = Memory(store, config=memory.config)
        await memory.setup()
    await session(memory, "member").review.unmerge(source.id)

    async def check_target():
        [result] = await memory.lookup(W, target.identifier)
        public = result.item
        assert public.description is None and public.aliases == ("PUBLIC NAME",)
        assert not public.merged_into and await get(W, "PRIVATE NAME") is None
        stored = await _stored(store, target)
        assert stored["parents"] == [merged.rev] and stored["norms"] == []
        assert stored["vector"] == (None if single else pytest.approx(Embedder().embed_query("Public Name")))
        assert embedder.texts == ([] if single else ["Public Name"])
        return public.rev

    before = await check_target()
    restored = await get(W, source.name)
    assert restored.rev == source.rev and not restored.merged_into and restored.description == "PrivateBody"
    assert not await references(store)
    await memory.forget(Scope("u"))
    assert await check_target() == before
    assert "PrivateBody" not in str(await dump(store))
    assert {(r["id"], r["rev"]) for r in await references(store)} == {
        (source.identifier, revision), (source.identifier, None)}


@pytest.mark.parametrize("method", ["direct", "confirm"])
@pytest.mark.parametrize("owner", ["source", "target"])
@pytest.mark.parametrize("whole", [False, True])
async def test_forget_merged_entity_by_identifier(store, config, method, owner, whole):
    embedder = Embedder()
    memory = Memory(store, embedder, config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    await memory.setup()
    source, target, revision, fact = await deletion_pair(memory, method, owner, alternative=not whole)
    private, public = (source, target) if owner == "source" else (target, source)
    key = private.identifier
    [version] = await memory.lookup(W, key, rev=revision)
    assert version.item.description == "PrivateBody"
    merged = await memory.long_term.get_entity(W, target.id)
    rev = None if whole else revision
    async with unchanged(store):
        with pytest.raises(VisibilityError):
            await session(memory, "reader").forget_memory(key, reason="error", rev=rev)
    embedder.texts.clear()
    await session(memory, "admin").forget_memory(key, reason="legal", rev=rev)
    async with unchanged(store):
        await memory.forget_memory(W, key, reason="error", rev=rev)
    with pytest.raises(NotFoundError):
        await memory.lookup(W, key, rev=rev)
    assert "PrivateBody" not in str(await dump(store))
    get = memory.long_term.get_entity_by_name
    live = await get(W, "PUBLIC NAME")
    assert live and not live.merged_into
    assert await store.read("MATCH (c:EntityContribution {source:'admin'}) RETURN c.entityId AS id", {}) == [
        {"id": public.id}]
    expected = [revision]
    texts = []
    if whole:
        assert await get(W, private.name) is None
        assert live.id == public.id and live.aliases == ("PUBLIC NAME",) and live.description is None
        assert not await store.read("MATCH (a:Alias) RETURN a.norm", {})
        expected.append(None)
        if owner == "source" and method == "confirm":
            texts.append("Public Name")
    else:
        [remaining] = await memory.lookup(W, key)
        assert remaining.item.description == "PublicBody"
        texts.append("Private Name: PublicBody")
        assert (await get(W, private.name)).id == live.id == target.id
        assert (await memory.long_term.get_entity(W, source.id)).merged_into == target.id
        assert live.aliases == merged.aliases
        assert (await _stored(store, live))["norms"] == ([source.name.lower()] if method == "confirm" else [])
        if owner == "source" and method == "confirm":
            texts.append("Public Name: PublicBody")
        assert live.description == (None if method == "direct" and owner == "source" else "PublicBody")
    if live.id == target.id and live.rev != merged.rev:
        assert (await _stored(store, live))["parents"] == [merged.rev]
    assert sorted(embedder.texts) == sorted(texts)
    assert await store.read("MATCH (f:Fact)-[:ABOUT]->(e:Entity) RETURN f.id AS fact,e.id AS entity", {}) == [
        {"fact": fact.id, "entity": public.id if whole else private.id}]
    refs = await references(store)
    assert len(refs) == len(expected)
    assert {(r["id"], r["rev"], r["space"], r["actor"], r["reason"]) for r in refs} == {
        (key, version, "org:", "operator", "legal") for version in expected}


async def test_forget_last_contribution_keeps_the_named_owner(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True, "curation.direct_writes": True}))
    await memory.setup()
    source, target, rev, _ = await deletion_pair(memory, "confirm", "source")
    await memory.forget_memory(W, source.identifier, rev=rev, reason="error")
    for entity in (source, target):
        [result] = await memory.lookup(W, entity.identifier)
        assert result.item.description is None
    assert (await memory.long_term.get_entity_by_name(W, source.name)).id == target.id
    assert [(r["id"], r["rev"]) for r in await references(store)] == [(source.identifier, rev)]
    await memory.review.unmerge(W, source.id)
    assert (await memory.long_term.get_entity_by_name(W, source.name)).id == source.id


async def test_unmerge_detaches_middle_without_its_members(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    add = memory.long_term.add_entity
    member = await add(Scope("u"), "Member", "company", description="PrivateBody")
    middle = await add(Scope("v"), "Middle", "company")
    target = await add(Scope("v"), "Target", "company")
    await merge_pair(memory, member, middle, "confirm")
    await merge_pair(memory, middle, target, "confirm")
    await memory.review.unmerge(W, middle.id)
    get = memory.long_term.get_entity_by_name
    restored = await get(W, middle.name)
    assert restored.id == middle.id and not restored.aliases and restored.description is None
    assert not (await _stored(store, middle))["norms"]
    live = await get(W, member.name)
    assert live.id == target.id and live.aliases == ("Member",) and live.description == "PrivateBody"
    assert (await _stored(store, target))["norms"] == ["member"]
    await memory.forget(Scope("u"))
    assert "PrivateBody" not in str(await dump(store))


async def test_undo_keeps_an_independently_supported_alias(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    source, sibling, target = [await memory.long_term.add_entity(Scope("v"), name, "company")
                               for name in ("Source", "Sibling", "Target")]
    # Both identities already had this alternate name before either merge.
    await store.write("MATCH (e:Entity) WHERE e.id IN $ids SET e.aliases=['Shared']",
                      {"ids": [source.id, sibling.id]})
    for member in (sibling, source):
        await merge_pair(memory, member, target, "confirm")
    await memory.review.unmerge(W, source.id)
    assert (await memory.long_term.get_entity(W, source.id)).aliases == ("Shared",)
    assert set((await memory.long_term.get_entity(W, target.id)).aliases) == {"Sibling", "Shared"}
    assert set((await _stored(store, target))["norms"]) == {"sibling", "shared"}


async def test_forget_member_retires_its_relationship_copy(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    source, target, other = [await memory.long_term.add_entity(Scope("v"), name, "company")
                             for name in ("Source", "Target", "Other")]
    link = memory.long_term.add_relationship
    live = await link(Scope("v"), target.id, other.id, "KNOWS", properties={"note": "keep"})
    await link(Scope("u"), source.id, other.id, "KNOWS", properties={"note": "private"})
    await merge_pair(memory, source, target, "confirm")
    [copy] = await store.read("MATCH (c:EntityContribution {entityId:$id,forUserId:'u'}) RETURN c.rev AS rev",
                              {"id": live.id})
    await memory.forget_memory(W, source.identifier, reason="legal")
    assert await store.read("MATCH ()-[r:KNOWS]->() RETURN r.id AS id, r.note AS note", {}) == [
        {"id": live.id, "note": "keep"}]
    assert not await store.read("MATCH (c:EntityContribution {forUserId:'u'}) RETURN c.id", {})
    assert [(r["id"], r["rev"]) for r in await references(store) if r["id"] == live.id] == [
        (live.id, copy["rev"])]


async def test_forget_orphan_with_no_endpoint_ids(store, config):
    memory = Memory(store, config=config.with_values({"agents.enabled": True}))
    await memory.setup()
    await store.write("CREATE (:EntityContribution {id:'orphan', source:'relationship', entityId:'missing', "
                      "forUserId:'u', rev:'version'})", {})
    await memory.forget(Scope("u"))
    assert not await store.read("MATCH (c:EntityContribution) RETURN c.id", {})
    assert [(r["id"], r["rev"]) for r in await references(store)] == [("missing", "version")]
