"""Only a server may curate. A slice contains the shared result without review data."""

import pytest

from neo4j_agent_memory import LocalStoreError, Memory, Scope, engine, queries as Q
from neo4j_agent_memory.stores import RelateStore
from support.recording import dump
from support.sync_cases import A, NOW, server, session


async def test_curated_group_transfers_only_the_owner_and_is_read_only_in_a_cache(store, config, tmp_path):
    settings = config.with_values({"agents.enabled": True, "curation.enabled": True, "curation.direct_writes": True})
    source = await server(store, settings)
    owner = await source.long_term.add_fact(Scope(""), "Museum", "opens", "daily")
    member = await source.long_term.add_fact(A, "Museum", "opens", "daily", level="agent")
    await store.write_batch([
        (Q.CURATION_MERGE_MEMBERS, {"id": owner.id, "ids": [member.id]}),
        ("MATCH (s:Statement {id:$item}) CREATE (:Proposal {id:'review-id', status:'promoted', "
         "previousBinding:'confidential user', reviewText:'unpublished text'})-[:PROPOSES]->(s)",
         {"item": owner.id}),
    ])
    path = tmp_path / "slice"
    await session(source).slices.export(path=path, users=["sam"])
    body = path.read_text()
    assert owner.identifier in body
    for private in (member.identifier, "confidential user", "unpublished text", "review-id", "PROMOTED_FROM"):
        assert private not in body
    cache = Memory(await RelateStore.open(tmp_path / "cache.rl"), clock=lambda: NOW,
                   config=settings.with_values({"local.enabled": True, "outbox.enabled": True}))
    try:
        await cache.setup()
        await cache.slices.apply(path)
        assert (await cache.lookup(A, owner.identifier))[0].item.id == owner.id
        workspace = Scope.workspace()
        before = await dump(cache.store)
        with pytest.raises(LocalStoreError):
            await cache.curation.remove(workspace, [owner.id])
        with pytest.raises(LocalStoreError):
            await cache.review.decide(workspace, "review-id", "promote")
        with pytest.raises(LocalStoreError):
            await engine.run_stage(cache, "curation", workspace)
        with pytest.raises(LocalStoreError):
            await cache.long_term.add_fact(A, "Museum", "opens", "weekends", level="workspace")
        await cache.flush()
        assert await dump(cache.store) == before
    finally:
        await cache.close()
