"""Seed workspace entity merges and inspect their deletion records."""

from neo4j_agent_memory import Scope


async def merge_pair(memory, source, target, method):
    if method == "direct":
        await memory.long_term.merge_duplicate_entities(Scope("v"), source.id, target.id)
    else:
        # A pending pair with an explicit survivor. Confirmation exercises the
        # resolver's transfer of the member description, vector and Alias rows.
        await memory.store.write(
            "MATCH (s:Entity {id:$source}), (t:Entity {id:$target}) "
            "SET s.origin='extract' CREATE (s)-[:SAME_AS {status:'pending', createdAt:$now}]->(t)",
            {"source": source.id, "target": target.id, "now": memory._now()})
        [pair] = await memory.review.pending(Scope.workspace())
        await memory.review.decide(Scope.workspace(), pair.id, "confirm")
    assert (await memory.long_term.get_entity(Scope.workspace(), source.id)).merged_into == target.id


async def references(store):
    return await store.read("MATCH (n:Tombstone) RETURN n.identifier AS id, n.rev AS rev, n.space AS space, "
                            "n.forgottenBy AS actor, n.reason AS reason ORDER BY id", {})
