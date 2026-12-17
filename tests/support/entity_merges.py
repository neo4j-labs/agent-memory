"""Seed workspace entity merges and inspect their deletion records."""

from neo4j_agent_memory import Principal, Scope, SessionContext, keys


def session(memory, grants):
    return memory.session(SessionContext("s", "", "a", memory.origin, Principal("member", "human"), grants))


async def merge_pair(memory, source, target, method):
    if method == "direct":
        await memory.long_term.merge_duplicate_entities(Scope("v"), source.id, target.id)
    else:
        # A pending pair with an explicit survivor. Confirmation exercises the
        # resolver's transfer of the member description, vector and Alias rows.
        await memory.store.write(
            "MATCH (s:Entity {id:$source}), (t:Entity {id:$target}) "
            "SET s.origin='extract' CREATE (s)-[:SAME_AS {itemId:$item, status:'pending', createdAt:$now}]->(t)",
            {"source": source.id, "target": target.id, "now": memory._now(),
             "item": keys.review_item_id(source.id, target.id)})
        [pair] = await memory.review.pending(Scope.workspace())
        await memory.review.decide(Scope.workspace(), pair.id, "confirm")
    assert (await memory.long_term.get_entity(Scope.workspace(), source.id)).merged_into == target.id


async def references(store):
    return await store.read("MATCH (n:Tombstone) RETURN n.identifier AS id, n.rev AS rev, n.space AS space, "
                            "n.forgottenBy AS actor, n.reason AS reason ORDER BY id", {})


async def deletion_pair(memory, method, owner, *, alternative=False):
    """Return (source, target, writer revision, fact) with the writer on the selected end."""
    add = memory.long_term.add_entity
    if alternative:
        await add(Scope("v"), "Private Name", "company", description="PublicBody")
    private = await add(Scope("u"), "Private Name", "company", description="PrivateBody")
    await add(Scope(""), "Public Name", "company")
    public = await add(Scope(""), "PUBLIC NAME", "company")
    [lost] = await memory.store.read(
        "MATCH (c:EntityContribution {forUserId:'u'})-[:CONTRIBUTES_TO]->(:Entity {id:$id}) RETURN c.rev AS rev",
        {"id": private.id})
    fact = await memory.long_term.add_fact(Scope("v", agent_id="a"), "Transit", "runs", "daily", level="agent")
    await memory.store.write("MATCH (f:Fact {id:$fact}), (e:Entity {id:$id}) CREATE (f)-[:ABOUT]->(e)",
                             {"fact": fact.id, "id": private.id})
    source, target = (private, public) if owner == "source" else (public, private)
    await merge_pair(memory, source, target, method)
    return source, target, lost["rev"], fact


async def seed_pairs(store, rows):
    """One entity on each end, with independent pair properties and a known directed id."""
    await store.write(
        "UNWIND $rows AS row "
        "CREATE (a:Entity {id:row.a, key:row.a, identifier:row.a, name:row.a, type:'place', space:'org:'}) "
        "CREATE (b:Entity {id:row.b, key:row.b, identifier:row.b, name:row.b, type:'place', space:'org:'}) "
        "CREATE (a)-[r:SAME_AS]->(b) SET r = row.props, a.mergedInto = row.merged",
        {"rows": rows})


def pair_row(i, created, *, merged=None, status="pending", **props):
    a, b = f"from-{i}", f"to-{i}"
    return dict(a=a, b=b, merged=merged, props=dict(itemId=keys.derived_id("same_as", a, b),
                                                   createdAt=created, status=status, **props))
