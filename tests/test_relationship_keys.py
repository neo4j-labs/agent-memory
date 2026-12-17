"""Merge keys for repeatable relationships and ordered pairs for all others."""

import json
import re

import pytest

from neo4j_agent_memory import Memory, SchemaError, Scope, keys, queries as Q
from neo4j_agent_memory.schema import slices, v1, v2
from neo4j_agent_memory.write.curation_queries import LABELS, proposal_write
from support.recording import RecordingStore


async def relationship_keys(store):
    rows = await store.read(
        "SHOW CONSTRAINTS YIELD entityType, labelsOrTypes, properties "
        "WHERE entityType = 'RELATIONSHIP' RETURN labelsOrTypes, properties", {})
    return {r["labelsOrTypes"][0] for r in rows if r["properties"] == ["id"]}


async def test_allowlist_and_ontology_activation_install_relationship_keys(store, config):
    workspace = Scope.workspace()
    config = config.with_values({"agents.enabled": True, "long_term.allowed_relations": ("VISITED",)})
    memory = Memory(store, config=config)
    await memory.setup()
    assert await relationship_keys(store) >= {*v2.REPEATABLE_RELATIONS, "VISITED"}
    extended = config.with_values({"long_term.allowed_relations": ("VISITED", "ALIGHTED_AT")})
    with pytest.raises(SchemaError, match="rel_alighted_at_id"):
        await Memory(store, config=extended, read_only=True).setup()
    await Memory(store, config=extended).setup()
    assert "ALIGHTED_AT" in await relationship_keys(store)

    def schema(kind):
        return json.dumps({"node_types": [{"label": "Station"}], "relationship_types": [{"label": kind}]})

    await memory.agents.create(workspace, "agent", name="Travel")
    ontologies = memory.ontologies
    first = await ontologies.create(workspace, "rail", name="Rail", schema=schema("CONNECTS"), source="test")
    assert "CONNECTS" not in await relationship_keys(store)
    await ontologies.assign(workspace, "agent", first.latest_revision.id)
    assert "CONNECTS" in await relationship_keys(store)
    await ontologies.revise(workspace, "rail", schema("ARRIVES_AT"))
    assert "ARRIVES_AT" not in await relationship_keys(store)
    await ontologies.set_default(workspace, "rail")
    assert "ARRIVES_AT" in await relationship_keys(store)
    await ontologies.revise(workspace, "rail", schema("DEPARTS_FROM"))
    assert "DEPARTS_FROM" in await relationship_keys(store)


async def test_distinct_keys_on_parallel_links_and_same_keys_on_replay(store, config):
    memory = Memory(store, config=config.with_values({"long_term.allowed_relations": ("VISITED",)}))
    await memory.setup()
    scope = Scope("u")
    a = await memory.long_term.add_entity(scope, "Mumbai", "city")
    b = await memory.long_term.add_entity(scope, "New Delhi", "city")
    await store.write(
        "CREATE (:RunSet {id:'s'}), (:Conversation {id:'c'}), (:Message {id:'m:1'}), "
        "(:Statement:Decision {id:'d',identifier:'i'})", {})

    async def write():
        for kind in ("VISITED", "passed", "stopped"):
            await memory.long_term.add_relationship(scope, a.id, b.id, kind)
        await store.write(Q.PATHS_WRITE, {
            "userId": "u", "now": "now", "runHash": "run",
            "paths": [{"id": "path", "entityIds": [a.id, b.id, a.id], "length": 3}],
        })
        await store.write(Q.STATEMENT_GROUNDING_TO_MESSAGE, {
            "links": [{"sourceId": "d", "targetId": "m:1", "props": {"role": role}}
                      for role in ("based_on", "made_at")],
        })
        await store.write(Q.Workbench.RUN_SET_INCLUDE, {"id": "s", "members": [{"id": "c", "key": "s:c"}]})
        return await store.read("MATCH ()-[r]->() RETURN type(r) AS kind, r.id AS id ORDER BY kind, id", {})

    before = await write()
    assert [r["kind"] for r in before] == ["GROUNDED_IN"] * 2 + ["INCLUDES"] + ["RELATED_TO"] * 2 + [
        "THROUGH", "THROUGH", "THROUGH", "VISITED"]
    assert before == await write()
    assert all(r["id"] for r in before)
    assert len({(r["kind"], r["id"]) for r in before}) == len(before)
    assert {r["kind"] for r in before} <= await relationship_keys(store)


async def test_scored_and_team_proposals_merge_one_link_per_pair(store, config):
    recording = RecordingStore(store)
    memory = Memory(recording, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    agent = await memory.long_term.add_fact(Scope("sam", agent_id="desk"), "Shop", "opens", "Friday", level="agent")
    await memory.flush()
    team = await memory.long_term.add_fact(Scope("sam", team_id="red"), "Shop", "closes", "Sunday", level="team")
    assert await memory.curation.promote(Scope.workspace(), [team.id, team.id]) == 1
    rows = await store.read(
        "MATCH (p:Proposal)-[:PROPOSES]->(n:Statement) RETURN p.itemId AS item, n.id AS id", {})
    assert len(rows) == 2
    assert {(r["item"], r["id"]) for r in rows} == {(agent.id, agent.id), (team.id, team.id)}

    # The team writer builds its query outside the static catalogue. Check both paths.
    links = [query for call, ops, *_ in recording.calls if call == "write_batch"
             for query, _ in ops if "[:PROPOSES]" in query]
    assert len(links) == 2
    for query in links:
        assert re.search(r"MERGE\s+\(\w+\)-\[:PROPOSES\]->\(\w+\)", query), query


def test_pair_writers_merge_on_endpoints_without_properties():
    # MERGED_REL and JUDGED_AGAINST have no writers. Snapshot restore creates
    # links into an empty store from a dynamic type, preserving multiplicity.
    pairs = set("""HAS_MESSAGE HAS_TRACE HAS_STEP USED_TOOL INSTANCE_OF MENTIONS EXTRACTED_FROM ABOUT
                   HAS_OBSERVATION HAS_REFLECTION IN_COMMUNITY HAS_VERSION SUPERSEDES HAS_COMPONENT
                   DISTILLED_FROM HAS_CRITERIA HAS_VERDICT CONTRIBUTES_TO ALIAS_OF CHOSE REJECTED
                   GOVERNED_BY HAS_PRECEDENT STRUCT_SIMILAR SUGGESTED_RELATION SAME_AS SUPERSEDED_BY
                   PROPOSES SUPPORTED_BY TARGETS PROMOTED_FROM
                   RESTATES CONTRADICTS INFLUENCED HAS_REVISION USES_ONTOLOGY""".split())
    written = set()
    link = re.compile(r"(CREATE|MERGE)\s*\(\w+\)\s*-\[\w*:([A-Z_]+)([^\]]*)\]->\(\w+\)")
    writers = [(name, link.findall(query)) for namespace in (Q, Q.Workbench)
               for name, query in vars(namespace).items() if isinstance(query, str)]
    for label in dict.fromkeys(LABELS.values()):
        for replace in (False, True):
            links = link.findall(proposal_write(label, replace))
            assert any(kind == "PROPOSES" for _, kind, _ in links), (label, replace)
            writers.append(((label, replace), links))

    for name, links in writers:
        for operation, kind, props in links:
            if kind not in v2.REPEATABLE_RELATIONS:
                assert (operation, props) == ("MERGE", ""), name
                written.add(kind)
    assert pairs <= written


def test_reserved_properties_cover_every_entity_relationship_in_slices():
    kinds = (*v1.NAMS_DEFAULT_ALLOWED_RELATIONS, v1.NAMS_FALLBACK_RELATION)
    fields = {name for kind in kinds for name in slices.RELATIONSHIPS[kind]}
    assert keys.RESERVED_RELATIONSHIP_PROPERTIES == fields | set(keys.STAMP_PROPERTIES) | {"mergedMessages"}
