"""What the schema tests share: what setup() and migrate() could change in a store, and stores
in the shapes they start from (one NAMS provisioned, one at schema version 1)."""

from __future__ import annotations

from typing import Any, NamedTuple

from conftest import DIM, axis
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.schema import v1
from neo4j_agent_memory.schema.manager import META_WORKSPACE, _await_indexes
from neo4j_agent_memory.stores.base import GUARD_ABORT_KEYS

SCHEMA_RECORD = {"id": v1.META_ID, "workspaceId": META_WORKSPACE}


# NAMS's range indexes on a key, which version 2's constraints replace.
REPLACED = {"idx_conversation_id", "idx_message_id", "idx_reasoningtrace_id", "idx_agentstep_id", "idx_toolcall_id",
            "idx_observation_id", "idx_reflection_id", "idx_skill_id", "idx_skillversion_id", "idx_distillationrun_id",
            "idx_tool_toolname"}
KEY_CONSTRAINTS = {"conversation_id", "message_id", "reasoningtrace_id", "agentstep_id", "toolcall_id", "observation_id",
                   "reflection_id", "skill_id", "skillversion_id", "skillstep_id", "skillcomponent_id",
                   "distillationrun_id", "community_id", "entitypath_id", "tool_toolname", "alias_id"}
KEY_CONSTRAINTS |= {name for name, _ in GUARD_ABORT_KEYS}
KEY_CONSTRAINTS |= {"journalentry_id", "proposal_id", "verdict_id", "runset_id", "includes_id", "ontology_id", "ontologyrevision_id"}
REPEATING = (*v1.NAMS_DEFAULT_ALLOWED_RELATIONS, "RELATED_TO", "THROUGH", "GROUNDED_IN")
KEY_CONSTRAINTS |= {f"rel_{kind.lower()}_id" for kind in REPEATING}
KEY_CONSTRAINTS |= {"tombstone_id", "withdrawal_id", "entitycontribution_id", "agent_id", "criteriarevision_id", "marker_id"}
KEY_CONSTRAINTS |= {"statement_identifier", "entity_identifier", "observation_identifier", "reflection_identifier",
                    "community_identifier", "skill_identifier", "memoryrevision_identifier_rev"}
ADDED = {"idx_sameas_itemid_ft", "idx_proposal_status_created",
         "idx_conversation_agent_started", "idx_tombstone_identifier", "idx_community_user", "idx_entitypath_user",
         "idx_reflection_user", "idx_skill_user", "idx_entity_merged_into",
         "idx_distillationrun_stage", "idx_alias_user", "idx_reasoningtrace_task_fulltext", "idx_conversation_space", "idx_reasoningtrace_space",
         "idx_message_space", "idx_statement_space", "idx_entity_space", "idx_reflection_space", "idx_community_space"}

ADDED |= {f"idx_{label}_agentid" for label in (
    "entitycontribution", "runset", "marker", "distillationrun", "conversation",
    "message", "reasoningtrace", "agentstep", "toolcall")}
ADDED |= {"idx_observation_space", "idx_skill_space", "idx_memoryrevision_space",
          "idx_memoryrevision_conversationid", "idx_statement_bounduserid", "idx_memoryrevision_bounduserid",
          "idx_memoryrevision_userid", "idx_proposal_previousbinding", "idx_entitycontribution_foruserid",
          "idx_statement_foruserid"}


async def schema_snapshot(store) -> dict:
    """Everything setup() could change: indexes, constraints, the record."""
    indexes = await store.read("SHOW INDEXES YIELD name, type RETURN name, type ORDER BY name", {})
    vectors = await store.read(Q.SHOW_VECTOR_INDEXES, {})
    constraints = await store.read("SHOW CONSTRAINTS YIELD name RETURN name ORDER BY name", {})
    meta = await store.read(Q.META_READ, SCHEMA_RECORD)
    return {
        "indexes": [(r["name"], r["type"]) for r in indexes if r["type"] != "LOOKUP"],
        "vector_properties": sorted((r["name"], tuple(r["properties"])) for r in vectors),
        "constraints": [r["name"] for r in constraints],
        "meta": meta,
    }


async def record(store) -> dict | None:
    rows = await store.read(Q.META_READ, SCHEMA_RECORD)
    return rows[0] if rows else None


async def write_record(store, **meta: Any) -> None:
    """Writes the schema record's properties given (a value of None removes one)."""
    await store.write(Q.META_WRITE, {**SCHEMA_RECORD, "meta": meta})


async def provision_like_nams(store) -> None:
    """NAMS's own 59 DDL statements, then data shaped the way NAMS writes it:
    `userId` on the conversation and none on its messages, and `userId: ''`
    on what NAMS's REST API creates without a user."""
    for statement in v1.nams_statements(DIM):
        await store.write(statement, {})
    await store.write(
        "UNWIND $rows AS row MERGE (c:Conversation {id: row.id}) SET c += row.props",
        {
            "rows": [
                {"id": "conv-alice", "props": {"userId": "alice", "workspaceId": "w1"}},
                {"id": "conv-bob", "props": {"userId": "bob", "workspaceId": "w1"}},
                {"id": "conv-shared", "props": {"workspaceId": "w1", "userId": ""}},
            ]
        },
    )
    # Alice's messages sit nearest the query, so a filter applied after a
    # global top-k would return none of Bob's.
    messages = [("alice", f"m-alice-{i}", axis(0, tilt=0.01 * i)) for i in range(12)]
    messages += [("bob", f"m-bob-{i}", axis(1, tilt=0.1 * i)) for i in range(3)]
    messages += [("shared", f"m-shared-{i}", axis(2)) for i in range(2)]
    await store.write(
        "UNWIND $rows AS row MATCH (c:Conversation {id: row.conversationId}) "
        "MERGE (m:Message {id: row.id}) SET m += row.props MERGE (c)-[:HAS_MESSAGE]->(m)",
        {
            "rows": [
                {
                    "id": mid,
                    "conversationId": f"conv-{who}",
                    "props": {"conversationId": f"conv-{who}", "role": "user", "content": f"{who} says {mid}", "embedding": vec},
                }
                for who, mid, vec in messages
            ]
        },
    )
    await store.write(
        "CREATE (:Entity {id: 'e-shared', name: 'Acme', type: 'ORGANIZATION', userId: ''}), "
        "(:ReasoningTrace {id: 'rt-shared', task: 'shared task', conversationId: 'conv-shared', userId: ''})",
        {},
    )
    await store.write("MERGE (m:PipelineMeta {id: 'resolution', workspaceId: 'w1'}) SET m.normNameReady = true", {})
    # NAMS's indexes populate in the background on Neo4j; a search before they are online fails with
    # "not ready yet" rather than with what the tests look for. setup() and migrate() wait the same way.
    await _await_indexes(store, 60.0)


async def make_version_1_store(store) -> None:
    """A store as setup() made it at schema version 1, holding a little of every label version 2
    keys: alice's conversation, messages, entity, trace, skill, community, path and reflection, a
    shared entity, and aliases written as NAMS and version 1 wrote them (no id, no userId): one of
    each entity, one naming alice's entity with no ALIAS_OF to it, and one whose entity is gone."""
    for statement in v1.fresh_store_statements(DIM):
        await store.write(statement, {})
    await _await_indexes(store, 60.0)
    await write_record(store, schemaVersion=1, embeddingModel="test-embedder", embeddingDimensions=DIM)
    await store.write(
        "CREATE (c:Conversation {id: 'c1', userId: 'u1', workspaceId: ''}) "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id: 'm1', conversationId: 'c1', userId: 'u1', role: 'user', "
        "content: 'Bob runs Acme', index: 0}) "
        "CREATE (c)-[:HAS_MESSAGE]->(:Message {id: 'm2', conversationId: 'c1', userId: 'u1', role: 'user', "
        "content: 'Bob again', index: 1}) "
        "CREATE (e1:Entity {id: 'e1', key: 'u1|person|robert', userId: 'u1', name: 'Robert', normName: 'robert', "
        "type: 'person'}) "
        "CREATE (e2:Entity {id: 'e2', key: '|organization|acme', name: 'Acme', normName: 'acme', type: 'organization'}) "
        "CREATE (:Alias {norm: 'bob', entityId: 'e1'})-[:ALIAS_OF]->(e1) "
        "CREATE (:Alias {norm: 'acme corp', entityId: 'e2'})-[:ALIAS_OF]->(e2) "
        "CREATE (:Alias {norm: 'robbie', entityId: 'e1'}) "
        "CREATE (:Alias {norm: 'ghost', entityId: 'gone'}) "
        "CREATE (c)-[:HAS_TRACE]->(:ReasoningTrace {id: 't1', userId: 'u1', conversationId: 'c1', task: 'plan'})"
        "-[:HAS_STEP]->(:AgentStep {id: 's1', traceId: 't1', conversationId: 'c1'})"
        "-[:USED_TOOL]->(tc:ToolCall {id: 'tc1', stepId: 's1', conversationId: 'c1', toolName: 'calc'}) "
        "CREATE (tc)-[:INSTANCE_OF]->(:Tool {toolName: 'calc'}) "
        "CREATE (e1)-[:IN_COMMUNITY]->(:Community {id: 'cm1', userId: 'u1'}) "
        "CREATE (:EntityPath {id: 'p1', userId: 'u1'})-[:THROUGH {position: 0}]->(e1) "
        "CREATE (:Skill {id: 'sk1', userId: 'u1', origin: 'learn'}) "
        "CREATE (:Reflection {id: 'r1', userId: 'u1', kind: 'period', content: 'a period'})",
        {},
    )


class Contents(NamedTuple):
    nodes: dict[str, int]  # by label set, "A/B"
    relationships: dict[str, int]  # by type


async def contents(store) -> Contents:
    """How many nodes of each label set and relationships of each type the store holds."""
    nodes = await store.read("MATCH (n) RETURN labels(n) AS labels, count(n) AS n", {})
    links = await store.read("MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS n", {})
    return Contents({"/".join(sorted(row["labels"])): row["n"] for row in nodes}, {row["type"]: row["n"] for row in links})


async def aliases(store) -> list[tuple]:
    rows = await store.read("MATCH (a:Alias) RETURN a.norm AS norm, a.id AS id, a.userId AS userId ORDER BY norm, id", {})
    return [(row["norm"], row["id"], row["userId"]) for row in rows]
