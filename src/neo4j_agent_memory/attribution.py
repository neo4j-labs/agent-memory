"""Internal workbench attribution through the current owners of runs.

These queries stay internal until the workbench needs a public call (#418).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neo4j_agent_memory._levels import filters
from neo4j_agent_memory.errors import ConfigError
from neo4j_agent_memory.spaces import _access

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.scope import Scope


# Keep each traversal bounded. A recurring reflection reaches a period, then
# a conversation reflection or observation. Steps are reached via their trace.
_PATHS = (
    ("Entity", "-[:HAS_MESSAGE]->(:Message)<-[:EXTRACTED_FROM]-(n:Entity)"),
    ("Entity", "-[:HAS_MESSAGE]->(:Message)-[:MENTIONS]->(n:Entity)"),
    ("Statement", "-[:HAS_MESSAGE]->(:Message)<-[:EXTRACTED_FROM]-(n:Statement)"),
    ("Observation", "-[:HAS_OBSERVATION]->(n:Observation)"),
    ("Reflection", "-[:HAS_REFLECTION]->(n:Reflection)"),
    ("Reflection", "-[:HAS_OBSERVATION|HAS_REFLECTION]->()<-[:GROUNDED_IN*1..2]-(n:Reflection)"),
    ("Statement", "-[:HAS_TRACE]->(:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)<-[:GROUNDED_IN]-(n:Statement)"),
    ("Statement", "-[:HAS_TRACE]->(:ReasoningTrace)<-[:GROUNDED_IN]-(n:Statement)"),
    ("Statement", "-[:HAS_MESSAGE]->(:Message)<-[:GROUNDED_IN]-(n:Statement)"),
    ("Skill", "-[:HAS_TRACE]->(:ReasoningTrace)<-[:DISTILLED_FROM]-(:SkillVersion)<-[:HAS_VERSION]-(n:Skill)"),
    ("Skill", "-[:HAS_TRACE]->(:ReasoningTrace)-[:HAS_STEP]->(:AgentStep)<-[:GROUNDED_IN]-"
              "(:SkillStep)<-[:HAS_STEP]-(:SkillVersion)<-[:HAS_VERSION]-(n:Skill)"),
)
_FIELDS = {"Entity": "description", "Statement": "text", "Observation": "content",
           "Reflection": "content", "Skill": "description"}


async def attributed(memory: Memory, scope: Scope, agent_id: str) -> list[dict[str, Any]]:
    """List visible items and content-free references to items still held elsewhere.

    This is not a lookup. Return a source id only when the reader may see its
    conversation. No agent list or denormalized assignment is stored on an item.
    """
    if not memory.config.agents.enabled:
        raise ConfigError("attribution needs agents.enabled")
    spaces = await memory._reader(scope).store.spaces()
    if _access(spaces, "agent:" + agent_id) is None:
        return []
    excluded = await memory._forget.excluded_users()
    view = filters(spaces, excluded, scope.conversation_id, curated=memory.config.curation.enabled)
    found = {}
    for label, path in (*_PATHS, ("Entity", "")):
        if path:
            match = ("MATCH (c:Conversation)" + path +
                     " WHERE coalesce(c.agentId, '') = $agentId AND NOT coalesce(c.userId, '') IN $excluded")
            source = f"CASE WHEN {view.visible('c', 'Conversation')} THEN c.id END"
            if view.conversation:
                match += " AND c.id = $conversationId"
        else:
            match = ("MATCH (n:Entity) WHERE n.createdByAgent = $agentId AND "
                     "NOT EXISTS { MATCH (n)-[:EXTRACTED_FROM|MENTIONS]-(:Message) }")
            source = "null"
        if label == "Entity":
            match += " AND n.mergedInto IS NULL"
        elif label == "Skill":
            match += " AND n.status = 'published'"
        held = "(n.space STARTS WITH 'agent:' AND n.space <> $agentSpace)"
        text = (match + f" AND ({view.visible('n', label)} OR {held}) "
                f"RETURN DISTINCT n.id AS id, {held} AS heldElsewhere, "
                f"CASE WHEN {held} THEN null ELSE n.{_FIELDS[label]} END AS text, {source} AS source")
        params = {**view.params, "agentId": agent_id, "agentSpace": "agent:" + agent_id, "excluded": sorted(excluded)}
        for row in await memory._read(text, params):
            item = found.setdefault((label, row["id"]), {"kind": label, "id": row["id"], "sources": set(),
                                                         "heldElsewhere": row["heldElsewhere"]})
            if not row["heldElsewhere"]:
                item["text"] = row["text"]
            if row["source"] is not None:
                item["sources"].add(row["source"])
    return [{**item, "sources": sorted(item["sources"])} for _, item in sorted(found.items())]
