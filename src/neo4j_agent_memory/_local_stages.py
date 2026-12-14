"""Keep quarantined inputs out of local processing and invalidate their cached outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.schema import v1

if TYPE_CHECKING:
    from neo4j_agent_memory.outbox import JournalEntry


READS = Q._local_reads
WRITES = Q._local_writes


_CURSORS = "MATCH (p:PipelineMeta) WHERE p.workspaceId = '' AND p.id STARTS WITH 'stage:' "
RESET_CURSORS = _CURSORS + "DETACH DELETE p"


def invalidate(failures: Sequence[JournalEntry]) -> list[tuple[str, dict]]:
    """Invalidate only cached outputs of runs whose pending input was rejected.

    Generated text can refer to any message in a window, including its lead
    context. Rebuild from the surviving input of the affected conversation.
    """
    messages = {e.scope["conversation_id"] for e in failures
                if e.op in ("remember", "short_term.add_message", "short_term.add_messages")}
    trace_edits = [e for e in failures if e.op in ("reasoning.start_trace", "reasoning.complete_trace",
                                                   "reasoning.add_step", "reasoning.record_tool_call")]
    runs = (messages | {e.scope["conversation_id"] for e in trace_edits}
            | {e.scope["conversation_id"] for e in failures if e.op.startswith("runs.")})
    ops = []
    if runs:
        ops.append(("MATCH (c:Conversation)-[:HAS_VERDICT]->(v:Verdict {syncState:'derived'}) "
                    "WHERE c.id IN $runs DETACH DELETE v", {"runs": sorted(runs)}))
    if trace_edits:
        ops.append(("MATCH (rt:ReasoningTrace) WHERE rt.id IN $traces OR EXISTS { "
                    "MATCH (rt)-[:HAS_STEP]->(s:AgentStep) WHERE s.id IN $steps } SET rt += $empty",
                    {"traces": [e.args["trace_id"] for e in trace_edits if "trace_id" in e.args],
                     "steps": [e.args["step_id"] for e in trace_edits if e.op == "reasoning.record_tool_call"],
                     "empty": dict.fromkeys(v1.OUTCOME_TRACE_PROPERTIES)}))
    if messages:
        params = {"runs": sorted(messages)}
        ops.extend([
            (_CURSORS + "AND p.conversationId IN $runs DETACH DELETE p", params),
            ("MATCH (c:Conversation) WHERE c.id IN $runs AND c.summaryInputs IS NOT NULL "
             "SET c.summaryInputs = c.summaryInputs + 1", params),
            ("MATCH (c:Conversation) WHERE c.id IN $runs SET c += $empty",
             {**params, "empty": dict.fromkeys(v1.OUTCOME_CONVERSATION_PROPERTIES)}),
            ("MATCH (r:Reflection {syncState:'derived'})-[:GROUNDED_IN*1..2]->(source) "
             "WHERE source.conversationId IN $runs WITH DISTINCT r DETACH DELETE r", params),
            ("MATCH (s:Statement {syncState:'derived'})-[:EARLIER_REVISION]->(r:MemoryRevision) "
             "WHERE s.conversationId IN $runs AND r.syncState='derived' DETACH DELETE r", params),
            ("MATCH (n {syncState:'derived'}) WHERE n.conversationId IN $runs DETACH DELETE n", params),
            ("MATCH (e:Entity {syncState:'derived'})-[:EXTRACTED_FROM]->(m:Message) "
             "WHERE m.conversationId IN $runs WITH DISTINCT e DETACH DELETE e", params),
            ("MATCH (c:EntityContribution {syncState:'derived'}) "
             "WHERE any(run IN c.runIds WHERE run IN $runs) DETACH DELETE c", params),
        ])
    return ops
