"""Keep quarantined inputs out of local processing and invalidate their cached outputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._scope_filter import RUN_SPACE, ScopedStatement, scoped
from neo4j_agent_memory.schema import v1

if TYPE_CHECKING:
    from neo4j_agent_memory.outbox import JournalEntry


# These are the stage reads that work directly on runs, outside SpaceReader.
# Bind the same set of messages for discovery, cursor counts, window targets
# and lead context. Filtering a page after LIMIT could skip a whole window.
READS: dict[str, str] = {}
WRITES: dict[str, str] = {}


def _guard(queries: Sequence[str], *guards: tuple[str, str], writes: bool = False) -> None:
    variants = WRITES if writes else READS
    for query in queries:
        text = str(query)
        for marker, condition in guards:
            if marker not in text:
                raise ValueError(f"missing local stage guard position {marker!r}")
            text = text.replace(marker, marker + condition, 1)
        variants[query] = scoped(text) if isinstance(query, ScopedStatement) else text


_message = (" WHERE ", "m.space = 'user:' + m.userId AND ")
_run = (" WHERE ", RUN_SPACE + " AND ")
_child = ("(m:Message) WHERE ", "m.space = c.space AND ")
_trace = (" WHERE ", "rt.space = 'user:' + rt.userId AND ")

_guard((Q.UNINDEXED_MESSAGES, Q.UNINDEXED_MESSAGES_IN_SCOPE, Q.PENDING_MESSAGES, Q.MESSAGES_BEFORE,
        Q.MESSAGES_THROUGH_COUNT, Q.LAST_MESSAGE, Q.MESSAGES_BY_ID, Q.RESOLVE_WORK, Q.RESOLVE_PROPERTY_WORK,
        Q.RECONCILE_SPACE_WORK, Q.LEARN_TRUSTED_TEXTS_USER), _message)
_guard((Q.FLUSH_CONVERSATIONS, Q.OUTCOME_CONVERSATION_COUNTS), _message,
       ("MATCH (c:Conversation {id: conversationId}) ", "WHERE " + RUN_SPACE + " "))
_guard((Q.FLUSH_SCOPED_CONVERSATIONS, Q.OUTCOME_CONVERSATION_COUNTS_IN_SCOPE), _run, _child)
_guard((Q.STAGE_CONVERSATION, Q.OUTCOME_RUNS, Q.OUTCOME_RUNS_IN_SCOPE, Q.OUTCOME_CONVERSATIONS_IN_SCOPE), _run)
_guard((Q.CONVERSATION_MESSAGES, Q.AGENT_CONVERSATION_STARTS), (" WHERE ", RUN_SPACE + " AND m.space = c.space AND "))
_guard((Q.OUTCOME_CONVERSATIONS,), ("OR c.judgedVerdict IS NOT NULL ", "WITH c WHERE " + RUN_SPACE + " "))
_guard((Q.OUTCOME_CONVERSATIONS_THROUGH, Q.OUTCOME_CONVERSATIONS_THROUGH_IN_SCOPE, Q.CONVERSATION_JUDGEMENTS),
       _run, ("WHERE last.conversationId = c.id ", "AND last.space = c.space "), _child)
_guard((Q.OUTCOME_TRACES, Q.OUTCOME_TRACES_IN_SCOPE), _trace)
_guard((Q.LEARN_TRACES_USER, Q.LEARN_TRACES_JUDGED_USER), _trace)
for _query in (Q.LEARN_TRACES_USER, Q.LEARN_TRACES_JUDGED_USER):
    READS[_query] = READS[_query].replace(
        "COUNT { (rt)-[:HAS_STEP]->(:AgentStep) }",
        "COUNT { MATCH (rt)-[:HAS_STEP]->(child:AgentStep) WHERE child.space=rt.space }",
    )
_guard((Q.OUTCOME_TRACE_STEPS, Q.TRACES_STEPS), (" WHERE ", "rt.space = 'user:' + rt.userId AND s.space = rt.space AND "),
       ("OPTIONAL MATCH (s)-[:USED_TOOL]->(tc:ToolCall) ", "WHERE tc.space = s.space "))

# An extracted name can resolve to a pulled entity. Its authoritative content
# and provenance must survive rejection of a new mention. Newly created nodes
# have no syncState until the end of this same transaction.
_guard((Q.ENTITIES_CONTRIBUTED,),
       ("WITH row, coalesce(t, e) AS live ", "WHERE coalesce(live.syncState,'derived') = 'derived' "), writes=True)
_guard((Q.ENTITIES_EXTRACT_WRITE, Q.CONTRIBUTIONS_WRITE, Q.CONTRIBUTION_CHOICE,
        Q.MENTION_COUNTS_WRITE_USER, Q.MENTION_COUNTS_WRITE_SHARED),
       (" WHERE ", "coalesce(e.syncState,'derived') = 'derived' AND "), writes=True)

# A deterministic id may already belong to output from the server's own
# flush. Do not replace or prune that output when processing a local append.
_statement = "coalesce(s.syncState,'derived') = 'derived' AND "
_guard((Q.FACTS_WRITE, Q.DECISIONS_WRITE, Q.PREFERENCES_WRITE), (" WHERE ", _statement), writes=True)
_guard((Q.DISTILLED_STATEMENTS_PRUNE_EXCEPT_PROPERTIES, Q.PROPERTY_FACTS_PRUNE),
       ("MATCH (s:Statement)-[:EXTRACTED_FROM]->(m) WHERE ", _statement), writes=True)
_guard((Q.CORROBORATE_STATEMENTS,), (" WHERE ", _statement),
       ("MATCH (p:Statement {space:s.space}) WHERE ", "coalesce(p.syncState,'derived') = 'derived' AND "), writes=True)
_guard((Q.OBSERVATION_WRITE, Q.OBSERVATIONS_DELETE),
       (" WHERE ", "coalesce(o.syncState,'derived') = 'derived' AND "), writes=True)
_guard((Q.REFLECTION_WRITE, Q.USER_REFLECTION_WRITE, Q.USER_REFLECTIONS_DELETE,
        Q.USER_REFLECTION_GROUNDING_CLEAR, Q.USER_REFLECTION_GROUNDED_IN_REFLECTIONS,
        Q.USER_REFLECTION_GROUNDED_IN_OBSERVATIONS, Q.AGENT_REFLECTION_GROUNDING),
       (" WHERE ", "coalesce(r.syncState,'derived') = 'derived' AND "), writes=True)
_guard((Q.REFLECTIONS_SUPERSEDE,), (" WHERE ", "coalesce(x.syncState,'derived') = 'derived' AND "), writes=True)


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
