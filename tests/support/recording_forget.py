"""Predict erasure calls in the committed compatibility recordings."""

from __future__ import annotations

from typing import Any

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._write_batch import WRITE_GUARD_REASONS
from neo4j_agent_memory.stores.base import abort_on_refusal


_DIRECT_WRITES = frozenset({
    Q.MESSAGES_WRITE, Q.ENTITIES_WRITE, Q.RELATIONSHIPS_WRITE, Q.RELATED_TO_WRITE, Q.FACTS_WRITE,
    Q.PREFERENCES_WRITE, Q.TRACE_WRITE, Q.STEP_WRITE, Q.TOOL_CALL_WRITE, Q.TRACE_COMPLETE,
})


_STEPS_BY_STATEMENT = {step.statement: step for step in Q.user_forget_steps()}


def bounded_forget_statement(statement: str, *, remaining: bool = False) -> str:
    step = _STEPS_BY_STATEMENT[statement]
    return step.remaining if remaining else step.bounded


def job_lookup(user: str | None) -> list[Any]:
    return ["read", Q.FORGET_JOB, {"jobId": f"forget:{user or ''}"}]


def write_guard(ops: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    queries = {cypher for cypher, _ in ops}
    if Q.CURSOR_WRITE in queries:
        cursor = next(params["cursor"] for cypher, params in ops if cypher == Q.CURSOR_WRITE)
        return [job_lookup(cursor["userId"])]
    for cypher, params in ops:
        if cypher in (Q.RELATIONSHIPS_WRITE, Q.RELATED_TO_WRITE) and Q.SAME_AS_UPDATE in queries:
            continue  # the existing resolver guard is already in the historical statement table
        if cypher in _DIRECT_WRITES or (cypher == Q.DELETE_SCOPE_SKILL_STEPS and params.get("conversationId") is not None):
            return [job_lookup(params["userId"])]
    return []


def outcome_admission(calls: list[Any]) -> list[Any]:
    """An outcome pass with work loads pending erase jobs before its first unit."""
    from support.recording_flush import _recorded_call

    out = []
    selecting = False
    for item in calls:
        call = _recorded_call(item)
        if call is not None:
            _, ops = call
            queries = {cypher for cypher, _ in ops}
            if Q.OUTCOME_TRACES in queries:
                selecting = True
            elif selecting and queries.intersection({Q.OUTCOME_TRACE_STEPS, Q.PENDING_MESSAGES,
                                                       Q.OUTCOME_TRACE_WRITE, Q.OUTCOME_CONVERSATION_WRITE}):
                # Recheck the four outcome selection queries under the claims.
                selected = out[-4:]
                assert [item[1] for item in selected] == [Q.OUTCOME_TRACES, Q.OUTCOME_CONVERSATION_COUNTS,
                                                          Q.OUTCOME_CONVERSATIONS, Q.OUTCOME_CONVERSATIONS_THROUGH]
                out.append(["read", Q.FORGET_JOBS, {}])
                out.extend(selected)
                selecting = False
        out.append(item)
    return out


def erasure_calls(items: list[Any]) -> list[Any]:
    """The three recordings erase one run at a time and have no shared dependents."""
    if len(items) == 2 and isinstance(items[0], str):
        query, params = items
        if query == "write_batch" and len(params) == 1 and params[0][0] == Q.FORGET_JOB_START_REQUEST:
            # ADR 0479. RecordingStore has only the four required methods.
            guard = abort_on_refusal(Q.FORGET_PUBLICATION_GUARD, ("publishing",))
            return [query, [[guard, {"jobId": params[0][1]["jobId"]}], *params]]
        if query.startswith("MATCH (m:Message) WHERE m.conversationId IN $runs AND ($message IS NULL"):
            [run] = params["runs"]
            return [Q.ERASE_RELATION_SOURCES["run"], {"run": run, "message": None}]
        if query == Q.ERASE_SETS.replace(" + 1", "+1"):
            return [Q.ERASE_SETS, params]

    out = []
    runs = Q.ERASE_LEVEL_RUNS_USER.replace("WHERE $message IS NULL OR s.id IN $drawnSummaries ", "")
    calls = iter(items)
    for call in calls:
        if isinstance(call, list) and call[:1] == ["read"]:
            # These runs have neither earlier revisions nor community summaries.
            if call[1].startswith("MATCH (s:Statement)-[:GROUNDED_IN|EXTRACTED_FROM]->(x)"):
                out.append(["read", Q.FORGET_CONVERSATION_HISTORY, call[2]])
            if call[1].endswith("RETURN DISTINCT x.identifier AS identifier, x.space AS space"):
                out.extend([call, ["read", Q.CLEAR_SCOPE_COMMUNITY_TARGETS, {**call[2], "rows": []}]])
                continue
        if not isinstance(call, list) or call[:2] != ["read", runs]:
            out.append(call)
            continue
        out.append(["read", Q.ERASE_LEVEL_RUNS_USER, {**call[2], "drawnSummaries": []}])
        entities, statements, reflections, skills, heads = [next(calls) for _ in range(5)]
        assert entities[1].startswith("MATCH (e:Entity {space:'org:'}) OPTIONAL MATCH")
        for old, label in zip((statements, reflections, skills), ("Statement", "Reflection", "Skill")):
            assert old[1].startswith(f"MATCH (n:{label}) WHERE n.identifier IS NOT NULL")
        assert heads[1].startswith("MATCH (r:MemoryRevision) WHERE r.emptied=true")
        [run] = entities[2]["runs"]
        user = entities[2]["user"]
        source = {"run": run, "message": None}
        attribution = {"user": user, "run": None if entities[2]["whole"] else run}
        out.append(["read", Q.ERASE_USER_CONTRIBUTIONS, attribution])
        out.append(["read", Q.ERASE_ENTITY_KEYS["run"], source])
        out.append(["read", Q.ERASE_USER_RELATIONS, attribution])
        for query in (*Q.ERASE_STATEMENTS.values(), Q.ERASE_REFLECTIONS, Q.ERASE_SKILLS):
            out.append(["read", query, {**source, "ids": []}])
        out.append(["read", Q.ERASE_DIRECT, {"run": run}])
        routes = [("conversationId", run)]
        if entities[2]["whole"]:
            out.extend(["read", query, {"user": user}] for query in (Q.ERASE_BOUND, Q.ERASE_PREVIOUS))
            routes.extend([("space", "user:" + user), ("boundUserId", user), ("userId", user)])
        out.extend(["read", Q.ERASE_EMPTY_HEADS[field], {"id": value}] for field, value in routes)
    return out


def add_erasure_guards(recording: dict) -> None:
    """ADR 0472. Derive the conversation precondition from each recorded pre-deletion dump."""
    def insert(calls, nodes):
        found = next(i for i, call in enumerate(calls) if call[:2] == ["read", Q.FORGET_CONVERSATION_FOUND])
        scope = calls[found][2]
        run = scope["conversationId"]
        stages = ("distill", "extract", "resolve", "reconcile", "summarize", "outcome")
        ids = [f"stage:{stage}:{run}" for stage in stages]
        params = {"cursorIds": ids, "conversationId": run, "userId": scope["userId"]}
        progress = sorted((node["props"] for node in nodes if node["props"].get("id") in ids), key=lambda p: p["id"])
        checkpoints = [dict(id=p["id"], position=p["throughIndex"], last=p["throughId"],
                            total=p["throughCount"], state="") for p in progress]
        batch = next(call[1] for call in calls[found:] if call[0] == "write_batch")
        calls.insert(found, ["read", Q.ERASE_PROGRESS, params])
        batch.insert(1, [abort_on_refusal(Q.ERASE_PROGRESS_GUARD, WRITE_GUARD_REASONS),
                         {**params, "stageProgress": checkpoints}])

    if "before_delete" in recording:
        insert(recording["calls"], recording["before_delete"]["nodes"])
    for key in recording:
        if key.endswith("/before_forget"):
            insert(recording[key.removesuffix("/before_forget") + "/forget"]["calls"], recording[key]["nodes"])
