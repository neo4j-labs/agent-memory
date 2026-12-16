"""Additional EXPLAIN targets for agent-enabled reads. Keep parameter values out of statement text."""

from pathlib import Path
import re
from typing import Any, Iterator

from neo4j_agent_memory import _lookup, _slice_queries, _workspace, queries as Q
from neo4j_agent_memory._levels import filters, variant
from neo4j_agent_memory._scope_filter import PENDING_SKILL_JOBS, PERSONAL_ENTITY, SUMMARY_VECTORS, distinct_spaces, vector_label
from neo4j_agent_memory.namespaces.curation import _item_query
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write import curation
from neo4j_agent_memory.spaces import readable
from support.query_catalog import sample_params, statements
from support.run_queries import run_targets
from support.slice_queries import slice_targets
from support.curation_queries import curation_targets


def space_reads() -> dict[str, str]:
    """Queries used by composite reads, and by the namespace reads (which share files with writes)."""
    selected = set("""
        ENTITY_BY_ID ENTITIES_BY_NAME RELATED_ENTITIES TRACE_GET TOOL_STATS TRACES_LIST TRACE_STEPS
        CONVERSATION_GET CONVERSATIONS_LIST CONVERSATION_MESSAGES CONVERSATION_RECENT_MESSAGES
        RETENTION_LIST RETENTION_OF_OBSERVATIONS RETENTION_OF_STATEMENTS RETENTION_OF_MESSAGES
        RECENCY_REFERENCE_USER RECENCY_REFERENCE_SHARED GdsGraph.PROJECT_USER_GRAPH GdsGraph.PAGERANK_STREAM
    """.split())
    for module in ("context", "search", "_trace_search", "recall", "summaries", "graph_legs", "supersession"):
        text = Path(Q.__file__).with_name(module + ".py").read_text()
        selected.update(re.findall(r"\bQ\.(\w+)", text))
    return {**SUMMARY_VECTORS, **{name: query for name, query in statements().items()
            if re.split(r"[\[(]", name)[0] in selected}}


def space_targets() -> Iterator[tuple[str, str, str, dict[str, Any]]]:
    """Every distinct text. Wildcards use two sample keys and all scope values are parameters."""
    yield from run_targets()
    yield from slice_targets()
    yield from curation_targets()
    yield "REVIEW_MIGRATION", "as written", Q.REVIEW_MIGRATION, {"skip": 0, "limit": 100}
    for i, label in enumerate(_workspace._INVENTORY):
        yield "WORKSPACE_LABEL_COUNT", label, _workspace._LABEL_COUNT[label], {}
        yield "WORKSPACE_LABEL_LINKS", label, _workspace._LABEL_LINKS[label], {
            "earlier": list(_workspace._INVENTORY[:i]), "owned": list(_workspace._INVENTORY),
        }
    wipe_params = {"keep": list(_workspace._RETAIN), "size": 2}
    for label, match in _workspace._WIPE_MATCH.items():
        yield "WORKSPACE_WIPE", label, match + "DETACH DELETE n RETURN count(*) AS total", wipe_params
        yield "WORKSPACE_WIPE_READ", label, match + "RETURN count(n) AS total", wipe_params
        yield "WORKSPACE_WIPE_DELETE", label, match + "DETACH DELETE n", wipe_params
    for agent in (None, "a"):
        yield "PENDING_SKILL_JOBS", "agent" if agent else "workspace", PENDING_SKILL_JOBS, {"agentId": agent}
    yield "CLAIM_SKILL_JOB", "as written", Q.WorkbenchSkills.CLAIM, {"id": "job1", "agentId": "a"}
    yield "CHECK_SKILL_TRACES", "as written", Q.WorkbenchSkills.CHECK_TRACES, {
        "sources": [{"id": "u1-c1-t0", "conversationId": "u1-c1", "userId": "u1"}], "agentId": "a", "workspace": False,
    }
    yield "GUARD_ERASURE_JOBS", "as written", curation._GUARD_JOBS, {
        "jobs": [{"id": "forget:u1", "generation": 0, "erasedAt": None}],
    }
    for name in ("EXISTING", "RECORD", "OUTCOME", "READ", "LINKS"):
        text = getattr(Q.PlacedDecision, name)
        yield f"PLACED_DECISION_{name}", "as written", text, sample_params(name, text, {"personalSpace": "user:u1"})
    for name in ("CORROBORATE_STATEMENTS", "ENTITY_CONTRIBUTIONS", "CONTRIBUTIONS_WRITE", "CONTRIBUTION_ENTITIES",
                 "CONTRIBUTIONS_DELETE", "CONTRIBUTION_CHOICE", "UNSUPPORTED_ENTITY_DELETE"):
        text = getattr(Q, name)
        yield name, "as written", text, sample_params(name, text)
    yield "PERSONAL_ENTITY", "levels", PERSONAL_ENTITY, {"userId": "u1", "space": "user:u1"}
    for label in _slice_queries.TEAM_LABELS:
        yield f"DISTINCT_SPACES[{label}]", "levels", distinct_spaces(label), {"prefix": "team:"}
    for name in ("HELD", "SKILL_VERSION", "CONTRIBUTION"):
        text = getattr(_lookup, name)
        yield f"LOOKUP_{name}", "as written", text, sample_params(name, text)
    for label in (*_lookup.MEMORY_LABELS, "MemoryRevision"):
        text = _lookup.heads(label)
        yield f"LOOKUP_HEADS[{label}]", "as written", text, sample_params("heads", text)
    seen = set()
    for shape, scope in (
        ("user-agent", Scope("u1", "u1-c1", agent_id="a")),
        ("team", Scope("u1", agent_id="a", team_id="t")),
        ("user", Scope("u1")),
        ("agent", Scope.agent("a")),
        ("workspace", Scope.workspace()),
        ("pending", Scope.workspace()),
        ("org", Scope("")),
    ):
        def visibility(*, curated=False):
            excluded = {"u3"} if shape == "pending" else set()
            return filters(readable(scope), excluded, scope.conversation_id, curated=curated)

        def emit(name, text, args):
            if text not in seen:
                seen.add(text)
                yield name, f"levels-{shape}", text, sample_params(name, text, args)

        f = visibility()
        yield from emit("LOOKUP_EMPTY_HEAD", _lookup.empty_head(f), f.params)
        for label in _lookup.MEMORY_LABELS:
            f = visibility()
            if not f.keys[label]:
                continue
            yield from emit(f"LOOKUP[{label}]", _lookup.match(label, f), f.params)
            if label != "Skill":
                yield from emit(f"CONTEXT_CONFLICT[{label}]", _lookup.conflicts(label, f), f.params)
        for label in ("Statement", "Observation", "Reflection"):
            f = visibility(curated=True)
            if f.keys[label]:
                yield from emit(f"CURATION_ITEMS[{label}]", _item_query(label, f), f.params)
        for label in ("Message", "Observation", "Reflection"):
            f = visibility()
            if not f.keys[label]:
                continue
            yield from emit(f"VISIBLE_IDS[{label}]", f.visible_ids(label), f.params)
        for name, query in space_reads().items():
            f = visibility()
            keys = ()
            if label := vector_label(query):
                keys = tuple(exact for space in f.keys[label] for exact in (
                    (space[:-1] + "1", space[:-1] + "2") if space.endswith(":*") else (space,)))
                if not keys:
                    continue
            text = variant(f, query, keys)
            yield from emit(name, text, f.params)
