"""Run how-to/migrate-from-0-8.adoc's steps with 1.0 on a database 0.8 wrote, and check each claim. Run by ../from_0_8.sh.

    python read_with_1_0.py refuse URI PASSWORD            1.0 refuses the database and leaves it unchanged
    python read_with_1_0.py copy URI PASSWORD NEW_URI      the page's copy, twice, into Relate and into a new Neo4j database
    python read_with_1_0.py empty URI PASSWORD             a database that 0.8 only connected to
"""

import asyncio
import json
import re
import sys
import tempfile
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

from neo4j_agent_memory import Memory, MemoryConfig, SchemaError, Scope, migrate
from neo4j_agent_memory.stores import Neo4jStore, RelateStore

PAGE = Path(__file__).resolve().parents[3] / "docs/modules/ROOT/examples/migrate-from-0-8/copy_messages.py"
ALICE = Scope("alice")
failed = []


def check(what: str, ok: bool, seen: object = "") -> None:
    print("ok  " if ok else "FAIL", what, "" if ok else f"| {seen}")
    if not ok:
        failed.append(what)


def page_copy() -> dict:
    """The query and the copy function exactly as the page shows them."""
    source = PAGE.read_text(encoding="utf-8")
    shown = "".join(re.search(rf"# tag::{tag}\[\]\n(.*?)# end::{tag}\[\]", source, re.S)[1] for tag in ("read", "copy"))
    names = {"json": json, "groupby": groupby, "Memory": Memory, "Scope": Scope}
    exec(compile(shown, str(PAGE), "exec"), names)
    return names


async def fingerprint(store) -> str:
    """Everything in the database: nodes, relationships, indexes and constraints."""
    return json.dumps([await store.read(query, {}) for query in (
        "MATCH (n) RETURN elementId(n) AS id, labels(n) AS labels, properties(n) AS props ORDER BY id",
        "MATCH (a)-[r]->(b) RETURN elementId(r) AS id, type(r) AS type, elementId(a) AS a, elementId(b) AS b, "
        "properties(r) AS props ORDER BY id",
        "SHOW INDEXES YIELD name RETURN name ORDER BY name",
        "SHOW CONSTRAINTS YIELD name RETURN name ORDER BY name",
    )], default=str, sort_keys=True)


async def refuse(uri: str, password: str) -> None:
    store = Neo4jStore.connect(uri, ("neo4j", password))
    memory = Memory(store)
    message = [{"role": "user", "content": "Hello"}]
    calls = {
        "setup()": memory.setup,
        "migrate()": lambda: migrate(store, MemoryConfig()),
        "remember()": lambda: memory.remember(Scope("alice", conversation_id="new"), message),
    }
    try:
        before = await fingerprint(store)
        for name, call in calls.items():
            try:
                await call()
                check(f"{name} is refused", False, "no error")
            except SchemaError as error:
                check(f"{name} is refused: {error}", True)
        check("the database is unchanged", await fingerprint(store) == before)
    finally:
        await memory.close()


async def copy_the_rest(source, memory: Memory) -> None:
    """Entities, preferences, facts and traces, as the page's list says."""
    async def every(pattern: str, **params) -> list[dict]:
        return [row["x"] for row in await source.read(f"MATCH {pattern}", params)]

    def value(text: str | None):
        return json.loads(text) if text else None

    for e in await every("(e:Entity) RETURN properties(e) AS x"):
        await memory.long_term.add_entity(ALICE, e["name"], e["type"], description=e.get("description"))
    for p in await every("(p:Preference) RETURN properties(p) AS x"):
        await memory.long_term.add_preference(ALICE, p["category"], p["preference"], context=p.get("context"), statement_id=p["id"])
    for f in await every("(f:Fact) RETURN properties(f) AS x"):
        await memory.long_term.add_fact(ALICE, f["subject"], f["predicate"], f["object"], statement_id=f["id"])
    for t in await every("(t:ReasoningTrace) RETURN properties(t) AS x"):
        scope = Scope("alice", conversation_id=f"alice:{t['session_id']}")
        await memory.reasoning.start_trace(scope, t["task"], trace_id=t["id"], started_at=t["started_at"])
        for s in await every("(:ReasoningTrace {id: $id})--(s:ReasoningStep) RETURN properties(s) AS x ORDER BY s.step_number", id=t["id"]):
            await memory.reasoning.add_step(scope, t["id"], thought=s.get("thought"), action=s.get("action"),
                                            observation=s.get("observation"), step_id=s["id"], created_at=s["timestamp"])
            for c in await every("(:ReasoningStep {id: $id})-[:USES_TOOL]->(c:ToolCall) RETURN properties(c) AS x", id=s["id"]):
                await memory.reasoning.record_tool_call(
                    scope, s["id"], c["tool_name"], value(c["arguments"]), result=value(c.get("result")), status=c["status"],
                    duration_ms=c.get("duration_ms"), tool_call_id=c["id"], created_at=c["timestamp"])
        await memory.reasoning.complete_trace(scope, t["id"], outcome=t.get("outcome"), success=t.get("success"),
                                              completed_at=t["completed_at"])


async def stored(memory: Memory) -> dict:
    messages = {}
    for user in ("alice", "bob", "shared-0-8"):
        for conversation in await memory.short_term.list_sessions(Scope(user)):
            full = await memory.short_term.get_conversation(Scope(user, conversation_id=conversation.id))
            for m in full.messages:
                messages[m.id] = (conversation.id, m.role, m.content, m.created_at.isoformat(), json.dumps(m.metadata, sort_keys=True))
    traces = [await memory.reasoning.get_trace_with_steps(ALICE, t.id) for t in await memory.reasoning.list_traces(ALICE)]
    counts = await memory.store.read("MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n ORDER BY label", {})
    return {"messages": messages, "traces": [repr(trace) for trace in traces], "counts": counts}


async def copy(uri: str, password: str, new_uri: str) -> None:
    page = page_copy()
    source = Neo4jStore.connect(uri, ("neo4j", password))
    try:
        before = await fingerprint(source)
        want = {
            row["id"]: (f"{row['user'] or 'shared-0-8'}:{row['session']}", row["role"], row["content"], row["said_at"].isoformat(),
                        json.dumps(json.loads(row["metadata"] or "{}"), sort_keys=True))
            for row in await source.read(page["READ_0_8"], {})
        }
        written = (await source.read("MATCH (m:Message) RETURN count(m) AS n", {}))[0]["n"]
        check(f"the page's query reads every message, {written}", len(want) == written > 0, len(want))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            stores = {"Relate": RelateStore(Path(folder) / "memory.rl"), "Neo4j": Neo4jStore.connect(new_uri, ("neo4j", password))}
            for name, store in stores.items():
                memory = Memory(store)
                try:
                    await memory.setup()
                    runs = []
                    for _ in range(2):
                        await page["copy_conversations"](source, memory, default_user="shared-0-8")
                        await copy_the_rest(source, memory)
                        runs.append(await stored(memory))
                    got, traces = runs[0]["messages"], runs[0]["traces"]
                    check(f"{name}: each message keeps its id, role, text, time and metadata", got == want,
                          {key: (want.get(key), got.get(key)) for key in {*want, *got} if want.get(key) != got.get(key)})
                    check(f"{name}: copying again changes nothing", runs[0] == runs[1], runs)
                    parts = ("Find a hotel", "Search near the river", "hotel_search", "Casa do Rio", "$180 a night", "Booked")
                    check(f"{name}: the trace arrives whole", len(traces) == 1 and all(part in traces[0] for part in parts), traces)
                    hits = (await memory.search("window seats", ALICE)).hits
                    check(f"{name}: search finds the preference", any("window" in str(hit.item) for hit in hits), hits)
                    entity = await memory.long_term.get_entity_by_name(ALICE, "Lisbon")
                    check(f"{name}: the entity keeps its description", bool(entity) and entity.description == "Capital of Portugal", entity)
                finally:
                    await memory.close()
        check("the 0.8 database is unchanged", await fingerprint(source) == before)
    finally:
        await source.close()


async def empty(uri: str, password: str) -> None:
    store = Neo4jStore.connect(uri, ("neo4j", password))
    memory = Memory(store)

    async def indexes() -> set[str]:
        return {row["name"] for row in await store.read("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name", {})}

    try:
        old = await indexes()
        labels = [row["labels"] for row in await store.read("MATCH (n) RETURN labels(n) AS labels", {})]
        check(f"connecting 0.8 leaves {len(old)} indexes and two SchemaMigration nodes",
              bool(old) and labels == [["SchemaMigration"]] * 2, labels)
        try:
            await memory.setup()
            check("setup() is refused", False, "no error")
        except SchemaError:
            check("setup() is refused", True)
        await store.write("MATCH (n:SchemaMigration) DELETE n", {})
        status = await memory.setup()
        check("with the two nodes deleted, the first setup() returns", status.action == "created", status)
        check("0.8's indexes are still there", old <= await indexes(), old - await indexes())
        try:
            await memory.setup()
            check("the next setup() is refused", False, "no error: change the page")
        except SchemaError as error:
            check(f"the next setup() is refused: {error}", "missing indexes" in str(error), error)
    finally:
        await memory.close()


print("neo4j-agent-memory", version("neo4j-agent-memory"), sys.argv[1])
asyncio.run({"refuse": refuse, "copy": copy, "empty": empty}[sys.argv[1]](*sys.argv[2:]))
sys.exit(bool(failed))
