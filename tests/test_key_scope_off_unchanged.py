"""With `extract.key_scope = "user"` (the default; ADR 0154) on a store that holds no conversation
key, every statement, parameter and model request the library sends is byte-identical to what it
sends with no conversation-scoped key support at all.

The recording in `fixtures/key_scope_off_unchanged.json` was made by `record()` below:
`NAM_RECORD_KEY_SCOPE_FIXTURE=1 uv run pytest tests/test_key_scope_off_unchanged.py` rewrites the
entry of each backend it runs on. Do not rewrite the recording to make this test pass: a
difference is a change in what the library does with the switch off. Every model is a scripted
fake; none is called.

The script: extraction on the schema-free path and on the schema path with `extract.properties`
and `resolve.properties`; resolution with the judge off and on, including a held same-words pair,
a property-qualified split and a re-examined pending pair; `add_entity` of a name extraction also
wrote; `context()` with `context.entities`, `context.entity_leg` and `context.anchor_names`;
`forget` of a conversation. Each scenario runs on a store of its own.

The statements a later change replaced are expected in their current form through the one
translation table, `tests/support/recording_compatibility.py`; every result must still be what
was recorded."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from conftest import DIM, axis, wipe_neo4j
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory.write import runner
from support.recording import RecordingStore, dump, plain
from write_fakes import ScriptedLLM, ent, node, targets
from support.recording_flush import before_leases, stage_claims
from support.recording_compatibility import assert_as_recorded, expected_recording

pytestmark = pytest.mark.w0_exit

FIXTURE = Path(__file__).parent / "fixtures" / "key_scope_off_unchanged.json"
T0 = datetime(2026, 4, 6, 9, 0, tzinfo=timezone.utc)
MODEL = "fake-model"
BASE = MemoryConfig(embedding=EmbeddingConfig(model="fixed-embedder", dimensions=DIM)).with_values(
    {"flush.concurrency": 1})
RESOLVE = BASE.with_values({"extract.enabled": True, "resolve.enabled": True})
JUDGE = RESOLVE.with_values({"resolve.judge": True})
PROPERTIES = JUDGE.with_values({"extract.schema": "general", "extract.properties": True, "resolve.properties": True})
READ = BASE.with_values({"context.assemble": True, "context.entities": True, "context.entity_leg": True,
                         "context.anchor_names": True})
# The values conversation keys (ADR 0154) add; absent from the recording, at their defaults now.
NEW_VALUES = {"extract.key_scope": "user", "resolve.same_name_prompt": "same-name-v1", "resolve.same_name_reopen": 2}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def tilted(i: int, cos: float) -> list[float]:
    vector = [0.0] * DIM
    vector[i], vector[i + 1] = cos, math.sqrt(1 - cos * cos)
    return vector


class Names:
    """Each named text its chosen vector; every other text a vector of its own, from its hash, so that
    no two texts tie in a vector search (Neo4j breaks ties in an order of its own)."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table

    def embed_query(self, text: str) -> list[float]:
        if text in self.table:
            return self.table[text]
        digest = hashlib.sha256(text.encode()).digest()
        return [(b - 127.5) / 127.5 for b in digest[:DIM]]


NAMES = Names({
    "Maria Lopez": axis(0), "Maria López": tilted(0, 0.999),  # same words: merged without the judge
    "Lisbon": axis(2), "Lisboa": tilted(2, 0.7),  # the review band
    "Maria Garcia": axis(4), "Mario Garcia": tilted(4, 0.999),  # at auto_merge, different words: held
    "Bob Jones": axis(0), "Robert Jones": axis(3),
})
SCHEMA_FREE = (("Ana Silva", "person", "a cousin of the user"), ("Lisbon", "location", None),
               ("Lisboa", "location", "a sunny city"), ("Maria Lopez", "person", "the user's dentist"),
               ("Maria López", "person", None), ("Maria Garcia", "person", "runs the bakery"),
               ("Mario Garcia", "person", "fixed the car"))
CONVERSATIONS = {
    "c1": ["Ana Silva moved to Lisbon last spring.", "Maria Lopez is my dentist.", "Maria Garcia runs the bakery."],
    "c2": ["Ana Silva says Lisboa is sunny.", "Maria López moved her office.", "Mario Garcia fixed the car."],
}
LATER = {"c3": ["Lisboa again, with Ana Silva and Mario Garcia."]}
PROPERTY_CONVERSATIONS = {
    "c1": ["John Smith was born on 1980-01-01.", "Bob Jones wrote from bob@example.com."],
    "c2": ["John Smith, born 1991-02-02, called.", "Robert Jones, Bob@Example.com, called."],
    "c3": ["John Smith phoned.", "Ana Silva sent a card."],
}


def schema_free(text: str) -> str:
    found = [ent(n, t, d) for n, t, d in SCHEMA_FREE if n in text]
    return json.dumps({"entities": found, "relations": [{"source": "Ana Silva", "target": "Lisbon", "type": "LIVES_IN"}]
                       if "Ana Silva moved" in text else []})


GRAPH_RULES = (("born on 1980", "Person", "John Smith", {"date_of_birth": "1980-01-01"}),
               ("born 1991", "Person", "John Smith", {"date_of_birth": "1991-02-02"}),
               ("phoned", "Person", "John Smith", {}),
               ("bob@example.com", "Person", "Bob Jones", {"email": "bob@example.com"}),
               ("Bob@Example.com", "Person", "Robert Jones", {"email": "Bob@Example.com"}),
               ("card", "Person", "Ana Silva", {}))


def graph(text: str) -> str:
    nodes = []
    for _, _, body in targets(text):
        for trigger, label, name, props in GRAPH_RULES:
            if trigger in body:
                nodes.append(node(str(len(nodes)), label, name=name, **props))
    return json.dumps({"nodes": nodes, "relationships": []})


def judge(content: str) -> str:
    """'no' at 0.6 (pending) for the Garcia pair, 'yes' at 0.9 for the Lisbon pair, else 'no' at 0.6."""
    if "Lisbo" in content:
        return json.dumps({"same": "yes", "confidence": 0.9})
    return json.dumps({"same": "no", "confidence": 0.6})


def llm(answer: Callable[[str], str]) -> ScriptedLLM:
    return ScriptedLLM(answer, model_name=MODEL, by_format={"Judgement": judge})


def _requests(model: ScriptedLLM) -> list[Any]:
    sent = [{"format": getattr(f, "__name__", None), "messages": call} for call, f in zip(model.calls, model.formats)]
    return sorted(sent, key=lambda r: json.dumps(r, sort_keys=True))


def _report(result: Any) -> Any:
    return [[r.stage, r.windows, r.model_calls, r.written, r.dropped, list(r.failed), list(r.notes)]
            for r in result.stages]


def _values(config: MemoryConfig) -> dict[str, Any]:
    """The extract and resolve values, as a snapshot key holds them."""
    return {k: v for k, v in config.to_dict().items() if k.startswith(("extract.", "resolve."))}


async def _cursors(backend: Any) -> list[Any]:
    rows = await backend.read("MATCH (p:PipelineMeta) WHERE p.prompt IS NOT NULL RETURN p.id AS id, p.prompt AS prompt "
                              "ORDER BY id", {})
    return [[r["id"], r["prompt"]] for r in rows]


async def _say(memory: Memory, user: str, conversation: str, texts: list[str], minute: int) -> int:
    rows = []
    for text in texts:
        rows.append({"id": f"{conversation}-m{minute}", "role": "user", "content": text,
                     "created_at": T0 + timedelta(minutes=minute)})
        minute += 1
    await memory.remember(Scope(user, conversation_id=conversation), rows)
    return minute


async def _fresh(store: Any, tmp_path: Path, name: str) -> Any:
    if isinstance(store, Neo4jStore):
        await wipe_neo4j(store)
        return store
    return await RelateStore.open(tmp_path / f"{name}.rl")


async def _scenario(backend: Any, config: MemoryConfig, answer: Callable[[str], str], conversations: dict[str, list[str]],
                    later: dict[str, list[str]] | None, *, explicit: bool, read: bool) -> dict[str, Any]:
    """Two flushes around an optional `add_entity`, then the entity reads and `forget` of c1."""
    ticks = iter(range(100000))

    def clock() -> datetime:
        return T0 + timedelta(seconds=next(ticks))

    store = RecordingStore(backend)
    model = llm(answer)
    memory = Memory(store, NAMES, config, llm=model, clock=clock)
    await memory.setup()
    store.calls.clear()  # setup() polls index state on Neo4j, a different number of times per run
    out: dict[str, Any] = {"values": plain(_values(config))}
    minute = 0
    for conversation, texts in conversations.items():
        minute = await _say(memory, "u1", conversation, texts, minute)
    memory._forget.now = lambda: T0  # lease checks must not advance the recording's ticking data clock
    first = await memory.flush()
    store.calls[:] = before_leases(store.calls, stage_claims("extract resolve", "c1 c2"))
    out["flush-1"] = plain({"calls": store.calls, "requests": _requests(model), "reports": _report(first),
                            "cursors": await _cursors(backend)})
    if explicit:
        store.calls.clear()
        entity = await memory.long_term.add_entity(Scope("u1", conversation_id="c1"), "Ana Silva", "person",
                                                   description="my cousin")
        out["add_entity"] = plain({"calls": store.calls, "id": entity.id})
    for conversation, texts in (later or {}).items():
        minute = await _say(memory, "u1", conversation, texts, minute)
    store.calls.clear()
    model.calls.clear()
    model.formats.clear()
    second = await memory.flush()
    store.calls[:] = before_leases(store.calls, stage_claims("extract resolve", "c3"))
    out["flush-2"] = plain({"calls": store.calls, "requests": _requests(model), "reports": _report(second),
                            "cursors": await _cursors(backend)})
    if read:
        reader = Memory(store, NAMES, READ, clock=clock, read_only=True)
        for label, query in (("ana", "Where does Ana Silva live?"), ("lisbon", "What about Lisboa and Maria Lopez?")):
            store.calls.clear()
            context = await reader.context(query, Scope("u1"))
            out[f"context/{label}"] = plain({"calls": store.calls, "text": context.text, "tokens": context.tokens,
                                             "legs": [[l.kind, l.leg, l.status, l.hits] for l in context.legs]})
    out["before_forget"] = await dump(backend)
    store.calls.clear()
    await memory.forget(Scope("u1", conversation_id="c1"))
    out["forget"] = plain({"calls": store.calls})
    out["after_forget"] = await dump(backend)
    return out


async def record(store: Any, tmp_path: Path, monkeypatch: Any) -> dict[str, Any]:
    import neo4j_agent_memory.keys as keys_module

    counter = iter(range(10000))
    monkeypatch.setattr(keys_module, "new_origin", lambda: "store:recorded")
    monkeypatch.setattr(keys_module, "new_id", lambda: f"fixed-{next(counter):04d}")
    scenarios = {
        "schema-free/judge-off": (RESOLVE, schema_free, CONVERSATIONS, LATER, True, True),
        "schema-free/judge-on": (JUDGE, schema_free, CONVERSATIONS, LATER, True, True),
        "properties/judge-on": (PROPERTIES, graph, {c: PROPERTY_CONVERSATIONS[c] for c in ("c1", "c2")},
                                {"c3": PROPERTY_CONVERSATIONS["c3"]}, True, False),
    }
    out: dict[str, Any] = {}
    for name, (config, answer, conversations, later, explicit, read) in scenarios.items():
        backend = await _fresh(store, tmp_path, name.replace("/", "-"))
        try:
            recorded = await _scenario(backend, config, answer, conversations, later, explicit=explicit, read=read)
        finally:
            if backend is not store:
                await backend.close()
        for part, value in recorded.items():
            out[f"{name}/{part}"] = value
    return out


def _without_new_values(recording: dict[str, Any]) -> dict[str, Any]:
    """The recording with the three values conversation keys add taken out of each `values` entry,
    after checking that each is at its default."""
    out = {}
    for key, value in recording.items():
        if key.endswith("/values"):
            value = dict(value)
            for name, default in NEW_VALUES.items():
                if name in value:
                    assert value.pop(name) == default, (key, name)
        out[key] = value
    return out


async def test_with_user_keys_everything_is_byte_identical_to_the_recording(store, tmp_path, monkeypatch):
    recording = _without_new_values(await record(store, tmp_path, monkeypatch))
    backend = type(store).__name__
    expected = expected_recording("key_scope", FIXTURE, recording, "NAM_RECORD_KEY_SCOPE_FIXTURE", backend)
    assert_as_recorded(recording, expected)
    # The script exercises what it claims: a judge was asked, a pair held, a merge made, a key split.
    flushes = json.dumps({k: v for k, v in expected.items() if "/flush-" in k})
    assert '"Judgement"' in flushes and "held_for_review" in flushes and "merges" in flushes
    assert "split_on_conflict" in flushes and "reviews" in flushes
    assert "date_of_birth=" in json.dumps(expected["properties/judge-on/before_forget"])
