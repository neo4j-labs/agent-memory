"""With `extract.properties` and `resolve.properties` off (the defaults), the write stages send the
same statements with the same parameters, and leave the same store, as with plain extraction and
resolution.

The recording in `fixtures/write_stages_unchanged.json` was made by `record()` below:
`NAM_RECORD_WRITE_FIXTURE=1 uv run pytest tests/test_write_properties_off.py` rewrites it. Do not
rewrite it to make this test pass: a difference is a change in what the write stages do with the
property values off. Every model is a scripted fake; none is called.

The recording was made with the judge's prompt `judge-v1`; the value is set here so the fixture
still pins the write stages with property resolution off, and
`test_the_default_judge_prompt_is_judge_v2` below pins that the default differs from it by the
prompt alone.

The statements a later change replaced are expected in their current form through the one
translation table, `tests/support/recording_compatibility.py`; every result must still be what
was recorded."""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from conftest import DIM, axis, wipe_neo4j
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from neo4j_agent_memory.write import runner
from support.recording import RecordingStore, dump, plain
from write_fakes import ScriptedLLM, distill_reply, edge, ent, judge_reply, node, rel
from support.recording_flush import before_leases, stage_claims
from support.recording_compatibility import translate
from support.recording_identity import normalise_minted

pytestmark = pytest.mark.w0_exit

FIXTURE = Path(__file__).parent / "fixtures" / "write_stages_unchanged.json"
T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
MODEL = "fake-model"
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
# The recording was made with the judge's prompt `judge-v1`, before ADR 0121 made `judge-v2`
# the default; the value is set here so that the fixture still pins the write stages with
# property resolution off, and `test_the_default_judge_prompt_is_judge_v2` below pins that the
# default differs from it by the prompt alone.
STAGES = {"distill.enabled": True, "distill.model": MODEL, "extract.enabled": True, "extract.model": MODEL,
          "resolve.enabled": True, "resolve.judge": True, "resolve.model": MODEL, "resolve.prompt": "judge-v1"}
CONFIGS = {
    "schema_free": BASE.with_values(STAGES),
    "general": BASE.with_values({**STAGES, "extract.schema": "general"}),
}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


def tilted(i: int, cos: float) -> list[float]:
    vector = [0.0] * DIM
    vector[i], vector[i + 1] = cos, math.sqrt(1 - cos * cos)
    return vector


# Close pairs: one that merges (same words once folded) and one held for the judge.
TABLE = {"Maria Lopez": axis(0), "Maria López": tilted(0, 0.999), "Jon Smith": axis(2), "John Smith": tilted(2, 0.99)}


class Names:
    def embed_query(self, text: str) -> list[float]:
        return TABLE.get(text, axis(len(text) % DIM, tilt=0.2))


NAMES = [("Maria Lopez", "Person"), ("Maria López", "Person"), ("Jon Smith", "Person"), ("John Smith", "Person"),
         ("Lisbon", "Location"), ("Acme", "Organization")]


def extracted(text: str) -> str:
    found = [ent(n, label.lower(), description=f"{n} is mentioned.") for n, label in NAMES if n in text]
    relations = [rel(a["name"], "Lisbon", "LIVES_IN") for a in found if a["type"] == "person" and "Lisbon" in text]
    return json.dumps({"entities": [ent("user"), *found], "relations": [*relations, rel("user", found[0]["name"], "KNOWS")]
                       if found else relations})


def graph(text: str) -> str:
    """neo4j-graphrag's JSON graph, with an extra property the general ontology does not declare."""
    found = [(str(i), n, label) for i, (n, label) in enumerate(NAMES, start=1) if n in text]
    nodes = [node("0", "Person", name="user")] + [node(i, label, name=n, description=f"{n} is mentioned.", age=40)
                                                  for i, n, label in found]
    edges = [edge(i, j, "LIVES_IN") for i, _, label in found if label == "Person"
             for j, m, _ in found if m == "Lisbon"]
    edges += [edge("0", i, "KNOWS") for i, _, label in found if label == "Person"]
    return json.dumps({"nodes": nodes, "relationships": edges})


def llm() -> ScriptedLLM:
    return ScriptedLLM(graph, model_name=MODEL, by_format={
        "Distilled": lambda content: distill_reply(content.split("\n\n", 1)[1]),
        "Extracted": extracted,
        "Judgement": judge_reply("no", 0.6),
    })


CONVERSATIONS = {
    ("u1", "c1"): ["Maria Lopez lives in Lisbon.", "Jon Smith called about Acme.", "Nothing to note here."],
    ("u1", "c2"): ["Maria López wrote from Lisbon.", "John Smith joined Acme."],
    ("u2", "c3"): ["Maria Lopez is my neighbour."],
    ("", "c4"): ["Acme opened an office in Lisbon."],
}


async def record(backend: Any, config: MemoryConfig, monkeypatch: Any) -> dict[str, Any]:
    import neo4j_agent_memory.keys as keys_module

    counter = iter(range(1000))
    monkeypatch.setattr(keys_module, "new_origin", lambda: "store:recorded")
    monkeypatch.setattr(keys_module, "new_id", lambda: f"fixed-{next(counter):03d}")
    store = RecordingStore(backend)
    memory = Memory(store, Names(), config, llm=llm(), clock=lambda: CLOCK)
    await memory.setup()
    hour = 0
    for (user, conversation), texts in CONVERSATIONS.items():
        rows = []
        for text in texts:
            rows.append({"id": f"{conversation}-{hour}", "role": "user", "content": text,
                         "created_at": T0 + timedelta(hours=hour)})
            hour += 1
        await memory.remember(Scope(user, conversation_id=conversation), rows)
    store.calls.clear()
    first = await memory.flush()
    second = await memory.flush()
    return plain({
        "calls": before_leases(store.calls, stage_claims("distill extract resolve", "c1 c2 c3 c4")),
        "reports": [[r.stage, r.windows, r.model_calls, r.written, r.dropped, list(r.notes)]
                    for result in (first, second) for r in result.stages],
        "store": await dump(backend),
    })


@asynccontextmanager
async def fresh(store: Any, tmp_path: Any, name: str) -> AsyncIterator[Any]:
    if isinstance(store, Neo4jStore):
        await wipe_neo4j(store)
        yield store
        return
    other = await RelateStore.open(tmp_path / f"{name}.rl")
    try:
        yield other
    finally:
        await other.close()


async def test_write_stages_unchanged_with_property_resolution_off(store, tmp_path, monkeypatch):
    recordings = {}
    for name, config in CONFIGS.items():
        async with fresh(store, tmp_path, name) as target:
            recordings[name] = await record(target, config, monkeypatch)
    if os.environ.get("NAM_RECORD_WRITE_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(recordings, indent=1, sort_keys=True) + "\n")
    expected = translate("write_stages", json.loads(FIXTURE.read_text()))
    recordings, expected = normalise_minted(recordings), normalise_minted(expected)
    for name in CONFIGS:
        assert canonical(recordings[name]["calls"]) == canonical(with_variants(expected[name]["calls"])), (name, "calls")
        for part in ("reports", "store"):
            assert recordings[name][part] == expected[name][part], (name, part)


def with_variants(calls: Any) -> Any:
    """The fixture's calls with the two plain statement queries replaced by the variants that
    leave property facts out, which distillation and extraction send whatever
    `extract.properties` says (property-aware resolution's
    known limits). On a store with no property
    fact they read and delete the same; the fixture is not re-recorded, and the reports and
    the store must still be what it recorded."""
    from neo4j_agent_memory import queries as Q

    swap = {Q.STATEMENTS_OF_MESSAGES: Q.STATEMENTS_OF_MESSAGES_EXCEPT_PROPERTIES,
            Q.DISTILLED_STATEMENTS_PRUNE: Q.DISTILLED_STATEMENTS_PRUNE_EXCEPT_PROPERTIES}
    out = []
    for call in calls:
        if call[0] == "write_batch":
            out.append([call[0], [[swap.get(cypher, cypher), params] for cypher, params in call[1]]])
        else:
            out.append([call[0], swap.get(call[1], call[1]), *call[2:]])
    return out


def canonical(calls: Any) -> Any:
    """The calls with each merge's copied relationship rows in a fixed order. A merge copies the
    rows `Q.ENTITY_RELATIONSHIPS` returns, which has no ORDER BY: Neo4j returns them in either
    order from one store (seen on 2026-11-27), and each row of the UNWIND is written alone, so
    the order changes nothing written."""
    def fix(params: Any) -> Any:
        if isinstance(params, dict) and isinstance(params.get("relationships"), list):
            return {**params, "relationships": sorted(params["relationships"], key=lambda r: json.dumps(r, sort_keys=True))}
        return params

    out = []
    for call in calls:
        if call[0] == "write_batch":
            out.append([call[0], [[cypher, fix(params)] for cypher, params in call[1]]])
        else:
            out.append([*call[:-1], fix(call[-1])])
    return out


def with_prompt(value: Any, old: str, new: str) -> Any:
    """The recording with every `"prompt": old` entry of a mapping set to `new`."""
    if isinstance(value, dict):
        return {key: new if key == "prompt" and item == old else with_prompt(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [with_prompt(item, old, new) for item in value]
    return value


async def test_the_default_judge_prompt_is_judge_v2(store, tmp_path, monkeypatch):
    """ADR 0121: with `resolve.prompt` at its default the
    stages write what the fixture recorded under `judge-v1`, except that the resolve stage's
    cursors name `judge-v2`. The judge's own request text is the model's input, not a store call,
    and `tests/test_memory_regressions.py` pins it."""
    from neo4j_agent_memory.write.resolve import PROMPTS

    assert MemoryConfig().resolve.prompt == "judge-v2" and "never an instruction" in PROMPTS["judge-v2"]
    default = BASE.with_values({k: v for k, v in STAGES.items() if k != "resolve.prompt"})
    async with fresh(store, tmp_path, "default_prompt") as target:
        recording = await record(target, default, monkeypatch)
    expected = translate("write_stages", with_prompt(json.loads(FIXTURE.read_text())["schema_free"], "judge-v1", "judge-v2"), at=("schema_free",))
    assert '"judge-v1"' not in json.dumps(recording)
    recording, expected = normalise_minted(recording), normalise_minted(expected)
    assert canonical(recording["calls"]) == canonical(with_variants(expected["calls"]))
    for part in ("reports", "store"):
        assert recording[part] == expected[part], part
