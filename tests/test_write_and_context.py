"""The context candidates (branch phase-3) and the write stages (branch phase-3-write)
in one Memory, on both backends, after the two branches were merged. Every model is
a scripted fake (`write_fakes`); no real model is called.

The context reads only messages, so what the stages write must not change it; and the
stages must run as they do alone with the context switches on."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory.write import runner
from write_fakes import ScriptedLLM, distill_reply, ent, rel

T0 = datetime(2023, 5, 10, 9, 0, tzinfo=timezone.utc)
CLOCK = datetime(2030, 1, 1, tzinfo=timezone.utc)
BASE = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
STAGES = {"distill.enabled": True, "extract.enabled": True, "resolve.enabled": True}
CONTEXT = {"context.assemble": True, "context.fusion": "rrf", "context.token_budget": 3000,
           "context.timeline": True, "context.session_labels": True, "context.guidance": True}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Embedder:
    def embed_query(self, text: str) -> list[float]:
        return axis(len(text) % DIM, tilt=0.3)


def extract_answer(_: str) -> str:
    return json.dumps({"entities": [ent("Ana", description="The user's sister."), ent("Lisbon", "location")],
                       "relations": [rel("Ana", "Lisbon", "LIVES_IN")]})


def turns(conversation: str, start: int) -> list[dict[str, Any]]:
    return [
        {"id": f"{conversation}-{i}", "role": ("user", "assistant")[i % 2],
         "content": f"message {i} of {conversation}: my sister Ana lives in Lisbon and we plan a trip",
         "created_at": T0 + timedelta(days=start, hours=i)}
        for i in range(6)
    ]


async def count(memory: Memory, label: str) -> int:
    return (await memory.store.read(f"MATCH (n:{label}) RETURN count(n) AS n", {}))[0]["n"]


def shown(context: Any) -> tuple[Any, ...]:
    return context.text, tuple((s.name, s.lines) for s in context.sections), context.tokens


async def test_the_context_candidates_and_the_write_stages_work_in_one_memory(store):
    llm = ScriptedLLM(distill_reply, by_format={"Extracted": extract_answer})
    memory = Memory(store, Embedder(), BASE.with_values({**STAGES, **CONTEXT}), llm=llm, clock=lambda: CLOCK)
    await memory.setup()
    for conversation, start in (("c1", 0), ("c2", 7)):
        await memory.remember(Scope("u1", conversation_id=conversation), turns(conversation, start))
    user = Scope("u1")

    before = await memory.context("Ana's trip to Lisbon", user)
    assert [s.name for s in before.sections] == ["guidance", "timeline", "excerpts"]
    assert "session 1" in before.text and "session 2" in before.text  # session labels

    result = await memory.flush()
    assert result.complete, result
    assert result.stage("distill").written.get("facts", 0) > 0, result
    assert result.stage("extract").written.get("entities_created", 0) == 2, result
    assert await count(memory, "Statement") > 0 and await count(memory, "Entity") == 2

    # What the stages wrote changes nothing the context shows.
    assert shown(await memory.context("Ana's trip to Lisbon", user)) == shown(before)

    # forget() a conversation with the stages on: its messages leave the context, and the
    # entities stay (entities go only with the whole user; ADR 0078 was rejected).
    await memory.forget(Scope("u1", conversation_id="c1"))
    after = await memory.context("Ana's trip to Lisbon", user)
    assert after.sources and not [s for s in after.sources if s.startswith("c1-")]
    assert await count(memory, "Entity") == 2

    # With the stages off, the same messages give the same context as with them on.
    off = Memory(store, Embedder(), BASE.with_values(CONTEXT), clock=lambda: CLOCK)
    assert shown(await off.context("Ana's trip to Lisbon", user)) == shown(after)
