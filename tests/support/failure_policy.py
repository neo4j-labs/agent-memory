"""What the failure policy's runner tests share (ADR 0235): a probe stage that writes one fact per
target, a memory over a scripted model, and readers of its cursors, facts and evidence records."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from conftest import DIM
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, ProcessingError, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.probe import ProbeStage
from neo4j_agent_memory.write.windows import WindowSpec
from support.provider_errors import status
from write_fakes import RefusingEmbedder, by_marker

T0 = datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)
CONFIG = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
NOT_COUNTED = "not counted towards flush.max_failures"
NEVER_COUNTED = "never counted towards flush.max_failures"
EVIDENCE = "MATCH (p:PipelineMeta {id: $id, workspaceId: ''}) RETURN properties(p) AS p"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0.0)


class Clock:
    """Moves on one second at each read, so failures and answers have an order."""

    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def probe() -> ProbeStage:
    return ProbeStage(windows=WindowSpec(window_size=1))


def config(**values: Any) -> MemoryConfig:
    return CONFIG.with_values({"flush.attempts": 1, **{f"flush.{k}": v for k, v in values.items()}})


async def make(store: Any, *, llm: Any, embedder: Any = None, cfg: MemoryConfig | None = None, clock: Any = None,
               **kwargs: Any) -> Memory:
    memory = Memory(store, config=cfg or config(), llm=llm, embedder=embedder or RefusingEmbedder(),
                    clock=clock or (lambda: T0), **kwargs)
    await memory.setup()
    return memory


async def timed(store: Any, **kwargs: Any) -> Memory:
    """A memory whose clock moves on, as the evidence records need."""
    return await make(store, clock=Clock(), **kwargs)


def said(text: str, i: int, role: str = "user") -> dict[str, Any]:
    return {"role": role, "content": text, "created_at": T0 + timedelta(minutes=i)}


def refuse(marker: str = "POISON") -> Any:
    """Windows whose targets mention `marker` are refused, as a content policy refuses them (a 400)."""
    return by_marker({marker: status(400, "flagged by the content policy")})


async def cursors(memory: Memory) -> dict[str, dict[str, Any]]:
    return {row["conversationId"]: row for row in await memory.store.read(Q.STAGE_CURSORS, {"stage": "probe"})}


async def written(memory: Memory) -> list[str]:
    rows = await memory.store.read("MATCH (s:Fact) RETURN s.conversationId AS c, s.text AS text ORDER BY c, text", {})
    return [f"{row['c']}: {row['text']}" for row in rows]


async def evidence(memory: Memory, record: str = "evidence:probe") -> dict[str, Any] | None:
    rows = await memory.store.read(EVIDENCE, {"id": record})
    return rows[0]["p"] if rows else None


async def failing_flush(memory: Memory) -> Any:
    with pytest.raises(ProcessingError) as caught:
        await runner.flush(memory, [probe()])
    return caught.value.result.stage("probe")


async def assert_never_counted(memory: Memory, flushes: int) -> None:
    """`flushes` flushes, each failing with no window skipped and its first failure not counted."""
    for _ in range(flushes):
        report = await failing_flush(memory)
        assert report.skipped == () and NOT_COUNTED in report.failed[0]


async def answer_elsewhere(memory: Memory, conversation: str = "elsewhere") -> None:
    """A fresh answer from the stage's model for another conversation, recorded in the store,
    without giving any flush a window that calls the model: `run_stage` over an assistant message,
    which it takes as a target and a flush does not."""
    scope = Scope("u9", conversation_id=conversation)
    rows = await memory.short_term.add_messages(scope, [said(f"aside {datetime.now().timestamp()}", 0, "assistant")])
    await runner.run_stage(memory, probe(), scope, [row.id for row in rows])
