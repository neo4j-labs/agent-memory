"""Bounded entity extraction for short-term memory batch jobs."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from neo4j_agent_memory.extraction.base import ExtractionResult
from neo4j_agent_memory.memory.short_term import ShortTermMemory


class _ConcurrencyRecordingExtractor:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0

    async def extract(self, text: str, **_: object) -> ExtractionResult:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0)
        self.active -= 1
        return ExtractionResult(source_text=text)


@pytest.fixture
def mock_client() -> MagicMock:
    client = MagicMock()
    client.execute_write = AsyncMock(return_value=[])
    client.execute_read = AsyncMock(return_value=[])
    return client


@pytest.mark.asyncio
async def test_add_messages_batch_bounds_extractor_concurrency(mock_client: MagicMock) -> None:
    extractor = _ConcurrencyRecordingExtractor()
    memory = ShortTermMemory(mock_client, extractor=extractor)

    await memory.add_messages_batch(
        "session-1",
        [{"role": "user", "content": f"message {i}"} for i in range(4)],
        generate_embeddings=False,
        extract_entities=True,
        max_concurrency=2,
    )

    assert extractor.max_active == 2


@pytest.mark.asyncio
async def test_session_extraction_bounds_extractor_concurrency(mock_client: MagicMock) -> None:
    mock_client.execute_read = AsyncMock(
        return_value=[{"id": f"message-{i}", "content": f"message {i}"} for i in range(4)]
    )
    extractor = _ConcurrencyRecordingExtractor()
    memory = ShortTermMemory(mock_client, extractor=extractor)

    stats = await memory.extract_entities_from_session("session-1", batch_size=4, max_concurrency=2)

    assert stats["messages_processed"] == 4
    assert extractor.max_active == 2
