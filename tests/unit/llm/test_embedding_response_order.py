"""Embedding adapters must pair every vector with the text it was made from.

OpenAI numbers the items of an embedding response and does not promise their
order. Some OpenAI-compatible servers leave ``index`` out, and the OpenAI SDK
then reports it as ``None``. Neither SDK nor network is needed here.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from neo4j_agent_memory.embeddings.openai import OpenAIEmbedder
from neo4j_agent_memory.llm.adapters import litellm as litellm_adapter
from neo4j_agent_memory.llm.adapters.litellm import LiteLLMEmbeddingProvider
from neo4j_agent_memory.llm.adapters.openai import OpenAIEmbeddingProvider

Embed = Callable[[list[dict[str, Any]]], Awaitable[list[list[float]]]]

TEXTS = ["a", "b", "c"]


def _openai_client(items: list[dict[str, Any]]) -> Any:
    response = SimpleNamespace(data=[SimpleNamespace(**item) for item in items])
    return SimpleNamespace(embeddings=SimpleNamespace(create=AsyncMock(return_value=response)))


async def _openai_provider(items: list[dict[str, Any]]) -> list[list[float]]:
    provider = OpenAIEmbeddingProvider("openai/compatible-model", dimensions=1)
    provider._client = _openai_client(items)
    return await provider.embed(TEXTS)


async def _openai_embedder(items: list[dict[str, Any]]) -> list[list[float]]:
    embedder = OpenAIEmbedder("compatible-model", dimensions=1)
    embedder._client = _openai_client(items)
    return await embedder.embed_batch(TEXTS)


async def _litellm_dicts(items: list[Any]) -> list[list[float]]:
    sdk = SimpleNamespace(aembedding=AsyncMock(return_value=SimpleNamespace(data=items)))
    with patch.object(litellm_adapter, "_ensure_litellm", return_value=sdk):
        return await LiteLLMEmbeddingProvider("openai/compatible-model", dimensions=1).embed(TEXTS)


async def _litellm_objects(items: list[dict[str, Any]]) -> list[list[float]]:
    return await _litellm_dicts([SimpleNamespace(**item) for item in items])


@pytest.mark.parametrize(
    "embed", [_openai_provider, _openai_embedder, _litellm_dicts, _litellm_objects]
)
@pytest.mark.parametrize(
    "items",
    [
        pytest.param([(2, 0.3), (0, 0.1), (1, 0.2)], id="out-of-order"),
        pytest.param([(None, 0.1), (None, 0.2), (None, 0.3)], id="no-index"),
        pytest.param([(None, 0.1), (1, 0.2), (2, 0.3)], id="zero-omitted"),
    ],
)
async def test_vectors_follow_input_order(
    embed: Embed, items: list[tuple[int | None, float]]
) -> None:
    vectors = await embed([{"index": index, "embedding": [value]} for index, value in items])

    assert vectors == [[0.1], [0.2], [0.3]]
