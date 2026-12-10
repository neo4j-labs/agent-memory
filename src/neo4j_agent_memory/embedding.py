"""Calling the embedder.

Any object with the neo4j-graphrag `Embedder` shape is accepted by duck
typing, so the no-model path never imports neo4j-graphrag. neo4j-graphrag's
interface has no batch call, so a batch runs its texts concurrently: through
`async_embed_query` when the embedder has it, otherwise through `embed_query`
on worker threads. Every vector is length-checked before it is used.

Each text is cut to `embedding.max_input_bytes` UTF-8 bytes before it reaches
the embedder (ADR 0047): OpenAI's embedding models refuse inputs over 8,191
tokens, and a byte-level BPE token covers at least one byte. Only the
embedder's input is cut; what is stored, indexed and returned is not.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Sequence

from neo4j_agent_memory.checks import check_embedding
from neo4j_agent_memory.errors import ConfigError

if TYPE_CHECKING:
    from neo4j_agent_memory.model_calls import ModelCaller


def check_embedder(embedder: Any) -> None:
    if not callable(getattr(embedder, "embed_query", None)) and not callable(
        getattr(embedder, "async_embed_query", None)
    ):
        raise ConfigError(
            f"embedder must have embed_query or async_embed_query (the neo4j-graphrag Embedder shape), "
            f"got {type(embedder).__name__}"
        )


def cut_utf8(text: str, max_bytes: int | None) -> str:
    """The longest prefix of `text` of at most `max_bytes` UTF-8 bytes, never
    splitting a character. None means no cut."""
    if max_bytes is None or len(text) * 4 <= max_bytes:
        return text
    data = text.encode("utf-8", "surrogatepass")
    if len(data) <= max_bytes:
        return text
    end = max_bytes
    while end > 0 and data[end] & 0xC0 == 0x80:  # a continuation byte: the character started earlier
        end -= 1
    return data[:end].decode("utf-8", "surrogatepass")


async def embed_texts(
    embedder: Any,
    texts: Sequence[str],
    dimensions: int,
    *,
    calls: ModelCaller | None = None,
    model: str | None = None,
    stage: str = "embed",
    max_bytes: int | None = None,
    timeout: float | None = None,
) -> list[list[float]]:
    """Embed each text, cut to `max_bytes` (`cut_utf8`) and bounded by `timeout` seconds
    (`_embed_query`; the timeout stops the wait, a blocking embedder's worker thread goes on).
    With `calls`, each text
    is one ledgered request, keyed and counted on the text sent, and on the
    model name. Caching needs `model`: the embedder's class name, which the
    ledger uses when `model` is None, does not tell two models apart."""
    name = _embedding_name(embedder, model, calls)
    if not texts:
        return []
    texts = [cut_utf8(text, max_bytes) for text in texts]

    async def embed_one(text: str) -> list[float]:
        return await _embed_query(embedder, text, timeout=timeout)

    if calls is None:
        vectors = await asyncio.gather(*(embed_one(text) for text in texts))
    else:
        from neo4j_agent_memory.model_calls import Usage, estimate_tokens

        vectors = await asyncio.gather(
            *(
                calls.call(
                    "embedding",
                    name,
                    {"text": text, "dimensions": dimensions},
                    lambda text=text: _embed_checked(embed_one, text, dimensions),
                    stage=stage,
                    usage=lambda _result, text=text: Usage(estimate_tokens(text), 0, None, True),
                )
                for text in texts
            )
        )
    return [check_embedding(vector, dimensions) for vector in vectors]


def _embedding_name(embedder: Any, model: str | None, calls: ModelCaller | None) -> str:
    """The name an embedding call is cached and ledgered under: `model`, else the embedder's class
    name, which cannot key a cache (two models would share it), so a cache needs `model`."""
    if calls is not None and calls.cache is not None and model is None:
        raise ConfigError("set embedding.model to cache embeddings: the cache key must name the model")
    return model or type(embedder).__name__


async def _embed_query(embedder: Any, text: str, timeout: float | None = None) -> list[float]:
    """One text through the embedder: its `async_embed_query` when it has one, else `embed_query`
    on a worker thread, so a blocking embedder does not hold up the event loop. `timeout`
    seconds bounds the wait (once, here: a caller inside a guard does not add a second one);
    the wait stops, a worker thread already started goes on."""
    own = getattr(embedder, "async_embed_query", None)

    async def call() -> list[float]:
        if callable(own):
            return await own(text)
        return await asyncio.to_thread(embedder.embed_query, text)

    if timeout is None:
        return await call()
    async with asyncio.timeout(timeout):
        return await call()


async def _embed_checked(embed_one: Any, text: str, dimensions: int) -> list[float]:
    # Checked before it is cached, so a wrong-length vector is never stored.
    return check_embedding(await embed_one(text), dimensions)
