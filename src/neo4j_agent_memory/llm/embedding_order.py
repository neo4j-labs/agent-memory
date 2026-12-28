"""Put the vectors of an OpenAI-style embedding response in input order."""

from __future__ import annotations

from collections.abc import Iterable

from neo4j_agent_memory.llm.errors import ProviderError


def in_input_order(
    items: Iterable[tuple[int | None, list[float]]], text_count: int
) -> list[list[float]]:
    """Order the ``(index, vector)`` pairs returned for ``text_count`` texts.

    OpenAI does not guarantee response order, and some OpenAI-compatible
    servers omit ``index``. Without any index, the vectors are assumed to
    arrive in input order. A single missing index takes the one position the
    others leave free.

    Raises:
        ProviderError: If an index is missing and its position is not certain.
            Guessing would pair vectors with the wrong texts.
    """
    pairs = list(items)
    missing = sum(index is None for index, _ in pairs)
    gap = 0
    if missing:
        free = set(range(text_count)) - {index for index, _ in pairs}
        if len(pairs) != text_count or (missing != text_count and len(free) != 1):
            raise ProviderError(
                f"Embedding response for {text_count} texts has {len(pairs)} items, "
                f"{missing} without an index, so its vectors cannot be matched to the texts."
            )
        gap = min(free)
    # The sort is stable, so items that all lack an index stay in arrival order.
    pairs.sort(key=lambda pair: gap if pair[0] is None else pair[0])
    return [vector for _, vector in pairs]
