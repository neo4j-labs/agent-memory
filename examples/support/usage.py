"""Stage counts and the last cell's `USAGE` line from the shared model-call ledger."""

from __future__ import annotations

import json

from neo4j_agent_memory import EmbeddingConfig
from neo4j_agent_memory.model_calls import ModelCaller

USAGE_KEYS = ("chat_requests", "chat_input_tokens", "chat_output_tokens", "embedding_requests",
              "embedding_input_tokens", "embedding_output_tokens", "cached_requests")


def usage(calls: ModelCaller, embedding: EmbeddingConfig) -> dict[str, int]:
    """Requests and tokens by kind, and the calls the cache answered, from `calls`' ledger. Every
    embedding call is recorded under the embedding model's name (`embedding.model`); every other
    row is a chat model's. Tokens count requests sent, not cache hits.

    A notebook with several memories passes the same `calls` and the same `embedding` to every
    one of them, so this one ledger counts the whole run."""
    out = dict.fromkeys(USAGE_KEYS, 0)
    for row in calls.ledger.rows():
        kind = "embedding" if row.model == embedding.model else "chat"
        out[f"{kind}_requests"] += int(row.requests)
        out[f"{kind}_input_tokens"] += int(row.input_tokens)
        out[f"{kind}_output_tokens"] += int(row.output_tokens)
        out["cached_requests"] += int(row.cache_hits)
    return out


def show_stage_usage(calls: ModelCaller) -> None:
    """Show every stage in the ledger without printing model names or request contents."""
    print("stage | requests | cache hits | failed requests")
    for stage, row in calls.ledger.by_stage().items():
        print(f"{stage} | {row.requests} | {row.cache_hits} | {row.failed_requests}")


def print_usage(calls: ModelCaller, embedding: EmbeddingConfig) -> None:
    """Print one line, `USAGE` and the counts as JSON (`usage`). The last cell calls it once,
    after closing every memory the notebook opened."""
    print("USAGE " + json.dumps(usage(calls, embedding)))
