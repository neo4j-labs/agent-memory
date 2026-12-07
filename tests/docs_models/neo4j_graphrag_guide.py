"""Stand-ins for the neo4j-graphrag guide (docs/modules/ROOT/examples/neo4j-graphrag/).

The guide's scripts call their LLM in three ways: `GraphRAG` asks it for an answer and, with a
message history, for a summary of the history (no output model: the same short line for
both); and the knowledge-graph builder's extractor asks it for a `Neo4jGraph` (structured
output). The extractor's reply is read from the chunk by a small gazetteer: each name below
that the text contains becomes a node of its label, and each pair below whose two names it
contains becomes a relationship. A real model reads the text and finds its own entities.
"""

from __future__ import annotations

import json
from typing import Any

from docs_models.memory_tools import ScriptedChatLLM

_NAMES = {
    "Alice": "Person", "Bob": "Person", "Lisbon": "Location", "Sintra": "Location",
    "Pena Palace": "Location", "Belem": "Location", "Pasteis de Belem": "Organization",
    "TAP Portugal": "Organization",
}
_PAIRS = [
    ("Pena Palace", "LOCATED_IN", "Sintra"), ("Sintra", "NEAR", "Lisbon"),
    ("Belem", "LOCATED_IN", "Lisbon"), ("Pasteis de Belem", "LOCATED_IN", "Belem"),
    ("Bob", "FLIES_WITH", "TAP Portugal"),
]


def _text(input: Any) -> str:
    return input if isinstance(input, str) else "\n".join(message["content"] for message in input)


def _graph(input: Any) -> str:
    # The text to extract from follows the prompt's last "Input text:" line.
    text = _text(input).rsplit("Input text:", 1)[-1]
    found = [name for name in _NAMES if name in text]
    ids = {name: str(n) for n, name in enumerate(found)}
    nodes = [{"id": ids[name], "label": _NAMES[name], "properties": {"name": name}} for name in found]
    relationships = [
        {"start_node_id": ids[a], "end_node_id": ids[b], "type": kind, "properties": {}}
        for a, kind, b in _PAIRS if a in ids and b in ids
    ]
    return json.dumps({"nodes": nodes, "relationships": relationships})


llm = ScriptedChatLLM({"Neo4jGraph": _graph})
