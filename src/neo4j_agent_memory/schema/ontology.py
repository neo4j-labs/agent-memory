"""The store-wide graph description. Agent extraction schemas live in OntologyRevision."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import TYPE_CHECKING, Any

from neo4j_agent_memory.errors import SchemaError
from neo4j_agent_memory.schema import v1, v2
from neo4j_agent_memory.stores.base import GraphStore

if TYPE_CHECKING:
    from neo4j_agent_memory.config import MemoryConfig


@lru_cache(maxsize=8)
def _document(dimensions: int, relations: tuple[str, ...]) -> str:
    """Specialize the packaged reference without reading any memory or agent data."""
    doc = json.loads(files(__package__).joinpath("graph-ontology.json").read_text(encoding="utf-8"))
    for node in doc["nodes"].values():
        for index in node.get("extensions", {}).get("indexes", {}).values():
            if index["type"] == "VECTOR":
                index["options"]["vector.dimensions"] = dimensions

    # Only the direct Entity-to-Entity types vary. Keep RELATED_TO for other predicates.
    edges = doc["relationships"]
    template = edges[f"Entity_{v1.NAMS_DEFAULT_ALLOWED_RELATIONS[0]}_Entity"]
    for kind in set(v1.NAMS_DEFAULT_ALLOWED_RELATIONS).difference(relations):
        del edges[f"Entity_{kind}_Entity"]
    for kind in sorted(set(relations).difference(v1.NAMS_DEFAULT_ALLOWED_RELATIONS)):
        key = v2.relationship_key(kind)
        edges[f"Entity_{kind}_Entity"] = {
            **template, "type": kind,
            "constraints": {key.name: {"type": "UNIQUE", "name": key.name, "properties": list(key.properties)}},
        }
    return json.dumps(doc, separators=(",", ":"))


async def ensure_database_ontology(store: GraphStore, config: MemoryConfig) -> None:
    """Initialize an empty catalog only, after the schema has been accepted."""

    def document() -> str:
        return _document(config.embedding.dimensions, config.long_term.allowed_relations)

    # Catalog storage belongs to each engine. The GraphStore protocol stays unchanged.
    install = getattr(store, "_ensure_database_ontology", None)
    if install is not None:
        await install(document)


async def database_ontology(store: GraphStore) -> dict[str, Any] | None:
    """Read the installed Ontology Graph Specification document, or None if absent."""
    read = getattr(store, "_read_database_ontology", None)
    if read is None:
        return None
    text = await read()
    if text is None:
        return None
    try:
        doc = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise SchemaError("the stored database ontology is not valid JSON") from exc
    if not isinstance(doc, dict):
        raise SchemaError("the stored database ontology must be a JSON object")
    return doc
