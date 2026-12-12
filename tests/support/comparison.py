"""Snapshot one run and provide a clean store on the same backend for its comparison."""

from contextlib import asynccontextmanager

from conftest import wipe_neo4j
from neo4j_agent_memory.stores import Neo4jStore, RelateStore
from support.recording import dump


@asynccontextmanager
async def comparison_store(store, tmp_path, name):
    expected = await dump(store)
    if isinstance(store, Neo4jStore):
        # Neo4j Community has one database. Preserve the snapshot before clearing it.
        await wipe_neo4j(store)
        yield expected, store
    else:
        other = await RelateStore.open(tmp_path / f"{name}.rl")
        try:
            yield expected, other
        finally:
            await other.close()


def equivalent(value):
    """Normalize only random public IDs in comparisons of independently built stores.

    Same-store tests deliberately compare the original UUIDs. Retain revision
    timestamps, parent counts, property presence and the ordering of query rows.
    """
    import json
    from uuid import UUID

    def visit(item):
        if isinstance(item, list):
            return [visit(v) for v in item]
        if not isinstance(item, dict):
            return item
        out = {k: visit(v) for k, v in item.items()}
        for key in ("identifier", "rev"):
            if key in out:
                assert UUID(out[key]).version == 4
                out[key] = f"<{key}>"
        if "parentRevs" in out:
            assert all(UUID(rev).version == 4 for rev in out["parentRevs"])
            out["parentRevs"] = ["<rev>"] * len(out["parentRevs"])
        if out.get("id") == "store" and "origin" in out:
            assert out["origin"].startswith("store:") and UUID(out["origin"][6:]).version == 4
            out["origin"] = "<origin>"
        return out

    compared = visit(value)
    if isinstance(compared, dict) and "nodes" in compared and "relationships" in compared:
        compared["nodes"].sort(key=json.dumps)
    return compared
