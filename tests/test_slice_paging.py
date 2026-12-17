"""Ordered export pages, budget boundaries and resource bounds."""

import tracemalloc

import pytest

from neo4j_agent_memory import Grant, Principal, Scope, _slice_queries as S
from neo4j_agent_memory._slice_format import encoded, read
from neo4j_agent_memory.slices import SliceBudget
from neo4j_agent_memory.spaces import grants_agent_wide, grants_user_agent
from support.entity_merges import pair_row, seed_pairs
from support.scale_metrics import MeteredStore
from support.sync_cases import A, NOW, local_cache, server, session


async def test_workspace_export_cost_follows_budget(store, config, tmp_path):
    meter = MeteredStore(store)
    memory = await server(meter, config.with_values({"embedding.dimensions": 128}))
    await memory.agents.create(Scope.workspace(), "desk", name="Desk", criteria=["one"])
    path = tmp_path / "selection"
    export = session(memory, grants_agent_wide("desk")).slices.export
    budget = SliceBudget(100, 2_000_000)
    rows = []
    peaks = []
    start = 0
    for count in (500, 5000):
        await store.write(
            "UNWIND range($start,$last) AS i WITH 'key-' + toString(i) AS k "
            "CREATE (:Entity {id:k, key:k, space:'org:', embedding:$vector})",
            {"start": start, "last": count - 1, "vector": [i / 128 for i in range(128)]})
        start = count
        meter.reset()
        tracemalloc.start()
        try:
            info = await export(path=path, budget=budget)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        header, _ = read(path)
        assert header["budgetedNodes"] == budget.max_items
        rows.append(meter.rows)
        peaks.append(peak)
        outside = info.nodes - budget.max_items + info.relationships
        assert meter.rows <= budget.max_items + S.PAGE + outside
        assert max(max(lengths) for lengths in meter.list_lengths.values()) <= 1000
        # Allow decoded Python floats, driver buffers, file encoding and one page.
        size = path.stat().st_size
        assert peak < 16 * size * (budget.max_items + S.PAGE) / budget.max_items
        print(count, "rows", meter.rows, "peak", peak, "bytes", size, "keys", meter.list_lengths)
    assert rows[0] == rows[1]
    assert peaks[1] < 2 * peaks[0]


async def test_dense_workspace_export_skips_review_edges_and_releases_vectors(store, config, tmp_path, monkeypatch):
    from neo4j_agent_memory.testing import ScriptedEmbedder
    from support.scale_seed import WIDTH

    # Exercise eight pages without adding the full scale workload to every test run.
    monkeypatch.setattr(S, "PAGE", 16)
    meter = MeteredStore(store)
    memory = await server(meter, config.with_values({"embedding.dimensions": WIDTH}))
    await seed_pairs(store, [pair_row(i, NOW) for i in range(64)])
    vector = ScriptedEmbedder(WIDTH).embed_query(" ".join(f"token0-{i}" for i in range(WIDTH)))
    await store.write("MATCH (e:Entity) SET e.embedding=$v, e.nameEmbedding=$v", {"v": vector})
    path = tmp_path / "dense"
    export = session(memory, grants_user_agent("sam", "desk")).slices.export
    meter.reset()
    tracemalloc.start()
    try:
        info = await export(path=path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert info.nodes == 128 and not info.relationships
    assert meter.statements <= 32 and meter.rows == info.nodes + 1
    assert peak < 2 * path.stat().st_size
    header, records = read(path)
    assert header["budgetedNodes"] == len(records) == info.nodes
    for row in records:
        assert row["props"]["embedding"] == row["props"]["nameEmbedding"] == vector


async def test_explicitly_allowed_review_type_is_charged_and_exported(store, config, tmp_path):
    meter = MeteredStore(store)
    memory = await server(meter, config.with_values({"long_term.allowed_relations": ("SAME_AS",)}))
    await seed_pairs(store, [pair_row(1, NOW, id="custom")])
    path = tmp_path / "custom"
    export = session(memory).slices.export
    await export(path=path)
    header, records = read(path)
    assert header["budgetedBytes"] == sum(len(encoded(row)) for row in records)
    assert records[-1]["type"] == "SAME_AS" and records[-1]["props"] == {"id": "custom"}
    info = await export(path=path, budget=SliceBudget(2, header["budgetedBytes"] - 1))
    assert info.nodes == 1 and not info.relationships
    # A custom type beyond the parameter limit must still be found.
    types = tuple(f"CUSTOM_{i}" for i in range(1000)) + ("SAME_AS",)
    memory.config = memory.config.with_values({"long_term.allowed_relations": types})
    meter.reset()
    await export(path=path)
    assert read(path)[1] == records
    assert all(max(lengths) <= 1000 for lengths in meter.list_lengths.values())


async def test_export_chunks_user_pin_source_and_link_keys(store, config, tmp_path):
    users = [f"u{i}" for i in range(1001)]
    pins = [f"absent-{i}" for i in range(1001)]
    grants = grants_user_agent("sam", "desk") + (Grant("user:*", "write"),)
    meter = MeteredStore(store)
    memory = await server(meter, config)
    await store.write("UNWIND $users AS u CREATE (:Message {id:u, space:'user:' + u, agentId:'desk'})",
                      {"users": users})
    await store.write(
        "CREATE (:Reflection {space:'agent:desk', userId:'u1000', id:'owned', sourceIds:$ids}) "
        "CREATE (:Reflection {space:'agent:desk', id:'common'}) "
        "CREATE (:Entity {space:'org:', key:'a', id:'a', salience:17}) "
        "WITH 1 AS x MATCH (m:Message {id:'u1000'}) CREATE (m)-[:MENTIONS]->(:Entity {space:'org:', key:'z', id:'z'})",
        {"ids": pins})
    meter.reset()
    path = tmp_path / "chunked"
    info = await session(memory, grants).slices.export(path=path, users=users, pinned=pins, budget=SliceBudget(1, 1000))
    assert info.nodes == 1004 and info.withdrawn == tuple(pins)
    header, records = read(path)
    assert header["budgetedNodes"] == 1 and records[0]["key"] == "z"
    assert info.relationships == 1
    assert all(max(lengths) <= 1000 for lengths in meter.list_lengths.values())
    assert meter.list_lengths["jobs"] == [1000, 1] * 3  # guard, register and release
    for name in ("refs", "ids", "spaces", "boundUsers", "targets", "keys", "runs"):
        assert max(meter.list_lengths[name]) == 1000


async def test_non_workspace_limit_refuses_without_changing_the_file(store, config, tmp_path):
    from neo4j_agent_memory import ConfigError, LocalStoreError

    with pytest.raises(ConfigError):
        config.with_values({"slices.max_non_workspace_items": 0})
    path = tmp_path / "limited"
    grants = grants_user_agent("sam", "desk")
    kwargs = dict(path=path, users=["sam"], budget=SliceBudget(0, 0))
    memory = await server(store, config)
    await memory.remember(A, [{"role": "user", "content": "first"}])
    expected = await session(memory, grants).slices.export(**kwargs)
    assert expected.nodes == 2
    original = read(path)[1]
    limited = await server(store, config.with_values({"slices.max_non_workspace_items": expected.nodes}))
    await limited.slices.export("desk", principal=Principal("desk", "agent"), grants=grants, **kwargs)
    assert read(path)[1] == original
    before = path.read_bytes()
    await limited.remember(A, [{"role": "user", "content": "one more"}])
    with pytest.raises(LocalStoreError, match="slices.max_non_workspace_items"):
        await limited.slices.export("desk", principal=Principal("desk", "agent"), grants=grants, **kwargs)
    assert path.read_bytes() == before
    with pytest.raises(LocalStoreError, match="fewer users"):
        await session(limited, grants).slices.export(path=tmp_path / "new", users=["sam"])
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("source,target", [("a", "b"), ("b", "a")])
async def test_parallel_links_across_pages(store, config, tmp_path, monkeypatch, source, target):
    from uuid import UUID

    memory = await server(store, config)
    nodes = [dict(t="node", labels=["Entity"], key=k,
                  props=dict(id=k, key=k, space="org:", identifier=str(UUID(int=i)), rev="v1", parentRevs=[]))
             for i, k in enumerate(("a", "b"), 1)]
    await store.write("UNWIND $rows AS row CREATE (n:Entity) SET n=row.props", {"rows": nodes})

    # The later root b has a self-loop and links in both directions. Charge
    # the parallel edges on the incoming seek in one case and outgoing in the other.
    edges = [(source, target, "x", "one"), (source, target, "y", "second"), (source, target, "z", "the longest"),
             (target, source, "reverse", "back"), ("b", "b", "loop", "self")]
    links = [dict(t="rel", sourceLabel="Entity", targetLabel="Entity", source=a, target=b, type="RELATED_TO",
                  props=dict(id=key, predicate=predicate, sourceMessages=[]))
             for a, b, key, predicate in sorted(edges)]
    await store.write(
        "UNWIND $rows AS row MATCH (a:Entity {id:row.source}), (b:Entity {id:row.target}) "
        "CREATE (a)-[r:RELATED_TO]->(b) SET r=row.props, r.private='hidden', r.sourceMessages=['private']",
        {"rows": links})

    original = memory._read

    async def change_traversal(query, params):
        if "targets" in params:
            # Flip the traversal within each pair before the query's own page
            # ordering. Without the latter the two-row pages return x,y,x.
            direction = "DESC" if params["skip"] else "ASC"
            query = query.replace("RETURN a.id AS source",
                                  f"WITH a,b,r ORDER BY a.id,b.id,r.id {direction} RETURN a.id AS source")
        return await original(query, params)

    monkeypatch.setattr(memory, "_read", change_traversal)
    export = session(memory).slices.export
    expected = nodes + links
    size = sum(len(encoded(row)) for row in expected)
    path = tmp_path / "parallel"
    for page in (S.PAGE, 2):
        monkeypatch.setattr(S, "PAGE", page)
        await export(path=path, budget=SliceBudget(2, size))
        header, records = read(path)
        assert records == expected
        assert header["budgetedNodes"] == 2 and header["budgetedBytes"] == size
    async with await local_cache(config, tmp_path / "cache.rl") as cache:
        applied = await cache.slices.apply(path)
        assert applied.relationships == len(links)

    await export(path=path, budget=SliceBudget(2, size - 1))
    header, records = read(path)
    assert records == nodes[:1]
    assert header["budgetedNodes"] == 1 and header["budgetedBytes"] == len(encoded(nodes[0]))


async def test_ordered_pages_match_eager_export(store, config, tmp_path, monkeypatch):
    from support.slice_oracle import eager, sample

    memory = await server(store, config)
    graph = await sample(memory)
    monkeypatch.setattr(S, "PAGE", 3)  # Cross tier, child, edge and keyset page boundaries.
    grants = grants_user_agent("sam", "desk") + (Grant("team:*", "read"),)
    path = tmp_path / "comparison"
    original = memory._read

    async def check_projection(query, params):
        if params.get("spaces") == ["user:sam"] and "AS props" in query and not vectors:
            assert "properties(n)" not in query and "embedding" not in query.lower()
        return await original(query, params)

    monkeypatch.setattr(memory, "_read", check_projection)
    edge = eager(graph, memory.origin, SliceBudget(4, 100_000), (), False)[0]["budgetedBytes"]
    for i, (items, size, pins) in enumerate((
        (0, 0, ("previous", "not-found", "draft", "bound")),
        (3, 100_000, ("public-e2-Entity", "unmarked", "expired")),
        (4, edge-1, ()), (4, edge, ()), (11, 100_000, ("sk", "unknown")),
        (18, 100_000, ()), (100, 100_000, ("e4",)),
    )):
        budget = SliceBudget(items, size)
        for vectors in (False, True):
            kwargs = dict(users=["sam"], path=path, budget=budget, pinned=pins, personal_vectors=vectors)
            if vectors:
                await memory.slices.export("desk", principal=Principal("desk", "agent"), grants=grants, **kwargs)
            else:
                await session(memory, grants).slices.export(**kwargs)
            header, records = read(path)
            for field in ("issuedAt", "expiresAt", "sliceId"):
                del header[field]
            expected, ordered = eager(graph, memory.origin, budget, pins, vectors)
            assert header == expected, (i, vectors)
            assert records == ordered, (i, vectors)


async def test_first_oversized_group_stops_at_one_extra_child(store, config, tmp_path):
    meter = MeteredStore(store)
    memory = await server(meter, config)
    await store.write(
        "CREATE (e:Entity {id:'wide',key:'wide',space:'org:',salience:10}), "
        "(:Entity {id:'small',key:'small',space:'org:'}) WITH e "
        "UNWIND range(1,500) AS i CREATE (:Statement:Fact {id:toString(i),space:'org:'})-[:ABOUT]->(e)", {})
    meter.reset()
    path = tmp_path / "fan-out"
    info = await session(memory).slices.export(path=path, budget=SliceBudget(4, 10_000))
    assert info.nodes == 0 and read(path)[1] == []
    # Schema, two ranked entities, four claims. The fourth proves overflow.
    assert meter.rows == 7
