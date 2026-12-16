"""Measure the workbench on an isolated, disposable database. See README.md for usage."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import tomllib
import tracemalloc
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from neo4j_agent_memory import Grant, Memory, MemoryConfig, Principal, Scope, engine, forgetting
from neo4j_agent_memory.schema import v2
from neo4j_agent_memory.stores import RelateStore
from neo4j_agent_memory.testing import ScriptedEmbedder, ScriptedLLM, scripted_embedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from support.neo4j_target import fresh_neo4j_store  # noqa: E402
from support.scale_metrics import MeteredStore  # noqa: E402
from support.scale_seed import A, USERS, W, WIDTH, seed  # noqa: E402


class _LocalMeter(MeteredStore, RelateStore):
    """The local apply path requires a concrete RelateStore. Meter its reads and batches."""


async def aggregates(memory, measure, n):
    runs = memory.runs
    total = 20 * n
    stats = await measure("runs.stats", runs.stats(A), rows=3 * total + 14 * n)
    assert stats.runs == stats.completed == total and stats.judged == 10 * n
    assert stats.average_steps == 3 and stats.average_tool_calls == 2 and stats.tool_failure_rate == .1
    window = memory.config.runs.daily_window
    days = [i % 365 for i in range(total)]
    recent = sum(age < 7 + window - 1 for age in days)
    daily = await measure("runs.daily", runs.daily(A, 7, "UTC"), rows=4 * recent)
    assert [day.runs for day in daily] == [days.count(age) for age in reversed(range(7))]

    # One continuation row per 128-run page plus one tool aggregate per page.
    pages = (total + 127) // 128
    [usage] = await measure("runs.tool_usage", runs.tool_usage(A), rows=total + 2 * pages)
    assert (usage.calls, usage.failures) == (2 * total, 4 * n)
    [gap] = await measure("runs.tool_gaps", runs.tool_gaps(A), rows=3 * total + pages)
    assert (gap.failures, gap.empty_answers) == (4 * n, 2 * n)
    [criterion] = await measure("runs.unmet_criteria", runs.unmet_criteria(A), rows=total + 10 * n + 2)
    assert criterion.runs == 10 * n and criterion.criterion == "Verified"
    page = await measure("runs.list", runs.list(A, limit=20), rows=81)
    assert len(page.items) == 20 and all(r.agent_id == "A" and r.message_count == 10 for r in page.items)
    [skill] = await measure("skills.list", memory.skills.list(A))
    assert skill.id == "lookup" and memory.store.statements <= 4
    [frozen] = await measure("run_sets.list", memory.run_sets.list(A))
    assert len(frozen.conversation_ids) == 20 and memory.store.statements <= 3


async def review(memory, measure, n):
    queue = memory.review
    limit = min(10, 5 * n)
    pairs = await measure("review.pending.entity_pair", queue.pending(W, limit=10), rows=limit)
    assert len(pairs) == limit and all(item.status == "pending" for item in pairs)
    promotions = await measure("review.pending.promotion", queue.pending(W, kind="promotion", limit=10), rows=3 * limit)
    assert len(promotions) == limit and all(item.text and item.status == "proposed" for item in promotions)
    counts = await measure("review.counts", queue.counts(W), rows=1)
    assert counts["pending"] == 5 * n
    decision = await measure("review.decide", queue.decide(W, pairs[0].id, "reject"), rows=2)
    assert decision.status == "rejected" and (await queue.counts(W))["pending"] == 5 * n - 1

    flushed = await measure("flush", memory.flush(), rows=1)
    assert flushed.complete and not flushed.deferred and not flushed.stage("curation").written
    full = await measure("curation", engine.run_stage(memory, "curation", W))
    assert not full.failed and full.dropped == {"review_cap": 30 * n}
    assert memory.store.rows >= 40 * n


async def transfer(memory, measure, operations, directory, n):
    path = directory / "slice"
    grants = (Grant("agent:A", "read"), Grant("org:", "read"), *(Grant(f"user:{u}", "write") for u in USERS))
    tracemalloc.start()
    try:
        info = await measure("slices.export", memory.slices.export(
            "A", principal=Principal("A", "agent"), grants=grants, users=USERS, path=path))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert info.complete and info.users == USERS and info.nodes > 40 * n and info.relationships
    operations["slices.export"].update(bytes=path.stat().st_size, peak_bytes=peak, nodes=info.nodes)
    config = memory.config.with_values({"local.enabled": True})
    meter = _LocalMeter(await RelateStore.open(directory / "local.rl"))
    async with Memory(meter, config=config) as cache:
        await cache.setup()
        applied = await measure("slices.apply", cache.slices.apply(path), meter=meter)
        operations["slices.apply"]["success"] = applied == info
        assert applied == info and not path.exists()
        # Each selected user must have actual run content in the installed graph.
        users = await meter.read("MATCH (m:Message) RETURN DISTINCT m.userId AS user", {})
        assert {row["user"] for row in users} == set(USERS)


async def _owners(store):
    """Keep identities and content for the erasure oracle, without copying vectors."""
    return {row["id"]: row for label in v2.MEMORY_LABELS for row in await store.read(
        f"MATCH (n:{label}) RETURN n.id AS id, n.identifier AS identifier, n.rev AS rev, "
        "n.space AS space, n.boundUserId AS bound, coalesce(n.text,n.name,n.content) AS text", {})}


async def erase(memory, measure, sizes, n):
    store = memory.store
    remaining = await _owners(store)
    tombstones = set()

    async def check(keys):
        for key in keys:
            owner = remaining.pop(key)
            tombstones.update((owner["identifier"], rev) for rev in (None, owner["rev"]))
        assert await forgetting.forgotten(memory, tombstones) == tombstones
        assert await _owners(store) == remaining
        assert not await forgetting.forgotten(memory, ((row["identifier"], row["rev"]) for row in remaining.values()))

    deleted = await measure("delete_message", memory.short_term.delete_message(
        Scope("u0", "run0", agent_id="A"), "m0-0"))
    assert deleted and not await store.read("MATCH (m:Message {id:'m0-0'}) RETURN m.id", {})
    await check(["fact0", f"fact{60 * n}"])

    await measure("forget.conversation", memory.forget(Scope("u0", "run1", agent_id="A")))
    await check(["fact1", f"fact{60 * n + 1}"])
    assert (await memory.runs.stats(A)).runs == sizes["agent_a_runs"] - 1
    assert not await store.read("MATCH (m:Message {conversationId:'run1'}) RETURN m.id", {})

    personal = [key for key, row in remaining.items() if row["space"] == "user:u0" or row["bound"] == "u0"]
    assert "fact2" in personal and f"fact{60 * n + 2}" in personal
    await measure("forget.user", memory.forget(Scope("u0")))
    await check(personal)
    assert "u0" in await forgetting.erasures(memory, ["u0"]) and not await memory._forget.excluded_users()
    assert (await memory.runs.stats(A)).runs == sizes["agent_a_runs"] - sizes["heaviest_runs"]

    counts = await measure("counts", memory.counts(W))
    # One row per label, one correction per nonempty label (including metadata), plus schema and two lookup indexes.
    assert store.rows <= len(v2.LIBRARY_LABELS) + len(counts.by_label) + 1 + counts.indexes + 2
    assert counts.by_label["Conversation"] == sizes["runs"] - sizes["heaviest_runs"]
    assert counts.by_label["Message"] == counts.by_label["Conversation"] * 10
    assert counts.by_label["Tombstone"] == sizes["erased_users"] + len(tombstones) // 2
    removed = await measure("wipe", memory.wipe(W), rows=0)
    assert store.statements <= len(v2.LIBRARY_LABELS) + removed // memory.config.forget.batch_nodes + 1
    retained = await memory.counts(W)
    assert retained.by_label == dict(Agent=10, CriteriaRevision=10, Tombstone=counts.by_label["Tombstone"])
    assert retained.relationships == 10 and retained.indexes == counts.indexes
    assert removed >= counts.nodes - retained.nodes and await forgetting.forgotten(memory, tombstones) == tombstones


async def run_workload(backend, size, directory):
    n = 1 if size == "smoke" else 100
    now = datetime.now(UTC)
    meter = MeteredStore(fresh_neo4j_store() if backend == "neo4j" else await RelateStore.open(directory / "server.rl"))
    config = MemoryConfig(embedding=scripted_embedding(WIDTH)).with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.max_review_per_agent_per_day": n})
    operations = {}

    async def measure(name, call, *, meter=meter, rows=None):
        meter.reset()
        start = time.perf_counter()
        result = await call
        elapsed = time.perf_counter() - start
        operations[name] = dict(seconds=elapsed, statements=meter.statements, rows=meter.rows)
        if rows is not None:
            assert meter.rows <= rows, (name, meter.rows, rows)
        return result

    async with Memory(meter, config=config, embedder=ScriptedEmbedder(WIDTH),
                      llm=ScriptedLLM(), clock=lambda: now) as memory:
        if backend == "neo4j":
            [row] = await meter.read("CALL dbms.components() YIELD name, versions WHERE name = 'Neo4j Kernel' "
                                     "RETURN versions[0] AS version, gds.version() AS gds", {})
            engine_version = f"{row['version']} with GDS {row['gds']}"
        else:
            engine_version = version("relate-db")
        await memory.setup()
        start = time.perf_counter()
        sizes = await seed(memory, n, now)
        seed_seconds = time.perf_counter() - start
        print(f"Seeded {backend} {engine_version} in {seed_seconds:.2f} s", flush=True)
        await aggregates(memory, measure, n)
        await review(memory, measure, n)
        await transfer(memory, measure, operations, directory, n)
        await erase(memory, measure, sizes, n)
    return dict(date=now.isoformat(), commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
                engine=backend, engine_version=engine_version, python=platform.python_version(),
                runner=os.getenv("ImageOS") or platform.platform(), size=size, sizes=sizes,
                seed_seconds=seed_seconds, operations=operations)


def _budgets():
    return tomllib.loads(Path(__file__).with_name("scale_budgets.toml").read_text())


def render(reports):
    """Render the two saved full reports without opening a store or timing any calls."""
    if set(reports) != {"relate", "neo4j"}:
        raise ValueError("expected one Relate and one Neo4j report")
    expected = _budgets().keys() - {"export_peak_ratio"}
    for backend, report in reports.items():
        if report["engine"] != backend or report["size"] != "full" or report["overruns"]:
            raise ValueError(f"expected a passing full report for {backend}")
        operations = report["operations"]
        if difference := expected ^ operations.keys():
            raise ValueError(f"{backend} operations differ from the workload: {sorted(difference)}")
        if not operations["slices.apply"]["success"]:
            raise ValueError(f"{backend} slice failed to apply")

    relate, neo4j = reports["relate"], reports["neo4j"]
    if relate["commit"] != neo4j["commit"] or relate["sizes"] != neo4j["sizes"]:
        raise ValueError("the reports must use the same commit and dataset")
    lines = [
        "// Generated by scripts/scale_run.py from scale-run.json. Do not edit.",
        "",
        f"Commit `{relate['commit']}`",
        "",
        '[cols="6,>2,>2,>2,>2,>2,>2",options="header"]',
        "|===",
        "|Operation |Relate (s) |Queries |Rows |Neo4j (s) |Queries |Rows",
        "",
    ]
    for name, left in relate["operations"].items():
        right = neo4j["operations"][name]
        lines.append(f"|`{name}` |{left['seconds']:.4f} |{left['statements']:,} |{left['rows']:,} "
                     f"|{right['seconds']:.4f} |{right['statements']:,} |{right['rows']:,}")

    lines += ["|===", "", '[cols="1,1,1",options="header"]', "|===", "|Measurement |Relate |Neo4j", ""]
    lines.append(f"|Date (UTC) |{relate['date'][:10]} |{neo4j['date'][:10]}")
    for label, field in (("Version", "engine_version"), ("Runner", "runner"), ("Python", "python")):
        lines.append(f"|{label} |{relate[field]} |{neo4j[field]}")
    lines.append(f"|Seeding (s) |{relate['seed_seconds']:.2f} |{neo4j['seed_seconds']:.2f}")
    a, b = relate["operations"]["slices.export"], neo4j["operations"]["slices.export"]
    for label, field in (("Slice nodes", "nodes"), ("File size (bytes)", "bytes"), ("Python peak (bytes)", "peak_bytes")):
        lines.append(f"|{label} |{a[field]:,} |{b[field]:,}")
    lines.append(f"|Peak / file size |{a['peak_bytes'] / a['bytes']:.3f} |{b['peak_bytes'] / b['bytes']:.3f}")
    lines += ["|===", "", ".Starting dataset on both engines", '[cols="1,3"]', "|==="]
    s = relate["sizes"]
    lines += [
        f"|Workspace |{s['users']:,} users including {s['erased_users']:,} erased during setup, "
        f"{s['agents']:,} agents, {s['teams']:,} teams",
        f"|Runs |{s['runs']:,} total, {s['agent_a_runs']:,} for agent A, {s['unassigned_runs']:,} unassigned, "
        f"{s['heaviest_runs']:,} for the busiest user",
        f"|History |{s['messages']:,} messages, {s['traces']:,} traces, {s['steps']:,} steps, {s['verdicts']:,} verdicts",
        f"|Tool calls |{s['tool_calls']:,} total, {s['failed_calls']:,} failed, {s['empty_answers']:,} empty answers",
        f"|Statements |{s['statements']:,} total, {s['personal_statements']:,} personal, {s['agent_statements']:,} agent, "
        f"{s['team_statements']:,} team, {s['curated_statements']:,} curated",
        f"|Entities |{s['entities']:,} total, {s['workspace_entities']:,} workspace, {s['personal_entities']:,} personal",
        f"|Entity pairs |{s['pairs']:,} total, {s['pending_pairs']:,} pending",
        f"|Proposals |{s['open_proposals']:,} open, {s['rejected_proposals']:,} rejected",
        f"|Embeddings |{s['vector_width']:,} dimensions",
        "|===",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", choices=("relate", "neo4j"),
                      help="neo4j wipes the disposable NAM_TEST_NEO4J_URI database")
    mode.add_argument("--render", type=Path, help="render a saved pair of full JSON reports as AsciiDoc")
    parser.add_argument("--size", choices=("smoke", "full"))
    parser.add_argument("--output", required=True, type=Path, help="JSON results or rendered AsciiDoc file")
    args = parser.parse_args(argv)
    if args.render:
        if args.size:
            parser.error("--size only applies with --engine")
        args.output.write_text(render(json.loads(args.render.read_text())))
        return 0
    if not args.size:
        parser.error("--engine requires --size")
    if args.engine == "neo4j" and not (os.getenv("NAM_TEST_NEO4J_URI") and os.getenv("NAM_TEST_NEO4J_PASSWORD")):
        parser.error("set NAM_TEST_NEO4J_URI and NAM_TEST_NEO4J_PASSWORD for a disposable Neo4j database")
    with tempfile.TemporaryDirectory() as directory:
        report = asyncio.run(run_workload(args.engine, args.size, Path(directory)))
    for name, op in report["operations"].items():
        print(f"{name:28} {op['seconds']:9.4f} s  {op['statements']:5} statements  {op['rows']:7} rows")
    overruns = report["overruns"] = []
    if args.size == "full":
        budgets = _budgets()
        for name, result in report["operations"].items():
            ceiling = budgets[name][args.engine]
            if result["seconds"] > ceiling:
                overruns.append(f"{name} exceeded {ceiling} s")
        export = report["operations"]["slices.export"]
        ratio = budgets["export_peak_ratio"][args.engine]
        if export["peak_bytes"] >= ratio * export["bytes"]:
            overruns.append(f"slices.export peak reached {ratio} times file size")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for message in overruns:
        print(message, file=sys.stderr)
    return int(bool(overruns))


if __name__ == "__main__":
    sys.exit(main())
