"""Two independent writers at real erasure boundaries, including separate Neo4j processes."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pytest

from conftest import NEO4J_AUTH, NEO4J_DATABASE, NEO4J_URI
from neo4j_agent_memory import (
    Grant, Memory, MemoryConfig, NotFoundError, Principal, Scope, ScopeError, SessionContext, VisibilityError,
    forgetting, queries as Q,
)
from neo4j_agent_memory.stores import Neo4jStore
from write_fakes import ScriptedLLM, item, items_reply

NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)
CALLERS = ["off", "agent", "session"]


def config(agents):
    return MemoryConfig().with_values({
        "agents.enabled": agents, "distill.enabled": True, "distill.prompt": "distill-v3",
        "distill.window_size": 1, "distill.overlap": 0, "flush.batch_windows": 1, "flush.max_model_calls": 1,
    })


def scope(agents):
    return Scope("u", "c", agent_id="a" if agents else None)


async def writer(store, agents, action, pause):
    """Stop inside the model or after direct admission, before the actual commit."""
    class Model(ScriptedLLM):
        async def ainvoke(self, *args, **kwargs):
            if action != "control":
                await pause()
            return await super().ainvoke(*args, **kwargs)

    model = Model(items_reply(
        item("fact", 1, "I like tea", subject="I", predicate="like", object="tea", about_speaker=True),
        item("fact", 1, "Delta is open", subject="Delta", predicate="is", object="open", about_speaker=False),
    ))
    memory = Memory(store, config=config(agents), llm=model, clock=lambda: NOW)
    target = scope(agents)
    if action == "edit":
        await memory.reasoning.record_decision(target, decision_id="decision", chosen="second")
    elif action == "fact":
        commit = memory._commit_for_user

        async def delayed(*args, **kwargs):
            await pause()
            return await commit(*args, **kwargs)

        memory._commit_for_user = delayed
        try:
            await memory.long_term.add_fact(target, "Delta", "is", "open", statement_id="late")
        except ScopeError as exc:
            assert "being forgotten" in str(exc)
            return "refused"
    else:
        result = await memory.flush(target)
        report = result.stage("distill")
        assert len(model.calls) == 1
        if not report.windows:
            if report.dropped == {"the flush claim was lost": 1}:
                assert result.deferred and result.held == (("distill", "c"),)
                return "superseded"
            assert report.dropped == {"the user is being forgotten": 1}
            return "dropped"
        assert report.windows == 1
    return "committed"


async def subprocess_writer():
    # Only the parent prepares and clears this database.
    store = Neo4jStore.connect(NEO4J_URI, NEO4J_AUTH, NEO4J_DATABASE)

    async def pause():
        print("ready", flush=True)
        assert input() == "release"

    try:
        print(await writer(store, sys.argv[1] == "True", sys.argv[2], pause))
    finally:
        await store.close()


@asynccontextmanager
async def peer(store, agents, action):
    """Yield a one-shot release that waits for the peer's final result."""
    paused = action in ("flush", "fact")
    async with asyncio.timeout(90):
        if isinstance(store, Neo4jStore):
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(Path(__file__).resolve()), str(agents), action,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            )

            async def finish():
                out, _ = await proc.communicate(b"release\n" if paused else None)
                assert proc.returncode == 0
                return out.decode().strip()

            try:
                if paused:
                    assert await proc.stdout.readline() == b"ready\n"
                yield finish
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        else:
            ready, release = asyncio.Event(), asyncio.Event()

            async def pause():
                ready.set()
                await release.wait()

            task = asyncio.create_task(writer(store, agents, action, pause))
            task.add_done_callback(lambda _: ready.set())

            async def finish():
                release.set()
                return await task

            try:
                if paused:
                    await ready.wait()
                    if task.done():
                        await task
                yield finish
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)


def before_commit(monkeypatch, owner, method, callback, when=lambda *args, **kwargs: True):
    """Interleave once. A repeated selection must be free to finish."""
    original = getattr(owner, method)

    async def interleave(*args, **kwargs):
        if when(*args, **kwargs):
            monkeypatch.setattr(owner, method, original)
            await callback()
        return await original(*args, **kwargs)

    monkeypatch.setattr(owner, method, interleave)


async def seed(memory, agents):
    await memory.setup()
    await memory.remember(scope(agents), [{"id": "target", "role": "user", "content": "I like tea. Delta is open."}])
    for user, key in (("u", "other"), ("v", "foreign")):
        other = Scope(user, key)
        await memory.remember(other, [{"id": key, "role": "user", "content": key}])
        await memory.long_term.add_fact(other, key, "is", "safe", statement_id=key)


def session(memory, authorized):
    grants = (Grant("user:u", "write"), Grant("agent:a", "write"))
    if authorized:
        grants += (Grant("user:u", "forget"),)
    return memory.session(SessionContext("c", "u", "a", memory.origin, Principal("a", "agent"), grants))


async def statements(store):
    rows = await store.read(
        "MATCH (s:Statement) RETURN s.id AS id, s.identifier AS identifier, s.rev AS rev, "
        "s.space AS space, s.text AS text", {})
    return {row["id"]: row for row in rows}


async def sourced(store, agents):
    rows = await store.read(
        "MATCH (s:Statement)-[:EXTRACTED_FROM]->(:Message {id:'target'}) "
        "WHERE s.id <> 'other' RETURN s.id AS id, s.space AS space", {})
    assert sorted(row["space"] for row in rows) == (["agent:a", "user:u"] if agents else ["user:u"] * 2)
    return {row["id"] for row in rows}


async def check_erased(memory, before, deleted, messages):
    """Check the three rules independently, even after the source links are gone."""
    after = await statements(memory.store)
    kept = {key: row for key, row in before.items() if key not in deleted}
    refs = {(before[key]["identifier"], rev) for key in deleted for rev in (None, before[key]["rev"])}
    missing = refs - await forgetting.forgotten(memory, refs)
    remaining = await memory.store.read("MATCH (m:Message) RETURN m.id AS id", {})
    failures = {
        "missing tombstones": missing,
        "survivors": set(after) - kept.keys(),
        "unrelated changes": {k for k, row in kept.items() if after.get(k) != row},
        "wrong messages": {r["id"] for r in remaining} ^ messages,
    }
    assert not any(failures.values()), failures
    assert not await forgetting.forgotten(memory, [(r["identifier"], r["rev"]) for r in kept.values()])
    assert not await memory.store.read("MATCH (r:MemoryRevision) RETURN r.id AS id", {})


async def erase_conversation(client, *args):
    await client.forget(*args)


async def erase_message(client, *args):
    assert await client.short_term.delete_message(*args, "target")


async def prepare_delete(store, caller, erase, extra=()):
    agents = caller != "off"
    memory = Memory(store, config=MemoryConfig().with_values({"agents.enabled": agents}))
    await seed(memory, agents)
    # The other conversation also has independent support for this property fact.
    await store.write(
        "MATCH (s:Statement {id:'other'}), (m:Message) WHERE m.id IN ['target','other'] "
        "SET s.kind='property' CREATE (s)-[:EXTRACTED_FROM]->(m)", {})
    if extra:
        await memory.remember(scope(agents), extra)
    if agents:
        with pytest.raises(VisibilityError):
            await erase(session(memory, False))
    args = (session(memory, True),) if caller == "session" else (memory, scope(agents))
    return memory, agents, args


async def committed_flush(store, agents, finish):
    assert await finish() == "committed"
    before = await statements(store)
    assert await sourced(store, agents) == before.keys() - {"other", "foreign"}
    return before


async def check_delete(memory, before, messages, conversations):
    assert len(before) == 4
    await check_erased(memory, before, before.keys() - {"other", "foreign"}, messages)
    assert await memory.store.read("MATCH (c:Conversation {id:'c'}) RETURN c.id AS id", {}) == conversations
    assert await memory.store.read(
        "MATCH (:Statement {id:'other'})-[:EXTRACTED_FROM]->(m:Message) RETURN m.id AS id", {}
    ) == [{"id": "other"}]


@pytest.mark.parametrize("caller", CALLERS)
async def test_precommitted_flush_before_conversation_delete(store, caller):
    memory, agents, args = await prepare_delete(store, caller, erase_conversation)
    async with peer(store, agents, "control") as finish:
        before = await committed_flush(store, agents, finish)
    await erase_conversation(*args)
    await check_delete(memory, before, {"foreign", "other"}, [])


@pytest.mark.parametrize("caller", CALLERS)
@pytest.mark.parametrize(("erase", "extra", "messages", "conversations"), [
    pytest.param(erase_conversation, [], {"foreign", "other"}, [], id="conversation"),
    pytest.param(erase_message, [{"id": "saved", "role": "user", "content": "keep me"}],
                 {"foreign", "other", "saved"}, [{"id": "c"}], id="message"),
])
async def test_flush_commit_before_delete(store, monkeypatch, caller, erase, extra, messages, conversations):
    memory, agents, args = await prepare_delete(store, caller, erase, extra)
    async with peer(store, agents, "flush") as finish:
        before = {}

        async def committed():
            before.update(await committed_flush(store, agents, finish))

        before_commit(monkeypatch, memory, "_commit_for_user", committed)
        await erase(*args)
    await check_delete(memory, before, messages, conversations)


@pytest.mark.parametrize("agents", [False, True])
@pytest.mark.parametrize("batch", [2, None])
@pytest.mark.parametrize(("action", "boundary"), [
    ("fact", "admission"), ("flush", "admission"),
    ("fact", "selection"), ("flush", "selection"), ("flush", "live"),
])
async def test_user_erasure(store, monkeypatch, agents, batch, action, boundary):
    now = NOW
    memory = Memory(store, config=config(agents).with_values({"forget.batch_nodes": batch}), clock=lambda: now)
    await seed(memory, agents)
    before = await statements(store)
    done = []
    async with peer(store, agents, action) as finish:
        async def resume():
            outcome = await finish()
            done.append(outcome)
            current = await statements(store)
            if boundary == "admission":
                assert outcome == "committed"
                added = {"late"} if action == "fact" else await sourced(store, agents)
                assert current.keys() - before.keys() == added
                before.update(current)
            else:
                assert outcome == ("refused" if action == "fact" else "dropped")
                assert current == before

        jobs = memory._forget
        if boundary == "admission":
            before_commit(monkeypatch, jobs, "_open_job", resume)
        elif boundary == "live":
            # The job is visible. A live claim must finish before target selection.
            read = store.read

            async def live(query, params):
                rows = await read(query, params)
                if query == Q.FLUSH_USER_LEASES:
                    monkeypatch.setattr(store, "read", read)
                    assert any(row["leaseUntil"] > now for row in rows)
                    await resume()
                return rows

            monkeypatch.setattr(store, "read", live)
        else:
            now += timedelta(seconds=memory.config.flush.lease_seconds + 1)
            step = next(s for s in Q.user_forget_steps() if s.statement == Q.DELETE_SCOPE_STATEMENTS)
            before_commit(monkeypatch, jobs, "write_erasure", resume,
                          lambda job, ops, **kw: any(q in (step.bounded, step.statement) for q, _ in ops))
        await memory.forget(Scope("u"))
    assert len(done) == 1
    await check_erased(memory, before, before.keys() - {"foreign"}, {"foreign"})
    assert await forgetting.erasures(memory, ["u"])


@pytest.mark.parametrize("caller", CALLERS)
@pytest.mark.parametrize("exact", [False, True])
async def test_new_decision_revision(store, monkeypatch, caller, exact):
    agents = caller != "off"
    target = scope(agents)
    memory = Memory(store, config=MemoryConfig().with_values({"agents.enabled": agents}))
    await seed(memory, agents)
    old = await memory.reasoning.record_decision(target, decision_id="decision", chosen="first")
    before = await statements(store)
    options = {"reason": "legal", "rev": old.rev if exact else None}
    if agents:
        with pytest.raises(VisibilityError):
            await session(memory, False).forget_memory(old.identifier, **options)

    async def edit():
        async with peer(store, agents, "edit") as finish:
            assert await finish() == "committed"
        new = (await statements(store))["decision"]
        assert old.identifier == new["identifier"] and old.rev != new["rev"]
        before["decision"] = new
        assert (await memory.lookup(target, old.identifier, rev=old.rev))[0].rev == old.rev

    before_commit(monkeypatch, memory, "_prepare_batch", edit)
    if caller == "session":
        await session(memory, True).forget_memory(old.identifier, **options)
    else:
        await memory.forget_memory(target, old.identifier, **options)

    new = before["decision"]
    assert new["rev"] != old.rev
    refs = {(old.identifier, rev) for rev in (None, old.rev, new["rev"])}
    covered = await forgetting.forgotten(memory, refs)
    history = await store.read(
        "MATCH (r:MemoryRevision {identifier:$id}) RETURN r.rev AS rev, r.emptied AS empty, "
        "r.chosen AS chosen, r.text AS text, r.head AS head", {"id": old.identifier})
    expected = {k: row for k, row in before.items() if exact or k != "decision"}
    assert covered == ({(old.identifier, old.rev)} if exact else refs)
    assert history == ([{"rev": old.rev, "empty": True, "chosen": None, "text": None, "head": False}]
                       if exact else [])
    assert await statements(store) == expected
    with pytest.raises(NotFoundError):
        await memory.lookup(target, old.identifier, rev=old.rev)
    if exact:
        assert (await memory.lookup(target, old.identifier))[0].rev == new["rev"]
    else:
        with pytest.raises(NotFoundError):
            await memory.lookup(target, old.identifier)


@pytest.mark.parametrize("agents", [False, True])
@pytest.mark.parametrize("erase", ["message", "last-message", "conversation"])
async def test_delete_commits_while_model_is_paused(store, agents, erase):
    memory = Memory(store, config=MemoryConfig().with_values({"agents.enabled": agents}))
    await seed(memory, agents)
    messages = {"other", "foreign"}
    if erase == "message":
        await memory.remember(scope(agents), [{"id": "saved", "role": "user", "content": "keep me"}])
        messages.add("saved")
    before = await statements(store)
    async with peer(store, agents, "flush") as finish:
        if erase != "conversation":
            assert await memory.short_term.delete_message(scope(agents), "target")
        else:
            await memory.forget(scope(agents))
        outcome = await finish()
    await check_erased(memory, before, set(), messages)
    assert outcome == "superseded"
    assert not await store.read(Q.FLUSH_USER_LEASES, {"userId": "u"})


if __name__ == "__main__":
    asyncio.run(subprocess_writer())
