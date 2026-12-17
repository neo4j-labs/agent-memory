"""Ownership checks cover every group's exact support before and under the erasure locks."""

from neo4j_agent_memory import Memory, Scope
from neo4j_agent_memory._batching import BATCH_SIZE
from neo4j_agent_memory.forgetting import JOB_READ, deletion_context
from neo4j_agent_memory.write import curation_eligibility as eligibility
from support.curation_scenarios import intervene_after
from support.recording import RecordingStore, writes


async def test_commit_batches_unique_owners_by_label_on_both_passes(store, config):
    recorder = RecordingStore(store)
    memory = Memory(recorder, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    ids = [f"s{i}" for i in range(BATCH_SIZE)]
    await store.write(
        "UNWIND $ids AS id CREATE (:Statement:Fact {id:id,rev:'v',boundUserId:'sam'})", {"ids": ids})
    await store.write(
        "CREATE (:Statement:Fact {id:'target',rev:'t',space:'org:',curated:true,forUserId:'lee'}), "
        "(:Observation {id:'s0',rev:'v',userId:'ana'})", {})
    # One label spans multiple groups and batches. The observation deliberately
    # shares its id and revision with a statement, but has a different owner.
    proposals = [
        dict(kind="fact", supportIds=ids, supportRevs=["v"] * len(ids)),
        dict(kind="fact", supportIds=["s0"], supportRevs=["v"], targetId="target", comparisonRevs=["t"]),
        dict(kind="fact", supportIds=["s1"], supportRevs=["v"]),
        dict(kind="observation", supportIds=["s0"], supportRevs=["v"], _users={"ana"}),
    ]
    recorder.calls.clear()
    assert await eligibility.commit_many(memory, proposals, [])
    owners = eligibility._OWNERS
    queries = {*owners.values(), JOB_READ}
    reads = [(c[1], c[2]["ids"]) for c in recorder.calls if c[0] == "read" and c[1] in queries]
    expected = [(owners["Statement"], ids), (owners["Statement"], ["target"]), (owners["Observation"], ["s0"])]
    assert reads == [*expected, (JOB_READ, ["forget:ana", "forget:lee", "forget:sam"]), *expected]


async def test_commit_checks_each_group_and_reloads_owners_after_locking(store, config, monkeypatch):
    recorder = RecordingStore(store)
    memory = Memory(recorder, config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    await store.write(
        "CREATE (:Statement:Fact {id:'a',rev:'v',boundUserId:'sam'}), "
        "(:Statement:Fact {id:'b',rev:'v',boundUserId:'lee'})", {})
    first = dict(kind="fact", supportIds=["a", "b"], supportRevs=["v", "v"])
    second = dict(kind="fact", supportIds=["a"], supportRevs=["v"])
    for invalid, reads in (
        (dict(second, supportIds=["missing"]), 1),
        (dict(second, supportRevs=["old"]), 1),
        (dict(second, supportRevs=[]), 0),
        (dict(second, supportIds=[], supportRevs=[]), 0),
        (dict(second, _users={"lee"}), 1),
        (dict(second, kind="reflection"), 2),
    ):
        recorder.calls.clear()
        assert not await eligibility.commit_many(memory, [first, invalid], [])
        assert len(recorder.calls) == reads
        assert all(c[0] == "read" and c[1] in eligibility._OWNERS.values() for c in recorder.calls)

    async def replace_owner():
        await store.write("MATCH (n:Statement {id:'a'}) SET n.boundUserId='new'", {})

    recorder.calls.clear()
    intervene_after(monkeypatch, eligibility, "job_versions", replace_owner)
    assert not await eligibility.commit_many(memory, [first, second], [])
    assert not writes(memory)
    owners = eligibility._OWNERS["Statement"]
    assert [c[1] for c in recorder.calls] == [owners, JOB_READ, owners]
    assert recorder.calls[1][2]["ids"] == ["forget:lee", "forget:sam"]


async def test_single_transaction_review_excludes_local_interruption_and_peer_job(store, config):
    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "forget.batch_nodes": None}))
    await memory.setup()
    peer = Memory(store, config=memory.config.with_values({"forget.batch_nodes": 1}))
    await peer.setup()
    proposals = [dict(kind="fact", supportIds=[user], supportRevs=["v"]) for user in ("sam", "lee")]
    async with memory._forget.flush():
        await memory.forget(Scope("sam"))
        # New evidence is valid for the next pass, but this one was interrupted.
        await store.write(
            "UNWIND ['sam','lee'] AS u CREATE (:Statement:Fact {id:u,rev:'v',boundUserId:u, "
            "agentId:'a',space:'agent:a'})", {})
        assert await eligibility.current(memory, proposals) == proposals[1:]
        context = await deletion_context(peer, Scope("lee"), "user_request", None)
        await peer._forget.start_erasure("lee", context)
        assert not await eligibility.current(memory, proposals)
    assert await eligibility.current(memory, proposals) == proposals[:1]
