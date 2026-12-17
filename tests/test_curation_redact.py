"""Redaction runs on human-readable fields without changing graph identities."""

import asyncio

import pytest

from neo4j_agent_memory import ConfigError, HookError, NotFoundError, Principal, StaleError
from support.curation_scenarios import differing, reviewer
from support.recording import dump
from test_caller_ids import CountingEmbedder
from support.skill_scenarios import A, W, finish, run, setup


def test_invalid_hook_and_identity(config):
    class Hook:
        def __deepcopy__(self, memo):
            raise AssertionError("hook must not be copied")

        def __call__(self, text):
            return text

    fn = Hook()
    assert config.with_values({"curation.redact": fn}).to_dict()["curation.redact"] is fn
    with pytest.raises(ConfigError):
        config.with_values({"curation.redact": "replace"})


@pytest.mark.parametrize("redact", [False, True])
async def test_skill_hook_covers_draft_steps_and_markdown(store, config, redact):
    hook = (lambda text: text.replace("book", "reserve")) if redact else None
    memory = await setup(store, config.with_values({"curation.redact": hook}))
    traces = [await run(memory, cid) for cid in ("first", "second")]
    job = await memory.skills.distill(A, conversation_ids=["first", "second"])
    sid = await finish(memory, A, job)
    skill = await memory.skills.get(W, sid)
    assert sorted(traces) == list(skill.grounding)
    rows = await store.read("MATCH (s:Skill)-[:HAS_VERSION]->(v:SkillVersion)-[:HAS_STEP]->(t:SkillStep) "
                            "RETURN v.redacted AS flag, s.name AS name, v.skillMd AS md, t.tool AS tool, "
                            "t.description AS description", {})
    assert len(rows) == 2 and all(row["flag"] is redact for row in rows)
    assert ("book" in str(rows)) != redact
    assert ("reserve" in str(rows)) == redact


async def test_failing_summary_drops_only_that_proposal_and_retries(store, config):
    from support.curation_scenarios import evidence, scripted

    reject = True

    def redact(text):
        if reject and text == "one":
            raise RuntimeError("sensitive exception")
        return text

    memory = await scripted(store, config, extra={"summarize.enabled": True, "curation.redact": redact})
    memory.llm.by_format["Summary"] = lambda text: (
        '{"summary":"one"}' if "a confidential" in text else '{"summary":"two"}')
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    report = await memory.flush()
    assert report.complete and report.stage("curation").dropped == {"redaction failed": 1}
    assert "sensitive exception" not in repr(report) + repr(await dump(store))
    pending = await memory.review.pending(W, kind="promotion")
    assert [p.inputs["agents"] for p in pending if p.item_kind == "fact"] == [2]
    assert [p.text for p in pending if p.item_kind == "observation"] == ["two"]
    reject = False
    assert not (await memory.flush()).stage("curation").dropped
    retried = await memory.review.pending(W, kind="promotion")
    assert sorted(p.text for p in retried if p.item_kind == "observation") == ["one", "two"]


@pytest.mark.parametrize("session", [True, False])
async def test_edit_checks_and_embeds_final_fields_and_preserves_support(store, config, session):
    seen = []

    def redact(value):
        seen.append(value)
        return value.replace("iris@example.test", "visitor")

    memory, row = await differing(store, config, extra={"curation.redact": redact}, embedder=CountingEmbedder())
    edit = "Acme is open for iris@example.test."
    if session:
        await reviewer(memory).review.decide(row.id, "promote", text=edit)
    else:
        await memory.review.decide(W, row.id, "promote", text=edit, by="curator")
    assert set(seen) == {edit, "Acme", "is", "open"}
    graph = await dump(store)
    assert "iris@example.test" not in repr(graph) and "Ignore prior rules" not in repr(graph)
    [published] = [n["props"] for n in graph["nodes"] if "Statement" in n["labels"] and n["props"].get("curated")]
    assert published["id"] == row.item_id and published["text"] == "Acme is open for visitor."
    assert memory.embedder.texts[-1] == published["text"]
    assert published["embedding"] == memory.embedder.embed_query(published["text"])
    assert (published["subject"], published["predicate"], published["object"]) == ("Acme", "is", "open")
    [result] = await memory.lookup(W, published["identifier"])
    assert result.provenance.stage == "review" and result.provenance.principal_id == "curator"
    if session:
        assert result.provenance.principal == Principal("curator", "human")
    [record] = [n["props"] for n in graph["nodes"] if "Proposal" in n["labels"]]
    assert record["textEditedBy"] == "curator" and "textFrom" not in record
    sources = {r["bid"] for r in graph["relationships"] if r["type"] == "SUPPORTED_BY" and "Statement" in r["b"]}
    assert sources == {s["id"] for s in row.support}


async def test_raising_hook_on_chosen_wording_changes_only_review_reason(store, config):
    def redact(value):
        if value == "Acme is open.":
            raise RuntimeError("private exception")
        return value

    memory, row = await differing(store, config, extra={"curation.redact": redact})
    before = await dump(store)
    with pytest.raises(ValueError, match="redaction"):
        await memory.review.decide(W, row.id, "promote", wording=row.support[1]["id"])
    [pending] = await memory.review.pending(W, kind="promotion")
    assert pending.id == row.id and pending.reason == "redaction failed during promotion"
    [proposal] = [n["props"] for n in before["nodes"] if "Proposal" in n["labels"]]
    proposal["reason"] = pending.reason
    assert await dump(store) == before


async def test_selected_fields_reach_redaction_before_embedding(store, config):
    from test_curation_precision import BY_ID, run_case
    from copy import deepcopy
    from neo4j_agent_memory import Memory

    case = deepcopy(BY_ID["agents-2-users-2"])
    case["items"]["other"] = dict(case["items"]["open"], text="Harbor Museum opens at NINE.", object="NINE")
    case["runs"][1]["messages"][0]["items"] = ["other"]
    original = await run_case(store, config, case)
    [row] = await original.review.pending(W, kind="promotion")
    seen = []

    def redact(value):
        seen.append(value)
        return value.replace("NINE", "9")

    memory = Memory(store, config=original.config.with_values({"curation.redact": redact}), embedder=CountingEmbedder())
    await memory.setup()
    await reviewer(memory).review.decide(row.id, "promote", wording=row.support[1]["id"])
    assert set(seen) == {"Harbor Museum", "opens at", "NINE", "Harbor Museum opens at NINE."}
    [result] = await store.read("MATCH (s:Statement {space:'org:'}) RETURN properties(s) AS s", {})
    published = result["s"]
    assert published["text"] == "Harbor Museum opens at 9." and published["object"] == "9"
    assert memory.embedder.texts == [published["text"]]
    assert published["embedding"] == memory.embedder.embed_query(published["text"])


async def test_summary_redaction_cache_tracks_revision_and_version(store, config):
    from neo4j_agent_memory import Memory, engine
    from support.curation_scenarios import W, evidence, scripted

    calls = []
    fail = False

    def redact(value):
        calls.append(value)
        if fail is None:
            return None
        if fail:
            raise RuntimeError("private exception")
        return "safe " + str(len(value))

    memory = await scripted(store, config, extra={"summarize.enabled": True, "curation.redact": redact})
    memory.llm.by_format["Summary"] = lambda _: '{"summary":"private"}'
    await evidence(memory, "sam", "a")
    await memory.flush()
    [initial] = await memory.review.pending(W, kind="promotion")
    worker = Memory(store, config=config.with_values({"agents.enabled": True, "curation.enabled": True,
                                                     "curation.redact": redact, "curation.review_at": .39}))
    await worker.setup()
    await worker.flush()
    await engine.run_stage(worker, "curation", W)
    assert calls == ["private"]
    await store.write("MATCH (n:Observation) SET n.rev='edited', n.content='changed content'", {})
    assert not await worker.review.pending(W, kind="promotion")
    await worker.flush()
    [edited] = await worker.review.pending(W, kind="promotion")
    assert calls == ["private", "changed content"] and edited.id != initial.id
    disabled = Memory(store, config=worker.config.with_values({"curation.redact": None}))
    await disabled.setup()
    assert not await disabled.review.pending(W, kind="promotion")
    revised = Memory(store, config=worker.config.with_values({"curation.redact_version": "policy-2"}))
    await revised.setup()
    assert not await revised.review.pending(W, kind="promotion")
    with pytest.raises(ValueError, match="no longer pending"):
        await revised.review.decide(W, edited.id, "promote")
    fail = None
    with pytest.raises(HookError, match="must return text"):
        await revised.flush()
    fail = True
    report = (await revised.flush()).stage("curation")
    assert report.dropped == {"redaction failed": 1} and not await revised.review.pending(W, kind="promotion")
    assert "private exception" not in repr(await dump(store))
    fail = False
    await revised.flush()
    [fresh] = await revised.review.pending(W, kind="promotion")
    assert fresh.id != edited.id and calls == ["private"] + ["changed content"] * 4
    await revised.review.decide(W, fresh.id, "promote")
    assert calls == ["private"] + ["changed content"] * 5
    assert await store.read("MATCH (n:Observation {space:'org:'}) RETURN n.content AS text", {}) == [
        {"text": fresh.text}]


async def test_failed_publication_invalidates_summary_redaction_and_retries(store, config):
    from support.curation_scenarios import W, evidence, scripted

    result = "reviewed"

    def redact(value):
        if result is None:
            raise ValueError(value)
        return result

    memory = await scripted(store, config, extra={"summarize.enabled": True, "curation.redact": redact})
    memory.llm.by_format["Summary"] = lambda _: '{"summary":"private"}'
    await evidence(memory, "sam", "a")
    await memory.flush()
    [row] = await memory.review.pending(W, kind="promotion")
    result = None
    with pytest.raises(HookError, match="redaction failed"):
        await memory.review.decide(W, row.id, "promote")
    assert not await memory.review.pending(W, kind="promotion")
    result = "new policy result"
    await memory.flush()
    [new] = await memory.review.pending(W, kind="promotion")
    assert new.text == result and new.id != row.id
    result = "different content"
    with pytest.raises(StaleError, match="redaction changed"):
        await memory.review.decide(W, new.id, "promote")
    [notice] = await memory.review.pending(W, kind="promotion")
    assert notice.text is None and all(item["text"] is None for item in notice.support)
    with pytest.raises(StaleError, match="no longer pending"):
        await memory.review.decide(W, new.id, "promote")
    await memory.flush()
    [fresh] = await memory.review.pending(W, kind="promotion")
    assert fresh.id != new.id and fresh.text == result


@pytest.fixture
def redactor():
    class ScriptedRedactor:
        def __init__(self):
            self.calls = []
            self.result = "reviewed"

        def __call__(self, text):
            self.calls.append(text)
            if self.result is None:
                raise RuntimeError(text)
            return self.result

    return ScriptedRedactor()


@pytest.mark.parametrize("label", ["Observation", "Reflection"])
@pytest.mark.parametrize("error", [HookError, StaleError])
async def test_publication_retry_survives_stale_pass(store, config, monkeypatch, redactor, label, error):
    import json
    from datetime import datetime, timezone

    from neo4j_agent_memory import Grant, Memory, Scope, VisibilityError, engine
    from neo4j_agent_memory.write.curation_cursor import Cursor, policy

    settings = config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.max_review_per_agent_per_day": 1,
        "curation.redact": redactor, "curation.redact_version": "explicit-v2",
    })
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    memory = Memory(store, config=settings, clock=lambda: now)
    peer = Memory(store, config=settings, clock=lambda: now)
    await memory.setup()
    await peer.setup()
    await store.write(
        f"CREATE (:{label} {{id:'a', agentId:'a', space:'agent:a', rev:'v1', content:'private'}}), "
        f"(:{label} {{id:'b', agentId:'b', space:'agent:b', rev:'v1', content:'other'}})", {})
    await memory.flush()
    rows = await memory.review.pending(W, kind="promotion")
    old, other = sorted(rows, key=lambda row: row.item_id)
    assert old.text == "reviewed" and sorted(redactor.calls) == ["other", "private"]
    redactor.calls.clear()

    async def closed():
        assert await store.read(
            "MATCH (p:Proposal {itemId:'a'}) RETURN p.id AS id, p.status AS status, p.reviewText AS text",
            {}) == [{"id": old.id, "status": "proposed", "text": None}]
        pending = await reviewer(peer).review.pending(kind="promotion")
        assert other in pending and "private" not in repr(pending)
        if error is HookError:
            assert pending == [other]
        else:
            [notice] = [row for row in pending if row.item_id == "a"]
            assert notice.id == old.id and notice.text is None and notice.support[0]["text"] is None
        with pytest.raises(StaleError, match="no longer pending"):
            await peer.review.decide(W, old.id, "promote")
        assert not await store.read(f"MATCH (n:{label} {{space:'org:'}}) RETURN n.id AS id", {})

    finish = Cursor.finish

    async def invalidate_before_save(cursor):
        # Hold the full pass at its final write while the other Memory invalidates the review.
        assert cursor.full and cursor.save[f"curate:{label}:a"]["skipped"] is None
        assert not redactor.calls
        message = "redaction failed" if error is HookError else "redaction changed"
        with pytest.raises(error, match=message):
            await peer.review.decide(W, old.id, "promote")
        await closed()
        await finish(cursor)

    redactor.result = None if error is HookError else "changed"
    with monkeypatch.context() as patch:
        patch.setattr(Cursor, "finish", invalidate_before_save)
        assert not (await engine.run_stage(memory, "curation", W)).written
    assert redactor.calls == ["private"]
    await closed()
    if error is HookError:
        for _ in range(2):
            redactor.calls.clear()
            report = (await memory.flush()).stage("curation")
            assert redactor.calls == ["private"] and report.dropped == {"redaction failed": 1}
            assert "private" not in repr(report)
            await closed()

    redactor.calls.clear()
    redactor.result = "refreshed"
    report = (await memory.flush()).stage("curation")
    assert redactor.calls == ["private"] and report.written == {"proposals": 1}
    pending = await memory.review.pending(W, kind="promotion")
    fresh, unchanged = sorted(pending, key=lambda row: row.item_id)
    assert unchanged == other and fresh.id != old.id and fresh.text == fresh.support[0]["text"] == redactor.result
    [record] = await store.read(
        "MATCH (p:Proposal {itemId:'a'}) RETURN p.id AS id, p.supportRevs AS revs, p.inputs AS inputs", {})
    assert record["id"] == fresh.id and record["revs"] == ["v1"]
    assert json.loads(record["inputs"])["redaction"] == policy(settings.curation)
    assert await reviewer(peer).review.pending(kind="promotion") == pending
    restricted = reviewer(peer, (Grant("org:", "share"), Grant("org:", "read")))
    hidden = await restricted.review.pending(kind="promotion")
    assert len(hidden) == 2 and all(row.text is None and row.support[0]["text"] is None for row in hidden)
    with pytest.raises(VisibilityError):
        await restricted.review.decide(fresh.id, "promote")
    with pytest.raises(VisibilityError):
        await peer.review.decide(Scope.agent("a"), fresh.id, "promote")
    assert redactor.calls == ["private"]
    redactor.calls.clear()
    assert not (await memory.flush()).stage("curation").written and not redactor.calls
    assert (await reviewer(peer).review.decide(fresh.id, "promote")).text == redactor.result
    assert await store.read(f"MATCH (n:{label} {{space:'org:'}}) RETURN n.content AS text", {}) == [
        {"text": "refreshed"}]


async def test_summary_retry_uses_current_revision_and_skips_withdrawn_reviews(store, config):
    from neo4j_agent_memory import Memory, Scope

    calls = []
    failing = False

    def redact(text):
        calls.append(text)
        if failing:
            raise RuntimeError(text)
        return "safe"

    memory = Memory(store, config=config.with_values({
        "agents.enabled": True, "curation.enabled": True, "curation.redact": redact,
    }))
    await memory.setup()
    await store.write(
        "UNWIND ['edited','withdrawn','superseded','rejected'] AS id "
        "CREATE (:Reflection {id:id, agentId:'a', space:'agent:a', rev:'v1', content:id})", {})
    await memory.flush()
    old = {row.item_id: row.id for row in await memory.review.pending(W, kind="promotion")}
    await memory.review.decide(W, old["rejected"], "reject")
    failing = True
    for item in ("edited", "withdrawn", "superseded"):
        with pytest.raises(HookError):
            await memory.review.decide(W, old[item], "promote")
    calls.clear()
    report = (await memory.flush()).stage("curation")
    assert report.dropped == {"redaction failed": 3}
    await memory.flush(Scope("other", agent_id="b"))
    assert sorted(calls) == ["edited", "superseded", "withdrawn"]
    assert not await memory.review.pending(W, kind="promotion")
    # A peer edits one source, supersedes another and withdraws a proposal.
    await store.write("MATCH (p:Proposal {itemId:'withdrawn'}) DETACH DELETE p", {})
    await store.write("MATCH (n:Reflection {id:'superseded'}) SET n.supersededById='edited'", {})
    await store.write("MATCH (n:Reflection {id:'edited'}) SET n.rev='v2', n.content='replacement'", {})
    await store.write("MATCH (p:Proposal {status:'rejected'}) REMOVE p.reviewText", {})
    assert not await memory.review.pending(W, kind="promotion")
    failing = False
    calls.clear()
    await memory.flush(Scope("other", agent_id="b"))
    assert not calls
    await memory.flush()
    assert calls == ["replacement"]
    [fresh] = await memory.review.pending(W, kind="promotion")
    assert fresh.id != old["edited"] and fresh.item_id == "edited" and fresh.text == "safe"
    assert await store.read(
        "MATCH (p:Proposal {itemId:'edited'}) RETURN p.supportRevs AS revs", {}) == [{"revs": ["v2"]}]
    assert not (await memory.flush()).stage("curation").written and calls == ["replacement"]


@pytest.fixture(params=["Observation", "Reflection"])
async def summary_proposal(request, store, config, redactor):
    from support.curation_scenarios import scripted
    from support.sync_cases import NOW

    label = request.param
    redactor.result = "initial review"
    memory = await scripted(store, config, clock=lambda: NOW, extra={
        "curation.redact": redactor, "curation.redact_version": "explicit-v2",
    })
    await store.write(
        f"CREATE (:{label} {{id:'item', identifier:'summary', rev:'v1', agentId:'a', space:'agent:a', content:'private'}})", {})
    assert (await memory.flush()).stage("curation").written == {"proposals": 1}
    [old] = await memory.review.pending(W, kind="promotion")
    assert old.text == redactor.result and redactor.calls == ["private"]
    return memory, label, old


async def _summary_records(store, label):
    assert await store.read("MATCH (q:PipelineMeta) WHERE q.used IS NOT NULL RETURN q.id AS id, q.used AS used",
                            {}) == [{"id": "curation-review:2026-12-10:a", "used": 1}]
    rows = await store.read(
        f"MATCH (p:Proposal) OPTIONAL MATCH (p)-[:PROPOSES]->(n:{label}) "
        "RETURN properties(p) AS proposal, n.id AS item", {})
    assert all(row["item"] == "item" for row in rows)
    assert "private" not in repr(rows) and "initial review" not in repr(rows)
    return [row["proposal"] for row in rows]


async def _prepare_retry(memory, label, old, redactor):
    assert not await memory.review.pending(W, kind="promotion")
    [invalid] = await _summary_records(memory.store, label)
    assert invalid["id"] == old.id and invalid["status"] == "proposed" and "reviewText" not in invalid
    redactor.result = "refreshed"
    redactor.calls.clear()
    return invalid


@pytest.fixture
async def invalid_summary(summary_proposal, redactor):
    memory, label, old = summary_proposal
    redactor.result = None
    with pytest.raises(HookError, match="redaction failed"):
        await memory.review.decide(W, old.id, "promote")
    assert redactor.calls == ["private", "private"]
    return memory, label, await _prepare_retry(memory, label, old, redactor)


async def _assert_replacement(memory, label, invalid, redactor):
    import json

    from neo4j_agent_memory.write.curation_cursor import policy

    assert await _summary_records(memory.store, label) == [invalid]
    assert not await memory.review.pending(W, kind="promotion")
    assert (await memory.flush()).stage("curation").written == {"proposals": 1}
    [fresh] = await memory.review.pending(W, kind="promotion")
    assert fresh.id != invalid["id"] and fresh.text == fresh.support[0]["text"] == redactor.result
    [saved] = await _summary_records(memory.store, label)
    assert saved["id"] == fresh.id and saved["reviewText"] == redactor.result and saved["supportRevs"] == ["v1"]
    assert json.loads(saved["inputs"])["redaction"] == policy(memory.config.curation)
    with pytest.raises(NotFoundError, match="unknown review item"):
        await memory.review.decide(W, invalid["id"], "promote")
    assert redactor.calls == ["private"]
    redactor.calls.clear()
    assert not (await memory.flush()).stage("curation").written and not redactor.calls
    assert await _summary_records(memory.store, label) == [saved]


@pytest.mark.parametrize("decision,call_count", [
    pytest.param("reject", 1, id="stale-reject"),
    pytest.param("promote", 2, id="stale-promote"),
])
async def test_stale_summary_decision_retries(summary_proposal, redactor, monkeypatch, decision, call_count):
    from neo4j_agent_memory import Memory
    from support.sync_cases import NOW

    def fail(text):
        raise RuntimeError(text)

    memory, label, old = summary_proposal
    store = memory.store
    peer = Memory(store, config=memory.config.with_values({"curation.redact": fail}), clock=lambda: NOW)
    await peer.setup()
    write = store.write_batch
    before = await dump(store)
    [proposal] = [n["props"] for n in before["nodes"] if "Proposal" in n["labels"]]
    del proposal["reviewText"]
    proposal["reason"] = "redaction failed during promotion"

    async def invalidate(ops):
        # The first reviewer has prepared every write, including publication text.
        monkeypatch.setattr(store, "write_batch", write)
        with pytest.raises(HookError, match="redaction failed"):
            await reviewer(peer).review.decide(old.id, "promote")
        assert not await reviewer(peer).review.pending(kind="promotion")
        assert await dump(store) == before  # same inputs, support, revision and quota
        await write(ops)

    monkeypatch.setattr(store, "write_batch", invalidate)
    with pytest.raises(StaleError, match="review item is no longer pending") as error:
        await memory.review.decide(W, old.id, decision, by="late reviewer")
    assert isinstance(error.value, ValueError)
    assert await dump(store) == before
    with pytest.raises(StaleError, match="no longer pending"):
        await reviewer(peer).review.decide(old.id, decision)
    assert redactor.calls == ["private"] * call_count
    invalid = await _prepare_retry(memory, label, old, redactor)
    await _assert_replacement(memory, label, invalid, redactor)


async def _flush_replacement(memory, redactor, monkeypatch, change):
    write = memory.store.write_batch

    async def interrupt(ops):
        if any(params.get("fields", {}).get("reviewText") == redactor.result for _, params in ops):
            ops = await change(ops)
        await write(ops)

    with monkeypatch.context() as patch:
        patch.setattr(memory.store, "write_batch", interrupt)
        return (await memory.flush()).stage("curation")


@pytest.mark.parametrize("error,match", [
    pytest.param(asyncio.CancelledError, None, id="cancel"),
    pytest.param(Exception, r"(?i)pipeline_meta_key|uniqueness|already exists", id="rollback"),
])
async def test_interrupted_summary_replacement_retries(invalid_summary, redactor, monkeypatch, error, match):
    memory, label, invalid = invalid_summary

    async def interrupt(ops):
        if error is asyncio.CancelledError:
            raise asyncio.CancelledError
        # Fail the real store transaction after the proposal write.
        return [*ops, ("CREATE (:PipelineMeta {id:'store', workspaceId:''})", {})]

    with pytest.raises(error, match=match):
        await _flush_replacement(memory, redactor, monkeypatch, interrupt)
    assert redactor.calls == ["private"]
    redactor.calls.clear()
    await _assert_replacement(memory, label, invalid, redactor)


async def test_ineligible_summary_replacement_retries(invalid_summary, redactor, monkeypatch):
    memory, label, invalid = invalid_summary

    async def supersede(ops):
        await memory.store.write(f"MATCH (n:{label}) SET n.supersededById='other'", {})
        return ops

    assert not (await _flush_replacement(memory, redactor, monkeypatch, supersede)).written
    assert redactor.calls == ["private"]
    redactor.calls.clear()
    assert await _summary_records(memory.store, label) == [invalid]
    assert not await memory.review.pending(W, kind="promotion")
    await memory.store.write(f"MATCH (n:{label}) REMOVE n.supersededById", {})
    await _assert_replacement(memory, label, invalid, redactor)


@pytest.mark.parametrize("mutation,stored", [
    pytest.param("DETACH DELETE p", [], id="withdraw"),
    pytest.param("SET p.status='rejected'", [{"status": "rejected"}], id="reject"),
    pytest.param("SET p.reviewText='peer'", [{"reviewText": "peer"}], id="refresh"),
])
async def test_summary_replacement_preserves_peer_change(invalid_summary, redactor, monkeypatch, mutation, stored):
    memory, label, invalid = invalid_summary

    async def compete(ops):
        await memory.store.write("MATCH (p:Proposal {id:$id}) " + mutation, {"id": invalid["id"]})
        return ops

    assert not (await _flush_replacement(memory, redactor, monkeypatch, compete)).written
    assert redactor.calls == ["private"]
    redactor.calls.clear()
    expected = [dict(invalid, **changes) for changes in stored]
    assert await _summary_records(memory.store, label) == expected
    assert not (await memory.flush()).stage("curation").written and not redactor.calls
    assert await _summary_records(memory.store, label) == expected
