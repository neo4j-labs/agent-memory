"""A rejected append must not reappear through a still-visible run."""

import pytest

from neo4j_agent_memory import Grant, NotFoundError, Scope, ScopeError, engine
from support.sync_cases import RUN, pair
from test_write_outcome import judge
from write_fakes import ScriptedLLM, ent, extract_reply, item, items_reply, targets


@pytest.mark.parametrize("pulled", [True, False])
async def test_revoked_append_hidden_from_transcripts_and_summaries(pair, pulled):
    cache, source, peer = pair
    if pulled:
        await source.short_term.add_message(RUN, "assistant", "Welcome", token_count=2)
        await cache.slices.pull(peer, users=["sam"])
    else:
        await cache.slices.pull(peer, users=["sam"])
        await cache.short_term.add_message(RUN, "assistant", "Welcome", token_count=2)
        assert (await cache.outbox.push(peer)).applied == 1
    await cache.short_term.add_message(RUN, "user", "Restricted reply", token_count=9)
    before = await cache.runs.get(RUN)
    assert (before.message_count, before.token_count, before.first_user_message) == (2, 11, "Restricted reply")

    grants = peer.grants
    peer.grants = (Grant("user:sam", "read"),)
    report = await cache.outbox.push(peer)
    assert report.rejected == 1 and report.failures[0].error == "forbidden"
    await _only_welcome(cache)
    peer.grants = grants
    await cache.slices.pull(peer, users=["sam"])
    await _only_welcome(cache)
    await cache.outbox.retry([report.failures[0].id])
    await _only_welcome(cache)
    assert (await cache.outbox.push(peer)).applied == 1
    restored = await cache.runs.get(RUN)
    assert [line.message.content for line in restored.transcript] == ["Welcome", "Restricted reply"]


async def _only_welcome(cache):
    original = await cache.short_term.get_conversation(RUN)
    assert [m.content for m in original.messages] == ["Welcome"]
    assert original.message_count == 1
    [listed] = await cache.short_term.list_sessions(RUN)
    assert listed.message_count == 1
    run = await cache.runs.get(RUN)
    assert [line.message.content for line in run.transcript] == ["Welcome"]
    [summary] = (await cache.runs.list(RUN)).items
    for row in (run, summary):
        assert (row.message_count, row.token_count, row.first_user_message) == (1, 2, None)
    [day] = await cache.runs.daily(Scope.agent("desk"), 1, "UTC")
    assert day.tokens == 2


async def test_rejected_new_run_hidden_before_paging(pair):
    cache, source, peer = pair
    await source.runs.start(Scope("sam", "prior", agent_id="desk"), task="Public task")
    await cache.slices.pull(peer, users=["sam"])
    await cache.runs.start(RUN, task="Restricted task")
    assert (await cache.runs.get(RUN)).task == "Restricted task"
    peer.grants = (Grant("user:sam", "read"),)
    assert (await cache.outbox.push(peer)).rejected == 1
    assert await cache.runs.get(RUN) is None
    page = await cache.runs.list(RUN, limit=1)
    assert [item.id for item in page.items] == ["prior"]
    assert page.next is None
    with pytest.raises(NotFoundError):
        await cache.verdicts.state(RUN)
    with pytest.raises(NotFoundError):
        await cache.verdicts.list(RUN)


async def test_rejected_trace_payloads_hidden_from_run_aggregates(pair):
    cache, source, peer = pair
    trace = await source.reasoning.start_trace(RUN, "Original")
    original = await source.reasoning.add_step(RUN, trace.id, action="visible")
    await source.reasoning.complete_trace(RUN, trace.id, outcome="Accepted")
    await cache.slices.pull(peer, users=["sam"])
    await cache.reasoning.record_tool_call(RUN, original.id, "private", {}, result="Restricted", status="error")
    await cache.reasoning.add_step(RUN, trace.id, action="restricted")
    added = await cache.reasoning.start_trace(RUN, "Private task")
    await cache.reasoning.complete_trace(RUN, added.id, outcome="Restricted")
    before = await cache.runs.get(RUN)
    assert (before.step_count, before.tool_call_count, before.task) == (2, 1, "Private task")
    scope = Scope.workspace()
    assert "Restricted" in (await cache.runs.tool_gaps(scope))[0].snippets[0]
    peer.grants = (Grant("user:sam", "read"),)
    report = await cache.outbox.push(peer)
    assert (report.rejected, report.blocked) == (1, 3)
    run = await cache.runs.get(RUN)
    assert (run.step_count, run.tool_call_count, run.task, run.outcome, run.success) == (1, 0, "Original", "Accepted", None)
    [line] = run.transcript
    assert line.step.id == original.id and not line.step.tool_calls
    assert await cache.runs.step_vocabulary(scope) == [("visible", 1)]
    assert not await cache.runs.tool_usage(scope)
    assert not await cache.runs.tool_gaps(scope)
    cache.llm = ScriptedLLM(judge)
    cache.config = cache.config.with_values({"outcome.enabled": True})
    await cache.flush()
    [prompt] = cache.llm.windows
    assert "visible" in prompt and "restricted" not in prompt.lower() and "private" not in prompt.lower()


def _facts(text):
    replies = [item("fact", i, body, subject="Museum", predicate="opens", object=body, about_speaker=False)
               for i, _, body in targets(text)]
    return items_reply(*replies)(text)


@pytest.mark.parametrize("scoped", [False, True])
async def test_flush_and_explicit_stages_skip_rejected_messages_until_accepted(pair, scoped):
    cache, source, peer = pair
    await source.short_term.add_message(RUN, "user", "Accepted: opens at nine.", message_id="ok")
    await cache.slices.pull(peer, users=["sam"])
    await cache.short_term.add_message(RUN, "user", "Restricted: opens at ten.", message_id="denied")
    grants = peer.grants
    peer.grants = (Grant("user:sam", "read"),)
    report = await cache.outbox.push(peer)
    assert report.rejected == 1

    cache.llm = ScriptedLLM(_facts, by_format={"Judged": judge})
    cache.config = cache.config.with_values({
        "distill.enabled": True, "distill.prompt": "distill-v3", "outcome.enabled": True,
        "outcome.conversations": True, "outcome.min_messages": 1,
    })
    scope = RUN if scoped else None
    await cache.flush(scope)
    assert len(cache.llm.windows) == 2
    assert all("Accepted" in w and "Restricted" not in w for w in cache.llm.windows)
    await cache.flush(scope)
    assert len(cache.llm.windows) == 2
    with pytest.raises(ScopeError):
        await engine.run_stage(cache, "distill", RUN, ["denied"])
    await engine.run_stage(cache, "distill", RUN, ["ok"])
    assert "Restricted" not in str(cache.llm.windows)
    await cache.outbox.retry([report.failures[0].id])
    await cache.flush(scope)
    assert "Restricted" not in str(cache.llm.windows)
    peer.grants = grants
    assert (await cache.outbox.push(peer)).applied == 1
    await cache.flush(scope)
    assert "Restricted" in str(cache.llm.windows)


async def test_rejection_invalidates_only_affected_derived_work_and_resets_the_cursor(pair):
    cache, source, peer = pair
    other = Scope("sam", "unrelated", agent_id="desk")
    for scope in (RUN, other):
        await source.short_term.add_message(scope, "user", "Accepted museum schedule " + scope.conversation_id)
    await cache.slices.pull(peer, users=["sam"])
    await cache.short_term.add_message(RUN, "user", "Restricted museum schedule")
    cache.llm = ScriptedLLM(_facts)
    cache.config = cache.config.with_values({"distill.enabled": True, "distill.prompt": "distill-v3"})
    await cache.flush()
    assert (await cache.search("Restricted", RUN, kinds=["fact"])).hits
    [kept] = (await cache.search("unrelated", other, kinds=["fact"])).items()
    grants = peer.grants
    peer.grants = (Grant("user:sam", "read"),)
    assert (await cache.outbox.push(peer)).rejected == 1
    assert not (await cache.search("Restricted", RUN, kinds=["fact"])).hits
    assert (await cache.lookup(other, kept.identifier))[0].rev == kept.rev
    cache.llm.calls.clear()
    await cache.flush()
    [window] = cache.llm.windows
    assert "Accepted museum schedule visit" in window and "Restricted" not in window
    peer.grants = grants
    await cache.slices.pull(peer, users=["sam"])
    await cache.flush()
    assert (await cache.search("Accepted", RUN, kinds=["fact"])).hits
    assert not (await cache.search("Restricted", RUN, kinds=["fact"])).hits


async def test_rejection_clears_cached_entity_summary_and_reflection_without_republishing(pair):
    cache, _, peer = pair
    await cache.slices.pull(peer, users=["sam"])
    await cache.remember(RUN, [{"role": "user", "content": "Restricted has a museum."}])
    cache.llm = ScriptedLLM(by_format={
        "Extracted": extract_reply([ent("Restricted", "organization", "Restricted description")]),
        "Summary": lambda _: '{"summary":"Restricted has a museum."}',
    })
    cache.config = cache.config.with_values({
        "extract.enabled": True, "summarize.enabled": True, "summarize.min_open_targets": 1,
        "summarize.reflect_min_observations": 1,
    })
    await cache.flush()
    derived = "MATCH (n {syncState:'derived'}) RETURN labels(n) AS labels"
    labels = {label for row in await cache.store.read(derived, {}) for label in row["labels"]}
    assert {"Entity", "EntityContribution", "Observation", "Reflection"} <= labels
    assert (await cache.search("Restricted", RUN, kinds=["entity"])).hits
    assert await cache.runs.observations(Scope.workspace())
    peer.grants = (Grant("user:sam", "read"),)
    assert (await cache.outbox.push(peer)).rejected == 1
    assert not (await cache.search("Restricted", RUN, kinds=["entity"])).hits
    assert not await cache.runs.observations(Scope.workspace())
    assert not await cache.store.read(derived, {})
    cache.llm.calls.clear()
    await cache.flush()
    assert not cache.llm.calls
    with pytest.raises(ScopeError):
        await cache.flush(RUN)


async def test_rejected_extraction_cannot_replace_a_pulled_description(pair):
    cache, source, peer = pair
    entity = await source.long_term.add_entity(RUN, "Museum", "organization", description="Accepted description")
    await cache.slices.pull(peer, users=["sam"])
    await cache.remember(RUN, [{"role": "user", "content": "Museum has a restricted description."}])
    cache.llm = ScriptedLLM(extract_reply([ent("Museum", "organization", "Restricted description")]))
    cache.config = cache.config.with_values({"extract.enabled": True})
    await cache.flush()
    peer.grants = (Grant("user:sam", "read"),)
    assert (await cache.outbox.push(peer)).rejected == 1
    pulled = await cache.long_term.get_entity(RUN, entity.id)
    assert (pulled.description, pulled.rev) == (entity.description, entity.rev)


async def test_rejected_append_keeps_pulled_observations_reflections_and_statements(pair):
    cache, source, peer = pair
    config = {"summarize.enabled": True, "summarize.min_open_targets": 1, "summarize.reflect_min_observations": 1,
              "distill.enabled": True, "distill.prompt": "distill-v3"}
    source.config = source.config.with_values(config)
    source.llm = ScriptedLLM(_facts, by_format={"Summary": lambda _: '{"summary":"Accepted hours."}'})
    await source.short_term.add_message(RUN, "user", "Accepted hours.")
    await source.flush()
    await cache.slices.pull(peer, users=["sam"])
    query = ("MATCH (n {syncState:'pulled'}) WHERE n:Observation OR n:Reflection OR n:Statement "
             "RETURN labels(n) AS labels, properties(n) AS props ORDER BY n.id")
    before = await cache.store.read(query, {})
    assert {"Observation", "Reflection", "Fact"} <= {label for row in before for label in row["labels"]}
    await cache.short_term.add_message(RUN, "user", "Restricted hours.")
    cache.config = cache.config.with_values(config)
    cache.llm = ScriptedLLM(items_reply(), by_format={"Summary": lambda _: '{"summary":"Restricted hours."}'})
    await cache.flush()
    peer.grants = (Grant("user:sam", "read"),)
    assert (await cache.outbox.push(peer)).rejected == 1
    assert await cache.store.read(query, {}) == before
