"""Model calls: metering, caching and failure policy around one LLM call."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingLengthError, Memory, Scope
from neo4j_agent_memory.embedding import cut_utf8, embed_texts
from neo4j_agent_memory.model_calls import (
    Cache,
    FileCache,
    MemoryCache,
    ModelCaller,
    Price,
    Usage,
    cache_key,
)


class CountingEmbedder:
    def __init__(self, dimensions: int = DIM) -> None:
        self.dimensions = dimensions
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return axis(len(text) % DIM)[: self.dimensions] + [0.0] * max(0, self.dimensions - DIM)


@pytest.fixture(params=["memory", "file"])
def cache(request, tmp_path):
    return MemoryCache() if request.param == "memory" else FileCache(tmp_path / "cache")


def test_the_key_depends_on_the_request_and_not_on_dict_order():
    a = cache_key("embedding", "m", {"text": "x", "dimensions": 8})
    assert a == cache_key("embedding", "m", {"dimensions": 8, "text": "x"})
    assert a != cache_key("embedding", "m", {"text": "y", "dimensions": 8})
    assert a != cache_key("embedding", "other", {"text": "x", "dimensions": 8})
    assert a != cache_key("llm", "m", {"text": "x", "dimensions": 8})


def test_a_request_that_is_not_json_is_refused_not_stringified():
    with pytest.raises(TypeError):
        cache_key("embedding", "m", {"text": object()})


def test_both_caches_satisfy_the_protocol_and_return_copies(cache):
    assert isinstance(cache, Cache)
    assert cache.get("k" * 64) is None
    cache.set("k" * 64, [1.0, 2.0])
    first = cache.get("k" * 64)
    assert first == [1.0, 2.0]
    first.append(3.0)
    assert cache.get("k" * 64) == [1.0, 2.0]
    assert len(cache) == 1


def test_a_file_cache_survives_a_new_instance_and_a_corrupt_entry_raises(tmp_path):
    key = "ab" + "c" * 62
    FileCache(tmp_path).set(key, {"v": 1})
    assert FileCache(tmp_path).get(key) == {"v": 1}
    (tmp_path / "ab" / f"{key}.json").write_text("{not json")
    with pytest.raises(ValueError):
        FileCache(tmp_path).get(key)


async def test_a_repeated_request_is_answered_from_the_cache(cache):
    embedder = CountingEmbedder()
    calls = ModelCaller(cache)
    first = await embed_texts(embedder, ["budget", "travel"], DIM, calls=calls, model="m", stage="ingest")
    second = await embed_texts(embedder, ["budget", "travel"], DIM, calls=calls, model="m", stage="ingest")
    assert first == second
    assert sorted(embedder.calls) == ["budget", "travel"]
    row = calls.ledger.total()
    assert (row.requests, row.cache_hits) == (2, 2)


async def test_custom_cache_round_trips_nested_json():
    entries = MemoryCache()
    calls = ModelCaller(SimpleNamespace(get=entries.get, set=entries.set))

    values = [None, True, 0, 0.5, {"text": "café"}]

    async def run():
        return {"values": list(values)}

    result = await calls.call("chat", "m", {}, run, stage="s")
    result["values"].clear()
    hit = await calls.call("chat", "m", {}, boom, stage="s")
    assert hit == {"values": values}
    row = calls.ledger.total()
    assert (row.requests, row.cache_hits, row.failed_requests) == (1, 1, 0)


@pytest.mark.parametrize("operation", ["get", "set"])
async def test_custom_cache_errors_preserve_the_request_count(operation):
    failure = OSError(operation)

    def fail(*args):
        raise failure

    entries = MemoryCache()
    custom = SimpleNamespace(get=entries.get, set=entries.set)
    setattr(custom, operation, fail)
    calls = ModelCaller(custom)
    with pytest.raises(OSError) as caught:
        await calls.call("chat", "m", {}, answer, stage="s")
    assert caught.value is failure
    row = calls.ledger.total()
    assert (row.requests, row.cache_hits, row.failed_requests) == (int(operation == "set"), 0, 0)


async def test_a_different_model_does_not_share_cache_entries():
    embedder, calls = CountingEmbedder(), ModelCaller(MemoryCache())
    await embed_texts(embedder, ["budget"], DIM, calls=calls, model="a")
    await embed_texts(embedder, ["budget"], DIM, calls=calls, model="b")
    assert embedder.calls == ["budget", "budget"]


async def test_a_wrong_length_vector_is_refused_and_never_cached():
    calls = ModelCaller(MemoryCache())
    with pytest.raises(EmbeddingLengthError):
        await embed_texts(CountingEmbedder(DIM + 1), ["x"], DIM, calls=calls, model="m")
    assert len(calls.cache) == 0


async def test_the_ledger_reports_requests_tokens_and_cost_by_stage_and_model():
    calls = ModelCaller(prices={"cheap": Price(1.0, 2.0), "dear": Price(10.0, 20.0)})

    async def answer() -> dict:
        return {"text": "hi"}

    def used(_result) -> Usage:
        return Usage(1_000_000, 500_000)

    await calls.call("llm", "cheap", {"p": 1}, answer, stage="distill", usage=used)
    await calls.call("llm", "dear", {"p": 2}, answer, stage="distill", usage=used)
    await calls.call("llm", "cheap", {"p": 3}, answer, stage="judge", usage=used)
    await calls.call("llm", "unknown", {"p": 4}, answer, stage="judge", usage=used)
    assert calls.ledger.by_stage()["distill"].cost == pytest.approx(2.0 + 20.0)
    assert calls.ledger.by_model()["cheap"].requests == 2
    judge = calls.ledger.by_stage()["judge"]
    assert (judge.requests, judge.unpriced_requests, judge.input_tokens) == (2, 1, 2_000_000)
    assert judge.cost == pytest.approx(2.0)
    assert calls.ledger.total().requests == 4
    assert [(r["stage"], r["model"]) for r in calls.ledger.to_dicts()] == [
        ("distill", "cheap"), ("distill", "dear"), ("judge", "cheap"), ("judge", "unknown")
    ]


# --- Failed calls in the ledger (ADR 0235; review finding LLM-06) ---------------------------------


async def answer() -> dict:
    return {"text": "hi"}


async def boom() -> dict:
    raise TimeoutError("the provider timed out")


class NotSent(Exception):
    possibly_billed = False  # ADR 0136: the call never reached the model


async def settle(gate, stage, model, run):
    """A spending gate's guard: run the call, and on a failure count its worst case as a request."""
    try:
        return await run()
    except BaseException:
        gate.ledger.record(stage, model, Usage(10, 5, 0.01, True))
        raise


class Gate(ModelCaller):
    """A wrapper around `ModelCaller.call`, as a spending gate is: `guard(run)` is what it runs in
    the call's place (refusing it, or running it and settling a failure in the ledger)."""

    def __init__(self, guard) -> None:
        super().__init__()
        self.guard = guard

    async def call(self, kind, model, request, run, *, stage, usage=None):
        return await super().call(kind, model, request, lambda: self.guard(self, stage, model, run), stage=stage,
                                  usage=usage)


async def test_a_call_that_raises_is_not_cached_and_is_ledgered_as_failed_with_no_usage():
    calls = ModelCaller(MemoryCache(), prices={"m": Price(1.0, 1.0)})

    async def rate_limited():
        raise RuntimeError("rate limited")

    with pytest.raises(RuntimeError):
        await calls.call("llm", "m", {"prompt": "secret words"}, rate_limited, stage="s")
    assert len(calls.cache) == 0
    row, = calls.ledger.rows()
    assert (row.stage, row.model, row.failed_requests) == ("s", "m", 1)
    assert (row.requests, row.unpriced_requests, row.input_tokens, row.output_tokens, row.cost) == (0, 0, 0, 0, 0.0)
    # The row holds counts and names only: nothing of the request or the error.
    assert "secret" not in repr(calls.ledger.to_dicts()) and "rate limited" not in repr(calls.ledger.to_dicts())


async def test_serialised_rows_name_failed_requests_only_when_there_are_any():
    calls = ModelCaller()
    await calls.call("llm", "ok", {"p": 1}, answer, stage="s")
    with pytest.raises(TimeoutError):
        await calls.call("llm", "down", {"p": 1}, boom, stage="s")
    by_model = {row["model"]: row for row in calls.ledger.to_dicts()}
    assert "failed_requests" not in by_model["ok"] and by_model["down"]["failed_requests"] == 1


async def test_a_cancelled_call_is_ledgered_as_failed():
    import asyncio

    calls = ModelCaller()
    started = asyncio.Event()

    async def slow():
        started.set()
        await asyncio.sleep(60)

    task = asyncio.create_task(calls.call("llm", "m", {}, slow, stage="s"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls.ledger.total().failed_requests == 1 and calls.ledger.total().requests == 0


async def test_a_call_that_never_reached_the_model_leaves_no_row():
    """`possibly_billed` false (ADR 0136): the call was not sent, so it is no request, failed or not."""
    calls = ModelCaller()

    async def refused():
        raise NotSent("not sent")

    with pytest.raises(NotSent):
        await calls.call("llm", "m", {}, refused, stage="s")
    assert calls.ledger.rows() == []


async def test_a_failed_call_of_a_caller_that_knows_nothing_of_the_lifecycle_is_ledgered():
    """ModelCaller.call is public: a caller's own run (a routed chat client, an adapter of its own)
    says nothing about sending, and its failed call is still a failed request."""
    calls = ModelCaller()

    async def own_run():
        raise ConnectionError("the provider dropped the connection")

    with pytest.raises(ConnectionError):
        await calls.call("chat", "m", {"p": 1}, own_run, stage="agent")
    row, = calls.ledger.rows()
    assert (row.requests, row.failed_requests) == (0, 1)


async def test_a_wrapper_that_refuses_a_call_says_so_and_leaves_no_row():
    """A spending limit raised before the request goes out says it never reached the model, as the
    harness's does: no row, whoever made the call."""
    async def refuse(gate, stage, model, run):
        raise NotSent("over the limit")

    gate = Gate(refuse)
    with pytest.raises(NotSent):
        await gate.call("chat", "m", {}, boom, stage="agent")
    assert gate.ledger.rows() == []


async def test_a_failed_call_a_wrapper_settles_is_one_request_not_also_a_failed_one():
    """A spending gate that counts a failed call's worst case records it as a request while the call
    runs; the call is then not counted again as a failed request."""
    gate = Gate(settle)
    with pytest.raises(TimeoutError):
        await gate.call("llm", "m", {}, boom, stage="s")
    row, = gate.ledger.rows()
    assert (row.requests, row.failed_requests, row.cost) == (1, 0, 0.01)


async def test_a_call_whose_usage_function_raises_is_a_request_with_no_usage():
    """The call returned, so it was sent: when reading its usage raises, it is still in the ledger
    (one request, unpriced), the error is raised, and nothing is cached."""
    calls = ModelCaller(MemoryCache())

    def unreadable(_result):
        raise KeyError("input_tokens")

    with pytest.raises(KeyError):
        await calls.call("llm", "m", {"p": 1}, answer, stage="s", usage=unreadable)
    row, = calls.ledger.rows()
    assert (row.requests, row.unpriced_requests, row.failed_requests) == (1, 1, 0) and len(calls.cache) == 0


async def test_a_library_call_cancelled_while_it_waits_for_its_turn_is_no_failed_request():
    """The library's chat calls wait for `flush.concurrency`'s semaphore before they send: one
    cancelled in that queue never reached the model."""
    import asyncio

    from neo4j_agent_memory.write.llm import metered_call

    calls = ModelCaller()
    memory = SimpleNamespace(calls=calls)
    semaphore = asyncio.Semaphore(1)
    await semaphore.acquire()  # another call holds the only turn

    async def invoke():
        raise AssertionError("never sent")

    task = asyncio.create_task(metered_call(memory, "probe", "m", {"p": 1}, invoke, lambda c, r: (c, None), semaphore))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls.ledger.rows() == []


async def test_a_call_made_inside_another_calls_run_leaves_the_outer_call_registered():
    """A call nested in another's run, in the same task and ledger: once it ends, the outer call is
    the one in flight again, so a gate settling the outer call's failure counts it once."""
    gate = Gate(settle)

    async def outer():
        await ModelCaller.call(gate, "llm", "inner", {"p": 1}, answer, stage="s")  # nested, ungated
        raise TimeoutError("the outer call timed out")

    with pytest.raises(TimeoutError):
        await gate.call("llm", "m", {"p": 2}, outer, stage="s")
    rows = {row.model: row for row in gate.ledger.rows()}
    assert (rows["m"].requests, rows["m"].failed_requests) == (1, 0) and rows["inner"].requests == 1


async def test_failed_requests_are_summed_by_stage_model_and_in_total():
    calls = ModelCaller()
    await calls.call("llm", "a", {"p": 1}, answer, stage="distill")
    for model, stage in (("a", "distill"), ("a", "extract"), ("b", "extract")):
        with pytest.raises(TimeoutError):
            await calls.call("llm", model, {"p": 2}, boom, stage=stage)
    assert calls.ledger.by_stage()["extract"].failed_requests == 2
    assert calls.ledger.by_model()["a"].failed_requests == 2
    total = calls.ledger.total()
    assert (total.requests, total.failed_requests) == (1, 3)


async def test_embedding_tokens_are_marked_as_estimates():
    calls = ModelCaller()
    await embed_texts(CountingEmbedder(), ["twelve chars"], DIM, calls=calls, model="m")
    row = calls.ledger.total()
    assert (row.input_tokens, row.estimated_requests) == (3, 1)


async def test_memory_routes_ingest_and_search_embeddings_through_the_wrapper(store, config):
    embedder, calls = CountingEmbedder(), ModelCaller(MemoryCache())
    memory = Memory(store, embedder=embedder, config=config, calls=calls)
    await memory.setup()
    scope = Scope("alice", conversation_id="c1")
    await memory.remember(scope, [{"role": "user", "content": "my budget is 6200"}])
    await memory.search("budget", scope)
    await memory.search("budget", scope)
    assert embedder.calls == ["my budget is 6200", "budget"]
    stages = calls.ledger.by_stage()
    assert stages["ingest"].requests == 1 and stages["search"].requests == 1 and stages["search"].cache_hits == 1


async def test_caching_embeddings_needs_the_model_name():
    from neo4j_agent_memory.errors import ConfigError

    embedder = CountingEmbedder()
    with pytest.raises(ConfigError, match="embedding.model"):
        await embed_texts(embedder, ["budget"], DIM, calls=ModelCaller(MemoryCache()), model=None)
    assert embedder.calls == []
    # Without a cache the class name only labels the ledger, which is safe.
    calls = ModelCaller()
    await embed_texts(embedder, ["budget"], DIM, calls=calls, model=None)
    assert calls.ledger.total().requests == 1


# --- The embedder's input limit (ADR 0047) ----------------------------------------


def test_the_cut_keeps_whole_characters_within_the_byte_limit():
    assert cut_utf8("short", 100) == "short"
    assert cut_utf8("abcdefgh", 8) == "abcdefgh"  # at the limit: not cut
    assert cut_utf8("abcdefgh", 4) == "abcd"
    assert cut_utf8("é" * 10, 5) == "éé"  # two bytes each; the third would straddle the boundary
    assert cut_utf8("ab\U0001F600cd", 5) == "ab"  # a four-byte character is dropped whole, not split
    assert cut_utf8("ab\U0001F600cd", 6) == "ab\U0001F600"
    assert cut_utf8("x" * 20_000, None) == "x" * 20_000
    for text in ("é" * 7_000, "日本語" * 3_000, "a\U0001F600" * 2_000):
        cut = cut_utf8(text, 8_000)
        assert text.startswith(cut) and 8_000 - 4 < len(cut.encode()) <= 8_000


async def test_embed_texts_sends_and_counts_only_the_cut_text():
    embedder, calls = CountingEmbedder(), ModelCaller(MemoryCache())
    long = "word " * 4_000  # 20,000 bytes
    await embed_texts(embedder, [long, "short"], DIM, calls=calls, model="m", max_bytes=8_000)
    assert sorted(len(text.encode()) for text in embedder.calls) == [5, 8_000]
    assert calls.ledger.total().input_tokens == 2_000 + 2  # the estimate of what was sent, not of the whole text
    # Two texts that agree up to the cut send the same input, so they share a cache entry.
    await embed_texts(embedder, [long + "different tail"], DIM, calls=calls, model="m", max_bytes=8_000)
    assert len(embedder.calls) == 2 and calls.ledger.total().cache_hits == 1


class RecordingEmbedder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def async_embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return axis(0)


LONG_MESSAGE = "filler words about the weather " * 700 + "the zebracorn arrived at dawn"  # about 21,700 bytes


async def test_a_long_message_is_stored_whole_and_keyword_searchable_beyond_the_cut(store, config):
    embedder = RecordingEmbedder()
    memory = Memory(store, embedder=embedder, config=config)  # the default limit, 8,000 bytes
    await memory.setup()
    scope = Scope("alice", conversation_id="c1")
    await memory.remember(scope, [{"role": "user", "content": LONG_MESSAGE}])
    assert [len(text.encode()) for text in embedder.calls] == [8_000]
    assert LONG_MESSAGE.startswith(embedder.calls[0])
    stored = await memory.short_term.get_conversation(scope)
    assert stored is not None and stored.messages[0].content == LONG_MESSAGE
    # "zebracorn" lies beyond the cut: only the fulltext leg can find it, and it returns the whole message.
    keyword = Memory(store, embedder=embedder, config=config.with_values({"search.vector": False}))
    result = await keyword.search("zebracorn", Scope("alice"), kinds=("message",))
    assert [hit.item.content for hit in result.hits] == [LONG_MESSAGE]
    # A search query is cut the same way before it is embedded (vector leg only: a fulltext
    # query this long is over the index's clause limit, which is a separate matter).
    vector = Memory(store, embedder=embedder, config=config.with_values({"search.fulltext": False}))
    await vector.search(LONG_MESSAGE, Scope("alice"), kinds=("message",))
    assert len(embedder.calls[-1].encode()) == 8_000


async def test_entity_text_is_cut_and_a_limit_of_none_sends_the_whole_text(store, config):
    embedder = RecordingEmbedder()
    memory = Memory(store, embedder=embedder, config=config.with_values({"embedding.max_input_bytes": 100}))
    await memory.setup()
    scope = Scope("alice")
    entity = await memory.long_term.add_entity(scope, "Zed", "PERSON", description="é" * 200)
    assert embedder.calls == ["Zed: " + "é" * 47]  # 99 bytes: a 48th "é" would straddle the 100th byte
    assert entity.description == "é" * 200
    whole = Memory(store, embedder=embedder, config=config.with_values({"embedding.max_input_bytes": None}))
    await whole.remember(Scope("alice", conversation_id="c2"), [{"role": "user", "content": LONG_MESSAGE}])
    assert embedder.calls[-1] == LONG_MESSAGE
