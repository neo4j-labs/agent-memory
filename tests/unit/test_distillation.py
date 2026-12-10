"""Unit tests for session distillation (``neo4j_agent_memory.memory.distillation``).

The LLM, the embedder and Neo4j are faked: these tests cover what the jobs ask
for, what they write, and what they skip.
"""

from __future__ import annotations

from typing import Any

import pytest

from neo4j_agent_memory.llm.types import Completion
from neo4j_agent_memory.memory.distillation import (
    DenialConflict,
    DenialConflicts,
    DistillationMemory,
    FactRelation,
    FactRelations,
    FactStatement,
    MessageStatements,
    PreferenceStatement,
    _date_of,
    _valid_date,
)


class FakeClient:
    """Reads answer from canned rows by a marker in the query; writes are recorded."""

    def __init__(self, rows: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.rows = rows or {}
        self.reads: list[tuple[str, dict[str, Any]]] = []
        self.writes: list[tuple[str, dict[str, Any]]] = []

    async def execute_read(self, query: str, parameters: dict[str, Any] | None = None, **_: Any):
        self.reads.append((query, parameters or {}))
        for marker, rows in self.rows.items():
            if marker in query:
                if marker == "s.embedding IS NULL" and "limit" in (parameters or {}):
                    rows = rows[: parameters["limit"]]
                return [dict(row) for row in rows]
        return []

    async def execute_write(self, query: str, parameters: dict[str, Any] | None = None, **_: Any):
        parameters = parameters or {}
        self.writes.append((query, parameters))
        if "SET s.embedding = row.embedding" in query and "s.embedding IS NULL" in self.rows:
            embedded = {row["id"] for row in parameters["rows"]}
            self.rows["s.embedding IS NULL"] = [
                row for row in self.rows["s.embedding IS NULL"] if row["id"] not in embedded
            ]
        if "RETURN count(*) AS superseded" in query:
            return [{"superseded": 0}]
        return []

    def written(self, marker: str) -> list[dict[str, Any]]:
        return [params for query, params in self.writes if marker in query]


class FakeEmbedder:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    async def embed(self, text: str) -> list[float]:
        return [float(len(text))]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(texts)
        return [[float(len(text))] for text in texts]


class FakeLLM:
    """Returns queued structured answers by response model; records the prompts."""

    model = "fake/model"

    def __init__(self, structured: dict[type, Any] | None = None, text: str = "") -> None:
        self.structured = structured or {}
        self.text = text
        self.prompts: list[str] = []

    async def complete_structured(self, messages, response_model, **_: Any):
        self.prompts.append(messages[-1].content)
        answer = self.structured[response_model]
        if isinstance(answer, Exception):
            raise answer
        return answer(messages[-1].content) if callable(answer) else answer

    async def complete(self, messages, **_: Any) -> Completion:
        self.prompts.append(messages[-1].content)
        return Completion(content=self.text, model=self.model)


def _messages(count: int = 4) -> list[dict[str, Any]]:
    return [
        {
            "id": f"m{i}",
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"message {i}",
            "timestamp": "2024-03-15T00:00:00Z",
            "statements_extracted": False,
        }
        for i in range(count)
    ]


class TestDates:
    def test_date_of_a_timestamp(self) -> None:
        assert _date_of("2024-03-15T10:00:00Z") == "2024-03-15"
        assert _date_of(None) is None

    @pytest.mark.parametrize("value", ["2024-13-01", "2024-3-1", "March 29", "", None])
    def test_implausible_dates_are_dropped(self, value: str | None) -> None:
        assert _valid_date(value) is None

    def test_a_plausible_date_is_kept(self) -> None:
        assert _valid_date("2024-03-29") == "2024-03-29"


class TestExtractStatements:
    @pytest.mark.asyncio
    async def test_facts_and_preferences_are_stored_with_their_source(self) -> None:
        found = MessageStatements(
            facts=[
                FactStatement(
                    statement="The user's first sprint ends on March 29.",
                    subject="first sprint",
                    attribute="end date",
                    value="March 29",
                    date="2024-03-29",
                    denial=False,
                ),
                FactStatement(
                    statement="The user has never used Docker.",
                    subject="Docker",
                    attribute="experience",
                    value="none",
                    date="not a date",
                    denial=True,
                ),
            ],
            preferences=[
                PreferenceStatement(
                    kind="instruction",
                    category="Response Format",
                    statement="The user wants version numbers included.",
                ),
            ],
        )
        client = FakeClient({"statements_extracted": _messages()})
        memory = DistillationMemory(client, FakeEmbedder(), FakeLLM({MessageStatements: found}))  # type: ignore[arg-type]

        stats = await memory.extract_statements("s", max_concurrency=2)

        # Only the two user messages are read.
        assert stats == {
            "messages_processed": 2,
            "facts": 4,
            "preferences": 2,
            "instructions": 2,
            "decisions": 0,
            "dropped": 0,
            "details_recovered": 0,
            "entity_links": 0,
            "failures": 0,
        }
        stored = client.written("CREATE (f:Fact")
        assert {params["message_index"] for params in stored} == {0, 2}
        first = next(params for params in stored if params["message_index"] == 0)
        assert first["said_at"] == "2024-03-15"
        assert [fact["event_date"] for fact in first["facts"]] == ["2024-03-29", None]
        assert [fact["denial"] for fact in first["facts"]] == [False, True]
        assert first["facts"][0]["predicate"] == "end date"
        assert first["preferences"][0]["kind"] == "instruction"
        assert first["preferences"][0]["category"] == "response format"
        assert all(fact["embedding"] for fact in first["facts"])

    @pytest.mark.asyncio
    async def test_the_prompt_carries_the_date_of_the_message(self) -> None:
        llm = FakeLLM({MessageStatements: MessageStatements(facts=[], preferences=[])})
        client = FakeClient({"statements_extracted": _messages(2)})
        await DistillationMemory(client, FakeEmbedder(), llm).extract_statements("s")  # type: ignore[arg-type]
        assert llm.prompts[0].startswith("Date of the message: 2024-03-15")

    @pytest.mark.asyncio
    async def test_a_message_with_nothing_to_remember_is_still_marked_read(self) -> None:
        llm = FakeLLM({MessageStatements: MessageStatements(facts=[], preferences=[])})
        client = FakeClient({"statements_extracted": _messages(2)})
        stats = await DistillationMemory(client, FakeEmbedder(), llm).extract_statements("s")  # type: ignore[arg-type]
        assert stats["messages_processed"] == 1 and stats["facts"] == 0
        assert client.written("SET m.statements_extracted = true") == [{"message_id": "m0"}]

    @pytest.mark.asyncio
    async def test_messages_already_read_are_skipped(self) -> None:
        rows = _messages(2)
        rows[0]["statements_extracted"] = True
        llm = FakeLLM({MessageStatements: MessageStatements(facts=[], preferences=[])})
        stats = await DistillationMemory(
            FakeClient({"statements_extracted": rows}),
            FakeEmbedder(),
            llm,  # type: ignore[arg-type]
        ).extract_statements("s")
        assert stats["messages_processed"] == 0 and llm.prompts == []

    @pytest.mark.asyncio
    async def test_a_failing_llm_is_counted_and_leaves_the_message_unread(self) -> None:
        client = FakeClient({"statements_extracted": _messages(2)})
        memory = DistillationMemory(
            client,
            FakeEmbedder(),
            FakeLLM({MessageStatements: RuntimeError("down")}),
            retries=1,  # type: ignore[arg-type]
        )
        stats = await memory.extract_statements("s")
        assert stats["failures"] == 1 and stats["messages_processed"] == 0
        assert client.writes == []

    @pytest.mark.asyncio
    async def test_distillation_needs_an_llm(self) -> None:
        with pytest.raises(RuntimeError, match="needs an LLM"):
            await DistillationMemory(FakeClient(), FakeEmbedder(), None).extract_statements("s")  # type: ignore[arg-type]


def _pending_fact(fact_id: str, index: int, text: str, *, denial: bool = False) -> dict[str, Any]:
    return {
        "id": fact_id,
        "text": text,
        "message_index": index,
        "said_at": "2024-03-15",
        "subject": "s",
        "attribute": "a",
        "value": "v",
        "denial": denial,
    }


class TestReconcile:
    @pytest.mark.asyncio
    async def test_an_update_closes_the_earlier_fact(self) -> None:
        client = FakeClient(
            {
                "f.reconciled IS NULL": [_pending_fact("new", 8, "Response time is 250ms.")],
                "node.message_index < f.message_index": [
                    {
                        "fact_id": "new",
                        "earlier": [
                            {
                                "id": "old",
                                "text": "Response time is 400ms.",
                                "message_index": 2,
                                "said_at": "2024-03-15",
                                "subject": "API",
                                "attribute": "response time",
                                "value": "400ms",
                                "score": 0.9,
                            }
                        ],
                    }
                ],
                "statements_extracted": _messages(10),
            }
        )
        llm = FakeLLM(
            {
                FactRelations: FactRelations(
                    relations=[
                        FactRelation(new=1, earlier=1, relation="update"),
                        FactRelation(new=7, earlier=1, relation="update"),  # out of range: ignored
                    ]
                )
            }
        )
        stats = await DistillationMemory(client, FakeEmbedder(), llm).reconcile("s")  # type: ignore[arg-type]

        assert stats["updates"] == 1 and stats["facts_checked"] == 1
        applied = client.written("MERGE (e)-[:SUPERSEDED_BY]->(n)")
        assert applied == [{"rows": [{"new": "new", "earlier": "old", "relation": "update"}]}]
        assert "E1. (message 3, 2024-03-15) Response time is 400ms." in llm.prompts[0]
        assert "attribute: response time" in llm.prompts[0]
        assert client.written("SET f.reconciled = true") == [{"ids": ["new"]}]

    @pytest.mark.asyncio
    async def test_a_fact_without_similar_earlier_facts_needs_no_llm(self) -> None:
        client = FakeClient(
            {
                "f.reconciled IS NULL": [_pending_fact("a", 0, "The user is a producer.")],
                "statements_extracted": _messages(2),
            }
        )
        llm = FakeLLM()
        stats = await DistillationMemory(client, FakeEmbedder(), llm).reconcile("s")  # type: ignore[arg-type]
        assert stats["facts_checked"] == 1 and llm.prompts == []

    @pytest.mark.asyncio
    async def test_a_denial_is_linked_to_what_it_conflicts_with(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        candidate_calls: list[tuple[Any, ...]] = []
        write_calls: list[dict[str, Any]] = []
        original_candidates = DistillationMemory._denial_candidates
        original_store = DistillationMemory._store_conflicting_statement

        async def spy_candidates(*args: Any, **kwargs: Any) -> Any:
            candidate_calls.append(args)
            return await original_candidates(*args, **kwargs)

        async def spy_store(*args: Any, **kwargs: Any) -> bool:
            write_calls.append(kwargs)
            return await original_store(*args, **kwargs)

        monkeypatch.setattr(DistillationMemory, "_denial_candidates", spy_candidates)
        monkeypatch.setattr(DistillationMemory, "_store_conflicting_statement", spy_store)
        messages = _messages(8)
        messages[2]["content"] = "I'm implementing the homepage route with Flask."
        client = FakeClient(
            {
                "f.reconciled IS NULL": [
                    _pending_fact(
                        "denial", 6, "The user has never written a Flask route.", denial=True
                    )
                ],
                "node.message_index <= d.message_index": [
                    {
                        "id": "setup",
                        "text": "The user set up Flask 2.3.1.",
                        "message_index": 0,
                        "said_at": "2024-03-15",
                        "score": 0.8,
                    },
                ],
                "message_embedding_idx": [
                    {
                        "id": "m2",
                        "content": messages[2]["content"],
                        "timestamp": "2024-03-15T00:00:02Z",
                        "score": 0.8,
                    },
                    # Said after the denial: not held against it.
                    {
                        "id": "m7",
                        "content": "later",
                        "timestamp": "2024-03-16T00:00:00Z",
                        "score": 0.7,
                    },
                ],
                "statements_extracted": messages,
            }
        )
        llm = FakeLLM(
            {
                DenialConflicts: DenialConflicts(
                    conflicts=[
                        DenialConflict(
                            source="message",
                            number=1,
                            said="The user implemented a homepage route with Flask.",
                        ),
                        DenialConflict(source="message", number=2, said="The user never did."),
                    ]
                ),
                FactRelations: FactRelations(relations=[]),
            }
        )
        stats = await DistillationMemory(client, FakeEmbedder(), llm).reconcile("s")  # type: ignore[arg-type]

        assert stats["denials"] == 1 and stats["contradictions"] == 1
        assert len(candidate_calls) == 1
        assert write_calls == [{"probability": None, "judge": None}]
        prompt = llm.prompts[0]
        assert "DENIAL: The user has never written a Flask route." in prompt
        assert "S1. The user set up Flask 2.3.1." in prompt
        assert "M1. I'm implementing the homepage route with Flask." in prompt
        assert "M2." not in prompt  # the later message was not offered
        created = client.written("MERGE (d)-[r:CONTRADICTS]->(f)")
        assert len(created) == 1
        assert created[0]["text"] == "The user implemented a homepage route with Flask."
        assert created[0]["message_index"] == 2 and created[0]["denial"] == "denial"

    @pytest.mark.asyncio
    async def test_a_conflicting_statement_is_linked_without_a_new_one(self) -> None:
        client = FakeClient(
            {
                "f.reconciled IS NULL": [
                    _pending_fact("denial", 6, "The user has never used Docker.", denial=True)
                ],
                "node.message_index <= d.message_index": [
                    {
                        "id": "used",
                        "text": "The user deployed with Docker.",
                        "message_index": 2,
                        "said_at": "2024-03-15",
                        "score": 0.9,
                    },
                ],
                "statements_extracted": _messages(8),
            }
        )
        llm = FakeLLM(
            {
                DenialConflicts: DenialConflicts(
                    conflicts=[
                        DenialConflict(source="statement", number=1, said="The user used Docker."),
                    ]
                ),
                FactRelations: FactRelations(relations=[]),
            }
        )
        stats = await DistillationMemory(client, FakeEmbedder(), llm).reconcile("s")  # type: ignore[arg-type]
        assert stats["contradictions"] == 1
        assert client.written("MERGE (d)-[:CONTRADICTS]->(o)") == [
            {"denial": "denial", "ids": ["used"]}
        ]
        assert client.written("MERGE (d)-[r:CONTRADICTS]->(f)") == []


class TestSummaries:
    @pytest.mark.asyncio
    async def test_one_summary_per_stretch(self) -> None:
        client = FakeClient({"statements_extracted": _messages(5)})
        llm = FakeLLM(text="- The user asked about sprints.")
        stats = await DistillationMemory(client, FakeEmbedder(), llm).summarize_session(  # type: ignore[arg-type]
            "s", span=2
        )
        assert stats == {"summaries": 3, "failures": 0}
        spans = sorted(
            (params["start_index"], params["end_index"])
            for params in client.written("MERGE (s:Summary")
        )
        assert spans == [(0, 1), (2, 3), (4, 4)]
        assert llm.prompts[0].startswith("<transcript>\nUSER: message")

    @pytest.mark.asyncio
    async def test_complete_stretches_already_summarized_are_skipped(self) -> None:
        client = FakeClient(
            {
                "statements_extracted": _messages(5),
                "RETURN s.start_index AS start_index": [{"start_index": 0}, {"start_index": 4}],
            }
        )
        llm = FakeLLM(text="- Something.")
        stats = await DistillationMemory(client, FakeEmbedder(), llm).summarize_session(  # type: ignore[arg-type]
            "s", span=2
        )
        # The stretch at 2 is new; the trailing short one at 4 is rewritten.
        assert stats["summaries"] == 2

    @pytest.mark.asyncio
    async def test_an_empty_summary_counts_as_a_failure(self) -> None:
        client = FakeClient({"statements_extracted": _messages(2)})
        stats = await DistillationMemory(
            client, FakeEmbedder(), FakeLLM(text="  ")
        ).summarize_session(  # type: ignore[arg-type]
            "s", span=2
        )
        assert stats == {"summaries": 0, "failures": 1}

    @pytest.mark.asyncio
    async def test_a_summary_is_embedded_and_marked_with_its_detail(self) -> None:
        client = FakeClient({"statements_extracted": _messages(2)})
        llm = FakeLLM(text="- The user asked about sprints.")
        await DistillationMemory(client, FakeEmbedder(), llm).summarize_session("s", span=2)  # type: ignore[arg-type]
        stored = client.written("MERGE (s:Summary")[0]
        assert stored["embedding"] == [float(len("- The user asked about sprints."))]
        assert stored["detail"] == "stretch"
        # Summaries written before there were two levels are marked as the first.
        assert client.written("SET s.detail = 'stretch'") == [{"session_id": "s"}]

    @pytest.mark.asyncio
    async def test_the_outline_can_have_a_line_per_exchange(self) -> None:
        client = FakeClient(
            {
                "statements_extracted": _messages(4),
                # The stretch outline is already there; this is another outline.
                "detail: $detail": [],
            }
        )
        llm = FakeLLM(text="- #1: Asked for a plan; got three phases.")
        stats = await DistillationMemory(client, FakeEmbedder(), llm).summarize_session(  # type: ignore[arg-type]
            "s", span=4, detail="exchange"
        )
        assert stats == {"summaries": 1, "failures": 0}
        assert client.written("MERGE (s:Summary")[0]["detail"] == "exchange"
        # The messages are numbered, so that a bullet can say where it is from.
        assert llm.prompts[0].startswith("<transcript>\n[#1] USER: message 0")
        assert "[#4] ASSISTANT: message 3" in llm.prompts[0]

    @pytest.mark.asyncio
    async def test_summaries_without_an_embedding_are_embedded(self) -> None:
        client = FakeClient(
            {
                "s.embedding IS NULL": [
                    {"id": "s1", "text": "- One."},
                    {"id": "s2", "text": "- Two!"},
                ]
            }
        )
        embedded = await DistillationMemory(client, FakeEmbedder(), None).embed_summaries("s")  # type: ignore[arg-type]
        assert embedded == 2
        assert client.written("SET s.embedding = row.embedding")[0]["rows"] == [
            {"id": "s1", "embedding": [6.0]},
            {"id": "s2", "embedding": [6.0]},
        ]

    @pytest.mark.asyncio
    async def test_embedding_backlog_is_processed_in_bounded_batches(self) -> None:
        client = FakeClient(
            {"s.embedding IS NULL": [{"id": f"s{i}", "text": f"- Summary {i}."} for i in range(5)]}
        )
        embedder = FakeEmbedder()
        embedded = await DistillationMemory(client, embedder, None).embed_summaries(  # type: ignore[arg-type]
            "s", batch_size=2
        )
        assert embedded == 5
        assert [len(batch) for batch in embedder.batches] == [2, 2, 1]
        reads = [params for query, params in client.reads if "s.embedding IS NULL" in query]
        assert len(reads) == 4
        assert all(params["limit"] == 2 for params in reads)
        assert len(client.written("SET s.embedding = row.embedding")) == 3

    @pytest.mark.asyncio
    async def test_nothing_to_embed_writes_nothing(self) -> None:
        client = FakeClient()
        assert await DistillationMemory(client, FakeEmbedder(), None).embed_summaries("s") == 0  # type: ignore[arg-type]
        assert not client.writes


class TestDistillSession:
    @pytest.mark.asyncio
    async def test_the_outline_per_exchange_is_written_when_asked_for(self) -> None:
        client = FakeClient()
        llm = FakeLLM(text="- #1: Asked for a plan; got three phases.")
        memory = DistillationMemory(client, FakeEmbedder(), llm)  # type: ignore[arg-type]
        plain = await memory.distill_session("s")
        assert "exchange_outline" not in plain
        both = await memory.distill_session("s", exchange_outline=True)
        assert both["exchange_outline"] == {"summaries": 0, "failures": 0}


class TestCommunities:
    @pytest.mark.asyncio
    async def test_detection_needs_the_graph_data_science_plugin(self) -> None:
        from neo4j_agent_memory.memory.communities import GraphDataScienceUnavailable

        memory = DistillationMemory(FakeClient(), FakeEmbedder(), FakeLLM())  # type: ignore[arg-type]
        with pytest.raises(GraphDataScienceUnavailable):
            await memory.detect_communities("s")
