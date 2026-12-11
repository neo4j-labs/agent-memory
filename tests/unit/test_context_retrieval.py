"""Unit tests for context session loading and search options."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from neo4j_agent_memory.memory import context as ctx
from neo4j_agent_memory.memory import context_assembly
from neo4j_agent_memory.memory.context import ContextAssembler, Relation
from tests.unit.context_support import (
    ConcurrentSessionClient,
    FakeClient,
    FakeEmbedder,
    RecordingClient,
    _related_rows,
    _session_rows,
)


class TestSessionLoading:
    @pytest.mark.asyncio
    async def test_independent_reads_run_concurrently_and_relations_are_bounded(self) -> None:
        client = ConcurrentSessionClient(_related_rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        session = await asyncio.wait_for(assembler._session("s", include_relations=True), timeout=1)
        assert client.max_active == 3
        assert session.relations_loaded
        assert all(isinstance(relation, Relation) for relation in session.relations)
        relation_query = next(q for q in client.queries if "source_message_ids" in q)
        assert "LIMIT $limit" in relation_query
        assert client.asked("source_message_ids")[0]["limit"] == ctx.SESSION_RELATION_LIMIT

    @pytest.mark.asyncio
    async def test_graph_options_control_and_refresh_relation_loading(self) -> None:
        client = RecordingClient(_related_rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        await assembler.assemble("What about the budget?", session_id="s")
        assert not client.asked("source_message_ids")

        first = await assembler._session("s")
        assert not first.relations_loaded
        await assembler.assemble("What do I use Todoist for?", session_id="s", entity_neighbours=1)
        refreshed = await assembler._session("s", include_relations=True)
        assert refreshed.relations_loaded
        assert refreshed.relations
        assert len(client.asked("source_message_ids")) == 1


class TestKeywordQuery:
    def test_content_words_are_quoted_and_the_rest_dropped(self) -> None:
        query = ctx.keyword_query('What did I say about "Paddington 2" and the $85,000 budget?')
        assert query == '"Paddington" "85,000" "budget"'

    def test_a_word_is_taken_once(self) -> None:
        assert ctx.keyword_query("Docker or docker, which Docker?") == '"Docker"'

    def test_nothing_in_a_word_is_read_as_query_syntax(self) -> None:
        # Version numbers and paths keep their punctuation inside the quotes.
        assert ctx.keyword_query("Flask v2.3.1 on src/app") == '"Flask" "v2.3.1" "src/app"'

    def test_a_question_without_content_words_gives_no_query(self) -> None:
        assert ctx.keyword_query("What did I do?") == ""


class TestInterleave:
    def test_rankings_take_turns_and_repeats_are_dropped(self) -> None:
        assert ctx.interleave([[1, 2, 3], [2, 9], [7]], limit=5) == [1, 2, 7, 9, 3]

    def test_the_limit_holds(self) -> None:
        assert ctx.interleave([[1, 2, 3], [4, 5, 6]], limit=3) == [1, 4, 2]


class TestBreadth:
    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            ("Can you list the order in which I brought up the parts of my project?", "order"),
            ("Walk me through the order in which I raised these ideas.", "order"),
            ("Can you list in order how I brought up my writing projects?", "order"),
            ("Can you give me a summary of how I planned the family events?", "summary"),
            ("Can you summarize how my resume developed over the past months?", "summary"),
            ("How has my estate plan changed over time?", "summary"),
            ("What is the deadline for the pilot episode?", None),
            ("How can I best sequence my resume updates?", None),
            ("How did you recommend keeping steady progress throughout the weeks?", None),
        ],
    )
    def test_questions_about_a_whole_thread_are_recognised(
        self, question: str, expected: str | None
    ) -> None:
        assert ctx.breadth_of(question) == expected


class TestSearchOptions:
    @pytest.mark.asyncio
    async def test_keyword_search_ranks_messages_and_statements(self) -> None:
        rows = _session_rows()
        rows["message_content_fulltext_idx"] = [{"id": "m2", "score": 3.1}]
        rows["fact_text_fulltext_idx"] = [
            {
                "id": "f7",
                "text": "The user set the budget at $85,000.",
                "message_index": 2,
                "said_at": "2024-03-15",
                "event_date": None,
                "score": 4.0,
            }
        ]
        client = RecordingClient(rows)
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "What was the $85,000 budget for?", session_id="s", keyword=True
        )
        assert result.details["keyword"] == '"85,000" "budget"'
        assert result.details["keyword_statements"] == 1
        assert "The user set the budget at $85,000." in result.text
        ranks = {tuple(p["messages"]): p["ranks"] for p in result.details["pairs"]}
        assert ranks[(3, 4)]["keyword"] == 1
        assert client.asked("message_content_fulltext_idx")[0]["query"] == '"85,000" "budget"'

    @pytest.mark.asyncio
    async def test_fact_rankings_use_the_shared_row_fusion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = _session_rows()
        rows["fact_text_fulltext_idx"] = [
            {
                "id": "f7",
                "text": "The user set the budget at $85,000.",
                "message_index": 2,
                "said_at": "2024-03-15",
                "event_date": None,
                "score": 4.0,
            }
        ]
        calls: list[list[list[dict[str, Any]]]] = []
        shared_fuse_rows = context_assembly.fuse_rows

        def record_fusion(rankings: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
            calls.append(rankings)
            return shared_fuse_rows(rankings)

        monkeypatch.setattr(context_assembly, "fuse_rows", record_fusion)
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        await assembler.assemble("What was the $85,000 budget for?", session_id="s", keyword=True)
        assert len(calls) == 1
        assert [[row["id"] for row in ranking] for ranking in calls[0]] == [
            ["f1", "f2"],
            ["f7"],
        ]

    @pytest.mark.asyncio
    async def test_keyword_search_is_off_by_default(self) -> None:
        client = RecordingClient(_session_rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("What was the $85,000 budget for?", session_id="s")
        assert result.details["keyword"] == ""
        assert not client.asked("fulltext")

    @pytest.mark.asyncio
    async def test_summary_search_ranks_the_exchanges_of_the_nearest_stretches(self) -> None:
        rows = _session_rows()
        rows["summary_embedding_idx"] = [{"start_index": 2, "end_index": 3, "score": 0.9}]
        rows["vector.similarity.cosine(m.embedding"] = [
            {"id": "m2", "score": 0.4},
            {"id": "m3", "score": 0.7},
        ]
        client = RecordingClient(rows)
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("Docker?", session_id="s", summary_search=2)
        assert result.details["summary_stretches"] == [[3, 4]]
        ranks = {tuple(p["messages"]): p["ranks"] for p in result.details["pairs"]}
        assert ranks[(3, 4)] == {"summaries": 1}
        assert client.asked("summary_embedding_idx")[0]["detail"] == "stretch"

    @pytest.mark.asyncio
    async def test_the_nearest_preferences_rank_their_messages(self) -> None:
        rows = _session_rows()
        rows["MATCH (p:Preference"] = [
            {
                "id": "p1",
                "text": "The user prefers few dependencies.",
                "kind": "preference",
                "message_index": 2,
                "score": 0.9,
            },
            {
                "id": "p2",
                "text": "The user likes tea.",
                "kind": "preference",
                "message_index": 6,
                "score": 0.3,  # too far from the question to rank its message
            },
        ]
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("Which library?", session_id="s", preference_search=5)
        ranks = {tuple(p["messages"]): p["ranks"] for p in result.details["pairs"]}
        assert ranks[(3, 4)] == {"preferences": 1}
        assert "preferences" not in ranks[(7, 8)]

    @pytest.mark.asyncio
    async def test_a_search_over_a_missing_index_is_done_without(self) -> None:
        class NoKeywordIndex(FakeClient):
            async def execute_read(self, query: str, parameters: Any = None, **_: Any):
                if "fulltext" in query:
                    raise RuntimeError("There is no such fulltext schema index")
                return await super().execute_read(query, parameters)

        assembler = ContextAssembler(NoKeywordIndex(_session_rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("What about Docker?", session_id="s", keyword=True)
        assert "## Conversation excerpts" in result.text
        assert result.details["keyword_statements"] == 0

    @pytest.mark.asyncio
    async def test_the_outline_can_be_the_one_with_every_exchange(self) -> None:
        client = RecordingClient(_session_rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "Can you summarize how my Docker setup went?",
            session_id="s",
            outline_detail="exchange",
        )
        assert client.asked("MATCH (s:Summary")[0]["detail"] == "exchange"
        # A summary question is pointed at the outline when no threads are shown.
        assert '"Outline of the conversation" has one line per exchange' in result.text

    @pytest.mark.asyncio
    async def test_a_summary_question_is_shown_the_outline_per_exchange_when_there_is_one(
        self,
    ) -> None:
        class TwoOutlines(RecordingClient):
            async def execute_read(self, query: str, parameters: Any = None, **_: Any):
                if "MATCH (s:Summary" in query and (parameters or {}).get("detail") == "exchange":
                    self.parameters.append((query, parameters or {}))
                    return [
                        {
                            "start_index": 0,
                            "end_index": 7,
                            "text": "- #1: Asked about Docker; the assistant gave three steps.",
                            "start_time": None,
                        }
                    ]
                return await super().execute_read(query, parameters)

        client = TwoOutlines(_session_rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        summary = await assembler.assemble(
            "Can you summarize how my Docker setup went?", session_id="s"
        )
        assert "the assistant gave three steps" in summary.text
        assert summary.details["outline_detail"] == "exchange"
        assert "This question asks for a summary." in summary.text

        other = await assembler.assemble("Have I used Docker?", session_id="s")
        assert "- Docker deployment." in other.text
        assert other.details["outline_detail"] == "stretch"
        assert "This question asks for a summary." not in other.text

    @pytest.mark.asyncio
    async def test_without_an_outline_per_exchange_a_summary_question_gets_the_other(
        self,
    ) -> None:
        client = RecordingClient(_session_rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]

        # The canned rows answer every summary read alike; tell the two apart by detail.
        async def only_stretch(query: str, parameters: Any = None, **_: Any):
            if "MATCH (s:Summary" in query and (parameters or {}).get("detail") == "exchange":
                return []
            return await RecordingClient.execute_read(client, query, parameters)

        client.execute_read = only_stretch  # type: ignore[method-assign]
        result = await assembler.assemble(
            "Can you summarize how my Docker setup went?", session_id="s"
        )
        assert result.details["outline_detail"] == "stretch"
        assert "- Docker deployment." in result.text

    def test_an_outline_entry_is_cut_at_the_end_of_a_bullet(self) -> None:
        summaries = [
            {
                "start_index": i * 10,
                "end_index": i * 10 + 9,
                "text": "- " + "a" * 150 + "\n- " + "b" * 150,
                "start_time": None,
            }
            for i in range(2)
        ]
        text = ContextAssembler._render_outline(summaries, 20, max_chars=520)
        assert "a" * 150 in text
        assert "bbb" not in text
