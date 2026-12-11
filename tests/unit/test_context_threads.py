"""Unit tests for conversation thread retrieval."""

from __future__ import annotations

from typing import Any

import pytest

from neo4j_agent_memory.memory import context_retrieval
from neo4j_agent_memory.memory.context import ContextAssembler
from tests.unit.context_support import (
    FakeClient,
    FakeEmbedder,
    RecordingClient,
    _session_rows,
    _thread,
)


class TestThreads:
    SUMMARY_QUESTION = "Can you give me a summary of how my pilot episode went?"

    def _rows(self) -> dict[str, list[dict[str, Any]]]:
        rows = _session_rows()
        rows["community_embedding_idx"] = [
            _thread(
                "c1",
                "Pilot episode planning",
                "- #1: Asked for a plan; the assistant laid out three phases.\n"
                "- #7: Pushed delivery back to July 15.",
                0.9,
            ),
            _thread("c2", "Pilot episode and editing", "- #3: Chose an editor.", 0.8),
            _thread("c3", "Family plans", "- #5: Planned a weekend.", 0.5),
        ]
        return rows

    @pytest.mark.asyncio
    async def test_a_summary_question_is_shown_the_nearest_threads(self) -> None:
        assembler = ContextAssembler(FakeClient(self._rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(self.SUMMARY_QUESTION, session_id="s", communities=2)
        section = result.text.split("## Threads of the conversation")[1].split("\n## ")[0]
        assert "### Pilot episode planning (messages #1 to #8)" in section
        assert "the assistant laid out three phases" in section
        assert "Family plans" not in section
        assert result.details["breadth"] == "summary"
        assert [t["title"] for t in result.details["threads"]] == [
            "Pilot episode planning",
            "Pilot episode and editing",
        ]
        assert result.details["threads"][0]["messages"] == [1, 7]
        # The threads come last of the memory, and the guidance says how to use them.
        assert result.text.index("## Threads of the conversation") > result.text.index(
            "## What the user has said"
        )
        assert "This question asks for a summary." in result.text
        # The messages the bullets point at are ranked.
        ranks = {tuple(p["messages"]): p["ranks"] for p in result.details["pairs"]}
        assert ranks[(1, 2)]["communities"] == 1
        assert ranks[(3, 4)]["communities"] == 2

    @pytest.mark.asyncio
    async def test_a_question_about_one_thing_is_not(self) -> None:
        client = RecordingClient(self._rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "What is the pilot's deadline?", session_id="s", communities=2
        )
        assert "## Threads of the conversation" not in result.text
        assert result.details["threads"] == []
        assert not client.asked("community_embedding_idx")

    @pytest.mark.asyncio
    async def test_threads_can_be_shown_for_every_question(self) -> None:
        assembler = ContextAssembler(FakeClient(self._rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "What is the pilot's deadline?", session_id="s", communities=1, thread_scope="all"
        )
        assert "### Pilot episode planning" in result.text
        assert "This question asks for" not in result.text

    @pytest.mark.asyncio
    async def test_an_order_question_gets_its_own_guidance(self) -> None:
        assembler = ContextAssembler(FakeClient(self._rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "Can you list the order in which I brought up the parts of the pilot?",
            session_id="s",
            communities=1,
            thread_scope="broad",
        )
        assert "This question asks for an order." in result.text

    @pytest.mark.asyncio
    async def test_an_order_question_is_not_shown_threads_unless_asked(self) -> None:
        assembler = ContextAssembler(FakeClient(self._rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "Can you list the order in which I brought up the parts of the pilot?",
            session_id="s",
            communities=1,
        )
        assert result.details["breadth"] == "order"
        assert "## Threads of the conversation" not in result.text

    @pytest.mark.asyncio
    async def test_a_community_and_its_parent_are_not_both_shown(self) -> None:
        rows = self._rows()
        rows["community_embedding_idx"] = [
            _thread("c1", "Pilot planning", "- #1: A plan.", 0.9, ancestors=["p1"]),
            _thread("p1", "Pilot episode", "- #1: Everything.", 0.85, level=1),
            _thread("c2", "Pilot editing", "- #3: An editor.", 0.8, ancestors=["p1"]),
            _thread("c3", "Family plans", "- #5: A weekend.", 0.5),
        ]
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(self.SUMMARY_QUESTION, session_id="s", communities=3)
        # The parent is skipped for its child; the sibling is another line of the story.
        assert [t["title"] for t in result.details["threads"]] == [
            "Pilot planning",
            "Pilot editing",
            "Family plans",
        ]

    @pytest.mark.asyncio
    async def test_threads_are_off_by_default(self) -> None:
        assembler = ContextAssembler(FakeClient(self._rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(self.SUMMARY_QUESTION, session_id="s")
        assert "## Threads of the conversation" not in result.text

    @pytest.mark.asyncio
    async def test_thread_rankings_use_the_shared_row_fusion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = self._rows()
        rows["community_summary_fulltext_idx"] = [
            _thread("c3", "Family plans", "- #5: Planned a weekend.", 7.0),
            _thread("c1", "Pilot episode planning", "- #1: A plan.", 5.0),
        ]
        calls: list[list[list[dict[str, Any]]]] = []
        shared_fuse_rows = context_retrieval.fuse_rows

        def record_fusion(rankings: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
            calls.append(rankings)
            return shared_fuse_rows(rankings)

        monkeypatch.setattr(context_retrieval, "fuse_rows", record_fusion)
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        hits = await assembler._threads("s", [0.0], '"pilot"', 3)
        assert len(calls) == 1
        assert [[row["id"] for row in ranking] for ranking in calls[0]] == [
            ["c1", "c2", "c3"],
            ["c3", "c1"],
        ]
        assert [hit["id"] for hit in hits] == ["c1", "c3", "c2"]

    @pytest.mark.asyncio
    async def test_keyword_search_joins_the_search_for_threads(self) -> None:
        rows = self._rows()
        rows["community_summary_fulltext_idx"] = [
            _thread("c3", "Family plans", "- #5: Planned a weekend.", 7.0),
            _thread("c1", "Pilot episode planning", "- #1: A plan.", 5.0),
        ]
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            self.SUMMARY_QUESTION, session_id="s", communities=1, keyword=True
        )
        # First by embedding and second by keyword beats third and first.
        assert [t["title"] for t in result.details["threads"]] == ["Pilot episode planning"]
