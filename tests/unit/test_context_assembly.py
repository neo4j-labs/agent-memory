"""Unit tests for core context ranking, rendering, and assembly."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import textwrap
from typing import Any, get_args

import pytest

from neo4j_agent_memory.memory import context as ctx
from neo4j_agent_memory.memory import context_assembly
from neo4j_agent_memory.memory.context import (
    ContextAssembler,
    clauses_of,
    entities_named_in,
    fuse_rankings,
    graph_message_scores,
    pair_of,
    select_pairs,
    to_pair_ranking,
)
from neo4j_agent_memory.memory.context_details import build_details
from neo4j_agent_memory.memory.context_ranking import fuse_rows
from neo4j_agent_memory.memory.context_types import (
    AssembledContext,
    DistilledMemory,
    EntityResults,
    ExchangeRanking,
    FactResults,
    GateDecisions,
    GraphResults,
    JudgedContext,
    OutlineResults,
    PreferenceResults,
    QueryAnalysis,
    Relation,
    RetrievalPlan,
    Session,
    Span,
)
from tests.unit.context_support import (
    FakeClient,
    FakeEmbedder,
    FakeJudge,
    _decision_rows,
    _session_rows,
)

ROLES = ["user", "assistant"] * 4


def _empty_stage_artifacts() -> tuple[
    DistilledMemory, ExchangeRanking, GraphResults, JudgedContext
]:
    distilled = DistilledMemory(
        query=QueryAnalysis(clauses=[], embeddings=[[0.0]], words="", breadth=None, elapsed=False),
        preferences=PreferenceResults(rows=[], instructions=[], preferences=[]),
        facts=FactResults(
            hits=[],
            shown={},
            rank={},
            dated=[],
            timeline=[],
            replaced_by={},
            conflicts={},
            conflict_probability={},
            keyword=[],
        ),
        decisions=[],
        outline=OutlineResults(summaries=[], detail="stretch", share=0.25),
        entities=EntityResults(question={}, facts={}, relations=[], neighbours=[]),
    )
    exchanges = ExchangeRanking(
        rankings={}, ranked=[], vector=[], summary_hits=[], threads=[], feedback={}
    )
    graph = GraphResults(entities=[], relations=[], rankings={}, ranked=[])
    judged = JudgedContext(
        gate=GateDecisions(
            shape="lookup",
            enumerated=None,
            reported={},
            closest=[],
            closing="",
            decisions=[],
            candidate_conflicts=[],
            applied=False,
        ),
        pair_probabilities={},
        rankings={},
        ranked=[],
        timeline_facts=[],
        span=None,
    )
    return distilled, exchanges, graph, judged


class TestRanking:
    def test_pair_of_groups_a_user_message_with_its_reply(self) -> None:
        assert pair_of(2, ROLES) == (2, 3)
        assert pair_of(3, ROLES) == (2, 3)

    def test_pair_of_leaves_an_unanswered_message_alone(self) -> None:
        assert pair_of(2, ["user", "assistant", "user"]) == (2, 2)

    def test_pair_ranking_keeps_each_exchange_at_its_best_rank(self) -> None:
        assert to_pair_ranking([3, 2, 0], ROLES) == [(2, 3), (0, 1)]

    def test_entity_named_in_question_matches_whole_words_only(self) -> None:
        names = {"a": "Flask", "b": "Fla", "c": "io"}
        assert entities_named_in("How do I use Flask routes?", names) == {"a"}

    def test_rare_entities_count_for_more(self) -> None:
        scores = graph_message_scores(
            {"rare": 1.0, "common": 1.0},
            {"rare": {0}, "common": {0, 1, 2, 3, 4, 5}},
            message_count=8,
        )
        # Message 0 is mentioned by both; message 1 only by the common entity.
        assert scores[0] > 2 * scores[1]

    def test_fusion_prefers_an_exchange_ranked_by_two_sources(self) -> None:
        fused = fuse_rankings({"vector": [(0, 1), (2, 3)], "graph": [(2, 3)]})
        assert fused[0]["pair"] == (2, 3)
        assert fused[0]["ranks"] == {"vector": 2, "graph": 1}

    def test_row_fusion_combines_ids_and_orders_ties_deterministically(self) -> None:
        fused = fuse_rows(
            [
                [{"id": "b"}, {"id": "a", "text": "vector"}],
                [{"id": "a", "text": "keyword"}, {"id": "c"}],
                [{"id": "d"}],
            ]
        )
        assert [row["id"] for row in fused] == ["a", "b", "d", "c"]
        assert fused[0]["text"] == "vector"

    def test_selection_always_keeps_the_best_vector_hits(self) -> None:
        # (6, 7) leads the vector ranking alone; three other exchanges are
        # ranked by both sources and would fill a top-3 without it.
        ranked = fuse_rankings(
            {
                "vector": [(6, 7), (0, 1), (2, 3), (4, 5)],
                "graph": [(0, 1), (2, 3), (4, 5)],
            }
        )
        assert (6, 7) not in [entry["pair"] for entry in ranked[:3]]
        chosen = select_pairs(ranked, [(6, 7)], [], lambda _pair: 10.0, top_k=3, budget=1000.0)
        assert (6, 7) in [entry["pair"] for entry in chosen]
        assert len(chosen) == 3

    def test_selection_skips_what_does_not_fit_and_adds_recent(self) -> None:
        ranked = fuse_rankings({"vector": [(0, 1), (2, 3)]})
        sizes = {(0, 1): 900.0, (2, 3): 50.0, (6, 7): 50.0}
        chosen = select_pairs(ranked, [], [(6, 7)], lambda pair: sizes[pair], top_k=2, budget=500.0)
        assert [entry["pair"] for entry in chosen] == [(2, 3), (6, 7)]
        assert chosen[-1]["recent"] is True


class TestClauses:
    def test_a_two_part_question_is_split(self) -> None:
        question = (
            "How many days passed between when I decided to reject the raise "
            "and when I rescheduled my final meeting?"
        )
        assert clauses_of(question) == [
            "How many days passed between when I decided to reject the raise",
            "when I rescheduled my final meeting",
        ]

    def test_a_single_part_question_has_no_clauses(self) -> None:
        assert clauses_of("When does my first sprint end?") == []

    def test_short_fragments_are_dropped(self) -> None:
        assert clauses_of("Is it red, blue or green?") == []


class TestRendering:
    def test_timeline_counts_days_from_the_first_entry(self) -> None:
        facts = [
            {
                "id": "b",
                "text": "Meeting rescheduled.",
                "event_date": "2024-03-30",
                "message_index": 64,
            },
            {"id": "a", "text": "Raise rejected.", "event_date": "2024-03-12", "message_index": 56},
        ]
        text = ContextAssembler._render_timeline(facts, {})
        lines = [line for line in text.splitlines() if line.startswith("- ")]
        assert lines == [
            "- 2024-03-12 (day 0): Raise rejected. (#57)",
            "- 2024-03-30 (day 18): Meeting rescheduled. (#65)",
        ]

    def test_timeline_needs_two_dated_statements(self) -> None:
        facts = [{"id": "a", "text": "x", "event_date": "2024-03-12", "message_index": 1}]
        assert ContextAssembler._render_timeline(facts, {}) == ""

    def test_a_replaced_statement_stays_on_the_timeline_marked(self) -> None:
        facts = [
            {"id": "old", "text": "Due March 29.", "event_date": "2024-03-29", "message_index": 1},
            {"id": "new", "text": "Due March 31.", "event_date": "2024-03-31", "message_index": 5},
            {"id": "x", "text": "Kickoff.", "event_date": "2024-03-01", "message_index": 0},
        ]
        text = ContextAssembler._render_timeline(facts, {"old": "new"})
        assert "Due March 29. (#2) (a later statement changed this)" in text
        assert "Due March 31. (#6)" in text and "Due March 31. (#6) (a later" not in text

    def test_statements_point_from_an_old_value_to_the_new_one(self) -> None:
        facts = {
            "old": {
                "id": "old",
                "text": "Response time is 400ms.",
                "message_index": 3,
                "said_at": "2024-03-15",
            },
            "new": {
                "id": "new",
                "text": "Response time is 250ms.",
                "message_index": 9,
                "said_at": None,
            },
        }
        text = ContextAssembler(None, None)._render_statements(facts, {"old": "new"})  # type: ignore[arg-type]
        assert "- [#4, 2024-03-15] Response time is 400ms. (later changed: see #10)" in text
        assert "- [#10] Response time is 250ms. (changes what was said at #4)" in text

    def test_contradictions_pair_a_denial_with_what_it_conflicts_with(self) -> None:
        facts = {
            "d": {
                "id": "d",
                "text": "The user has never written a Flask route.",
                "message_index": 58,
                "said_at": None,
                "score": 0.9,
            },
            "o": {
                "id": "o",
                "text": "The user implemented a homepage route.",
                "message_index": 24,
                "said_at": None,
                "score": 0.8,
            },
        }
        text = ContextAssembler(None, None)._render_conflicts(facts, {"d": ["o"]})  # type: ignore[arg-type]
        assert "## Contradictions in what the user has said" in text
        assert '(at #59): "The user has never written a Flask route."' in text
        assert '(at #25) "The user implemented a homepage route."' in text

    def test_no_contradiction_section_without_contradictions(self) -> None:
        assert ContextAssembler(None, None)._render_conflicts({}, {}) == ""  # type: ignore[arg-type]


class TestLongConversations:
    @staticmethod
    def summaries(count: int) -> list[dict[str, Any]]:
        return [
            {
                "start_index": 10 * i,
                "end_index": 10 * i + 9,
                "text": f"- stretch {i} " + "x" * 300,
                "start_time": "2024-03-15T00:00:00Z",
            }
            for i in range(count)
        ]

    def test_a_short_conversation_is_outlined_in_full(self) -> None:
        text = ContextAssembler._render_outline(self.summaries(5), 50, max_chars=4000)
        assert "The whole conversation (50 messages)" in text
        assert text.count("Messages #") == 5

    def test_a_long_one_shows_the_stretches_near_the_question(self) -> None:
        # Room for 10 of the 100 stretches; the rankings point into two of them.
        text = ContextAssembler._render_outline(
            self.summaries(100), 1000, max_chars=2600, near=[455, 457, 871]
        )
        assert "1000 messages in 100 stretches. These 10 are" in text
        assert text.count("Messages #") == 10
        assert "Messages #451-460" in text and "Messages #871-880" in text
        # The rest are spread over the conversation, in order, from its start.
        starts = [int(line.split("#")[1].split("-")[0]) for line in text.splitlines()[2::2]]
        assert starts == sorted(starts) and starts[0] == 1
        assert len(text) <= 2600 * 1.2

    def test_without_hints_the_stretches_are_spread_evenly(self) -> None:
        text = ContextAssembler._render_outline(self.summaries(100), 1000, max_chars=1300)
        assert [line for line in text.splitlines() if line.startswith("Messages #")] == [
            "Messages #1-10 (2024-03-15):",
            "Messages #201-210 (2024-03-15):",
            "Messages #401-410 (2024-03-15):",
            "Messages #601-610 (2024-03-15):",
            "Messages #801-810 (2024-03-15):",
        ]

    @pytest.mark.asyncio
    async def test_only_the_nearest_instructions_are_kept_beyond_the_limit(self) -> None:
        rows = _session_rows()
        rows["MATCH (p:Preference"] = [
            {
                "id": f"p{i}",
                "text": f"Instruction {i}.",
                "kind": "instruction",
                "message_index": i,
                "score": i / 10,
            }
            for i in range(6)
        ]
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("Have I used Docker?", session_id="s", max_instructions=2)
        assert result.details["instructions"] == 2
        assert "Instruction 5." in result.text and "Instruction 4." in result.text
        assert "Instruction 3." not in result.text


class TestAssemble:
    @pytest.mark.asyncio
    async def test_the_distilled_memory_follows_the_excerpts(self) -> None:
        assembler = ContextAssembler(FakeClient(_session_rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("Have I used Docker?", session_id="s")
        text = result.text
        order = [
            text.index("## Conversation excerpts"),
            text.index("## Outline of the conversation"),
            text.index("## What the user has said"),
            text.index("## The user's standing instructions and preferences"),
            text.index("## Contradictions in what the user has said"),
            text.index("## How to answer from this memory"),
        ]
        assert order == sorted(order)
        assert text.rstrip().endswith("- The user wants version numbers always included.")
        assert result.details["conflicts"] == 1
        assert result.details["instructions"] == 1
        # The vector hits (#5 and #1) and the two most recent exchanges.
        assert [p["messages"] for p in result.details["pairs"]] == [[1, 2], [5, 6], [7, 8]]

    @pytest.mark.asyncio
    async def test_guidance_can_be_left_out(self) -> None:
        assembler = ContextAssembler(FakeClient(_session_rows()), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "Have I used Docker?", session_id="s", include_guidance=False
        )
        assert "## How to answer from this memory" not in result.text
        assert "## Contradictions in what the user has said" in result.text

    @pytest.mark.asyncio
    async def test_the_context_stays_within_the_budget(self) -> None:
        rows = _session_rows()
        for row in rows["size(m.content) AS chars"]:
            row["chars"] = 4000
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble(
            "Have I used Docker?", session_id="s", token_budget=1500, chars_per_token=4.0
        )
        assert len(result.details["pairs"]) < 3

    @pytest.mark.asyncio
    async def test_an_empty_session_gives_an_empty_context(self) -> None:
        client = FakeClient({"RETURN count(m) AS messages": [{"messages": 0}]})
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("anything", session_id="none")
        assert result.text == ""

    @pytest.mark.asyncio
    async def test_the_session_skeleton_is_read_once(self) -> None:
        client = FakeClient(_session_rows())
        assembler = ContextAssembler(client, FakeEmbedder())  # type: ignore[arg-type]
        await assembler.assemble("Have I used Docker?", session_id="s")
        await assembler.assemble("Which version?", session_id="s")
        assert sum("size(m.content) AS chars" in q for q in client.queries) == 1


def test_rrf_constant_is_the_published_one() -> None:
    assert ctx.RRF_K == 60


def test_assemble_only_builds_and_executes_a_typed_plan() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(ContextAssembler.assemble)))
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
    }
    assert {"RetrievalPlan", "execute_plan"} <= calls
    assert "execute_read" not in calls
    assert not {
        name for name in calls if name.startswith(("_search", "_threads", "_feedback", "_render"))
    }
    assert "expand_entities" not in calls
    assert len(inspect.getsource(ctx).splitlines()) < 1000


def test_execute_plan_is_only_typed_stage_orchestration() -> None:
    source = inspect.getsource(context_assembly.execute_plan)
    tree = ast.parse(textwrap.dedent(source))
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
    }
    assert len(source.splitlines()) < 200
    assert {
        "_distilled_memory",
        "_rank_exchanges",
        "_expand_graph",
        "_judge_context",
        "_render_context",
    } <= calls
    assert not {"execute_read", "_search", "_threads", "expand_entities"} & calls
    assert "judged_gate" not in source
    assert "options.max_statements" not in source


def test_stage_artifacts_are_frozen_and_expose_named_fields() -> None:
    artifacts = _empty_stage_artifacts()
    for artifact in artifacts:
        assert dataclasses.is_dataclass(artifact)
        assert type(artifact).__dataclass_params__.frozen

    assert {"facts", "decisions", "preferences"} <= {
        field.name for field in dataclasses.fields(DistilledMemory)
    }
    assert {"rankings", "ranked", "threads", "vector"} <= {
        field.name for field in dataclasses.fields(ExchangeRanking)
    }
    assert {"entities", "relations", "rankings", "ranked"} <= {
        field.name for field in dataclasses.fields(GraphResults)
    }
    assert {"gate", "pair_probabilities", "timeline_facts", "span"} <= {
        field.name for field in dataclasses.fields(JudgedContext)
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        artifacts[0].decisions = []


@pytest.mark.asyncio
async def test_execute_plan_passes_each_stage_artifact_to_the_next_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    distilled, exchanges, graph, judged = _empty_stage_artifacts()
    calls: list[str] = []

    async def distilled_stage(*_args: Any) -> DistilledMemory:
        calls.append("distilled")
        return distilled

    async def exchange_stage(
        _self: ContextAssembler, _plan: RetrievalPlan, _session: Any, actual: DistilledMemory
    ) -> ExchangeRanking:
        assert actual is distilled
        calls.append("ranking")
        return exchanges

    async def graph_stage(
        _self: ContextAssembler,
        _plan: RetrievalPlan,
        _session: Any,
        actual_distilled: DistilledMemory,
        actual_exchanges: ExchangeRanking,
    ) -> GraphResults:
        assert actual_distilled is distilled
        assert actual_exchanges is exchanges
        calls.append("graph")
        return graph

    async def judged_stage(
        _self: ContextAssembler,
        _plan: RetrievalPlan,
        _session: Any,
        actual_distilled: DistilledMemory,
        actual_graph: GraphResults,
    ) -> JudgedContext:
        assert actual_distilled is distilled
        assert actual_graph is graph
        calls.append("judged")
        return judged

    async def render_stage(
        _self: ContextAssembler,
        _plan: RetrievalPlan,
        _session: Any,
        actual_distilled: DistilledMemory,
        actual_exchanges: ExchangeRanking,
        actual_graph: GraphResults,
        actual_judged: JudgedContext,
    ) -> AssembledContext:
        assert actual_distilled is distilled
        assert actual_exchanges is exchanges
        assert actual_graph is graph
        assert actual_judged is judged
        calls.append("render")
        return AssembledContext(text="rendered")

    monkeypatch.setattr(context_assembly, "_distilled_memory", distilled_stage)
    monkeypatch.setattr(context_assembly, "_rank_exchanges", exchange_stage)
    monkeypatch.setattr(context_assembly, "_expand_graph", graph_stage)
    monkeypatch.setattr(context_assembly, "_judge_context", judged_stage)
    monkeypatch.setattr(context_assembly, "_render_context", render_stage)
    assembler = ContextAssembler(FakeClient(_session_rows()), FakeEmbedder())  # type: ignore[arg-type]

    result = await context_assembly.execute_plan(
        assembler, RetrievalPlan(query="Have I used Docker?", session_id="s")
    )

    assert result.text == "rendered"
    assert calls == ["distilled", "ranking", "graph", "judged", "render"]


def test_closed_context_vocabularies_are_typed() -> None:
    assert get_args(ctx.Breadth) == ("order", "summary")
    assert get_args(ctx.ThreadScope) == ("summary", "broad", "all")
    assert get_args(ctx.OutlineDetail) == ("auto", "stretch", "exchange")


class TestFusionWeights:
    def test_a_weighted_ranking_counts_for_more(self) -> None:
        rankings = {"vector": [(0, 1), (2, 3)], "judge": [(2, 3), (0, 1)]}
        assert fuse_rankings(rankings)[0]["pair"] == (0, 1)  # a tie, earlier first
        assert fuse_rankings(rankings, {"judge": 3.0})[0]["pair"] == (2, 3)


class TestElapsedTime:
    @pytest.mark.parametrize(
        "question",
        [
            "How many days passed between the kickoff and the launch?",
            "How long after the review did I file the patent?",
            "How much time do I have from the sprint end to the deadline?",
        ],
    )
    def test_questions_about_elapsed_time_are_recognised(self, question: str) -> None:
        assert ctx.asks_for_elapsed_time(question)

    def test_other_questions_are_not(self) -> None:
        assert not ctx.asks_for_elapsed_time("Which libraries does my project use?")

    def test_a_span_is_described_in_days_and_weeks(self) -> None:
        assert ctx.describe_span(1) == "1 day"
        assert ctx.describe_span(18) == "18 days (2 weeks and 4 days)"
        assert ctx.describe_span(-21) == "21 days (3 weeks)"


class TestDecisionsAndProbabilities:
    def test_decisions_show_what_was_passed_over_and_what_changed(self) -> None:
        text = ContextAssembler(None, None)._render_decisions(_decision_rows())  # type: ignore[arg-type]
        assert "## What the user has decided" in text
        assert (
            "- [#3, 2024-03-15] The user decided to hash passwords with Argon2. "
            "(passed over: bcrypt; because: faster logins)" in text
        )
        assert "The user decided to use Bootstrap. (later changed: see #7)" in text

    @pytest.mark.asyncio
    async def test_without_a_judge_only_decisions_near_the_question_are_shown(self) -> None:
        rows = _session_rows()
        rows["MATCH (d:Decision"] = _decision_rows()
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("Which hashing did I pick?", session_id="s")
        assert "hash passwords with Argon2" in result.text
        assert "Bootstrap" not in result.text
        assert result.details["decisions"] == 1

    @pytest.mark.asyncio
    async def test_a_weak_relationship_is_not_reported(self) -> None:
        rows = _session_rows()
        rows["SUPERSEDED_BY|CONTRADICTS"][0]["probability"] = 0.35
        assembler = ContextAssembler(FakeClient(rows), FakeEmbedder())  # type: ignore[arg-type]
        result = await assembler.assemble("Have I used Docker?", session_id="s")
        assert "## Contradictions in what the user has said" not in result.text
        assert result.details["conflicts"] == 0

    def test_the_surest_conflict_is_shown_first(self) -> None:
        facts = {
            "d": {"id": "d", "text": "Never used Docker.", "message_index": 9, "said_at": None},
            "a": {
                "id": "a",
                "text": "Asked about Docker.",
                "message_index": 1,
                "said_at": None,
                "score": 0.9,
                "conflict_probability": 0.55,
            },
            "b": {
                "id": "b",
                "text": "Deployed with Docker.",
                "message_index": 3,
                "said_at": None,
                "score": 0.2,
                "conflict_probability": 0.97,
            },
        }
        text = ContextAssembler(None, None)._render_conflicts(  # type: ignore[arg-type]
            facts, {"d": ["a", "b"]}, per_denial=1
        )
        assert "Deployed with Docker." in text and "Asked about Docker." not in text


def test_details_builder_preserves_context_keys_and_values() -> None:
    distilled, exchanges, graph, judged = _empty_stage_artifacts()
    relation = Relation(a="e1", b="e2", type="USES")
    distilled = dataclasses.replace(
        distilled,
        query=dataclasses.replace(
            distilled.query,
            clauses=["Docker", "deployment"],
            words='"Docker"',
            breadth="summary",
        ),
        preferences=dataclasses.replace(
            distilled.preferences,
            instructions=[{"text": "Include versions."}],
            preferences=[{"text": "Use Docker."}],
        ),
        facts=dataclasses.replace(
            distilled.facts,
            shown={"f2": {"message_index": 4}, "f1": {"message_index": 0}},
            replaced_by={"f1": "f2"},
            keyword=[{"id": "f2"}],
        ),
        outline=dataclasses.replace(
            distilled.outline,
            summaries=[{"text": "Deployment."}],
            detail="exchange",
        ),
        entities=dataclasses.replace(
            distilled.entities,
            question={
                "e2": {"source": "expanded", "relevance": 0.5},
                "e1": {"source": "question", "relevance": 0.98766},
            },
            facts={"e1": [{"id": "ef1"}], "e2": []},
            relations=[relation],
            neighbours=["e2"],
        ),
    )
    exchanges = dataclasses.replace(
        exchanges,
        summary_hits=[{"start_index": 2, "end_index": 3}],
        threads=[
            {
                "title": "Deployment",
                "level": 1,
                "score": 0.98766,
                "messages": [0, 1],
                "summary": "- Planned at #1\n- Followed up at #7",
            }
        ],
        feedback={"e1": 0.98766},
    )
    graph = dataclasses.replace(graph, entities=["e1"], relations=[relation])
    judged = dataclasses.replace(
        judged,
        gate=dataclasses.replace(
            judged.gate,
            shape="summary",
            enumerated={
                "kind": "tool",
                "judged": True,
                "items": [{"name": "Docker"}, {"name": "Kubernetes"}],
            },
            reported={"f1": ["f2"], "f2": []},
            closest=[{"text": "Include versions."}],
            decisions=[{"message_index": 2}],
            candidate_conflicts=["f1"],
            applied=True,
        ),
        pair_probabilities={(0, 1): 0.98766},
        span=Span(
            events=[{"event_date": "2024-03-01"}, {"event_date": "2024-03-18"}],
            days=17,
            probabilities=[0.9, 0.8],
        ),
    )
    session = Session(
        messages=[],
        position={},
        roles=[],
        entities={
            "e1": {"name": "Docker", "type": "Tool", "mentions": [0, 2]},
            "e2": {"name": "Kubernetes", "type": "Tool", "mentions": [4]},
        },
    )
    assembler = ContextAssembler(None, None, FakeJudge())  # type: ignore[arg-type]

    details = build_details(
        assembler,
        RetrievalPlan(query="How was it deployed?", session_id="s"),
        session,
        distilled,
        exchanges,
        graph,
        judged,
        chosen=[{"pair": (0, 1), "ranks": {"vector": 1}, "recent": False}],
        estimated_tokens=42,
    )

    assert details == {
        "strategy": "hybrid",
        "top_k": 10,
        "estimated_tokens": 42,
        "instructions": 1,
        "preferences": 1,
        "clauses": ["Docker", "deployment"],
        "statements": 2,
        "statement_messages": [1, 5],
        "replaced": 1,
        "conflicts": 1,
        "decisions": 1,
        "decision_messages": [3],
        "summaries": 1,
        "outline_detail": "exchange",
        "question_entities": [
            {
                "name": "Docker",
                "type": "Tool",
                "source": "question",
                "relevance": 0.9877,
                "mentions": 2,
            },
            {
                "name": "Kubernetes",
                "type": "Tool",
                "source": "expanded",
                "relevance": 0.5,
                "mentions": 1,
            },
        ],
        "relations": 1,
        "keyword": '"Docker"',
        "keyword_statements": 1,
        "summary_stretches": [[3, 4]],
        "breadth": "summary",
        "threads": [
            {
                "title": "Deployment",
                "level": 1,
                "score": 0.9877,
                "exchanges": 2,
                "messages": [1, 7],
            }
        ],
        "graph_entities": 1,
        "graph_relations": 1,
        "entity_neighbours": ["Kubernetes"],
        "feedback_entities": {"Docker": 0.988},
        "graph_walk": "hop",
        "entity_statements": {"Docker": 1, "Kubernetes": 0},
        "enumerated": {
            "kind": "tool",
            "judged": True,
            "listed": ["Docker", "Kubernetes"],
        },
        "pairs": [
            {
                "messages": [1, 2],
                "ranks": {"vector": 1},
                "recent": False,
                "judged": 0.988,
            }
        ],
        "judge": {
            "name": "fake-judge",
            "shape": "summary",
            "candidate_conflicts": 1,
            "applicable_instructions": 1,
            "pairs_judged": 1,
            "span": {
                "days": 17,
                "from": "2024-03-01",
                "to": "2024-03-18",
                "probabilities": [0.9, 0.8],
            },
        },
    }


def test_details_builder_omits_judge_metadata_without_a_judge() -> None:
    distilled, exchanges, graph, judged = _empty_stage_artifacts()
    assembler = ContextAssembler(None, None)  # type: ignore[arg-type]

    details = build_details(
        assembler,
        RetrievalPlan(query="anything", session_id="s"),
        Session(messages=[], position={}, roles=[], entities={}),
        distilled,
        exchanges,
        graph,
        judged,
        chosen=[],
        estimated_tokens=0,
    )

    assert "judge" not in details
    assert details["enumerated"] is None
    assert details["outline_detail"] is None
    assert details["pairs"] == []
