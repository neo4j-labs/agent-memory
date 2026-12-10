"""Context assembly: what to put in front of the model for one question.

:class:`ContextAssembler` builds the context for a question about one session
from everything the memory holds about it, within a token budget:

* **Standing instructions and preferences** the user has given. All active
  instructions are included, because a question rarely resembles the
  instruction that should shape its answer ("show me how to log in" against
  "always use syntax highlighting"); preferences are ranked by similarity.
* **Statements** the user made that bear on the question (``:Fact``), each with
  where and when it was said. A value that was later replaced is marked as such,
  and statements that contradict each other are listed together.
* **A timeline** of the dated statements among them, with the days in between.
* **The outline** of the conversation (``:Summary``), in order.
* **Excerpts**: the user/assistant exchanges most relevant to the question,
  laid out in conversation order.

The excerpts are chosen by reciprocal rank fusion of three rankings of the
session's messages: vector search over message embeddings; a hop from the
question's entities to the messages that mention them, weighted so that a
rarely mentioned entity counts for more; and the source messages of the
statements that match the question. The best vector hits are always kept, so a
direct hit cannot be displaced by exchanges that are middling in every ranking.

Statements, preferences, decisions and summaries exist once
:meth:`~neo4j_agent_memory.memory.distillation.DistillationMemory.distill_session`
has run; without them the context is the excerpts and the entities.

With a :class:`~neo4j_agent_memory.judge.Judge` configured, the assembler asks
it a few closed questions per query, in parallel with one another:

* which contradictions, standing instructions and decisions bear on the
  question, so that a contradiction is reported only when the question is
  about it and only the instructions that apply are repeated at the end;
* for each candidate exchange, whether it holds information the answer needs,
  which joins the fusion as a fourth ranking;
* for a question about the time between two things, which dated statements they
  are. The days between them are then computed here, not left to the reader.

A judgement that fails is done without: the context falls back to what it
would have been with no judge.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from neo4j_agent_memory.memory.context_assembly import execute_plan
from neo4j_agent_memory.memory.context_judging import (
    _date_candidates,
    _enumerate,
    _judge_dates,
    _judge_entities,
    _judge_gate,
    _judge_pairs,
    _kinds,
    _span,
    _user_mentions,
)
from neo4j_agent_memory.memory.context_queries import (
    _ENTITY_INDEX,
    _MESSAGE_COUNT,
    _MESSAGE_INDEX,
    _SESSION_RELATIONS,
)
from neo4j_agent_memory.memory.context_ranking import (
    CANDIDATES,
    RRF_K,
    asks_for_elapsed_time,
    asks_to_count_or_list,
    breadth_of,
    clauses_of,
    describe_span,
    entities_named_in,
    expand_entities,
    fuse_rankings,
    graph_message_scores,
    interleave,
    keyword_query,
    kind_of,
    pair_of,
    select_pairs,
    to_pair_ranking,
    walk_message_scores,
)
from neo4j_agent_memory.memory.context_rendering import (
    _render_conflicts,
    _render_decisions,
    _render_entities,
    _render_entity_statements,
    _render_enumeration,
    _render_excerpts,
    _render_graph,
    _render_outline,
    _render_preferences,
    _render_statements,
    _render_threads,
    _render_timeline,
    _where,
)
from neo4j_agent_memory.memory.context_retrieval import (
    _feedback_entities,
    _message_scores,
    _search,
    _threads,
    deduplicate_threads,
)
from neo4j_agent_memory.memory.context_types import (
    AssembledContext,
    Breadth,
    GraphWalk,
    OutlineDetail,
    Relation,
    RetrievalOptions,
    RetrievalPlan,
    Session,
    ThreadScope,
)

if TYPE_CHECKING:
    from neo4j_agent_memory.embeddings.base import Embedder
    from neo4j_agent_memory.graph.client import Neo4jClient
    from neo4j_agent_memory.judge import Judge

#: An explicit upper bound keeps relationship loading finite on dense graphs.
SESSION_RELATION_LIMIT = 10_000

# Backwards-compatible private name used by the original implementation.
_Session = Session


class ContextAssembler:
    """Build the context for a question about one session."""

    def __init__(
        self, client: Neo4jClient, embedder: Embedder | None, judge: Judge | None = None
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._judge = judge
        self._sessions: dict[str, Session] = {}

    async def _session(self, session_id: str, *, include_relations: bool = False) -> Session:
        """Read a session skeleton, refreshing it when messages or graph needs change."""
        rows = await self._client.execute_read(_MESSAGE_COUNT, {"session_id": session_id})
        count = rows[0]["messages"] if rows else 0
        cached = self._sessions.get(session_id)
        if (
            cached is not None
            and len(cached.messages) == count
            and (cached.relations_loaded or not include_relations)
        ):
            return cached

        if include_relations:
            messages, entity_rows, relation_rows = await asyncio.gather(
                self._client.execute_read(_MESSAGE_INDEX, {"session_id": session_id}),
                self._client.execute_read(_ENTITY_INDEX, {"session_id": session_id}),
                self._client.execute_read(
                    _SESSION_RELATIONS,
                    {"session_id": session_id, "limit": SESSION_RELATION_LIMIT},
                ),
            )
        else:
            messages, entity_rows = await asyncio.gather(
                self._client.execute_read(_MESSAGE_INDEX, {"session_id": session_id}),
                self._client.execute_read(_ENTITY_INDEX, {"session_id": session_id}),
            )
            relation_rows = []

        position = {row["id"]: i for i, row in enumerate(messages)}
        entities: dict[str, dict[str, Any]] = {}
        for row in entity_rows:
            label = row["type"] or "ENTITY"
            if row.get("subtype"):
                label = f"{label}:{row['subtype']}"
            entities[row["id"]] = {
                "name": row["name"],
                "type": label,
                "mentions": {position[mid] for mid in row["message_ids"] if mid in position},
            }

        related: dict[str, set[str]] = {}
        relations: list[Relation] = []
        for row in relation_rows:
            if row["a"] in entities and row["b"] in entities:
                related.setdefault(row["a"], set()).add(row["b"])
                related.setdefault(row["b"], set()).add(row["a"])
                relations.append(
                    Relation(
                        a=row["a"],
                        b=row["b"],
                        type=row.get("type") or "RELATED_TO",
                        support=row.get("support") or 1,
                        positions=tuple(
                            sorted(
                                position[m] for m in row.get("message_ids") or [] if m in position
                            )
                        ),
                    )
                )
        session = Session(
            messages=messages,
            position=position,
            roles=[row["role"] for row in messages],
            entities=entities,
            related=related,
            relations=relations,
            relations_loaded=include_relations,
        )
        self._sessions[session_id] = session
        return session

    def forget(self, session_id: str | None = None) -> None:
        """Drop the cached skeleton of one session, or of all of them."""
        if session_id is None:
            self._sessions.clear()
        else:
            self._sessions.pop(session_id, None)

    async def assemble(
        self,
        query: str,
        *,
        session_id: str,
        token_budget: int = 16000,
        chars_per_token: float = 4.0,
        top_k: int = 10,
        vector_floor: int = 3,
        recent_pairs: int = 2,
        max_entities: int = 10,
        max_statements: int = 25,
        max_preferences: int = 20,
        max_instructions: int = 40,
        max_relations: int = 15,
        max_decisions: int = 10,
        conflict_depth: int = 8,
        max_timeline: int = 8,
        relevant_instructions: int = 3,
        min_update_probability: float = 0.75,
        min_conflict_probability: float = 0.5,
        include_guidance: bool = True,
        include_outline: bool = True,
        gate: bool = True,
        gate_threshold: float = 0.5,
        rerank: bool = True,
        rerank_candidates: int = 40,
        rerank_weight: float = 3.0,
        rerank_chars: int = 3000,
        resolve_dates: bool = True,
        date_threshold: float = 0.5,
        route: bool = False,
        broad_top_k: int = 24,
        broad_message_chars: int = 700,
        graph_walk: GraphWalk = "hop",
        entity_statements: int = 0,
        judge_entities: bool = False,
        enumerate_entities: bool = False,
        max_enumerated: int = 60,
        keyword: bool = False,
        summary_search: int = 0,
        preference_search: int = 0,
        communities: int = 0,
        thread_scope: ThreadScope = "summary",
        outline_detail: OutlineDetail = "auto",
        outline_share: float | None = None,
        feedback_entities: int = 0,
        feedback_pairs: int = 10,
        near_match: float = 0.9,
        chunk_entities: int = 0,
        related_match: float = 0.3,
        max_graph_relations: int = 60,
        entity_neighbours: int = 0,
        entity_communities: int = 0,
    ) -> AssembledContext:
        """Assemble the context for ``query`` from the memory of ``session_id``.

        Args:
            query: The question to be answered.
            session_id: The session whose memory is read.
            token_budget: Upper bound on the size of the context, in tokens
                estimated as characters / ``chars_per_token``.
            top_k: User/assistant exchanges chosen by relevance.
            vector_floor: The best vector hits that are always among them.
            recent_pairs: Most recent exchanges added on top.
            max_entities: Entities taken from entity vector search.
            max_statements: Statements matched to the question.
            max_preferences: Preferences shown, by similarity.
            max_instructions: Standing instructions shown. A session rarely
                has more, and then all are shown; beyond that the nearest to
                the question are kept.
            max_relations: Relationships between the question's entities shown.
            max_decisions: Decisions of the user shown.
            conflict_depth: Without a judge, a contradiction is reported when
                one of its two statements is among this many best-matching
                statements.
            max_timeline: Dated statements on the timeline: the closest ones
                to the question, also from beyond the ``max_statements`` shown.
            relevant_instructions: Without a judge, the standing instructions
                closest to the question that are repeated at the very end.
            min_update_probability: A statement counts as replaced when the
                relationship that says so has at least this probability.
            min_conflict_probability: The same for contradictions.
            include_guidance: Close with a short note on how to use the memory
                (follow instructions, surface contradictions, prefer the latest
                value, say when nothing is known).
            include_outline: Include the outline of the whole conversation.

        The remaining options take effect only with a judge
        (:class:`~neo4j_agent_memory.judge.Judge`), which is asked a few closed
        questions per query:

        Args:
            gate: Ask which contradictions, standing instructions and decisions
                bear on the question; only those at ``gate_threshold`` or more
                are reported as contradictions, repeated as applicable
                instructions, and listed as decisions.
            rerank: Ask, for each of the ``rerank_candidates`` best exchanges
                (their messages cut to ``rerank_chars``), whether it holds
                information the answer needs, and fuse that ranking with the
                others at ``rerank_weight`` times their weight.
            resolve_dates: For a question about the time between two things,
                ask which dated statements they are; when both are found with
                probability ``date_threshold`` or more, the span is computed
                and stated under the timeline.
            route: Ask what shape the question has. A question about the order
                of things, or for a summary, is given ``broad_top_k`` exchanges
                with each message cut to ``broad_message_chars`` characters, in
                place of fewer exchanges in full. Off by default: in testing
                the wider layout found more of the evidence for such questions
                without improving the answers.

        Four further options change how the entity graph is used:

        Args:
            graph_walk: How messages are ranked from the question's entities.
                ``"hop"`` scores the messages that mention them. ``"walk"``
                runs a random walk with restart over mentions and
                relationships (:func:`walk_message_scores`), which also
                reaches messages that mention none of them.
            entity_statements: When positive, go from the entities the question
                names to what the user said about them (``ABOUT``) and show up
                to this many statements per entity that the statement search
                did not already find, nearest to the question first.
            judge_entities: With a judge, ask which of the candidate entities
                the question is about, and keep only those.
            enumerate_entities: With a judge, and for a question worded as a
                count or a list (:func:`asks_to_count_or_list`), ask whether it
                wants things of one kind counted or listed, and of which kind
                (the entity types of the session). The entities of that kind which
                the user mentioned are then judged one by one, up to
                ``max_enumerated``, and those that fit are listed with where
                they came up.

        Five further options add rankings to the fusion that chooses the
        excerpts, and one of them a section of its own:

        Args:
            keyword: Search the messages and the statements by keyword as well
                (full-text indexes), with the question's content words. Finds
                the exact name, number or identifier that an embedding blurs.
            summary_search: When positive, search the summaries of the outline
                by embedding and rank the exchanges of the nearest this many
                stretches, those closest to the question first.
            preference_search: When positive, the source messages of the
                nearest this many preferences and instructions join the
                fusion (those similar enough to the question).
            communities: When positive, search the communities of the session
                (:meth:`~neo4j_agent_memory.memory.distillation.DistillationMemory.detect_communities`)
                by embedding, and by keyword with ``keyword``, and show the
                nearest this many as threads: a title and dated bullet points
                each. Of a community and its parent only the nearer one is
                shown. The messages the bullets point at join the fusion.
            thread_scope: Which questions are shown threads. ``"summary"``:
                those that ask for a summary of how something went.
                ``"broad"``: those, and questions about the order in which
                things came up (:func:`breadth_of`). ``"all"``: every
                question. For a summary or an order question the context
                closes with a note on how to answer it from the threads.
            outline_detail: Which outline to show, of those
                :meth:`~neo4j_agent_memory.memory.distillation.DistillationMemory.summarize_session`
                wrote: ``"stretch"`` (a few bullet points per stretch) or
                ``"exchange"`` (one per exchange, with the assistant's part).
                ``"auto"`` shows the one per exchange to a question that asks
                for a summary, when the session has it, and the other
                otherwise: a summary is asked to tell what happened step by
                step, and other questions are served as well by the shorter
                outline, which leaves more room for excerpts.
            outline_share: The share of the token budget the outline may take.
                By default a quarter, and half for the outline per exchange.
            feedback_entities: When positive, take the entities that the best
                ``feedback_pairs`` exchanges mention most, up to this many, and
                rank the other messages that mention them. An entity counts in
                proportion to how near it is to the question; one at
                ``near_match`` or more (on the scale of
                ``vector.similarity.cosine``) also brings in the other
                entities of its community.

        Three more read the graph around what was retrieved and around the
        question's entities, and show it:

        Args:
            chunk_entities: When positive, take the entities that the best
                ``feedback_pairs`` exchanges mention, those in most of them
                first and up to this many, and walk the relationships out
                from each: two out from an entity at ``near_match`` or more
                (on the scale of ``vector.similarity.cosine``), one from an
                entity at ``related_match`` or more, none from the rest. The
                entities and relationships reached are shown, at most
                ``max_graph_relations`` relationships, and the messages the
                relationships were taken from join the ranking of excerpts.
            entity_neighbours: When positive, also show the entities most
                connected to the question's entities, up to this many, with
                the relationships that connect them.
            entity_communities: When positive, show as threads the
                communities that the question's entities belong to, those
                that hold more of them first and up to this many, for every
                question.

        Returns:
            The context text and a record of what went into it.
        """
        plan = RetrievalPlan(
            query=query,
            session_id=session_id,
            options=RetrievalOptions(
                token_budget=token_budget,
                chars_per_token=chars_per_token,
                top_k=top_k,
                vector_floor=vector_floor,
                recent_pairs=recent_pairs,
                max_entities=max_entities,
                max_statements=max_statements,
                max_preferences=max_preferences,
                max_instructions=max_instructions,
                max_relations=max_relations,
                max_decisions=max_decisions,
                conflict_depth=conflict_depth,
                max_timeline=max_timeline,
                relevant_instructions=relevant_instructions,
                min_update_probability=min_update_probability,
                min_conflict_probability=min_conflict_probability,
                include_guidance=include_guidance,
                include_outline=include_outline,
                gate=gate,
                gate_threshold=gate_threshold,
                rerank=rerank,
                rerank_candidates=rerank_candidates,
                rerank_weight=rerank_weight,
                rerank_chars=rerank_chars,
                resolve_dates=resolve_dates,
                date_threshold=date_threshold,
                route=route,
                broad_top_k=broad_top_k,
                broad_message_chars=broad_message_chars,
                graph_walk=graph_walk,
                entity_statements=entity_statements,
                judge_entities=judge_entities,
                enumerate_entities=enumerate_entities,
                max_enumerated=max_enumerated,
                keyword=keyword,
                summary_search=summary_search,
                preference_search=preference_search,
                communities=communities,
                thread_scope=thread_scope,
                outline_detail=outline_detail,
                outline_share=outline_share,
                feedback_entities=feedback_entities,
                feedback_pairs=feedback_pairs,
                near_match=near_match,
                chunk_entities=chunk_entities,
                related_match=related_match,
                max_graph_relations=max_graph_relations,
                entity_neighbours=entity_neighbours,
                entity_communities=entity_communities,
            ),
        )
        return await execute_plan(self, plan)

    # Implementation entry points remain on the assembler for compatibility,
    # while their definitions live beside the retrieval or rendering concerns.
    _search = _search
    _message_scores = _message_scores
    _threads = _threads
    _feedback_entities = _feedback_entities
    _judge_gate = _judge_gate
    _user_mentions = staticmethod(_user_mentions)
    _kinds = _kinds
    _enumerate = _enumerate
    _judge_entities = _judge_entities
    _judge_pairs = _judge_pairs
    _judge_dates = _judge_dates
    _render_conflicts = _render_conflicts
    _render_statements = _render_statements
    _render_entity_statements = _render_entity_statements
    _render_decisions = _render_decisions
    _render_excerpts = _render_excerpts

    _date_candidates = staticmethod(_date_candidates)
    _span = staticmethod(_span)
    _where = staticmethod(_where)
    _render_threads = staticmethod(_render_threads)
    _render_preferences = staticmethod(_render_preferences)
    _render_enumeration = staticmethod(_render_enumeration)
    _render_timeline = staticmethod(_render_timeline)
    _render_graph = staticmethod(_render_graph)
    _render_entities = staticmethod(_render_entities)
    _render_outline = staticmethod(_render_outline)


__all__ = [
    "AssembledContext",
    "Breadth",
    "CANDIDATES",
    "ContextAssembler",
    "GraphWalk",
    "OutlineDetail",
    "RRF_K",
    "Relation",
    "RetrievalOptions",
    "RetrievalPlan",
    "ThreadScope",
    "asks_for_elapsed_time",
    "asks_to_count_or_list",
    "breadth_of",
    "clauses_of",
    "deduplicate_threads",
    "describe_span",
    "entities_named_in",
    "expand_entities",
    "fuse_rankings",
    "graph_message_scores",
    "interleave",
    "keyword_query",
    "kind_of",
    "pair_of",
    "select_pairs",
    "to_pair_ranking",
    "walk_message_scores",
]
