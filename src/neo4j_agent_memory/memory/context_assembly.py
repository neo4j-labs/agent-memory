"""Execution of a typed context-retrieval plan."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from neo4j_agent_memory.memory.communities import positions_in
from neo4j_agent_memory.memory.context_judging import _nothing
from neo4j_agent_memory.memory.context_queries import (
    _DECISIONS,
    _ENTITY_COMMUNITIES,
    _ENTITY_SCORES,
    _ENTITY_STATEMENTS,
    _FACT_LINKS,
    _KEYWORD_FACTS,
    _KEYWORD_MESSAGES,
    _PREFERENCES,
    _RELATIONS,
    _SUMMARIES,
    _VECTOR_DATED_FACTS,
    _VECTOR_ENTITIES,
    _VECTOR_FACTS,
    _VECTOR_MESSAGES,
    _VECTOR_SUMMARIES,
)
from neo4j_agent_memory.memory.context_ranking import (
    CANDIDATES,
    asks_for_elapsed_time,
    asks_to_count_or_list,
    breadth_of,
    clauses_of,
    entities_named_in,
    expand_entities,
    fuse_rankings,
    fuse_rows,
    graph_message_scores,
    interleave,
    keyword_query,
    pair_of,
    select_pairs,
    to_pair_ranking,
    walk_message_scores,
)
from neo4j_agent_memory.memory.context_retrieval import deduplicate_threads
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
)

if TYPE_CHECKING:
    from neo4j_agent_memory.memory.context import ContextAssembler

GUIDANCE = """\
## How to answer from this memory
Everything above is what the assistant's memory holds about its conversation with \
the user; #n is a message's position in that conversation. When you answer:
- Follow the user's standing instructions and preferences listed above, also when \
the question does not mention them.
- If "Contradictions in what the user has said" lists something the question \
touches, do not answer yes or no. Say that the user has given contradictory \
information, repeat both statements, and ask which one is correct.
- Where a statement is marked as later changed, the later value is the current one.
- For a question about dates or durations, find the two dates on the timeline, \
subtract their day numbers, and answer with the result and both dates ("18 days, \
from March 12 to March 30"). Where the timeline ends with a span worked out for \
this question and it is about the two things asked for, answer with that span; \
where it ends with the days between its dates, take the number from there.
- When asked in what order things came up, go by message position, earliest \
first, and draw the items from the whole length of the conversation, not only \
from its start.
- When asked to summarize, cover the whole course of the topic in order, with its \
specifics; the outline shows that course.
- If the question asks about something from the conversation that the memory does \
not contain, say that there is no information about it instead of guessing."""

BROAD_GUIDANCE = {
    "order": """
- This question asks for an order. {where} Take the steps that are about what is \
asked, sort them by message position, and give as many as are asked for, spread from \
the earliest to the latest and not only from the start. Name each step by what the \
user brought up in it.""",
    "summary": """
- This question asks for a summary. {where} Go through the steps that are about what \
is asked, in order and to the end, and for each step say what the user raised or \
decided and what was worked out in reply (the plan and its parts, the advice, the \
outcome), with its specifics. Do not reduce it to a list of facts about the user.""",
}
THREADS_HOLD = (
    '"Threads of the conversation" follows single topics across the whole conversation, '
    "each step with the position of its message."
)
OUTLINE_HOLDS = (
    '"Outline of the conversation" has one line per exchange, each with the position of '
    "its message."
)


async def _distilled_memory(
    self: ContextAssembler, plan: RetrievalPlan, session: Session
) -> DistilledMemory:
    """Retrieve the facts, decisions, preferences, outline, and question entities."""
    options = plan.options
    query = plan.query
    session_id = plan.session_id
    assert self._embedder is not None  # execute_plan rejects an embedder-less run

    clauses = clauses_of(query)
    embeddings = await self._embedder.embed_batch([query, *clauses])
    embedding = embeddings[0]
    words = keyword_query(query) if options.keyword else ""
    breadth = breadth_of(query)

    preference_rows = await self._client.execute_read(
        _PREFERENCES, {"session_id": session_id, "embedding": embedding}
    )
    instructions = sorted(
        (p for p in preference_rows if p["kind"] == "instruction"),
        key=lambda p: -p["score"],
    )[: options.max_instructions]
    preferences = sorted(
        (p for p in preference_rows if p["kind"] != "instruction"),
        key=lambda p: -p["score"],
    )[: options.max_preferences]

    fact_hits = await self._client.execute_read(
        _VECTOR_FACTS,
        {
            "embedding": embedding,
            "session_id": session_id,
            "fetch": (options.max_statements + 2 * CANDIDATES) * 4,
            "limit": options.max_statements + 2 * CANDIDATES,
        },
    )
    # Search each part of the question, and by keyword when asked, then fuse
    # the rankings so that each part is represented.
    rankings_of_facts = [fact_hits]
    for clause_embedding in embeddings[1:]:
        rankings_of_facts.append(
            await self._client.execute_read(
                _VECTOR_FACTS,
                {
                    "embedding": clause_embedding,
                    "session_id": session_id,
                    "fetch": CANDIDATES * 4,
                    "limit": CANDIDATES,
                },
            )
        )
    keyword_facts: list[dict[str, Any]] = []
    if words:
        keyword_facts = await self._search(
            _KEYWORD_FACTS,
            {
                "query": words,
                "session_id": session_id,
                "fetch": CANDIDATES * 8,
                "limit": CANDIDATES,
            },
            what="keyword search over statements",
        )
        if keyword_facts:
            rankings_of_facts.append(keyword_facts)
    if len(rankings_of_facts) > 1:
        fact_hits = fuse_rows(rankings_of_facts)
    shown_facts = {f["id"]: dict(f) for f in fact_hits[: options.max_statements]}
    fact_rank = {f["id"]: rank for rank, f in enumerate(fact_hits)}

    decision_rows = sorted(
        await self._client.execute_read(
            _DECISIONS,
            {
                "session_id": session_id,
                "embedding": embedding,
                "min_probability": options.min_update_probability,
            },
        ),
        key=lambda d: -d["score"],
    )

    # The timeline also takes dated statements from further down the ranking:
    # a question about two events rarely resembles both of them equally.
    dated_hits = [dict(f) for f in fact_hits if f.get("event_date")]
    timeline_facts = dated_hits[: options.max_timeline]
    links = (
        await self._client.execute_read(_FACT_LINKS, {"ids": list(shown_facts)})
        if shown_facts
        else []
    )
    replaced_by: dict[str, str] = {}
    conflicts: dict[str, list[str]] = {}
    conflict_probability: dict[str, float] = {}
    for link in links:
        threshold = (
            options.min_update_probability
            if link["type"] == "SUPERSEDED_BY"
            else options.min_conflict_probability
        )
        if link.get("probability", 1.0) < threshold:
            continue
        shown_facts.setdefault(
            link["id"],
            {
                "id": link["id"],
                "text": link["text"],
                "message_index": link["message_index"],
                "said_at": link["said_at"],
                "event_date": link["event_date"],
                "score": 0.0,
            },
        )
        if link["type"] == "SUPERSEDED_BY":
            replaced_by[link["source"]] = link["target"]
        elif link["target"] not in conflicts.setdefault(link["source"], []):
            conflicts[link["source"]].append(link["target"])
            # How sure the conflict is ranks the statements shown for a denial.
            conflict_probability[link["target"]] = max(
                conflict_probability.get(link["target"], 0.0), link.get("probability", 1.0)
            )

    detail = "stretch" if options.outline_detail == "auto" else options.outline_detail
    summaries: list[dict[str, Any]] = []
    if options.include_outline:
        if options.outline_detail == "auto" and breadth == "summary":
            summaries = await self._client.execute_read(
                _SUMMARIES, {"session_id": session_id, "detail": "exchange"}
            )
            if summaries:
                detail = "exchange"
        if not summaries:
            summaries = await self._client.execute_read(
                _SUMMARIES, {"session_id": session_id, "detail": detail}
            )
    outline_share = options.outline_share
    if outline_share is None:
        outline_share = 0.5 if detail == "exchange" else 0.25

    question_entities: dict[str, dict[str, Any]] = {}
    # A vector query for no neighbours is an error, so none is made.
    entity_rows = (
        await self._client.execute_read(
            _VECTOR_ENTITIES, {"embedding": embedding, "fetch": options.max_entities * 3}
        )
        if options.max_entities > 0
        else []
    )
    for row in entity_rows:
        if row["id"] in session.entities and len(question_entities) < options.max_entities:
            question_entities[row["id"]] = {
                "relevance": float(row["score"]),
                "source": "vector",
            }
    names = {entity_id: e["name"] for entity_id, e in session.entities.items()}
    for entity_id in entities_named_in(query, names):
        source = "name+vector" if entity_id in question_entities else "name"
        question_entities[entity_id] = {"relevance": 1.0, "source": source}
    if options.judge_entities and self._judge is not None and question_entities:
        question_entities = await self._judge_entities(query, session, question_entities)

    # What the user said about those entities, beyond what resembles the
    # question: the statements are reached through the graph.
    entity_facts: dict[str, list[dict[str, Any]]] = {}
    if options.entity_statements > 0 and any(
        "name" in e["source"] for e in question_entities.values()
    ):
        # Only named entities lead to statements, least mentioned first.
        seeds = sorted(
            (eid for eid, e in question_entities.items() if "name" in e["source"]),
            key=lambda eid: (len(session.entities[eid]["mentions"]), eid),
        )[:5]
        rows = await self._client.execute_read(
            _ENTITY_STATEMENTS,
            {
                "ids": seeds,
                "session_id": session_id,
                "embedding": embedding,
                "min_probability": options.min_update_probability,
            },
        )
        taken: set[str] = set(shown_facts)
        for seed in seeds:
            about = sorted(
                (r for r in rows if r["entity"] == seed and r["id"] not in taken),
                key=lambda r: -r["score"],
            )[: options.entity_statements]
            if about:
                entity_facts[seed] = sorted(about, key=lambda r: (r["message_index"], r["id"]))
                taken.update(r["id"] for r in about)
    relation_rows = (
        await self._client.execute_read(
            _RELATIONS, {"ids": list(question_entities), "limit": options.max_relations}
        )
        if question_entities and options.max_relations > 0
        else []
    )
    relations = [
        Relation(
            a=row["a"],
            b=row["b"],
            type=row.get("type") or "RELATED_TO",
            support=row.get("support") or 1,
        )
        for row in relation_rows
    ]
    # The entities most connected to the question's, and what connects them.
    neighbours: list[str] = []
    if options.entity_neighbours > 0 and question_entities:
        ties: dict[str, int] = {}
        for relation in session.relations:
            inside = (relation.a in question_entities, relation.b in question_entities)
            if inside[0] != inside[1]:
                other = relation.b if inside[0] else relation.a
                ties[other] = ties.get(other, 0) + 1
        neighbours = sorted(ties, key=lambda e: (-ties[e], session.entities[e]["name"]))[
            : options.entity_neighbours
        ]
        around = set(question_entities) | set(neighbours)
        listed = {(r.a, r.type, r.b) for r in relations}
        for relation in sorted(session.relations, key=lambda r: (-r.support, r.a, r.b, r.type)):
            if relation.a in around and relation.b in around:
                relation_key = (relation.a, relation.type, relation.b)
                if relation_key not in listed:
                    listed.add(relation_key)
                    relations.append(relation)
        relations = relations[: options.max_relations + 2 * options.entity_neighbours]

    return DistilledMemory(
        query=QueryAnalysis(
            clauses=clauses,
            embeddings=embeddings,
            words=words,
            breadth=breadth,
            elapsed=asks_for_elapsed_time(query),
        ),
        preferences=PreferenceResults(
            rows=preference_rows, instructions=instructions, preferences=preferences
        ),
        facts=FactResults(
            hits=fact_hits,
            shown=shown_facts,
            rank=fact_rank,
            dated=dated_hits,
            timeline=timeline_facts,
            replaced_by=replaced_by,
            conflicts=conflicts,
            conflict_probability=conflict_probability,
            keyword=keyword_facts,
        ),
        decisions=decision_rows,
        outline=OutlineResults(summaries=summaries, detail=detail, share=outline_share),
        entities=EntityResults(
            question=question_entities,
            facts=entity_facts,
            relations=relations,
            neighbours=neighbours,
        ),
    )


async def _rank_exchanges(
    self: ContextAssembler, plan: RetrievalPlan, session: Session, distilled: DistilledMemory
) -> ExchangeRanking:
    """Rank exchanges from messages, distilled memory, entities, and threads."""
    options = plan.options
    count = len(session.messages)
    embedding = distilled.query.embeddings[0]
    question_entities = distilled.entities.question
    fact_hits = distilled.facts.hits
    decision_rows = distilled.decisions

    vector_rows = await self._client.execute_read(
        _VECTOR_MESSAGES,
        {
            "embedding": embedding,
            "session_id": plan.session_id,
            "fetch": CANDIDATES * 4,
            "limit": CANDIDATES,
        },
    )
    vector_positions = [
        session.position[r["id"]] for r in vector_rows if r["id"] in session.position
    ]
    if options.graph_walk == "walk":
        graph_scores = walk_message_scores(
            {eid: e["relevance"] for eid, e in question_entities.items()},
            {eid: e["mentions"] for eid, e in session.entities.items()},
            session.related,
        )
    else:
        graph_scores = graph_message_scores(
            {eid: e["relevance"] for eid, e in question_entities.items()},
            {eid: session.entities[eid]["mentions"] for eid in question_entities},
            count,
        )
    graph_positions = sorted(graph_scores, key=lambda p: (-graph_scores[p], p))[:CANDIDATES]
    statement_positions = [
        f["message_index"]
        for f in fact_hits[:CANDIDATES]
        if f["message_index"] is not None and 0 <= f["message_index"] < count
    ]
    # Statements reached through the question's entities rank their messages too.
    entity_statement_positions = [
        f["message_index"]
        for f in sorted(
            (f for facts in distilled.entities.facts.values() for f in facts),
            key=lambda f: -f["score"],
        )
        if 0 <= f["message_index"] < count
    ]
    # Decisions are few, so only those that resemble the question rank.
    decision_positions = [
        d["message_index"]
        for d in decision_rows[:CANDIDATES]
        if d["score"] >= 0.72 and 0 <= d["message_index"] < count
    ]
    vector_ranking = to_pair_ranking(vector_positions, session.roles)

    keyword_positions: list[int] = []
    if distilled.query.words:
        rows = await self._search(
            _KEYWORD_MESSAGES,
            {
                "query": distilled.query.words,
                "session_id": plan.session_id,
                "fetch": CANDIDATES * 8,
                "limit": CANDIDATES,
            },
            what="keyword search over messages",
        )
        keyword_positions = [session.position[r["id"]] for r in rows if r["id"] in session.position]

    # The stretches whose summary is nearest the question, each stretch's
    # exchanges nearest the question first.
    summary_hits: list[dict[str, Any]] = []
    summary_positions: list[int] = []
    if options.summary_search > 0:
        summary_hits = await self._search(
            _VECTOR_SUMMARIES,
            {
                "embedding": embedding,
                "session_id": plan.session_id,
                "detail": distilled.outline.detail,
                "fetch": options.summary_search * 16,
                "limit": options.summary_search,
            },
            what="vector search over summaries",
        )
        stretches = [
            [p for p in range(hit["start_index"], hit["end_index"] + 1) if 0 <= p < count]
            for hit in summary_hits
        ]
        nearness_of = await self._message_scores(
            session, [p for stretch in stretches for p in stretch], embedding
        )
        summary_positions = interleave(
            [sorted(stretch, key=lambda p: (-nearness_of.get(p, 0.0), p)) for stretch in stretches],
            limit=CANDIDATES,
        )

    preference_positions = (
        [
            p["message_index"]
            for p in sorted(distilled.preferences.rows, key=lambda p: -p["score"])[
                : options.preference_search
            ]
            if p["score"] >= 0.72
            and p["message_index"] is not None
            and 0 <= p["message_index"] < count
        ]
        if options.preference_search > 0
        else []
    )

    # The threads nearest the question, and the messages their bullets refer to.
    threads: list[dict[str, Any]] = []
    thread_positions: list[int] = []
    breadth = distilled.query.breadth
    if options.communities > 0 and (
        options.thread_scope == "all"
        or (options.thread_scope == "broad" and breadth is not None)
        or (options.thread_scope == "summary" and breadth == "summary")
    ):
        threads = await self._threads(
            plan.session_id, embedding, distilled.query.words, options.communities
        )
        thread_positions = interleave(
            [[p for p in positions_in(thread["summary"]) if 0 <= p < count] for thread in threads],
            limit=CANDIDATES,
        )

    # Entity-local communities are found through the graph, not similarity.
    if options.entity_communities > 0 and question_entities:
        local = await self._search(
            _ENTITY_COMMUNITIES,
            {
                "ids": list(question_entities),
                "session_id": plan.session_id,
                "limit": options.entity_communities,
            },
            what="the communities of the question's entities",
        )
        threads = deduplicate_threads(
            [*threads, *local], limit=len(threads) + options.entity_communities
        )
        thread_positions = interleave(
            [[p for p in positions_in(thread["summary"]) if 0 <= p < count] for thread in threads],
            limit=CANDIDATES,
        )

    rankings = {
        "vector": vector_ranking,
        "graph": to_pair_ranking(graph_positions, session.roles),
        "statements": to_pair_ranking(statement_positions, session.roles),
        "decisions": to_pair_ranking(decision_positions, session.roles),
        "entity_statements": to_pair_ranking(entity_statement_positions, session.roles),
        "keyword": to_pair_ranking(keyword_positions, session.roles),
        "summaries": to_pair_ranking(summary_positions, session.roles),
        "preferences": to_pair_ranking(preference_positions, session.roles),
        "communities": to_pair_ranking(thread_positions, session.roles),
    }
    rankings = {name: r for name, r in rankings.items() if r}
    ranked = fuse_rankings(rankings)

    # Entities in the best exchanges lead to other exchanges about them.
    feedback: dict[str, float] = {}
    if options.feedback_entities > 0 and ranked:
        feedback = await self._feedback_entities(
            session,
            [entry["pair"] for entry in ranked[: options.feedback_pairs]],
            embedding,
            limit=options.feedback_entities,
            near_match=options.near_match,
            exclude=set(question_entities),
        )
        if feedback:
            feedback_scores = graph_message_scores(
                feedback, {eid: session.entities[eid]["mentions"] for eid in feedback}, count
            )
            feedback_positions = sorted(feedback_scores, key=lambda p: (-feedback_scores[p], p))[
                :CANDIDATES
            ]
            rankings["feedback"] = to_pair_ranking(feedback_positions, session.roles)
            ranked = fuse_rankings(rankings)

    return ExchangeRanking(
        rankings=rankings,
        ranked=ranked,
        vector=vector_ranking,
        summary_hits=summary_hits,
        threads=threads,
        feedback=feedback,
    )


async def _expand_graph(
    self: ContextAssembler,
    plan: RetrievalPlan,
    session: Session,
    distilled: DistilledMemory,
    exchanges: ExchangeRanking,
) -> GraphResults:
    """Expand the graph around the entities of the best-ranked exchanges."""
    options = plan.options
    rankings = {name: list(ranking) for name, ranking in exchanges.rankings.items()}
    ranked = list(exchanges.ranked)
    graph_entities: list[str] = []
    graph_relations: list[Relation] = []
    if options.chunk_entities > 0 and ranked:
        shown = {
            p
            for entry in ranked[: options.feedback_pairs]
            for p in range(entry["pair"][0], entry["pair"][1] + 1)
        }
        in_chunks = {
            entity_id: len(entity["mentions"] & shown)
            for entity_id, entity in session.entities.items()
            if entity["mentions"] & shown
        }
        seeds = sorted(in_chunks, key=lambda e: (-in_chunks[e], session.entities[e]["name"]))[
            : options.chunk_entities
        ]
        rows = (
            await self._client.execute_read(
                _ENTITY_SCORES, {"ids": seeds, "embedding": distilled.query.embeddings[0]}
            )
            if seeds
            else []
        )
        nearness_of_entity = {r["id"]: float(r["score"]) for r in rows}
        # An entity without an embedding is followed one relationship out.
        hops = {
            e: 2
            if nearness_of_entity.get(e, options.related_match) >= options.near_match
            else 1
            if nearness_of_entity.get(e, options.related_match) >= options.related_match
            else 0
            for e in seeds
        }
        graph_entities, graph_relations = expand_entities(hops, session.relations)
        graph_relations = graph_relations[: options.max_graph_relations]
        relation_positions = interleave(
            [list(r.positions) for r in graph_relations if r.positions], limit=CANDIDATES
        )
        if relation_positions:
            rankings["relations"] = to_pair_ranking(relation_positions, session.roles)
            ranked = fuse_rankings(rankings)
    return GraphResults(
        entities=graph_entities, relations=graph_relations, rankings=rankings, ranked=ranked
    )


async def _judge_context(
    self: ContextAssembler,
    plan: RetrievalPlan,
    session: Session,
    distilled: DistilledMemory,
    graph: GraphResults,
) -> JudgedContext:
    """Judge gate candidates and exchanges, decode answers, and resolve a date span."""
    options = plan.options
    query = plan.query
    facts = distilled.facts
    instructions = distilled.preferences.instructions

    # Contradictions that could be reported: those with a statement among the
    # ones shown, nearest the question first.
    def nearness(denial: str) -> int:
        ids = [denial, *facts.conflicts[denial]]
        return min(facts.rank.get(i, len(facts.hits)) for i in ids)

    candidate_conflicts = sorted(
        (d for d, others in facts.conflicts.items() if d in facts.shown and others), key=nearness
    )[: options.conflict_depth]
    candidate_decisions = distilled.decisions[: max(options.max_decisions, 15)]
    date_candidates: list[dict[str, Any]] = []
    timeline_facts = list(facts.timeline)
    if distilled.query.elapsed:
        # Search the two things asked about among dated statements only, one
        # search per part of the question.
        dated_rankings = [
            await self._client.execute_read(
                _VECTOR_DATED_FACTS,
                {
                    "embedding": part,
                    "session_id": plan.session_id,
                    "fetch": 400,
                    "limit": 8,
                },
            )
            for part in (distilled.query.embeddings[1:] or distilled.query.embeddings[:1])
        ]
        date_candidates = self._date_candidates([*dated_rankings, facts.dated], distilled.decisions)
        timeline_facts = date_candidates[: options.max_timeline]

    judged_gate, judged_pairs, judged_dates = await asyncio.gather(
        self._judge_gate(
            query,
            instructions if options.gate else [],
            [
                (facts.shown[d], [facts.shown[o] for o in facts.conflicts[d]])
                for d in candidate_conflicts
            ]
            if options.gate
            else [],
            candidate_decisions if options.gate else [],
            route=options.route,
            kinds=self._kinds(session)
            if options.enumerate_entities and asks_to_count_or_list(query)
            else {},
        ),
        self._judge_pairs(
            query,
            session,
            [e["pair"] for e in graph.ranked[: options.rerank_candidates]],
            options.rerank_chars,
        )
        if options.rerank
        else _nothing(),
        self._judge_dates(query, date_candidates)
        if options.resolve_dates and len(date_candidates) >= 2
        else _nothing(),
    )

    # All synthetic judge-answer keys are decoded here, at the stage boundary.
    shape = "lookup"
    if judged_gate is not None and "shape" in judged_gate:
        shape = judged_gate["shape"].choice or "lookup"

    enumerated: dict[str, Any] | None = None
    if judged_gate is not None and "kind" in judged_gate:
        answer = judged_gate["kind"]
        if (answer.choice or "none") != "none" and answer.probability >= options.gate_threshold:
            enumerated = await self._enumerate(
                query,
                session,
                str(answer.choice),
                options.max_enumerated,
                options.gate_threshold,
            )

    # With a judge, report contradictions it says the question is about;
    # without, those next to the question in the statement ranking.
    if judged_gate is not None and options.gate:
        reported_denials = [
            d
            for k, d in enumerate(candidate_conflicts)
            if judged_gate[f"c{k}"].probability >= options.gate_threshold
        ]
    else:
        near_question = {f["id"] for f in facts.hits[: options.conflict_depth]}
        reported_denials = [
            d
            for d in candidate_conflicts
            if d in near_question or near_question & set(facts.conflicts[d])
        ]
    reported = {d: [o for o in facts.conflicts[d] if o in facts.shown] for d in reported_denials}
    for fact_id, probability in facts.conflict_probability.items():
        if fact_id in facts.shown:
            facts.shown[fact_id]["conflict_probability"] = probability

    # Instructions repeated at the end: those that apply, or the closest.
    if judged_gate is not None and options.gate:
        applicable = sorted(
            (
                (judged_gate[f"i{k}"].probability, item)
                for k, item in enumerate(instructions)
                if judged_gate[f"i{k}"].probability >= options.gate_threshold
            ),
            key=lambda x: -x[0],
        )
        closest = [item for _, item in applicable]
        closing = (
            "The user's standing instructions that apply to this question. "
            "Follow each of them in the answer:"
        )
    else:
        closest = sorted(instructions, key=lambda p: -p["score"])[: options.relevant_instructions]
        closing = (
            "The user's standing instructions closest to this question. "
            "Apply each one that fits it:"
        )

    if judged_gate is not None and options.gate:
        decisions = [
            d
            for k, d in enumerate(candidate_decisions)
            if judged_gate[f"d{k}"].probability >= options.gate_threshold
        ][: options.max_decisions]
    else:
        decisions = [d for d in candidate_decisions if d["score"] >= 0.72][: options.max_decisions]

    # Exchanges the judge finds useful join the fusion as a ranking.
    pair_probabilities: dict[tuple[int, int], float] = judged_pairs or {}
    rankings = {name: list(ranking) for name, ranking in graph.rankings.items()}
    ranked = list(graph.ranked)
    if pair_probabilities:
        rankings["judge"] = [
            pair
            for pair, probability in sorted(
                pair_probabilities.items(), key=lambda kv: (-kv[1], kv[0])
            )
            if probability >= 0.3
        ]
        if rankings["judge"]:
            ranked = fuse_rankings(rankings, {"judge": options.rerank_weight})

    span = self._span(date_candidates, judged_dates, options.date_threshold)
    if span is not None:
        on_timeline = {f["id"] for f in timeline_facts}
        timeline_facts += [e for e in span.events if e["id"] not in on_timeline]

    return JudgedContext(
        gate=GateDecisions(
            shape=shape,
            enumerated=enumerated,
            reported=reported,
            closest=closest,
            closing=closing,
            decisions=decisions,
            candidate_conflicts=candidate_conflicts,
            applied=judged_gate is not None,
        ),
        pair_probabilities=pair_probabilities,
        rankings=rankings,
        ranked=ranked,
        timeline_facts=timeline_facts,
        span=span,
    )


async def _render_context(
    self: ContextAssembler,
    plan: RetrievalPlan,
    session: Session,
    distilled: DistilledMemory,
    exchanges: ExchangeRanking,
    graph: GraphResults,
    judged: JudgedContext,
) -> AssembledContext:
    """Render fixed sections, then spend the remaining budget on excerpts."""
    options = plan.options
    count = len(session.messages)
    facts = distilled.facts
    preferences = distilled.preferences
    entities = distilled.entities
    gate = judged.gate

    def tokens(text: str) -> float:
        return len(text) / options.chars_per_token

    # Excerpts come first and distilled memory after them, closest to the
    # question: what must not be missed goes last.
    sections = [
        self._render_entities(session, entities.question, entities.relations, entities.neighbours),
        self._render_graph(session, graph.entities, graph.relations),
        self._render_enumeration(gate.enumerated),
        self._render_outline(
            distilled.outline.summaries,
            count,
            max_chars=distilled.outline.share * options.token_budget * options.chars_per_token,
            # In a conversation too long to outline in full, show stretches
            # around what the rankings point at.
            near=[p for entry in judged.ranked[:CANDIDATES] for p in entry["pair"]]
            + [f["message_index"] for f in facts.shown.values()]
            + [d["message_index"] for d in gate.decisions],
        ),
        self._render_statements(facts.shown, facts.replaced_by),
        self._render_entity_statements(session, entities.facts),
        self._render_decisions(gate.decisions),
        self._render_timeline(
            judged.timeline_facts,
            facts.replaced_by,
            judged.span,
            between=distilled.query.elapsed,
        ),
        self._render_preferences(preferences.instructions, preferences.preferences),
        self._render_conflicts(facts.shown, gate.reported),
        # Last of the memory, nearest the question it was chosen for.
        self._render_threads(exchanges.threads),
    ]
    if options.include_guidance:
        # A question about a whole thread is told where its steps are.
        where = (
            THREADS_HOLD
            if exchanges.threads
            else OUTLINE_HOLDS
            if distilled.outline.summaries and distilled.outline.detail == "exchange"
            else None
        )
        broad_note = (
            BROAD_GUIDANCE[distilled.query.breadth].format(where=where)
            if distilled.query.breadth is not None and where is not None
            else ""
        )
        sections.append(GUIDANCE + broad_note)
    if gate.closest:
        sections.append("\n".join([gate.closing] + [f"- {item['text']}" for item in gate.closest]))
    fixed = "\n\n".join(s for s in sections if s)

    # Order and summary questions are better served by many exchanges cut
    # short than by a few in full.
    broad = gate.shape in ("order", "summary")
    message_chars = options.broad_message_chars if broad else None

    def pair_tokens(pair: tuple[int, int]) -> float:
        chars = sum(
            min(session.messages[p]["chars"], message_chars or session.messages[p]["chars"])
            for p in range(pair[0], pair[1] + 1)
        )
        return float((chars + 120) / options.chars_per_token)  # header and role labels

    recent: list[tuple[int, int]] = []
    position = count - 1
    while position >= 0 and len(recent) < options.recent_pairs:
        pair = pair_of(position, session.roles)
        recent.append(pair)
        position = pair[0] - 1

    chosen = select_pairs(
        judged.ranked,
        exchanges.vector[: options.vector_floor],
        recent,
        pair_tokens,
        top_k=max(options.top_k, options.broad_top_k) if broad else options.top_k,
        budget=options.token_budget - tokens(fixed) - 200,
    )
    excerpts = await self._render_excerpts(session, chosen, message_chars)
    text = "\n\n".join(part for part in (excerpts, fixed) if part)

    details: dict[str, Any] = {
        "strategy": "hybrid",
        "top_k": options.top_k,
        "estimated_tokens": round(tokens(text)),
        "instructions": len(preferences.instructions),
        "preferences": len(preferences.preferences),
        "clauses": distilled.query.clauses,
        "statements": len(facts.shown),
        "statement_messages": sorted({f["message_index"] + 1 for f in facts.shown.values()}),
        "replaced": len(facts.replaced_by),
        "conflicts": sum(1 for others in gate.reported.values() if others),
        "decisions": len(gate.decisions),
        "decision_messages": sorted({d["message_index"] + 1 for d in gate.decisions}),
        "summaries": len(distilled.outline.summaries),
        "outline_detail": distilled.outline.detail if distilled.outline.summaries else None,
        "question_entities": [
            {
                "name": session.entities[eid]["name"],
                "type": session.entities[eid]["type"],
                "source": e["source"],
                "relevance": round(e["relevance"], 4),
                "mentions": len(session.entities[eid]["mentions"]),
            }
            for eid, e in sorted(entities.question.items(), key=lambda kv: -kv[1]["relevance"])
        ],
        "relations": len(entities.relations),
        "keyword": distilled.query.words,
        "keyword_statements": len(facts.keyword),
        "summary_stretches": [
            [hit["start_index"] + 1, hit["end_index"] + 1] for hit in exchanges.summary_hits
        ],
        "breadth": distilled.query.breadth,
        "threads": [
            {
                "title": thread["title"],
                "level": thread["level"],
                "score": round(float(thread["score"]), 4),
                "exchanges": len(thread["messages"] or []),
                "messages": sorted({p + 1 for p in positions_in(thread["summary"])}),
            }
            for thread in exchanges.threads
        ],
        "graph_entities": len(graph.entities),
        "graph_relations": len(graph.relations),
        "entity_neighbours": [session.entities[e]["name"] for e in entities.neighbours],
        "feedback_entities": {
            session.entities[eid]["name"]: round(weight, 3)
            for eid, weight in exchanges.feedback.items()
        },
        "graph_walk": options.graph_walk,
        "entity_statements": {
            session.entities[eid]["name"]: len(entity_facts)
            for eid, entity_facts in entities.facts.items()
        },
        "enumerated": (
            {
                "kind": gate.enumerated["kind"],
                "judged": gate.enumerated["judged"],
                "listed": [item["name"] for item in gate.enumerated["items"]],
            }
            if gate.enumerated is not None
            else None
        ),
        "pairs": [
            {
                "messages": [p["pair"][0] + 1, p["pair"][1] + 1],
                "ranks": p["ranks"],
                "recent": p["recent"],
                **(
                    {"judged": round(judged.pair_probabilities[p["pair"]], 3)}
                    if p["pair"] in judged.pair_probabilities
                    else {}
                ),
            }
            for p in chosen
        ],
    }
    if self._judge is not None:
        details["judge"] = {
            "name": self._judge.name,
            "shape": gate.shape,
            "candidate_conflicts": len(gate.candidate_conflicts),
            "applicable_instructions": len(gate.closest) if gate.applied else None,
            "pairs_judged": len(judged.pair_probabilities),
            "span": (
                {
                    "days": judged.span.days,
                    "from": judged.span.events[0]["event_date"],
                    "to": judged.span.events[1]["event_date"],
                    "probabilities": judged.span.probabilities,
                }
                if judged.span is not None
                else None
            ),
        }
    return AssembledContext(text=text, details=details)


async def execute_plan(self: ContextAssembler, plan: RetrievalPlan) -> AssembledContext:
    """Build and render the context described by ``plan``."""
    session = await self._session(plan.session_id, include_relations=plan.needs_session_relations)
    count = len(session.messages)
    if count == 0 or self._embedder is None:
        return AssembledContext(text="", details={"strategy": "hybrid", "messages": count})
    distilled = await _distilled_memory(self, plan, session)
    exchanges = await _rank_exchanges(self, plan, session, distilled)
    graph = await _expand_graph(self, plan, session, distilled, exchanges)
    judged = await _judge_context(self, plan, session, distilled, graph)
    return await _render_context(self, plan, session, distilled, exchanges, graph, judged)
