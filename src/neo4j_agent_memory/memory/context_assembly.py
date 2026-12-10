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
    RRF_K,
    asks_for_elapsed_time,
    asks_to_count_or_list,
    breadth_of,
    clauses_of,
    entities_named_in,
    expand_entities,
    fuse_rankings,
    graph_message_scores,
    interleave,
    keyword_query,
    pair_of,
    select_pairs,
    to_pair_ranking,
    walk_message_scores,
)
from neo4j_agent_memory.memory.context_retrieval import deduplicate_threads
from neo4j_agent_memory.memory.context_types import AssembledContext, Relation, RetrievalPlan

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


async def execute_plan(self: ContextAssembler, plan: RetrievalPlan) -> AssembledContext:
    """Build and render the context described by ``plan``."""
    query = plan.query
    session_id = plan.session_id
    options = plan.options
    token_budget = options.token_budget
    chars_per_token = options.chars_per_token
    top_k = options.top_k
    vector_floor = options.vector_floor
    recent_pairs = options.recent_pairs
    max_entities = options.max_entities
    max_statements = options.max_statements
    max_preferences = options.max_preferences
    max_instructions = options.max_instructions
    max_relations = options.max_relations
    max_decisions = options.max_decisions
    conflict_depth = options.conflict_depth
    max_timeline = options.max_timeline
    relevant_instructions = options.relevant_instructions
    min_update_probability = options.min_update_probability
    min_conflict_probability = options.min_conflict_probability
    include_guidance = options.include_guidance
    include_outline = options.include_outline
    gate = options.gate
    gate_threshold = options.gate_threshold
    rerank = options.rerank
    rerank_candidates = options.rerank_candidates
    rerank_weight = options.rerank_weight
    rerank_chars = options.rerank_chars
    resolve_dates = options.resolve_dates
    date_threshold = options.date_threshold
    route = options.route
    broad_top_k = options.broad_top_k
    broad_message_chars = options.broad_message_chars
    graph_walk = options.graph_walk
    entity_statements = options.entity_statements
    judge_entities = options.judge_entities
    enumerate_entities = options.enumerate_entities
    max_enumerated = options.max_enumerated
    keyword = options.keyword
    summary_search = options.summary_search
    preference_search = options.preference_search
    communities = options.communities
    thread_scope = options.thread_scope
    outline_detail = options.outline_detail
    outline_share = options.outline_share
    feedback_entities = options.feedback_entities
    feedback_pairs = options.feedback_pairs
    near_match = options.near_match
    chunk_entities = options.chunk_entities
    related_match = options.related_match
    max_graph_relations = options.max_graph_relations
    entity_neighbours = options.entity_neighbours
    entity_communities = options.entity_communities

    session = await self._session(session_id, include_relations=plan.needs_session_relations)
    count = len(session.messages)
    if count == 0 or self._embedder is None:
        return AssembledContext(text="", details={"strategy": "hybrid", "messages": count})
    judge = self._judge

    def tokens(text: str) -> float:
        return len(text) / chars_per_token

    clauses = clauses_of(query)
    embeddings = await self._embedder.embed_batch([query, *clauses])
    embedding = embeddings[0]

    # --- what the memory knows that bears on the question -----------------
    preference_rows = await self._client.execute_read(
        _PREFERENCES, {"session_id": session_id, "embedding": embedding}
    )
    instructions = sorted(
        (p for p in preference_rows if p["kind"] == "instruction"),
        key=lambda p: -p["score"],
    )[:max_instructions]
    preferences = sorted(
        (p for p in preference_rows if p["kind"] != "instruction"),
        key=lambda p: -p["score"],
    )[:max_preferences]

    fact_hits = await self._client.execute_read(
        _VECTOR_FACTS,
        {
            "embedding": embedding,
            "session_id": session_id,
            "fetch": (max_statements + 2 * CANDIDATES) * 4,
            "limit": max_statements + 2 * CANDIDATES,
        },
    )
    # Statements are also searched for each part of the question, and by
    # keyword when asked, and the rankings fused, so that each is represented.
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
    words = keyword_query(query) if keyword else ""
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
        by_id: dict[str, dict[str, Any]] = {}
        fused_score: dict[str, float] = {}
        for ranking in rankings_of_facts:
            for rank, fact in enumerate(ranking, start=1):
                by_id.setdefault(fact["id"], fact)
                fused_score[fact["id"]] = fused_score.get(fact["id"], 0.0) + 1.0 / (RRF_K + rank)
        fact_hits = sorted(by_id.values(), key=lambda f: -fused_score[f["id"]])
    shown_facts = {f["id"]: dict(f) for f in fact_hits[:max_statements]}
    fact_rank = {f["id"]: rank for rank, f in enumerate(fact_hits)}

    decision_rows = sorted(
        await self._client.execute_read(
            _DECISIONS,
            {
                "session_id": session_id,
                "embedding": embedding,
                "min_probability": min_update_probability,
            },
        ),
        key=lambda d: -d["score"],
    )

    # The timeline also takes dated statements from further down the
    # ranking: a question about the time between two events rarely
    # resembles both of them equally.
    # It is kept short: the closest few dated statements, whichever part
    # of the ranking they come from. Every extra entry is one more date
    # the reader can pick by mistake.
    dated_hits = [dict(f) for f in fact_hits if f.get("event_date")]
    timeline_facts = dated_hits[:max_timeline]
    links = (
        await self._client.execute_read(_FACT_LINKS, {"ids": list(shown_facts)})
        if shown_facts
        else []
    )
    replaced_by: dict[str, str] = {}
    # A denial ("has never ...") and the statements it conflicts with.
    conflicts: dict[str, list[str]] = {}
    conflict_probability: dict[str, float] = {}
    for link in links:
        threshold = (
            min_update_probability if link["type"] == "SUPERSEDED_BY" else min_conflict_probability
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

    breadth = breadth_of(query)
    detail = "stretch" if outline_detail == "auto" else outline_detail
    summaries: list[dict[str, Any]] = []
    if include_outline:
        if outline_detail == "auto" and breadth == "summary":
            summaries = await self._client.execute_read(
                _SUMMARIES, {"session_id": session_id, "detail": "exchange"}
            )
            if summaries:
                detail = "exchange"
        if not summaries:
            summaries = await self._client.execute_read(
                _SUMMARIES, {"session_id": session_id, "detail": detail}
            )
    if outline_share is None:
        outline_share = 0.5 if detail == "exchange" else 0.25

    # --- the question's entities ------------------------------------------
    question_entities: dict[str, dict[str, Any]] = {}
    # A vector query for no neighbours is an error, so none is made.
    entity_rows = (
        await self._client.execute_read(
            _VECTOR_ENTITIES, {"embedding": embedding, "fetch": max_entities * 3}
        )
        if max_entities > 0
        else []
    )
    for row in entity_rows:
        if row["id"] in session.entities and len(question_entities) < max_entities:
            question_entities[row["id"]] = {
                "relevance": float(row["score"]),
                "source": "vector",
            }
    names = {entity_id: e["name"] for entity_id, e in session.entities.items()}
    for entity_id in entities_named_in(query, names):
        source = "name+vector" if entity_id in question_entities else "name"
        question_entities[entity_id] = {"relevance": 1.0, "source": source}
    if judge_entities and judge is not None and question_entities:
        question_entities = await self._judge_entities(query, session, question_entities)

    # What the user said about those entities, beyond what resembles the
    # question: the statements are reached through the graph.
    entity_facts: dict[str, list[dict[str, Any]]] = {}
    if entity_statements > 0 and any("name" in e["source"] for e in question_entities.values()):
        # Only the entities the question names, the least mentioned first:
        # an entity that is merely near the question in embedding space
        # leads to statements that have nothing to do with it.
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
                "min_probability": min_update_probability,
            },
        )
        taken: set[str] = set(shown_facts)
        for seed in seeds:
            about = sorted(
                (r for r in rows if r["entity"] == seed and r["id"] not in taken),
                key=lambda r: -r["score"],
            )[:entity_statements]
            if about:
                entity_facts[seed] = sorted(about, key=lambda r: (r["message_index"], r["id"]))
                taken.update(r["id"] for r in about)
    relation_rows = (
        await self._client.execute_read(
            _RELATIONS, {"ids": list(question_entities), "limit": max_relations}
        )
        if question_entities and max_relations > 0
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
    if entity_neighbours > 0 and question_entities:
        ties: dict[str, int] = {}
        for relation in session.relations:
            inside = (relation.a in question_entities, relation.b in question_entities)
            if inside[0] != inside[1]:
                other = relation.b if inside[0] else relation.a
                ties[other] = ties.get(other, 0) + 1
        neighbours = sorted(ties, key=lambda e: (-ties[e], session.entities[e]["name"]))[
            :entity_neighbours
        ]
        around = set(question_entities) | set(neighbours)
        listed = {(r.a, r.type, r.b) for r in relations}
        for relation in sorted(session.relations, key=lambda r: (-r.support, r.a, r.b, r.type)):
            if relation.a in around and relation.b in around:
                relation_key = (relation.a, relation.type, relation.b)
                if relation_key not in listed:
                    listed.add(relation_key)
                    relations.append(relation)
        relations = relations[: max_relations + 2 * entity_neighbours]

    # --- rank the exchanges -----------------------------------------------
    vector_rows = await self._client.execute_read(
        _VECTOR_MESSAGES,
        {
            "embedding": embedding,
            "session_id": session_id,
            "fetch": CANDIDATES * 4,
            "limit": CANDIDATES,
        },
    )
    vector_positions = [
        session.position[r["id"]] for r in vector_rows if r["id"] in session.position
    ]
    if graph_walk == "walk":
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
    # Statements reached through the question's entities rank their
    # messages too, nearest to the question first.
    entity_statement_positions = [
        f["message_index"]
        for f in sorted(
            (f for facts in entity_facts.values() for f in facts), key=lambda f: -f["score"]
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

    # Messages that have the question's words.
    keyword_positions: list[int] = []
    if words:
        rows = await self._search(
            _KEYWORD_MESSAGES,
            {
                "query": words,
                "session_id": session_id,
                "fetch": CANDIDATES * 8,
                "limit": CANDIDATES,
            },
            what="keyword search over messages",
        )
        keyword_positions = [session.position[r["id"]] for r in rows if r["id"] in session.position]

    # The stretches of the conversation whose summary is nearest the
    # question, each stretch's exchanges nearest the question first.
    summary_hits: list[dict[str, Any]] = []
    summary_positions: list[int] = []
    if summary_search > 0:
        summary_hits = await self._search(
            _VECTOR_SUMMARIES,
            {
                "embedding": embedding,
                "session_id": session_id,
                "detail": detail,
                "fetch": summary_search * 16,
                "limit": summary_search,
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

    # The messages in which the nearest preferences and instructions were given.
    preference_positions = (
        [
            p["message_index"]
            for p in sorted(preference_rows, key=lambda p: -p["score"])[:preference_search]
            if p["score"] >= 0.72
            and p["message_index"] is not None
            and 0 <= p["message_index"] < count
        ]
        if preference_search > 0
        else []
    )

    # The threads of the conversation nearest the question, and the
    # messages their bullet points refer to.
    threads: list[dict[str, Any]] = []
    thread_positions: list[int] = []
    if communities > 0 and (
        thread_scope == "all"
        or (thread_scope == "broad" and breadth is not None)
        or (thread_scope == "summary" and breadth == "summary")
    ):
        threads = await self._threads(session_id, embedding, words, communities)
        thread_positions = interleave(
            [[p for p in positions_in(thread["summary"]) if 0 <= p < count] for thread in threads],
            limit=CANDIDATES,
        )

    # The communities the question's entities belong to: the local view,
    # found through the graph and not by what resembles the question.
    if entity_communities > 0 and question_entities:
        local = await self._search(
            _ENTITY_COMMUNITIES,
            {
                "ids": list(question_entities),
                "session_id": session_id,
                "limit": entity_communities,
            },
            what="the communities of the question's entities",
        )
        threads = deduplicate_threads([*threads, *local], limit=len(threads) + entity_communities)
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

    # Entities that the best exchanges keep mentioning lead to the other
    # exchanges about the same things: a second pass over the graph, from
    # what the first pass found and not from what resembles the question.
    feedback: dict[str, float] = {}
    if feedback_entities > 0 and ranked:
        feedback = await self._feedback_entities(
            session,
            [entry["pair"] for entry in ranked[:feedback_pairs]],
            embedding,
            limit=feedback_entities,
            near_match=near_match,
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

    # The graph around what was retrieved: the entities of the best
    # exchanges, each followed along its relationships as far as it is
    # near the question.
    graph_entities: list[str] = []
    graph_relations: list[Relation] = []
    if chunk_entities > 0 and ranked:
        shown = {
            p
            for entry in ranked[:feedback_pairs]
            for p in range(entry["pair"][0], entry["pair"][1] + 1)
        }
        in_chunks = {
            entity_id: len(entity["mentions"] & shown)
            for entity_id, entity in session.entities.items()
            if entity["mentions"] & shown
        }
        seeds = sorted(in_chunks, key=lambda e: (-in_chunks[e], session.entities[e]["name"]))[
            :chunk_entities
        ]
        rows = (
            await self._client.execute_read(_ENTITY_SCORES, {"ids": seeds, "embedding": embedding})
            if seeds
            else []
        )
        nearness_of_entity = {r["id"]: float(r["score"]) for r in rows}
        # An entity without an embedding is followed one relationship out.
        hops = {
            e: 2
            if nearness_of_entity.get(e, related_match) >= near_match
            else 1
            if nearness_of_entity.get(e, related_match) >= related_match
            else 0
            for e in seeds
        }
        graph_entities, graph_relations = expand_entities(hops, session.relations)
        graph_relations = graph_relations[:max_graph_relations]
        relation_positions = interleave(
            [list(r.positions) for r in graph_relations if r.positions], limit=CANDIDATES
        )
        if relation_positions:
            rankings["relations"] = to_pair_ranking(relation_positions, session.roles)
            ranked = fuse_rankings(rankings)

    # --- ask the judge ----------------------------------------------------
    # Contradictions that could be reported: those with a statement among
    # the ones shown, nearest the question first.
    def nearness(denial: str) -> int:
        ids = [denial, *conflicts[denial]]
        return min(fact_rank.get(i, len(fact_hits)) for i in ids)

    candidate_conflicts = sorted(
        (d for d, others in conflicts.items() if d in shown_facts and others), key=nearness
    )[:conflict_depth]
    candidate_decisions = decision_rows[: max(max_decisions, 15)]
    elapsed = asks_for_elapsed_time(query)
    date_candidates: list[dict[str, Any]] = []
    if elapsed:
        # The two things asked about are searched for among the dated
        # statements only, one search per part of the question: in the
        # ranking of all statements a dated one is easily crowded out.
        dated_rankings = [
            await self._client.execute_read(
                _VECTOR_DATED_FACTS,
                {
                    "embedding": part,
                    "session_id": session_id,
                    "fetch": 400,
                    "limit": 8,
                },
            )
            for part in (embeddings[1:] or [embedding])
        ]
        date_candidates = self._date_candidates([*dated_rankings, dated_hits], decision_rows)
        # The timeline shows the same statements the judge chooses among.
        timeline_facts = date_candidates[:max_timeline]
    judged_gate, judged_pairs, judged_dates = await asyncio.gather(
        self._judge_gate(
            query,
            instructions if gate else [],
            [(shown_facts[d], [shown_facts[o] for o in conflicts[d]]) for d in candidate_conflicts]
            if gate
            else [],
            candidate_decisions if gate else [],
            route=route,
            kinds=self._kinds(session)
            if enumerate_entities and asks_to_count_or_list(query)
            else {},
        ),
        self._judge_pairs(
            query, session, [e["pair"] for e in ranked[:rerank_candidates]], rerank_chars
        )
        if rerank
        else _nothing(),
        self._judge_dates(query, date_candidates)
        if resolve_dates and len(date_candidates) >= 2
        else _nothing(),
    )

    shape = "lookup"
    if judged_gate is not None and "shape" in judged_gate:
        shape = judged_gate["shape"].choice or "lookup"

    # Things of one kind that the question wants counted or listed.
    enumerated: dict[str, Any] | None = None
    if judged_gate is not None and "kind" in judged_gate:
        answer = judged_gate["kind"]
        if (answer.choice or "none") != "none" and answer.probability >= gate_threshold:
            enumerated = await self._enumerate(
                query, session, str(answer.choice), max_enumerated, gate_threshold
            )
    broad = shape in ("order", "summary")

    # Contradictions: with a judge, those it says the question is about;
    # without, those next to the question in the statement ranking.
    if judged_gate is not None and gate:
        reported_denials = [
            d
            for k, d in enumerate(candidate_conflicts)
            if judged_gate[f"c{k}"].probability >= gate_threshold
        ]
    else:
        near_question = {f["id"] for f in fact_hits[:conflict_depth]}
        reported_denials = [
            d
            for d in candidate_conflicts
            if d in near_question or near_question & set(conflicts[d])
        ]
    reported = {d: [o for o in conflicts[d] if o in shown_facts] for d in reported_denials}
    for fact_id, probability in conflict_probability.items():
        if fact_id in shown_facts:
            shown_facts[fact_id]["conflict_probability"] = probability

    # Instructions repeated at the end: those that apply, or the closest.
    if judged_gate is not None and gate:
        applicable = sorted(
            (
                (judged_gate[f"i{k}"].probability, item)
                for k, item in enumerate(instructions)
                if judged_gate[f"i{k}"].probability >= gate_threshold
            ),
            key=lambda x: -x[0],
        )
        closest = [item for _, item in applicable]
        closing = (
            "The user's standing instructions that apply to this question. "
            "Follow each of them in the answer:"
        )
    else:
        closest = sorted(instructions, key=lambda p: -p["score"])[:relevant_instructions]
        closing = (
            "The user's standing instructions closest to this question. "
            "Apply each one that fits it:"
        )

    # Decisions: those that bear on the question.
    if judged_gate is not None and gate:
        decisions = [
            d
            for k, d in enumerate(candidate_decisions)
            if judged_gate[f"d{k}"].probability >= gate_threshold
        ][:max_decisions]
    else:
        decisions = [d for d in candidate_decisions if d["score"] >= 0.72][:max_decisions]

    # Exchanges the judge finds useful join the fusion as a ranking.
    pair_probability: dict[tuple[int, int], float] = judged_pairs or {}
    if pair_probability:
        rankings["judge"] = [
            pair
            for pair, probability in sorted(
                pair_probability.items(), key=lambda kv: (-kv[1], kv[0])
            )
            if probability >= 0.3
        ]
        if rankings["judge"]:
            ranked = fuse_rankings(rankings, {"judge": rerank_weight})

    # The span between the two events a question asks about.
    span = self._span(date_candidates, judged_dates, date_threshold)
    if span is not None:
        on_timeline = {f["id"] for f in timeline_facts}
        timeline_facts += [e for e in span["events"] if e["id"] not in on_timeline]

    # --- render what is fixed, then spend the rest on excerpts ------------
    # The excerpts come first and the distilled memory after them, closest
    # to the question: what must not be missed goes last.
    sections = [
        self._render_entities(session, question_entities, relations, neighbours),
        self._render_graph(session, graph_entities, graph_relations),
        self._render_enumeration(enumerated),
        self._render_outline(
            summaries,
            count,
            max_chars=outline_share * token_budget * chars_per_token,
            # In a conversation too long to outline in full, the stretches
            # shown are those around what the rankings point at.
            near=[p for entry in ranked[:CANDIDATES] for p in entry["pair"]]
            + [f["message_index"] for f in shown_facts.values()]
            + [d["message_index"] for d in decisions],
        ),
        self._render_statements(shown_facts, replaced_by),
        self._render_entity_statements(session, entity_facts),
        self._render_decisions(decisions),
        self._render_timeline(timeline_facts, replaced_by, span, between=elapsed),
        self._render_preferences(instructions, preferences),
        self._render_conflicts(shown_facts, reported),
        # Last of the memory, nearest the question it was chosen for.
        self._render_threads(threads),
    ]
    if include_guidance:
        # A question about a whole thread is told where its steps are: in the
        # threads when they are shown, else in an outline that has every exchange.
        where = (
            THREADS_HOLD
            if threads
            else OUTLINE_HOLDS
            if summaries and detail == "exchange"
            else None
        )
        broad_note = (
            BROAD_GUIDANCE[breadth].format(where=where)
            if breadth is not None and where is not None
            else ""
        )
        sections.append(GUIDANCE + broad_note)
    if closest:
        sections.append("\n".join([closing] + [f"- {item['text']}" for item in closest]))
    fixed = "\n\n".join(s for s in sections if s)

    # A question about the order of things, or for a summary, is better
    # served by many exchanges cut short than by a few in full.
    message_chars = broad_message_chars if broad else None

    def pair_tokens(pair: tuple[int, int]) -> float:
        chars = sum(
            min(session.messages[p]["chars"], message_chars or session.messages[p]["chars"])
            for p in range(pair[0], pair[1] + 1)
        )
        return float((chars + 120) / chars_per_token)  # header and role labels

    recent: list[tuple[int, int]] = []
    position = count - 1
    while position >= 0 and len(recent) < recent_pairs:
        pair = pair_of(position, session.roles)
        recent.append(pair)
        position = pair[0] - 1

    chosen = select_pairs(
        ranked,
        vector_ranking[:vector_floor],
        recent,
        pair_tokens,
        top_k=max(top_k, broad_top_k) if broad else top_k,
        budget=token_budget - tokens(fixed) - 200,
    )
    excerpts = await self._render_excerpts(session, chosen, message_chars)
    text = "\n\n".join(part for part in (excerpts, fixed) if part)

    details: dict[str, Any] = {
        "strategy": "hybrid",
        "top_k": top_k,
        "estimated_tokens": round(tokens(text)),
        "instructions": len(instructions),
        "preferences": len(preferences),
        "clauses": clauses,
        "statements": len(shown_facts),
        "statement_messages": sorted({f["message_index"] + 1 for f in shown_facts.values()}),
        "replaced": len(replaced_by),
        "conflicts": sum(1 for others in reported.values() if others),
        "decisions": len(decisions),
        "decision_messages": sorted({d["message_index"] + 1 for d in decisions}),
        "summaries": len(summaries),
        "outline_detail": detail if summaries else None,
        "question_entities": [
            {
                "name": session.entities[eid]["name"],
                "type": session.entities[eid]["type"],
                "source": e["source"],
                "relevance": round(e["relevance"], 4),
                "mentions": len(session.entities[eid]["mentions"]),
            }
            for eid, e in sorted(question_entities.items(), key=lambda kv: -kv[1]["relevance"])
        ],
        "relations": len(relations),
        "keyword": words,
        "keyword_statements": len(keyword_facts),
        "summary_stretches": [
            [hit["start_index"] + 1, hit["end_index"] + 1] for hit in summary_hits
        ],
        "breadth": breadth,
        "threads": [
            {
                "title": thread["title"],
                "level": thread["level"],
                "score": round(float(thread["score"]), 4),
                "exchanges": len(thread["messages"] or []),
                "messages": sorted({p + 1 for p in positions_in(thread["summary"])}),
            }
            for thread in threads
        ],
        "graph_entities": len(graph_entities),
        "graph_relations": len(graph_relations),
        "entity_neighbours": [session.entities[e]["name"] for e in neighbours],
        "feedback_entities": {
            session.entities[eid]["name"]: round(weight, 3) for eid, weight in feedback.items()
        },
        "graph_walk": graph_walk,
        "entity_statements": {
            session.entities[eid]["name"]: len(facts) for eid, facts in entity_facts.items()
        },
        "enumerated": (
            {
                "kind": enumerated["kind"],
                "judged": enumerated["judged"],
                "listed": [item["name"] for item in enumerated["items"]],
            }
            if enumerated is not None
            else None
        ),
        "pairs": [
            {
                "messages": [p["pair"][0] + 1, p["pair"][1] + 1],
                "ranks": p["ranks"],
                "recent": p["recent"],
                **(
                    {"judged": round(pair_probability[p["pair"]], 3)}
                    if p["pair"] in pair_probability
                    else {}
                ),
            }
            for p in chosen
        ],
    }
    if judge is not None:
        details["judge"] = {
            "name": judge.name,
            "shape": shape,
            "candidate_conflicts": len(candidate_conflicts),
            "applicable_instructions": len(closest) if judged_gate is not None else None,
            "pairs_judged": len(pair_probability),
            "span": (
                {
                    "days": span["days"],
                    "from": span["events"][0]["event_date"],
                    "to": span["events"][1]["event_date"],
                    "probabilities": span["probabilities"],
                }
                if span is not None
                else None
            ),
        }
    return AssembledContext(text=text, details=details)
