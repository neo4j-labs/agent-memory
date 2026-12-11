"""Metadata describing how an assembled context was put together."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neo4j_agent_memory.memory.communities import positions_in
from neo4j_agent_memory.memory.context_types import (
    DistilledMemory,
    ExchangeRanking,
    GraphResults,
    JudgedContext,
    RetrievalPlan,
    Session,
)

if TYPE_CHECKING:
    from neo4j_agent_memory.memory.context import ContextAssembler


def build_details(
    self: ContextAssembler,
    plan: RetrievalPlan,
    session: Session,
    distilled: DistilledMemory,
    exchanges: ExchangeRanking,
    graph: GraphResults,
    judged: JudgedContext,
    chosen: list[dict[str, Any]],
    estimated_tokens: int,
) -> dict[str, Any]:
    """Build the metadata dictionary returned with an assembled context."""
    options = plan.options
    facts = distilled.facts
    preferences = distilled.preferences
    entities = distilled.entities
    gate = judged.gate

    details: dict[str, Any] = {
        "strategy": "hybrid",
        "top_k": options.top_k,
        "estimated_tokens": estimated_tokens,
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
    return details
