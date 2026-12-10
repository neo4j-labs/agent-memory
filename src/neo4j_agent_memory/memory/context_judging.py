"""Closed-question judging used by context assembly."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from neo4j_agent_memory.judge import OneOf, Question, YesNo, judge_safely
from neo4j_agent_memory.memory.context_queries import _MESSAGE_CONTENT
from neo4j_agent_memory.memory.context_ranking import _days_between, kind_of
from neo4j_agent_memory.memory.context_types import Session

if TYPE_CHECKING:
    from neo4j_agent_memory.judge import Judge
    from neo4j_agent_memory.memory.context import ContextAssembler

QUESTION_SHAPES: dict[str, str] = {
    "lookup": "It asks for a particular fact, detail, value or piece of advice.",
    "elapsed": "It asks how much time lies between two things, or when something is.",
    "order": "It asks in what order things were brought up or happened.",
    "summary": "It asks for a summary or recap of how something went over time.",
}


async def _ask(
    judge: Judge, state: Any, questions: Any, *, what: str, retries: int = 2
) -> dict[str, Any] | None:
    """Ask the judge for a context. Assembly does without a judge that is unavailable."""
    answers = await judge_safely(judge, state, questions, what=what, retries=retries, degrade=True)
    return dict(answers) if answers is not None else None


async def _nothing() -> None:
    """Stands in for a judgement that was not asked for."""
    return None


async def _judge_gate(
    self: ContextAssembler,
    query: str,
    instructions: list[dict[str, Any]],
    contradictions: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    decisions: list[dict[str, Any]],
    *,
    route: bool,
    kinds: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """One request: what bears on the question, and what shape it has.

    Question names: ``i<k>`` per instruction, ``c<k>`` per contradiction,
    ``d<k>`` per decision, ``shape``, and ``kind`` (which of ``kinds``, a
    mapping of kind to description, the question wants counted or listed).
    """
    if self._judge is None:
        return None
    questions: dict[str, Question] = {}
    state: dict[str, Any] = {"question": query}
    if instructions:
        state["instructions"] = [item["text"] for item in instructions]
        for k in range(len(instructions)):
            questions[f"i{k}"] = YesNo(
                f"Should the assistant apply `instructions[{k}]` when it answers `question`?",
                yes="The instruction covers this kind of question or the kind of "
                "content its answer will have.",
                no="The instruction is about another kind of question or content.",
            )
    if contradictions:
        state["contradictions"] = [
            {"user_said": denial["text"], "but_also_said": [o["text"] for o in others[:2]]}
            for denial, others in contradictions
        ]
        for k in range(len(contradictions)):
            questions[f"c{k}"] = YesNo(
                "Does `question` ask whether the user has done, used or had the thing "
                f"that `contradictions[{k}].user_said` says they never did?",
                yes="The question asks about the user's own experience with that very thing.",
                no="The question asks for something else, even if on a related subject.",
            )
    if decisions:
        state["decisions"] = [d["text"] for d in decisions]
        for k in range(len(decisions)):
            questions[f"d{k}"] = YesNo(
                f"Does the choice in `decisions[{k}]` matter for answering `question`?",
                yes="The answer depends on it, or should take it into account.",
                no="It is about something the question does not touch.",
            )
    if route:
        questions["shape"] = OneOf("What does `question` ask for?", QUESTION_SHAPES)
    if kinds:
        questions["kind"] = OneOf(
            "Does `question` ask to count or list things of one kind that came up in "
            "the conversation, and if so, things of which kind?",
            {
                "none": "It does not ask to count or list things, or the things are "
                "of none of these kinds.",
                **kinds,
            },
        )
    if not questions:
        return None
    return await _ask(self._judge, state, questions, what="context gate")


def _user_mentions(session: Session, entity: dict[str, Any]) -> list[int]:
    """Where the user, not the assistant, mentioned an entity."""
    return sorted(p for p in entity["mentions"] if session.roles[p] == "user")


def _kinds(self: ContextAssembler, session: Session, *, limit: int = 24) -> dict[str, str]:
    """The kinds of thing the user mentioned in a session, each with examples."""
    members: dict[str, list[tuple[int, str]]] = {}
    for entity in session.entities.values():
        mentions = len(self._user_mentions(session, entity))
        if mentions:
            members.setdefault(kind_of(entity["type"]), []).append((mentions, entity["name"]))
    kinds = sorted(members.items(), key=lambda kv: -len(kv[1]))[:limit]
    return {
        kind: f"{len(found)} in the conversation, such as "
        + ", ".join(name for _, name in sorted(found, key=lambda x: -x[0])[:4])
        for kind, found in kinds
        if len(found) >= 2 and kind != "none"
    }


async def _enumerate(
    self: ContextAssembler,
    query: str,
    session: Session,
    kind: str,
    limit: int,
    threshold: float,
) -> dict[str, Any] | None:
    """The entities of one kind that the question asks to count or list.

    The candidates are the entities of that kind the user mentioned, most
    mentioned first; the judge says of each whether it is one of the things
    asked for.
    """
    if self._judge is None:
        return None
    candidates = sorted(
        (
            {"name": e["name"], "mentions": self._user_mentions(session, e)}
            for e in session.entities.values()
            if kind_of(e["type"]) == kind
        ),
        key=lambda c: (-len(c["mentions"]), c["name"]),
    )
    candidates = [c for c in candidates if c["mentions"]][:limit]
    if not candidates:
        return None
    answers = await _ask(
        self._judge,
        {"question": query, "things": [c["name"] for c in candidates]},
        {
            f"t{i}": YesNo(
                f"Is `things[{i}]` one of the things that `question` asks to count or list?",
                yes="It is a thing of the sort asked for, within what the question is about.",
                no="It is of another sort, or outside what the question is about.",
            )
            for i in range(len(candidates))
        },
        what="enumeration",
    )
    if answers is None:
        return None
    items = [
        {**c, "probability": answers[f"t{i}"].probability}
        for i, c in enumerate(candidates)
        if answers[f"t{i}"].probability >= threshold
    ]
    return {"kind": kind, "judged": len(candidates), "items": items}


async def _judge_entities(
    self: ContextAssembler,
    query: str,
    session: Session,
    candidates: dict[str, dict[str, Any]],
    *,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Of the candidate entities, those the judge says the question is about.

    When the judge keeps none, or cannot be asked, the candidates stand.
    """
    if self._judge is None:
        return candidates
    ids = list(candidates)
    answers = await _ask(
        self._judge,
        {
            "question": query,
            "entities": [
                {
                    "name": session.entities[i]["name"],
                    "kind": kind_of(session.entities[i]["type"]),
                }
                for i in ids
            ],
        },
        {
            f"e{k}": YesNo(
                f"Is `entities[{k}]` something that `question` is about?",
                yes="The question names it, or asks about it.",
                no="The question is about other things, even if on a related subject.",
            )
            for k in range(len(ids))
        },
        what="question entities",
    )
    if answers is None:
        return candidates
    kept = {
        entity_id: {**candidates[entity_id], "judged": answers[f"e{k}"].probability}
        for k, entity_id in enumerate(ids)
        if answers[f"e{k}"].probability >= threshold
    }
    return kept or candidates


async def _judge_pairs(
    self: ContextAssembler,
    query: str,
    session: Session,
    pairs: list[tuple[int, int]],
    max_chars: int,
) -> dict[tuple[int, int], float] | None:
    """For each exchange, the probability that the answer needs it.

    One request per exchange, so that each is judged against a small state.
    """
    if self._judge is None or not pairs:
        return None
    judge = self._judge
    positions = sorted({p for first, last in pairs for p in range(first, last + 1)})
    rows = await self._client.execute_read(
        _MESSAGE_CONTENT, {"ids": [session.messages[p]["id"] for p in positions]}
    )
    content = {session.position[r["id"]]: r["content"] for r in rows}
    question = YesNo(
        "Does `exchange` contain information that an answer to `question` needs?",
        yes="It states a fact, figure, date, choice, instruction or event that the "
        "answer depends on or should mention.",
        no="It is about something else, or only shares a subject with the question.",
    )

    async def one(pair: tuple[int, int]) -> float | None:
        exchange = {
            session.messages[p]["role"]: (content.get(p) or "")[:max_chars]
            for p in range(pair[0], pair[1] + 1)
        }
        answers = await _ask(
            judge,
            {"question": query, "exchange": exchange},
            {"needed": question},
            what="exchange relevance",
            retries=1,
        )
        return answers["needed"].probability if answers is not None else None

    probabilities = await asyncio.gather(*(one(pair) for pair in pairs))
    return {pair: p for pair, p in zip(pairs, probabilities, strict=True) if p is not None}


def _date_candidates(
    rankings: list[list[dict[str, Any]]],
    decisions: list[dict[str, Any]],
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Dated statements a question about elapsed time may be about.

    The rankings are read in turn, one statement from each, so that every
    part of the question contributes its best matches. A statement that
    was later replaced stays a candidate: what it reports did happen, or
    was the plan, at its time.
    """
    candidates: dict[str, dict[str, Any]] = {}
    depth = max((len(r) for r in rankings), default=0)
    for rank in range(depth):
        for ranking in rankings:
            if rank < len(ranking) and len(candidates) < limit - 2:
                fact = ranking[rank]
                candidates.setdefault(fact["id"], dict(fact))
    for decision in decisions:
        dated = decision.get("event_date") and decision.get("changed_at") is None
        if dated and decision["score"] >= 0.72 and len(candidates) < limit:
            candidates.setdefault(decision["id"], dict(decision))
    return list(candidates.values())


async def _judge_dates(
    self: ContextAssembler, query: str, candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Which dated statements a question about elapsed time refers to.

    Each entry is asked about on its own, twice (``a<i>``: is it the first
    thing, ``b<i>``: is it the second), so that the judge can say no to
    all of them when the thing asked about is not among the entries.
    """
    if self._judge is None:
        return None
    questions: dict[str, Question] = {}
    for i in range(len(candidates)):
        questions[f"a{i}"] = YesNo(
            "`question` asks about the time between two things. Is "
            f"`entries[{i}]` the first of the two things it names?",
            yes="The entry is that event or deadline itself.",
            no="The entry is something else, or the second of the two.",
        )
        questions[f"b{i}"] = YesNo(
            "`question` asks about the time between two things. Is "
            f"`entries[{i}]` the second of the two things it names?",
            yes="The entry is that event or deadline itself.",
            no="The entry is something else, or the first of the two.",
        )
    return await _ask(
        self._judge,
        {
            "question": query,
            "entries": [{"what": c["text"], "date": c["event_date"]} for c in candidates],
        },
        questions,
        what="date resolution",
    )


def _span(
    candidates: list[dict[str, Any]],
    judged: dict[str, Any] | None,
    threshold: float,
) -> dict[str, Any] | None:
    """The days between the two entries the judge is sure of.

    The pair with the highest joint probability is taken, among entries
    that are each at ``threshold`` or more and carry different dates.
    """
    if judged is None:
        return None
    firsts = [
        (judged[f"a{i}"].probability, i)
        for i in range(len(candidates))
        if judged[f"a{i}"].probability >= threshold
    ]
    seconds = [
        (judged[f"b{i}"].probability, i)
        for i in range(len(candidates))
        if judged[f"b{i}"].probability >= threshold
    ]
    best: tuple[float, int, int] | None = None
    for p_first, i in firsts:
        for p_second, j in seconds:
            if i == j or candidates[i]["event_date"] == candidates[j]["event_date"]:
                continue
            if best is None or p_first * p_second > best[0]:
                best = (p_first * p_second, i, j)
    if best is None:
        return None
    _, i, j = best
    days = _days_between(candidates[i]["event_date"], candidates[j]["event_date"])
    if days is None:
        return None
    return {
        "events": [candidates[i], candidates[j]],
        "days": days,
        "probabilities": [
            round(judged[f"a{i}"].probability, 3),
            round(judged[f"b{j}"].probability, 3),
        ],
    }
