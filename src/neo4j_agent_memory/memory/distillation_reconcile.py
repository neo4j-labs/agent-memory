"""Fact, denial, and decision reconciliation for session distillation."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from neo4j_agent_memory.judge import Judge, LLMJudge, OneOf, YesNo, judge_safely
from neo4j_agent_memory.llm.types import ChatMessage
from neo4j_agent_memory.memory.async_utils import gather_bounded, retry_async
from neo4j_agent_memory.memory.distillation_helpers import _date_of, _fact_relation_question
from neo4j_agent_memory.memory.distillation_models import DenialConflicts, FactRelations
from neo4j_agent_memory.memory.distillation_prompts import (
    CONFLICT_SENTENCE_PROMPT,
    DENIAL_PROMPT,
    RECONCILE_PROMPT,
)
from neo4j_agent_memory.memory.distillation_queries import (
    _APPLY_CONFLICTS,
    _APPLY_DECISION_RELATIONS,
    _APPLY_FACT_RELATIONS,
    _APPLY_JUDGED_CONFLICTS,
    _APPLY_JUDGED_FACT_RELATIONS,
    _EARLIER_SIMILAR_DECISIONS,
    _EARLIER_SIMILAR_FACTS,
    _MARK_DECISIONS_RECONCILED,
    _MARK_FACTS_RECONCILED,
    _MESSAGES_LIKE_FACT,
    _SESSION_DECISIONS,
    _STATEMENTS_BEFORE_DENIAL,
    _STORE_CONFLICTING_STATEMENT,
    _SUPERSEDE_RESTATED_PREFERENCES,
    _UNRECONCILED_FACTS,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from neo4j_agent_memory.memory.distillation import DistillationMemory


async def _denial_candidates(
    self: DistillationMemory,
    session_id: str,
    denial: dict[str, Any],
    positions: dict[str, dict[str, Any]],
    *,
    candidates: int,
    similarity: float,
    message_limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the statements and prior user messages offered as denial evidence."""
    statements = await self._client.execute_read(
        _STATEMENTS_BEFORE_DENIAL,
        {
            "id": denial["id"],
            "session_id": session_id,
            "fetch": candidates * 8,
            "limit": candidates,
            "min_score": similarity,
        },
    )
    similar = await self._client.execute_read(
        _MESSAGES_LIKE_FACT,
        {"id": denial["id"], "session_id": session_id, "fetch": message_limit * 12},
    )
    messages = [
        row
        for row in similar
        if row["id"] in positions and positions[row["id"]]["position"] <= denial["message_index"]
    ][:message_limit]
    return statements, messages


async def _store_conflicting_statement(
    self: DistillationMemory,
    session_id: str,
    denial: dict[str, Any],
    message_id: str,
    said: str,
    positions: dict[str, dict[str, Any]],
    covered: set[int],
    *,
    probability: float | None,
    judge: str | None,
) -> bool:
    """Store one message-derived conflict unless its message is already covered."""
    message = positions[message_id]
    position = message["position"]
    text = said.strip()
    # A conflicting statement is something the user did, not another denial:
    # the model sometimes echoes the denial back.
    if position in covered or not text or "never" in text.lower():
        return False
    embedding = await self._embedder.embed(text) if self._embedder is not None else None
    await self._client.execute_write(
        _STORE_CONFLICTING_STATEMENT,
        {
            "denial": denial["id"],
            "message_id": message_id,
            "id": str(uuid4()),
            "text": text,
            "said_at": _date_of(message["timestamp"]),
            "session_id": session_id,
            "message_index": position,
            "embedding": embedding,
            "timestamp": message["timestamp"],
            "metadata": json.dumps({"source": "distillation:denial-check"}),
            "probability": probability,
            "judge": judge,
        },
    )
    covered.add(position)
    return True


async def reconcile(
    self: DistillationMemory,
    session_id: str,
    *,
    candidates: int | None = None,
    min_similarity: float | None = None,
    denial_candidates: int | None = None,
    denial_similarity: float | None = None,
    denial_messages: int | None = None,
    denial_message_chars: int = 1200,
    preference_similarity: float = 0.96,
    store_floor: float = 0.3,
    close_above: float = 0.8,
    max_concurrency: int = 8,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, int]:
    """Find the statements that replace or contradict earlier ones.

    Each fact not yet reconciled is compared with up to ``candidates``
    earlier facts of the session whose embedding similarity is at least
    ``min_similarity`` (Neo4j's cosine score, between 0 and 1), and each
    pair is judged an update, a restatement or unrelated.

    Each denial among them ("has never ...") is compared with up to
    ``denial_candidates`` statements and ``denial_messages`` user messages
    (their first ``denial_message_chars`` characters) from up to and
    including the denial's own message, and linked to what it conflicts
    with. A conflict found in a message becomes a statement of its own. A
    statement made after a denial is not held against it: by then the user
    may have done the thing.

    Each decision is compared with the earlier decisions it resembles, and
    with those that named its choice as an alternative; a decision that
    settles the same question differently replaces the earlier one.

    **Without a judge** the LLM decides, for the facts of one message at a
    time, and its answers are final. **With a judge**
    (:class:`~neo4j_agent_memory.judge.Judge`) every pair is judged on its
    own and more candidates are considered (the defaults widen from 5 to 15
    facts and from 8 to 24 statements per denial). A relationship is stored
    with the judge's ``probability`` whenever that is at least
    ``store_floor``, so that a reader can apply its own threshold; the
    earlier statement is closed (``valid_until``, a decision's status
    ``reversed``) only at ``close_above``.

    Returns:
        ``facts_checked``, ``updates``, ``restatements``, ``denials`` and the
        ``contradictions`` found for them, ``decisions_checked``,
        ``decisions_reversed``, ``preferences_superseded`` and ``failures``.
        With a judge, ``updates`` and ``contradictions`` count the
        relationships at probability 0.5 or more.
    """
    judged = self._judge is not None

    def default(value: Any, with_judge: Any, without: Any) -> Any:
        return value if value is not None else (with_judge if judged else without)

    candidates = default(candidates, 15, 5)
    min_similarity = default(min_similarity, 0.72, 0.78)
    denial_candidates = default(denial_candidates, 24, 8)
    denial_similarity = default(denial_similarity, 0.62, 0.70)
    denial_messages = default(denial_messages, 6, 4)
    if judged:
        stats = await self._reconcile_facts_with_judge(
            session_id,
            candidates=candidates,
            min_similarity=min_similarity,
            denial_candidates=denial_candidates,
            denial_similarity=denial_similarity,
            denial_messages=denial_messages,
            denial_message_chars=denial_message_chars,
            store_floor=store_floor,
            close_above=close_above,
            max_concurrency=max_concurrency,
            on_progress=on_progress,
        )
    else:
        stats = await self._reconcile_facts_with_llm(
            session_id,
            candidates=candidates,
            min_similarity=min_similarity,
            denial_candidates=denial_candidates,
            denial_similarity=denial_similarity,
            denial_messages=denial_messages,
            denial_message_chars=denial_message_chars,
            max_concurrency=max_concurrency,
            on_progress=on_progress,
        )
    stats.update(
        await self._reconcile_decisions(
            session_id,
            store_floor=store_floor,
            close_above=close_above,
            max_concurrency=max_concurrency,
        )
    )
    superseded = await self._client.execute_write(
        _SUPERSEDE_RESTATED_PREFERENCES,
        {"session_id": session_id, "fetch": 24, "min_score": preference_similarity},
    )
    stats["preferences_superseded"] = superseded[0]["superseded"] if superseded else 0
    return stats


async def _reconcile_facts_with_llm(
    self: DistillationMemory,
    session_id: str,
    *,
    candidates: int,
    min_similarity: float,
    denial_candidates: int,
    denial_similarity: float,
    denial_messages: int,
    denial_message_chars: int,
    max_concurrency: int,
    on_progress: Callable[[int, int], None] | None,
) -> dict[str, int]:
    """The facts of one message at a time, decided by the LLM."""
    llm = self._require_llm()
    pending = await self._client.execute_read(_UNRECONCILED_FACTS, {"session_id": session_id})
    by_message: dict[int, list[dict[str, Any]]] = {}
    for row in pending:
        by_message.setdefault(row["message_index"], []).append(row)
    stats = {
        "facts_checked": 0,
        "updates": 0,
        "denials": 0,
        "contradictions": 0,
        "restatements": 0,
        "failures": 0,
    }

    async def one(new_facts: list[dict[str, Any]]) -> None:
        ids = [f["id"] for f in new_facts]
        rows = await self._client.execute_read(
            _EARLIER_SIMILAR_FACTS,
            {
                "ids": ids,
                "session_id": session_id,
                "fetch": candidates * 8,
                "limit": candidates,
                "min_score": min_similarity,
            },
        )
        earlier: dict[str, dict[str, Any]] = {}
        for row in rows:
            for candidate in row["earlier"]:
                earlier.setdefault(candidate["id"], candidate)
        if not earlier:
            await self._client.execute_write(_MARK_FACTS_RECONCILED, {"ids": ids})
            stats["facts_checked"] += len(ids)
            return

        earlier_list = sorted(earlier.values(), key=lambda c: (c["message_index"], c["id"]))

        def shown(fact: dict[str, Any]) -> str:
            return (
                f"{fact['text']} [subject: {fact.get('subject')}; "
                f"attribute: {fact.get('attribute')}; value: {fact.get('value')}]"
            )

        lines = ["EARLIER statements:"]
        lines += [
            f"E{i}. (message {c['message_index'] + 1}"
            + (f", {c['said_at']}" if c.get("said_at") else "")
            + f") {shown(c)}"
            for i, c in enumerate(earlier_list, start=1)
        ]
        first = new_facts[0]
        lines += [
            "",
            f"NEW statements (message {first['message_index'] + 1}"
            + (f", {first['said_at']}" if first.get("said_at") else "")
            + "):",
        ]
        lines += [f"N{i}. {shown(f)}" for i, f in enumerate(new_facts, start=1)]
        prompt = [
            ChatMessage(role="system", content=RECONCILE_PROMPT),
            ChatMessage(role="user", content="\n".join(lines)),
        ]
        decided = await retry_async(
            lambda: llm.complete_structured(prompt, FactRelations, temperature=0.0),
            f"Distillation fact reconciliation (message {first['message_index'] + 1})",
            retries=self._retries,
        )
        if decided is None:
            stats["failures"] += 1
            return
        applied: list[dict[str, str]] = []
        for relation in decided.relations:
            if not (1 <= relation.new <= len(new_facts)):
                continue
            if not (1 <= relation.earlier <= len(earlier_list)):
                continue
            applied.append(
                {
                    "new": new_facts[relation.new - 1]["id"],
                    "earlier": earlier_list[relation.earlier - 1]["id"],
                    "relation": relation.relation,
                }
            )
        if applied:
            await self._client.execute_write(_APPLY_FACT_RELATIONS, {"rows": applied})
        await self._client.execute_write(_MARK_FACTS_RECONCILED, {"ids": ids})
        stats["facts_checked"] += len(ids)
        stats["updates"] += sum(r["relation"] == "update" for r in applied)
        stats["restatements"] += sum(r["relation"] == "same" for r in applied)

    positions = {m["id"]: m for m in await self._session_messages(session_id)}

    async def check_denial(denial: dict[str, Any]) -> None:
        statements, messages = await self._denial_candidates(
            session_id,
            denial,
            positions,
            candidates=denial_candidates,
            similarity=denial_similarity,
            message_limit=denial_messages,
        )
        if not statements and not messages:
            return
        lines = [f"DENIAL: {denial['text']}", ""]
        lines.append("STATEMENTS:")
        lines += [f"S{i}. {s['text']}" for i, s in enumerate(statements, start=1)] or ["(none)"]
        lines += ["", "MESSAGES:"]
        lines += [
            f"M{i}. {m['content'][:denial_message_chars]}" for i, m in enumerate(messages, start=1)
        ] or ["(none)"]
        prompt = [
            ChatMessage(role="system", content=DENIAL_PROMPT),
            ChatMessage(role="user", content="\n".join(lines)),
        ]
        decided = await retry_async(
            lambda: llm.complete_structured(prompt, DenialConflicts, temperature=0.0),
            f"Distillation denial check (message {denial['message_index'] + 1})",
            retries=self._retries,
        )
        if decided is None:
            stats["failures"] += 1
            return
        fact_ids: set[str] = set()
        from_messages: dict[str, str] = {}
        for conflict in decided.conflicts:
            if conflict.source == "statement" and 1 <= conflict.number <= len(statements):
                fact_ids.add(statements[conflict.number - 1]["id"])
            elif conflict.source == "message" and 1 <= conflict.number <= len(messages):
                from_messages.setdefault(messages[conflict.number - 1]["id"], conflict.said)
        # A message already represented by a conflicting statement needs no new one.
        covered = {s["message_index"] for s in statements if s["id"] in fact_ids}
        if fact_ids:
            await self._client.execute_write(
                _APPLY_CONFLICTS, {"denial": denial["id"], "ids": sorted(fact_ids)}
            )
        for message_id, said in from_messages.items():
            if await self._store_conflicting_statement(
                session_id,
                denial,
                message_id,
                said,
                positions,
                covered,
                probability=None,
                judge=None,
            ):
                stats["contradictions"] += 1
        stats["contradictions"] += len(fact_ids)

    # Denials first: the general pass marks the facts as reconciled.
    denials = [row for row in pending if row["denial"]]
    stats["denials"] = len(denials)
    await gather_bounded([partial(check_denial, d) for d in denials], max_concurrency, None)

    groups = [by_message[index] for index in sorted(by_message)]
    await gather_bounded([partial(one, g) for g in groups], max_concurrency, on_progress)
    return stats


async def _reconcile_facts_with_judge(
    self: DistillationMemory,
    session_id: str,
    *,
    candidates: int,
    min_similarity: float,
    denial_candidates: int,
    denial_similarity: float,
    denial_messages: int,
    denial_message_chars: int,
    store_floor: float,
    close_above: float,
    max_concurrency: int,
    on_progress: Callable[[int, int], None] | None,
) -> dict[str, int]:
    """Every pair on its own, judged with a probability."""
    judge = self._judge
    assert judge is not None
    pending = await self._client.execute_read(_UNRECONCILED_FACTS, {"session_id": session_id})
    positions = {m["id"]: m for m in await self._session_messages(session_id)}
    stats = {
        "facts_checked": 0,
        "updates": 0,
        "denials": 0,
        "contradictions": 0,
        "restatements": 0,
        "failures": 0,
    }

    def shown(fact: dict[str, Any]) -> dict[str, Any]:
        return {
            "statement": fact["text"],
            "subject": fact.get("subject"),
            "attribute": fact.get("attribute"),
            "value": fact.get("value"),
            "said_on": fact.get("said_at"),
        }

    async def one(fact: dict[str, Any]) -> None:
        rows = (
            []
            # A denial is checked against what conflicts with it, above; it
            # is not a new value for anything.
            if fact["denial"]
            else await self._client.execute_read(
                _EARLIER_SIMILAR_FACTS,
                {
                    "ids": [fact["id"]],
                    "session_id": session_id,
                    "fetch": candidates * 8,
                    "limit": candidates,
                    "min_score": min_similarity,
                },
            )
        )
        earlier = [c for c in (rows[0]["earlier"] if rows else []) if not c.get("denial")]
        if earlier:
            answers = await judge_safely(
                judge,
                {"new": shown(fact), "earlier": [shown(c) for c in earlier]},
                {f"e{i}": _fact_relation_question(i) for i in range(len(earlier))},
                what=f"fact reconciliation (message {fact['message_index'] + 1})",
            )
            if answers is None:
                stats["failures"] += 1
                return
            applied: list[dict[str, Any]] = []
            for i, candidate in enumerate(earlier):
                answer = answers[f"e{i}"]
                update, same = answer.of("update"), answer.of("same")
                if update >= store_floor and update >= same:
                    relation, probability = "update", update
                elif same >= 0.5:
                    relation, probability = "same", same
                else:
                    continue
                applied.append(
                    {
                        "new": fact["id"],
                        "earlier": candidate["id"],
                        "relation": relation,
                        "probability": probability,
                    }
                )
            if applied:
                await self._client.execute_write(
                    _APPLY_JUDGED_FACT_RELATIONS,
                    {"rows": applied, "judge": judge.name, "close_above": close_above},
                )
            stats["updates"] += sum(
                r["relation"] == "update" and r["probability"] >= 0.5 for r in applied
            )
            stats["restatements"] += sum(r["relation"] == "same" for r in applied)
        await self._client.execute_write(_MARK_FACTS_RECONCILED, {"ids": [fact["id"]]})
        stats["facts_checked"] += 1

    async def check_denial(denial: dict[str, Any]) -> None:
        statements, messages = await self._denial_candidates(
            session_id,
            denial,
            positions,
            candidates=denial_candidates,
            similarity=denial_similarity,
            message_limit=denial_messages,
        )
        covered: set[int] = set()
        if statements:
            answers = await judge_safely(
                judge,
                {"denial": denial["text"], "statements": [s["text"] for s in statements]},
                {
                    f"s{i}": YesNo(
                        f"Does `statements[{i}]` show the user doing, having done, using "
                        "or already working on the very thing that `denial` says they "
                        "have never done, had or used?",
                        yes="The user was implementing, integrating, configuring, using "
                        "or testing that very thing, also when asking for help with it.",
                        no="It is about something else, or the user only wonders "
                        "whether to do the thing, or plans to start on it.",
                    )
                    for i in range(len(statements))
                },
                what=f"denial check (message {denial['message_index'] + 1})",
            )
            if answers is None:
                stats["failures"] += 1
                return
            rows = [
                {"id": s["id"], "probability": answers[f"s{i}"].probability}
                for i, s in enumerate(statements)
                if answers[f"s{i}"].probability >= store_floor
            ]
            if rows:
                await self._client.execute_write(
                    _APPLY_JUDGED_CONFLICTS,
                    {"denial": denial["id"], "rows": rows, "judge": judge.name},
                )
            by_id = {s["id"]: s for s in statements}
            covered = {by_id[r["id"]]["message_index"] for r in rows if r["probability"] >= 0.5}
            stats["contradictions"] += sum(r["probability"] >= 0.5 for r in rows)

        async def check_message(row: dict[str, Any]) -> None:
            message = positions[row["id"]]
            if message["position"] in covered:
                return
            excerpt = row["content"][:denial_message_chars]
            answers = await judge_safely(
                judge,
                {"denial": denial["text"], "message": excerpt},
                {
                    "conflict": YesNo(
                        "In `message`, is the user doing, or has the user done, used or "
                        "already started working on, the very thing that `denial` says "
                        "they have never done, had or used?",
                        yes="The user is implementing, integrating, configuring, using "
                        "or testing that very thing in the message, also when asking "
                        "for help with it.",
                        no="The message is about something else, only repeats the "
                        "denial, or the user only wonders whether to do the thing.",
                    )
                },
                what=f"denial check against a message (message {message['position'] + 1})",
            )
            if answers is None or answers["conflict"].probability < 0.5:
                return
            written = await retry_async(
                lambda: self._require_llm().complete(
                    [
                        ChatMessage(role="system", content=CONFLICT_SENTENCE_PROMPT),
                        ChatMessage(
                            role="user",
                            content=f"DENIAL: {denial['text']}\n\nMESSAGE:\n{excerpt}",
                        ),
                    ],
                    temperature=0.0,
                    max_tokens=80,
                ),
                f"Distillation conflict sentence (message {message['position'] + 1})",
                retries=self._retries,
            )
            said = written.content.strip() if written is not None else ""
            if await self._store_conflicting_statement(
                session_id,
                denial,
                row["id"],
                said,
                positions,
                covered,
                probability=answers["conflict"].probability,
                judge=judge.name,
            ):
                stats["contradictions"] += 1

        await asyncio.gather(*(check_message(row) for row in messages))

    # Denials first: a conflict found in a message adds a statement, and
    # the general pass marks the facts as reconciled.
    denials = [row for row in pending if row["denial"]]
    stats["denials"] = len(denials)
    await gather_bounded([partial(check_denial, d) for d in denials], max_concurrency, None)
    await gather_bounded([partial(one, f) for f in pending], max_concurrency, on_progress)
    return stats


async def _reconcile_decisions(
    self: DistillationMemory,
    session_id: str,
    *,
    candidates: int = 8,
    min_similarity: float = 0.75,
    store_floor: float,
    close_above: float,
    max_concurrency: int,
) -> dict[str, int]:
    """Find the decisions that replace earlier ones.

    A decision is compared with the earlier decisions whose embedding
    similarity is at least ``min_similarity`` (Neo4j's cosine score) and
    with every earlier decision that named its choice among the
    alternatives, or whose choice it names among its own. Without a judge
    the LLM answers the same questions.
    """
    stats = {"decisions_checked": 0, "decisions_reversed": 0}
    decisions = await self._client.execute_read(_SESSION_DECISIONS, {"session_id": session_id})
    pending = [d for d in decisions if not d["reconciled"]]
    if not pending:
        return stats
    judge: Judge = self._judge if self._judge is not None else LLMJudge(self._require_llm())

    def named(decision: dict[str, Any]) -> tuple[str, set[str]]:
        return (
            (decision.get("chosen") or "").strip().lower(),
            {a.strip().lower() for a in decision.get("alternatives") or [] if a.strip()},
        )

    # Who chose what and who passed over what, to find reversals by name
    # without comparing every decision with every other.
    by_id = {d["id"]: d for d in decisions}
    chose: dict[str, list[str]] = {}
    passed: dict[str, list[str]] = {}
    for decision in decisions:
        chosen_name, passed_names = named(decision)
        if chosen_name:
            chose.setdefault(chosen_name, []).append(decision["id"])
        for name in passed_names:
            passed.setdefault(name, []).append(decision["id"])

    def shown(decision: dict[str, Any]) -> dict[str, Any]:
        return {
            "decision": decision["text"],
            "chosen": decision.get("chosen"),
            "passed_over": decision.get("alternatives") or [],
            "said_on": decision.get("decided_on"),
        }

    async def one(decision: dict[str, Any]) -> None:
        chosen, passed_over = named(decision)
        # Earlier decisions that passed over this choice, or chose what
        # this one passes over, come first; then the ones that resemble it.
        flagged = [*passed.get(chosen, [])] if chosen else []
        for name in passed_over:
            flagged += chose.get(name, [])
        similar = await self._client.execute_read(
            _EARLIER_SIMILAR_DECISIONS,
            {
                "id": decision["id"],
                "session_id": session_id,
                "fetch": candidates * 8,
                "limit": candidates,
                "min_score": min_similarity,
            },
        )
        order: list[str] = []
        for other_id in [*flagged, *(row["id"] for row in similar)]:
            other = by_id.get(other_id)
            if (
                other is not None
                and other["message_index"] < decision["message_index"]
                and other_id not in order
            ):
                order.append(other_id)
        earlier = [by_id[other_id] for other_id in order[:candidates]]
        if earlier:
            answers = await judge_safely(
                judge,
                {"new": shown(decision), "earlier": [shown(e) for e in earlier]},
                {
                    f"e{i}": OneOf(
                        f"How does the decision in `new` relate to the one in `earlier[{i}]`?",
                        {
                            "unrelated": "They settle different questions.",
                            "same": f"`new` repeats or confirms the choice made in `earlier[{i}]`.",
                            "replaces": "`new` settles the same question differently: the "
                            "user changed their mind, or moved on from the earlier "
                            "choice to another.",
                        },
                    )
                    for i in range(len(earlier))
                },
                what=f"decision reconciliation (message {decision['message_index'] + 1})",
            )
            if answers is None:
                return
            rows = [
                {
                    "new": decision["id"],
                    "earlier": e["id"],
                    "probability": answers[f"e{i}"].of("replaces"),
                }
                for i, e in enumerate(earlier)
                if answers[f"e{i}"].of("replaces") >= store_floor
                and answers[f"e{i}"].of("replaces") >= answers[f"e{i}"].of("same")
            ]
            if rows:
                await self._client.execute_write(
                    _APPLY_DECISION_RELATIONS,
                    {"rows": rows, "judge": judge.name, "close_above": close_above},
                )
            stats["decisions_reversed"] += sum(r["probability"] >= close_above for r in rows)
        await self._client.execute_write(_MARK_DECISIONS_RECONCILED, {"ids": [decision["id"]]})
        stats["decisions_checked"] += 1

    await gather_bounded([partial(one, d) for d in pending], max_concurrency, None)
    return stats
