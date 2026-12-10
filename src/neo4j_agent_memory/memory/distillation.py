"""Session distillation: turn a stored conversation into long-term memory.

Entity extraction records *what things* a conversation mentions. It does not
record what the user said is true, how they want to be answered, what they
decided, what changed along the way, or what the conversation covered.
``client.distillation`` adds those, as three jobs over the messages of one
session:

* :meth:`DistillationMemory.extract_statements` reads each user message and
  stores the **facts** it states (``:Fact``), the **preferences and standing
  instructions** it gives (``:Preference``) and, on request, the **decisions**
  the user makes (``:Decision``: what was chosen, what was passed over, why,
  and whether it is settled). Each is linked to its source message with
  ``EXTRACTED_FROM`` and carries the message's position and date. A fact about
  a dated event or a deadline carries that date, resolved against the date of
  the message.
* :meth:`DistillationMemory.reconcile` compares each fact with the earlier facts
  it resembles. A fact that replaces an earlier value is linked to it
  (``(old)-[:SUPERSEDED_BY]->(new)``). A *denial* ("has never ...", "does not
  use ...") is checked against what the user said up to then, and linked with
  ``CONTRADICTS`` to each statement in which they did or had the thing. A
  decision that settles the same question differently replaces the earlier
  one. Restated preferences are superseded by their latest wording.
* :meth:`DistillationMemory.summarize_session` writes a running outline of the
  conversation as ``:Summary`` nodes, one per stretch of messages.

:meth:`DistillationMemory.distill_session` runs all three. Every job is
resumable: it skips what an earlier run already did.

An LLM writes: the statements and the summaries. What remains is judging, and a
:class:`~neo4j_agent_memory.judge.Judge` can do it (``MemorySettings.judge``):
whether a statement is in the message it was drawn from, whether it is a denial
or a standing instruction, which numbers in a message no statement recorded,
and how two statements relate. Its answers are probabilities, and they are
stored: on the statements (``support``, ``denial_probability``,
``instruction_probability``, ``commit_probability``) and on the relationships
(``probability``, ``judge``), so that a reader of the graph applies its own
threshold. Without a judge the LLM decides, and its answers are final.

The jobs are independent per message (or per stretch), so they run
concurrently; ``max_concurrency`` bounds the calls in flight.
"""

from __future__ import annotations

import json
import re
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel

from neo4j_agent_memory.judge import Judge, Judgement, Question, YesNo, judge_safely
from neo4j_agent_memory.llm.types import ChatMessage
from neo4j_agent_memory.memory.async_utils import gather_bounded, retry_async
from neo4j_agent_memory.memory.communities import CommunityDetector, CommunityLinks, SummarySource
from neo4j_agent_memory.memory.distillation_helpers import (
    _date_of,
    _valid_date,
    _with_value,
    digits_of,
    entities_named_in_texts,
    mentions_detail,
    stated_details,
    topic_spans,
)
from neo4j_agent_memory.memory.distillation_helpers import (
    _fact_relation_question as _fact_relation_question,
)
from neo4j_agent_memory.memory.distillation_models import (
    DecisionStatement,
    DenialConflict,
    DenialConflicts,
    FactRelation,
    FactRelations,
    FactStatement,
    MessageStatements,
    MessageStatementsAndDecisions,
    PreferenceStatement,
)
from neo4j_agent_memory.memory.distillation_prompts import (
    CONFLICT_SENTENCE_PROMPT,
    DECISIONS_NOTE,
    DENIAL_PROMPT,
    EXCHANGE_SUMMARY_PROMPT,
    MISSED_DETAILS_PROMPT,
    RECONCILE_PROMPT,
    REPLY_CONTEXT_NOTE,
    STATEMENTS_PROMPT,
    SUMMARY_PROMPT,
)
from neo4j_agent_memory.memory.distillation_queries import (
    _DELETE_SUMMARIES_AT,
    _EXISTING_SUMMARY_SPANS,
    _EXISTING_SUMMARY_STARTS,
    _LINK_DECISION_ENTITIES,
    _LINK_STATEMENT_ENTITIES,
    _MARK_MESSAGE_DONE,
    _MARK_SUMMARY_DETAIL,
    _SESSION_DECISIONS,
    _SESSION_ENTITY_NAMES,
    _SESSION_MESSAGES,
    _SESSION_STATEMENT_TEXTS,
    _SET_SUMMARY_EMBEDDINGS,
    _SET_TOPIC_STARTS,
    _STORE_STATEMENTS,
    _STORE_SUMMARY,
    _SUMMARIES_WITHOUT_EMBEDDING,
)
from neo4j_agent_memory.memory.distillation_reconcile import (
    _denial_candidates,
    _reconcile_decisions,
    _reconcile_facts_with_judge,
    _reconcile_facts_with_llm,
    _store_conflicting_statement,
    reconcile,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from neo4j_agent_memory.embeddings.base import Embedder
    from neo4j_agent_memory.graph.client import Neo4jClient
    from neo4j_agent_memory.llm.protocol import LLMProvider


class DistillationMemory:
    """``client.distillation``: facts, preferences, decisions and summaries from a session.

    Args:
        client: The Neo4j client.
        embedder: Embeds the statements, for search and for finding candidates.
        llm: Writes the statements and summaries.
        judge: Optional :class:`~neo4j_agent_memory.judge.Judge`. When given, it
            types and verifies the statements the LLM writes and makes the
            judgements of reconciliation, each stored with its probability.
        retries: Attempts per LLM call.
    """

    def __init__(
        self,
        client: Neo4jClient,
        embedder: Embedder | None,
        llm: LLMProvider | None,
        judge: Judge | None = None,
        *,
        retries: int = 3,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._llm = llm
        self._judge = judge
        self._retries = retries

    # -- plumbing -------------------------------------------------------------

    def _require_llm(self) -> Any:
        if self._llm is None:
            raise RuntimeError(
                "Distillation needs an LLM. Configure MemorySettings.llm with a provider."
            )
        return self._llm

    async def _session_messages(self, session_id: str) -> list[dict[str, Any]]:
        rows = await self._client.execute_read(_SESSION_MESSAGES, {"session_id": session_id})
        for position, row in enumerate(rows):
            row["position"] = position
        return rows

    # -- statements -----------------------------------------------------------

    async def _judge_statements(
        self,
        message: dict[str, Any],
        replied_to: str | None,
        facts: list[FactStatement],
        preferences: list[PreferenceStatement],
        decisions: list[DecisionStatement],
        *,
        max_chars: int,
    ) -> dict[str, Judgement] | None:
        """Ask the judge what each statement is and whether the user said it.

        One request per message. Question names are ``supported<i>``, and by
        kind ``denial<i>``, ``instruction<i>`` or ``commit<i>``, where ``i`` is
        the statement's place among facts, then preferences, then decisions.
        """
        if self._judge is None:
            return None
        texts = (
            [f.statement for f in facts]
            + [p.statement for p in preferences]
            + [d.statement for d in decisions]
        )
        state: dict[str, Any] = {"user_message": message["content"][:max_chars]}
        if replied_to:
            state["assistant_message_before"] = replied_to
        state["statements"] = texts
        questions: dict[str, Question] = {}
        for i in range(len(texts)):
            questions[f"supported{i}"] = YesNo(
                f"Does the user say, confirm or accept `statements[{i}]` in `user_message`?",
                yes="The user states it, or accepts or confirms it where the assistant proposed it.",
                no="The user does not say it: it is only the assistant's suggestion, a "
                "question the user asks, or absent from the message.",
            )
        for i in range(len(facts)):
            questions[f"denial{i}"] = YesNo(
                f"Does `statements[{i}]` say that the user has never done something, has no "
                "experience of it, or has never had or used it?",
                yes="It states that the user never did, had or used the thing.",
                no="Anything else, including what the user wants to avoid, has not "
                "finished yet, plans to do, or tried without success.",
            )
        for i in range(len(facts), len(facts) + len(preferences)):
            questions[f"instruction{i}"] = YesNo(
                f"Is `statements[{i}]` a standing rule for how the assistant should write "
                "its answers from now on?",
                yes="A lasting instruction about the assistant's answers: what to "
                "always include, how to format them, what never to do.",
                no="Something the user likes, values or chooses, or a one-off request "
                "about the task at hand.",
            )
        for i in range(len(facts) + len(preferences), len(texts)):
            questions[f"commit{i}"] = YesNo(
                f"In `user_message`, does the user commit to the choice in `statements[{i}]`?",
                yes="The user has made the choice, or says they will go with it.",
                no="The user is still weighing it or asking about it, or it is only "
                "suggested to them.",
            )
        return await judge_safely(
            self._judge,
            state,
            questions,
            what=f"statement typing (message {message['position'] + 1})",
        )

    async def _missed_details(
        self,
        message: dict[str, Any],
        facts: list[FactStatement],
        preferences: list[PreferenceStatement],
        decisions: list[DecisionStatement],
        *,
        max_chars: int = 6000,
        limit: int = 4,
    ) -> list[FactStatement]:
        """Facts for the numbers and dates of a message that nothing recorded.

        Code finds the details and checks which are missing; the judge says
        which of the missing ones the user states about their own situation;
        the LLM writes a fact for each of those.
        """
        judge = self._judge
        if judge is None:
            return []
        recorded = " ".join(
            [f"{f.statement} {f.value} {f.date or ''}" for f in facts]
            + [p.statement for p in preferences]
            + [f"{d.statement} {d.chosen} {d.date or ''}" for d in decisions]
        )
        missing = [
            detail
            for detail in stated_details(message["content"])
            if not mentions_detail(recorded, detail)
        ]
        if not missing:
            return []
        answers = await judge_safely(
            judge,
            {"user_message": message["content"][:max_chars], "details": missing},
            {
                f"v{i}": YesNo(
                    f"In `user_message`, does the user state `details[{i}]` as a fact about "
                    "their own situation: an amount, a count, a measurement, a date or a "
                    "deadline of theirs?",
                    yes="The user reports it as how things are, were or will be for them.",
                    no="It appears only in code or an example, in a label or reference "
                    "mark, or in a question about what to do.",
                )
                for i in range(len(missing))
            },
            what=f"missed details (message {message['position'] + 1})",
        )
        if answers is None:
            return []
        wanted = [d for i, d in enumerate(missing) if answers[f"v{i}"].probability >= 0.5][:limit]
        if not wanted:
            return []
        prompt = [
            ChatMessage(role="system", content=MISSED_DETAILS_PROMPT),
            ChatMessage(
                role="user",
                content=f"Date of the message: {_date_of(message['timestamp']) or 'unknown'}\n\n"
                f"DETAILS that were missed: {'; '.join(wanted)}\n\n"
                f"Message from the user:\n{message['content']}",
            ),
        ]
        found = await retry_async(
            lambda: self._require_llm().complete_structured(
                prompt, MessageStatements, temperature=0.0
            ),
            f"Distillation missed details (message {message['position'] + 1})",
            retries=self._retries,
        )
        if found is None:
            return []
        # Keep only facts that do carry one of the details asked for.
        return [
            fact
            for fact in found.facts
            if fact.statement.strip()
            and any(mentions_detail(f"{fact.statement} {fact.value}", d) for d in wanted)
        ][:limit]

    async def extract_statements(
        self,
        session_id: str,
        *,
        roles: Sequence[str] = ("user",),
        skip_existing: bool = True,
        reply_context: bool = False,
        reply_context_chars: int = 1500,
        decisions: bool = False,
        verify: bool = True,
        complete: bool = True,
        min_support: float = 0.2,
        max_concurrency: int = 8,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Store the facts, preferences, instructions and decisions stated in a session.

        Args:
            session_id: The session to read.
            roles: Roles whose messages are read. The default reads what the
                user wrote: what the assistant wrote is advice, not a record of
                the user's situation.
            skip_existing: Skip messages an earlier run already read.
            reply_context: Show the LLM the end of the message being replied
                to (its last ``reply_context_chars`` characters), so that "I'll
                go with that" can be recorded as what was chosen.
            decisions: Also record the choices the user makes, as ``:Decision``
                nodes with what was chosen, what was passed over and why.
            verify: With a judge configured, have it check every statement
                against the message and type it. A statement whose probability
                of being said by the user is under ``min_support`` is dropped;
                whether a fact is a denial, a preference a standing instruction
                and a decision a commitment is taken from the judge and stored
                with its probability.
            complete: With a judge configured, look for numbers, amounts and
                dates in the message that no statement records. The judge says
                which of them the user states about their own situation, and
                the LLM is asked once more for a fact about each of those.
            max_concurrency: LLM calls in flight.
            on_progress: Called with (messages done, messages to do).

        Returns:
            ``messages_processed``, ``facts``, ``preferences`` (of which
            ``instructions``), ``decisions``, ``dropped`` (statements the judge
            did not find in their message), ``details_recovered`` (facts added
            for details the first reading missed) and ``failures`` (messages the LLM
            never answered for; they stay unread and a later run picks them up).
        """
        llm = self._require_llm()
        everything = await self._session_messages(session_id)
        messages = [
            m
            for m in everything
            if m["role"] in roles and not (skip_existing and m["statements_extracted"])
        ]
        stats = {
            "messages_processed": 0,
            "facts": 0,
            "preferences": 0,
            "instructions": 0,
            "decisions": 0,
            "dropped": 0,
            "details_recovered": 0,
            "entity_links": 0,
            "failures": 0,
        }
        system = STATEMENTS_PROMPT
        if decisions:
            system += DECISIONS_NOTE
        if reply_context:
            system += REPLY_CONTEXT_NOTE
        payload: type[BaseModel] = MessageStatementsAndDecisions if decisions else MessageStatements

        async def one(message: dict[str, Any]) -> None:
            said_at = _date_of(message["timestamp"])
            replied_to: str | None = None
            if reply_context and message["position"] > 0:
                before = everything[message["position"] - 1]
                if before["role"] != message["role"] and before["content"]:
                    replied_to = before["content"][-reply_context_chars:]
            content = f"Date of the message: {said_at or 'unknown'}\n\n"
            if replied_to:
                content += (
                    "End of the assistant's message the user replies to (context only):\n"
                    f"<assistant>\n{replied_to}\n</assistant>\n\n"
                )
            content += f"Message from the user:\n{message['content']}"
            prompt = [
                ChatMessage(role="system", content=system),
                ChatMessage(role="user", content=content),
            ]
            found = await retry_async(
                lambda: llm.complete_structured(prompt, payload, temperature=0.0),
                f"Distillation statement extraction (message {message['position'] + 1})",
                retries=self._retries,
            )
            if found is None:
                stats["failures"] += 1
                return
            facts: list[FactStatement] = [f for f in found.facts if f.statement.strip()][:8]
            preferences: list[PreferenceStatement] = [
                p for p in found.preferences if p.statement.strip()
            ][:4]
            chosen: list[DecisionStatement] = [
                d for d in getattr(found, "decisions", []) if d.statement.strip()
            ][:3]
            if not facts and not preferences and not chosen:
                await self._client.execute_write(_MARK_MESSAGE_DONE, {"message_id": message["id"]})
                stats["messages_processed"] += 1
                return

            if complete and self._judge is not None:
                missed = await self._missed_details(message, facts, preferences, chosen)
                if missed:
                    stats["details_recovered"] += len(missed)
                    facts = (facts + missed)[:12]

            judged = (
                await self._judge_statements(
                    message, replied_to, facts, preferences, chosen, max_chars=6000
                )
                if verify
                else None
            )

            def probability(name: str) -> float | None:
                return judged[name].probability if judged and name in judged else None

            fact_rows: list[dict[str, Any]] = []
            preference_rows: list[dict[str, Any]] = []
            decision_rows: list[dict[str, Any]] = []
            for i, fact in enumerate(facts):
                support = probability(f"supported{i}")
                if support is not None and support < min_support:
                    stats["dropped"] += 1
                    continue
                denial = probability(f"denial{i}")
                fact_rows.append(
                    {
                        "id": str(uuid4()),
                        "subject": fact.subject.strip(),
                        "predicate": fact.attribute.strip(),
                        "object": fact.value.strip(),
                        "text": _with_value(fact),
                        "event_date": _valid_date(fact.date),
                        "denial": bool(fact.denial) if denial is None else denial >= 0.5,
                        "denial_probability": denial,
                        "support": support,
                    }
                )
            for i, pref in enumerate(preferences, start=len(facts)):
                support = probability(f"supported{i}")
                if support is not None and support < min_support:
                    stats["dropped"] += 1
                    continue
                instruction = probability(f"instruction{i}")
                kind = pref.kind
                if instruction is not None:
                    kind = "instruction" if instruction >= 0.5 else "preference"
                preference_rows.append(
                    {
                        "id": str(uuid4()),
                        "category": pref.category.strip().lower(),
                        "preference": pref.statement.strip(),
                        "kind": kind,
                        "instruction_probability": instruction,
                        "support": support,
                    }
                )
            for i, decision in enumerate(chosen, start=len(facts) + len(preferences)):
                support = probability(f"supported{i}")
                if support is not None and support < min_support:
                    stats["dropped"] += 1
                    continue
                commit = probability(f"commit{i}")
                status = decision.status
                if commit is not None:
                    status = "decided" if commit >= 0.5 else "considering"
                decision_rows.append(
                    {
                        "id": str(uuid4()),
                        "text": decision.statement.strip(),
                        "chosen": decision.chosen.strip(),
                        "alternatives": [a.strip() for a in decision.alternatives if a.strip()],
                        "reason": (decision.reason or "").strip() or None,
                        "status": status,
                        "commit_probability": commit,
                        "support": support,
                        "effective_date": _valid_date(decision.date),
                    }
                )
            rows = fact_rows + preference_rows + decision_rows
            if not rows:
                await self._client.execute_write(_MARK_MESSAGE_DONE, {"message_id": message["id"]})
                stats["messages_processed"] += 1
                return

            texts = [row.get("text") or row["preference"] for row in rows]
            embeddings: list[list[float] | None] = [None] * len(texts)
            if self._embedder is not None:
                embeddings = list(await self._embedder.embed_batch(texts))
            for row, embedding in zip(rows, embeddings, strict=True):
                row["embedding"] = embedding
            await self._client.execute_write(
                _STORE_STATEMENTS,
                {
                    "message_id": message["id"],
                    "session_id": session_id,
                    "message_index": message["position"],
                    "said_at": said_at,
                    "timestamp": message["timestamp"],
                    "metadata": json.dumps({"source": "distillation"}),
                    "facts": fact_rows,
                    "preferences": preference_rows,
                    "decisions": decision_rows,
                },
            )
            stats["messages_processed"] += 1
            stats["facts"] += len(fact_rows)
            stats["preferences"] += len(preference_rows)
            stats["instructions"] += sum(p["kind"] == "instruction" for p in preference_rows)
            stats["decisions"] += len(decision_rows)

        await gather_bounded([partial(one, m) for m in messages], max_concurrency, on_progress)
        if stats["decisions"]:
            await self._link_decisions_to_entities(session_id)
        if stats["facts"] or stats["preferences"] or stats["decisions"]:
            stats["entity_links"] = await self.link_statements_to_entities(session_id)
        return stats

    async def link_statements_to_entities(self, session_id: str) -> int:
        """Link each statement of a session to the entities it names (``ABOUT``).

        A fact, preference or decision is linked to every entity the session
        mentions whose name appears in its text as whole words. That is what
        lets a reader go from an entity to everything the user said about it,
        whatever the wording of the question. Names shorter than three
        characters are ignored. Running it again adds only what is missing.

        Returns:
            The number of links between statements and entities.
        """
        statements = await self._client.execute_read(
            _SESSION_STATEMENT_TEXTS, {"session_id": session_id}
        )
        entities = await self._client.execute_read(
            _SESSION_ENTITY_NAMES, {"session_id": session_id}
        )
        pairs = entities_named_in_texts(
            {row["id"]: row["text"] or "" for row in statements},
            {row["id"]: row["name"] or "" for row in entities},
        )
        label_of = {row["id"]: row["label"] for row in statements}
        for label in ("Fact", "Decision", "Preference"):
            rows = [
                {"statement": statement, "entity": entity}
                for statement, entity in pairs
                if label_of[statement] == label
            ]
            for start in range(0, len(rows), 2000):
                await self._client.execute_write(
                    _LINK_STATEMENT_ENTITIES.format(label=label),
                    {"rows": rows[start : start + 2000]},
                )
        return len(pairs)

    async def _link_decisions_to_entities(self, session_id: str) -> int:
        """Link each decision to the session's entities it chose or passed over.

        An entity is linked when its name appears as whole words in what was
        chosen (``CHOSE``) or in an alternative (``REJECTED``). Names shorter
        than three characters are ignored.
        """
        decisions = await self._client.execute_read(_SESSION_DECISIONS, {"session_id": session_id})
        entities = await self._client.execute_read(
            _SESSION_ENTITY_NAMES, {"session_id": session_id}
        )
        patterns = [
            (
                e["id"],
                e["name"].strip().lower(),
                re.compile(rf"(?<!\w){re.escape(e['name'].strip().lower())}(?!\w)"),
            )
            for e in entities
            if e.get("name") and len(e["name"].strip()) >= 3
        ]
        rows: list[dict[str, Any]] = []
        for decision in decisions:
            chosen = (decision.get("chosen") or "").lower()
            passed_over = " | ".join(decision.get("alternatives") or []).lower()
            for entity_id, name, pattern in patterns:
                # The substring test is cheap and rules out nearly every entity.
                if name in chosen and pattern.search(chosen):
                    rows.append({"decision": decision["id"], "entity": entity_id, "chosen": True})
                elif name in passed_over and pattern.search(passed_over):
                    rows.append({"decision": decision["id"], "entity": entity_id, "chosen": False})
        if rows:
            await self._client.execute_write(_LINK_DECISION_ENTITIES, {"rows": rows})
        return len(rows)

    # Reconciliation entry points remain on the facade for compatibility.
    reconcile = reconcile
    _reconcile_facts_with_llm = _reconcile_facts_with_llm
    _reconcile_facts_with_judge = _reconcile_facts_with_judge
    _reconcile_decisions = _reconcile_decisions
    _denial_candidates = _denial_candidates
    _store_conflicting_statement = _store_conflicting_statement

    # -- summaries ------------------------------------------------------------

    async def mark_topic_starts(
        self,
        session_id: str,
        *,
        role: str = "user",
        max_message_chars: int = 1500,
        max_concurrency: int = 8,
    ) -> int:
        """Judge, for each message of ``role``, whether it opens a new topic.

        The judge compares the message with the previous one of the same role,
        and its probability is stored on the message as ``topic_start``.
        Messages already judged are skipped. Needs a judge; returns the number
        of messages judged.
        """
        if self._judge is None:
            return 0
        judge = self._judge
        messages = [m for m in await self._session_messages(session_id) if m["role"] == role]
        rows: list[dict[str, Any]] = []

        async def one(previous: dict[str, Any], message: dict[str, Any]) -> None:
            answers = await judge_safely(
                judge,
                {
                    "previous_message": previous["content"][:max_message_chars],
                    "message": message["content"][:max_message_chars],
                },
                {
                    "new_topic": YesNo(
                        "Does `message` move the conversation to a different subject "
                        "from the one `previous_message` was about?",
                        yes="It takes up another subject or another part of the work.",
                        no="It continues with the same subject: a follow-up, a next "
                        "step, a detail or a problem with the same thing.",
                    )
                },
                what=f"topic start (message {message['position'] + 1})",
            )
            if answers is not None:
                rows.append({"id": message["id"], "probability": answers["new_topic"].probability})

        jobs = [
            partial(one, previous, message)
            for previous, message in zip(messages, messages[1:], strict=False)
            if message.get("topic_start") is None
        ]
        await gather_bounded(jobs, max_concurrency, None)
        if rows:
            await self._client.execute_write(_SET_TOPIC_STARTS, {"rows": rows})
        return len(rows)

    async def summarize_session(
        self,
        session_id: str,
        *,
        span: int = 10,
        detail: Literal["stretch", "exchange"] = "stretch",
        by_topic: bool = False,
        topic_threshold: float = 0.5,
        skip_existing: bool = True,
        max_message_chars: int = 3000,
        max_concurrency: int = 8,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """Write the outline of a session as ``:Summary`` nodes.

        By default there is one summary per ``span`` messages. A trailing
        stretch shorter than ``span`` is summarized too; run the job again
        after more messages arrive and that last summary is rewritten.

        ``detail`` sets how much a summary holds. ``"stretch"``: three or four
        bullet points for the stretch, mostly what the user brought up.
        ``"exchange"``: one bullet point per exchange, each saying what the
        user brought up and what the assistant gave in reply, with the
        position of the message. The two are stored side by side
        (``Summary.detail``), and ``get_context(outline_detail=...)`` chooses
        which one to show.

        With ``by_topic`` and a judge, the stretches follow the conversation
        instead: a stretch starts where a user message opens a new topic
        (``topic_start`` at ``topic_threshold`` or more, see
        :meth:`mark_topic_starts`), is at least ``span // 2`` messages long and
        at most ``2 * span``. Summaries of stretches that no longer exist are
        removed.

        Returns:
            ``summaries`` written and ``failures``.
        """
        llm = self._require_llm()
        stats = {"summaries": 0, "failures": 0}
        await self._client.execute_write(_MARK_SUMMARY_DETAIL, {"session_id": session_id})
        if by_topic and self._judge is not None:
            await self.mark_topic_starts(session_id, max_concurrency=max_concurrency)
            messages = await self._session_messages(session_id)
            spans = topic_spans(
                [m.get("topic_start") for m in messages],
                threshold=topic_threshold,
                shortest=max(2, span // 2),
                longest=2 * span,
            )
            stretches = [messages[first : last + 1] for first, last in spans]
            existing_spans = {
                (row["start_index"], row["end_index"])
                for row in await self._client.execute_read(
                    _EXISTING_SUMMARY_SPANS, {"session_id": session_id, "detail": detail}
                )
            }
            wanted = set(spans)
            stale = sorted({start for start, end in existing_spans if (start, end) not in wanted})
            if stale:
                await self._client.execute_write(
                    _DELETE_SUMMARIES_AT,
                    {"session_id": session_id, "starts": stale, "detail": detail},
                )
            # The last stretch may still grow, so it is always rewritten.
            existing = {start for start, end in existing_spans & wanted if end != len(messages) - 1}
        else:
            messages = await self._session_messages(session_id)
            stretches = [messages[start : start + span] for start in range(0, len(messages), span)]
            existing = {
                row["start_index"]
                for row in await self._client.execute_read(
                    _EXISTING_SUMMARY_STARTS, {"session_id": session_id, "detail": detail}
                )
                # A trailing stretch shorter than the span is rewritten.
                if row["start_index"] + span <= len(messages)
            }

        async def one(stretch: list[dict[str, Any]]) -> None:
            start = stretch[0]["position"]
            if skip_existing and start in existing:
                return
            # A long stretch is shown evenly cut, so that its end is not lost.
            chars = max(600, min(max_message_chars, int(span * max_message_chars / len(stretch))))
            by_exchange = detail == "exchange"
            transcript = (
                "<transcript>\n"
                + "\n\n".join(
                    (f"[#{m['position'] + 1}] " if by_exchange else "")
                    + f"{m['role'].upper()}: {m['content'][:chars]}"
                    for m in stretch
                )
                + "\n</transcript>\n\nWrite the outline bullets for this stretch."
            )
            prompt = [
                ChatMessage(
                    role="system",
                    content=EXCHANGE_SUMMARY_PROMPT if by_exchange else SUMMARY_PROMPT,
                ),
                ChatMessage(role="user", content=transcript),
            ]
            # An exchange is two messages, and its bullet takes about 70 tokens.
            room = 120 + 40 * len(stretch) if by_exchange else 260
            completion = await retry_async(
                lambda: llm.complete(prompt, temperature=0.0, max_tokens=room),
                f"Distillation summary (messages {start + 1}-{stretch[-1]['position'] + 1})",
                retries=self._retries,
            )
            text = completion.content.strip() if completion is not None else ""
            if not text:
                stats["failures"] += 1
                return
            # Embedded, so that the stretches a question is about can be searched for.
            embedding = await self._embedder.embed(text) if self._embedder is not None else None
            await self._client.execute_write(
                _STORE_SUMMARY,
                {
                    "session_id": session_id,
                    "id": str(uuid4()),
                    "start_index": start,
                    "end_index": stretch[-1]["position"],
                    "start_time": stretch[0]["timestamp"],
                    "text": text,
                    "embedding": embedding,
                    "detail": detail,
                },
            )
            stats["summaries"] += 1

        await gather_bounded([partial(one, s) for s in stretches], max_concurrency, on_progress)
        return stats

    async def embed_summaries(self, session_id: str, *, batch_size: int = 100) -> int:
        """Embed the summaries of a session that have no embedding yet.

        Summaries written before they were embedded are not found by
        ``summary_search``; this brings them up to date in bounded batches.
        Returns how many were embedded.
        """
        if self._embedder is None:
            return 0
        embedded = 0
        limit = max(1, batch_size)
        while rows := await self._client.execute_read(
            _SUMMARIES_WITHOUT_EMBEDDING, {"session_id": session_id, "limit": limit}
        ):
            embeddings = await self._embedder.embed_batch([row["text"] for row in rows])
            await self._client.execute_write(
                _SET_SUMMARY_EMBEDDINGS,
                {
                    "rows": [
                        {"id": row["id"], "embedding": embedding}
                        for row, embedding in zip(rows, embeddings, strict=True)
                    ]
                },
            )
            embedded += len(rows)
        return embedded

    # -- communities ----------------------------------------------------------

    async def detect_communities(
        self,
        session_id: str,
        *,
        summarize: bool = True,
        summary_source: SummarySource = "exchanges",
        links: CommunityLinks = "both",
        relation_weight: float = 0.5,
        max_levels: int = 4,
        min_units: int = 2,
        max_share: float = 0.4,
        min_statements: int = 3,
        max_concurrency: int = 8,
    ) -> dict[str, int]:
        """Group the session's entities into communities and summarize each as a thread.

        Entities that occur in the same exchanges are clustered with
        hierarchical Louvain in Neo4j Graph Data Science, every exchange is
        given to the community most of its entities belong to, and an LLM
        writes a title and dated bullet points for each community from the
        statements of its exchanges (see
        :mod:`neo4j_agent_memory.memory.communities`). Run it after
        :meth:`extract_statements`; running it again replaces the communities.

        Args:
            session_id: The session to cluster.
            summarize: Write and embed the summaries. Without them the
                communities are stored but ``get_context`` cannot search them.
            summary_source: ``"exchanges"`` writes each summary from the
                thread's exchanges, so that it says what the user brought up
                and what the assistant gave in reply; ``"statements"`` writes
                it from the user's statements alone.
            links: What links two entities: ``"cooccurrence"`` (sharing
                exchanges), ``"relations"`` (a relationship between them) or
                ``"both"``.
            relation_weight: What a relationship adds to the weight of a pair.
            max_levels: Levels of the hierarchy at most.
            min_units: Entities in fewer exchanges than this are left out.
            max_share: Entities in more than this share of the exchanges are
                left out.
            min_statements: Communities with fewer statements get no summary.

        Returns:
            ``entities``, ``links``, ``communities`` and ``levels``, and with
            ``summarize`` also ``summaries``, ``skipped`` and ``failures``.

        Raises:
            GraphDataScienceUnavailable: The Graph Data Science plugin is not
                installed on the server.
        """
        detector = CommunityDetector(self._client, self._embedder, self._llm, retries=self._retries)
        stats = await detector.detect(
            session_id,
            max_levels=max_levels,
            min_units=min_units,
            max_share=max_share,
            links=links,
            relation_weight=relation_weight,
        )
        if summarize and stats["communities"]:
            stats.update(
                await detector.summarize(
                    session_id,
                    source=summary_source,
                    min_statements=min_statements,
                    max_concurrency=max_concurrency,
                )
            )
        return stats

    # -- all three ------------------------------------------------------------

    async def distill_session(
        self,
        session_id: str,
        *,
        summary_span: int = 10,
        reply_context: bool = False,
        decisions: bool = False,
        verify: bool = True,
        complete: bool = True,
        topic_summaries: bool = False,
        exchange_outline: bool = False,
        communities: bool = False,
        max_concurrency: int = 8,
    ) -> dict[str, dict[str, int]]:
        """Extract statements, reconcile them and summarize the session.

        ``reply_context``, ``decisions``, ``verify`` and ``complete`` are those of
        :meth:`extract_statements`; ``topic_summaries`` is that of
        :meth:`summarize_session`. ``exchange_outline`` also writes the outline
        with a line per exchange (``summarize_session(detail="exchange")``),
        which ``get_context`` shows to a question that asks for a summary.
        ``communities`` also runs
        :meth:`detect_communities`, which needs the Neo4j Graph Data Science
        plugin on the server and raises
        :class:`~neo4j_agent_memory.memory.communities.GraphDataScienceUnavailable`
        without it.
        """
        statements = await self.extract_statements(
            session_id,
            reply_context=reply_context,
            decisions=decisions,
            verify=verify,
            complete=complete,
            max_concurrency=max_concurrency,
        )
        reconciliation = await self.reconcile(session_id, max_concurrency=max_concurrency)
        summaries = await self.summarize_session(
            session_id, span=summary_span, by_topic=topic_summaries, max_concurrency=max_concurrency
        )
        result = {
            "statements": statements,
            "reconciliation": reconciliation,
            "summaries": summaries,
        }
        if exchange_outline:
            result["exchange_outline"] = await self.summarize_session(
                session_id, span=summary_span, detail="exchange", max_concurrency=max_concurrency
            )
        if communities:
            result["communities"] = await self.detect_communities(
                session_id, max_concurrency=max_concurrency
            )
        return result


__all__ = [
    "CONFLICT_SENTENCE_PROMPT",
    "DECISIONS_NOTE",
    "DENIAL_PROMPT",
    "EXCHANGE_SUMMARY_PROMPT",
    "MISSED_DETAILS_PROMPT",
    "RECONCILE_PROMPT",
    "REPLY_CONTEXT_NOTE",
    "STATEMENTS_PROMPT",
    "SUMMARY_PROMPT",
    "DecisionStatement",
    "DenialConflict",
    "DenialConflicts",
    "DistillationMemory",
    "FactRelation",
    "FactRelations",
    "FactStatement",
    "MessageStatements",
    "MessageStatementsAndDecisions",
    "PreferenceStatement",
    "digits_of",
    "entities_named_in_texts",
    "mentions_detail",
    "stated_details",
    "topic_spans",
]
