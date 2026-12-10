"""Section rendering for assembled context."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neo4j_agent_memory.memory.context_queries import _MESSAGE_CONTENT
from neo4j_agent_memory.memory.context_ranking import _days_between, describe_span, kind_of
from neo4j_agent_memory.memory.context_types import Relation, Session

if TYPE_CHECKING:
    from neo4j_agent_memory.memory.context import ContextAssembler


def _render_threads(threads: list[dict[str, Any]]) -> str:
    if not threads:
        return ""
    lines = [
        "## Threads of the conversation",
        "What the user brought up about one topic each, across the whole conversation, "
        "in the order it came up. #n is the message where a point first came up.",
    ]
    for thread in threads:
        span = f"messages #{thread['first_index'] + 1} to #{thread['last_index'] + 2}"
        lines.append(f"### {thread['title']} ({span})")
        lines.append(thread["summary"])
    return "\n".join(lines)


def _where(fact: dict[str, Any]) -> str:
    where = f"#{fact['message_index'] + 1}"
    return f"{where}, {fact['said_at']}" if fact.get("said_at") else where


def _render_preferences(
    instructions: list[dict[str, Any]], preferences: list[dict[str, Any]]
) -> str:
    if not instructions and not preferences:
        return ""
    lines = ["## The user's standing instructions and preferences"]
    if instructions:
        lines.append("Instructions the user gave for all later answers:")
        for item in sorted(instructions, key=lambda p: p["message_index"]):
            lines.append(f"- {item['text']} (#{item['message_index'] + 1})")
    if preferences:
        lines.append("Preferences the user has expressed:")
        for item in sorted(preferences, key=lambda p: p["message_index"]):
            lines.append(f"- {item['text']} (#{item['message_index'] + 1})")
    return "\n".join(lines)


def _render_conflicts(
    self: ContextAssembler,
    facts: dict[str, dict[str, Any]],
    conflicts: dict[str, list[str]],
    *,
    per_denial: int = 3,
) -> str:
    entries = [
        (
            facts[denial],
            sorted(
                (facts[o] for o in others),
                key=lambda f: (-f.get("conflict_probability", 1.0), -f.get("score", 0.0)),
            ),
        )
        for denial, others in conflicts.items()
        if others
    ]
    if not entries:
        return ""
    lines = [
        "## Contradictions in what the user has said",
        "On each of these the user has said two things that cannot both be true, "
        "and the conversation does not settle which one is right:",
    ]
    seen: set[str] = set()
    for denial, others in sorted(entries, key=lambda e: e[0]["message_index"]):
        if denial["text"] in seen:  # the same denial, repeated in a later message
            continue
        seen.add(denial["text"])
        against = "; and ".join(
            f'(at {self._where(other)}) "{other["text"]}"' for other in others[:per_denial]
        )
        lines.append(
            f'- The user said (at {self._where(denial)}): "{denial["text"]}" '
            f"But the user also said {against}"
        )
    return "\n".join(lines)


def _render_statements(
    self: ContextAssembler, facts: dict[str, dict[str, Any]], replaced_by: dict[str, str]
) -> str:
    if not facts:
        return ""
    replaces = {new: old for old, new in replaced_by.items() if old in facts and new in facts}
    lines = [
        "## What the user has said",
        "Statements from the user that relate to the question, in the order they were made.",
    ]
    for fact in sorted(facts.values(), key=lambda f: (f["message_index"], f["id"])):
        line = f"- [{self._where(fact)}] {fact['text']}"
        newer = replaced_by.get(fact["id"])
        if newer in facts:
            line += f" (later changed: see #{facts[newer]['message_index'] + 1})"
        elif fact["id"] in replaces:
            older = facts[replaces[fact["id"]]]
            line += f" (changes what was said at #{older['message_index'] + 1})"
        lines.append(line)
    return "\n".join(lines)


def _render_enumeration(enumerated: dict[str, Any] | None, *, places: int = 5) -> str:
    if enumerated is None or not enumerated["items"]:
        return ""
    lines = [
        f"## Things of the kind the question asks about ({enumerated['kind']})",
        "From the memory's index of everything the conversation mentions: the "
        f"{enumerated['kind']} entries the user brought up that fit the question, with the "
        "messages where the user mentioned each. The index can miss a thing or split "
        "one thing under two names, so check it against the rest before counting.",
    ]
    for item in sorted(enumerated["items"], key=lambda i: i["mentions"][0]):
        where = ", ".join(f"#{p + 1}" for p in item["mentions"][:places])
        more = len(item["mentions"]) - places
        lines.append(f"- {item['name']}: {where}" + (f" and {more} more" if more > 0 else ""))
    return "\n".join(lines)


def _render_entity_statements(
    self: ContextAssembler, session: Session, entity_facts: dict[str, list[dict[str, Any]]]
) -> str:
    if not entity_facts:
        return ""
    lines = [
        "## What else the user has said about the things in the question",
        "Statements found through the things the question names, in the order they were made.",
    ]
    for entity_id, facts in entity_facts.items():
        lines.append(f"About {session.entities[entity_id]['name']}:")
        for fact in facts:
            line = f"- [{self._where(fact)}] {fact['text']}"
            if fact.get("changed_at") is not None:
                line += f" (later changed: see #{fact['changed_at'] + 1})"
            lines.append(line)
    return "\n".join(lines)


def _render_decisions(self: ContextAssembler, decisions: list[dict[str, Any]]) -> str:
    if not decisions:
        return ""
    lines = [
        "## What the user has decided",
        "Choices the user made that bear on the question, in the order they were "
        "made. A choice marked as later changed is no longer the current one.",
    ]
    for decision in sorted(decisions, key=lambda d: (d["message_index"], d["id"])):
        line = f"- [{self._where(decision)}] {decision['text']}"
        notes = []
        if decision.get("alternatives"):
            notes.append("passed over: " + ", ".join(decision["alternatives"][:4]))
        if decision.get("reason"):
            notes.append(f"because: {decision['reason']}")
        if decision.get("event_date"):
            notes.append(f"takes effect {decision['event_date']}")
        if notes:
            line += f" ({'; '.join(notes)})"
        if decision.get("changed_at") is not None:
            line += f" (later changed: see #{decision['changed_at'] + 1})"
        elif decision.get("status") == "considering":
            line += " (still being considered, not settled)"
        lines.append(line)
    return "\n".join(lines)


def _render_timeline(
    facts: list[dict[str, Any]],
    replaced_by: dict[str, str],
    span: dict[str, Any] | None = None,
    *,
    between: bool = False,
    max_dates: int = 6,
) -> str:
    """The dated statements in date order, with day numbers.

    A statement that was later replaced is kept and marked. ``span`` is
    stated below them as the answer worked out for the
    question. With ``between`` and no span, the days between every two of
    the first ``max_dates`` dates are listed, so that no subtraction is
    left to the reader.
    """
    dated = sorted(
        (f for f in facts if f.get("event_date")),
        key=lambda f: (f["event_date"], f["message_index"]),
    )
    if len(dated) < 2:
        return ""
    lines = [
        "## Timeline",
        "What the user said about dated events, by the date each refers to. "
        '"day N" counts days from the first entry, so the days between two '
        "entries are the difference of their day numbers.",
    ]
    first = dated[0]["event_date"]
    for fact in dated:
        days = _days_between(first, fact["event_date"])
        day = f" (day {days})" if days is not None else ""
        # A replaced statement stays: it is what was true, or planned, then.
        changed = " (a later statement changed this)" if fact["id"] in replaced_by else ""
        lines.append(
            f"- {fact['event_date']}{day}: {fact['text']} (#{fact['message_index'] + 1}){changed}"
        )
    if span is not None:
        first, second = span["events"]
        lines.append(
            "Worked out for this question: from "
            f'{first["event_date"]} ("{first["text"]}") to '
            f'{second["event_date"]} ("{second["text"]}") is {describe_span(span["days"])}.'
        )
    elif between:
        dates = sorted({f["event_date"] for f in dated})[:max_dates]
        pairs = [
            f"{a} to {b}: {describe_span(days)}"
            for i, a in enumerate(dates)
            for b in dates[i + 1 :]
            if (days := _days_between(a, b)) is not None
        ]
        if pairs:
            lines.append("Days between these dates, worked out: " + "; ".join(pairs) + ".")
    return "\n".join(lines)


def _render_graph(session: Session, entity_ids: list[str], relations: list[Relation]) -> str:
    """The entities of the retrieved exchanges and the relationships walked from them."""
    if not relations:
        return ""

    def named(entity_id: str) -> str:
        entity = session.entities[entity_id]
        return f"{entity['name']} ({kind_of(entity['type'])})"

    in_relations = {r.a for r in relations} | {r.b for r in relations}
    lines = [
        "## How the things in the excerpts are related",
        "From the memory's graph: the things the excerpts above mention and what the "
        "conversation says connects them.",
    ]
    lines += [f"- {named(r.a)} -[" + r.type + f"]-> {named(r.b)}" for r in relations]
    alone = [e for e in entity_ids if e not in in_relations][:20]
    if alone:
        lines.append("Also mentioned: " + ", ".join(named(e) for e in alone) + ".")
    return "\n".join(lines)


def _render_entities(
    session: Session,
    question_entities: dict[str, dict[str, Any]],
    relations: list[Relation],
    neighbours: list[str] | None = None,
) -> str:
    if not question_entities:
        return ""
    lines = ["## Entities the question mentions"]
    for entity_id, _ in sorted(question_entities.items(), key=lambda kv: -kv[1]["relevance"]):
        entity = session.entities[entity_id]
        mentions = sorted(entity["mentions"])
        if not mentions:
            continue
        lines.append(
            f"- {entity['name']} ({entity['type']}): mentioned in {len(mentions)} "
            f"messages, first #{mentions[0] + 1}, last #{mentions[-1] + 1}"
        )
    if neighbours:
        lines.append(
            "Most connected to them: "
            + ", ".join(
                f"{session.entities[e]['name']} ({kind_of(session.entities[e]['type'])})"
                for e in neighbours
            )
            + "."
        )
    for relation in relations:
        source = session.entities[relation.a]["name"]
        target = session.entities[relation.b]["name"]
        lines.append(f"- {source} -[" + relation.type + f"]-> {target}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _render_outline(
    summaries: list[dict[str, Any]],
    count: int,
    *,
    max_chars: float,
    near: list[int] | None = None,
    shortest: int = 200,
) -> str:
    """The outline of the conversation, within ``max_chars``.

    Each stretch gets an equal share of the space. When that share would
    fall under ``shortest`` characters the conversation is too long to
    outline in full: only as many stretches as fit are shown, those that
    hold the most of the ``near`` message positions first and the rest
    spread evenly over the conversation, always in order.
    """
    if not summaries:
        return ""
    room = max(1, int(max_chars / (shortest + 60)))  # 60: the header line
    shown = summaries
    if len(summaries) > room:
        hits = [0] * len(summaries)
        for position in near or []:
            for index, summary in enumerate(summaries):
                if summary["start_index"] <= position <= summary["end_index"]:
                    hits[index] += 1
                    break
        by_hits = sorted(range(len(summaries)), key=lambda i: (-hits[i], i))
        keep = {i for i in by_hits[:room] if hits[i] > 0}
        # What is left of the room is spread evenly, so the outline still
        # spans the whole conversation.
        rest = [i for i in range(len(summaries)) if i not in keep]
        spare = min(room - len(keep), len(rest))
        if spare > 0:
            step = len(rest) / spare
            keep.update(rest[int(k * step)] for k in range(spare))
        shown = [summaries[i] for i in sorted(keep)]
    lines = ["## Outline of the conversation"]
    if len(shown) == len(summaries):
        lines.append(f"The whole conversation ({count} messages), stretch by stretch, in order.")
    else:
        lines.append(
            f"The conversation has {count} messages in {len(summaries)} stretches. "
            f"These {len(shown)} are the ones nearest the question, with others at "
            "even distances, in order."
        )
    per_summary = max(shortest, int(max_chars / len(shown)) - 60)
    for summary in shown:
        header = f"Messages #{summary['start_index'] + 1}-{summary['end_index'] + 1}"
        if summary.get("start_time"):
            header += f" ({summary['start_time'][:10]})"
        lines.append(f"{header}:")
        text = summary["text"]
        if len(text) > per_summary:
            # Whole bullets only: a bullet cut in the middle misleads.
            cut = text.rfind("\n", 0, per_summary)
            text = text[:cut] if cut > 0 else text[:per_summary]
        lines.append(text)
    return "\n".join(lines)


async def _render_excerpts(
    self: ContextAssembler,
    session: Session,
    chosen: list[dict[str, Any]],
    message_chars: int | None = None,
) -> str:
    if not chosen:
        return ""
    positions = [p for entry in chosen for p in range(entry["pair"][0], entry["pair"][1] + 1)]
    rows = await self._client.execute_read(
        _MESSAGE_CONTENT, {"ids": [session.messages[p]["id"] for p in positions]}
    )
    content = {session.position[r["id"]]: r["content"] for r in rows}

    count = len(session.messages)
    lines = [
        "## Conversation excerpts",
        f"Exchanges from the conversation of {count} messages, in the order "
        "they were said. Those marked 'most recent' are where the conversation "
        "currently ends.",
    ]
    if message_chars is not None:
        lines[-1] += " Long messages are cut short, marked [...]."
    for entry in chosen:
        first, last = entry["pair"]
        where = f"#{first + 1}" if first == last else f"#{first + 1}-{last + 1}"
        header = f"[{where} of {count}"
        timestamp = session.messages[first].get("timestamp")
        if timestamp:
            header += f" | {timestamp[:10]}"
        if entry["recent"]:
            header += " | most recent"
        lines += ["", header + "]"]
        for position in range(first, last + 1):
            role = session.messages[position]["role"].upper()
            said = content.get(position, "")
            if message_chars is not None and len(said) > message_chars:
                said = said[:message_chars].rstrip() + " [...]"
            lines.append(f"{role}: {said}")
    return "\n".join(lines)
