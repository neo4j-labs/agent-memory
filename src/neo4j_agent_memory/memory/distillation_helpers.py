"""Pure text, date, entity, and topic helpers for session distillation."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from neo4j_agent_memory.judge import OneOf

if TYPE_CHECKING:
    from collections.abc import Sequence

    from neo4j_agent_memory.memory.distillation_models import FactStatement


def _with_value(fact: FactStatement) -> str:
    """The fact's sentence, with its value added when the sentence left a number out.

    The model sometimes writes "The user is optimizing the dashboard API response
    time" and puts "250ms" only in the value field; a reader of the sentence
    alone would never see it.
    """
    text = fact.statement.strip()
    value = fact.value.strip()
    if value and digits_of(value) and not mentions_detail(text, value) and len(value) <= 80:
        attribute = fact.attribute.strip()
        text = f"{text.rstrip('.')} ({attribute}: {value})." if attribute else f"{text} ({value})"
    return text


def _fact_relation_question(index: int) -> OneOf:
    """How the new fact relates to ``earlier[index]``. "unrelated" comes first:
    a judge that is unsure leans toward the first option, and should link nothing.

    "follows" keeps a later event apart from a new value: a second meeting does
    not replace the first one, while a moved deadline does replace the old date.
    """
    return OneOf(
        f"How does the statement in `new` relate to the one in `earlier[{index}]`?",
        {
            "unrelated": "They are about different things, or about different attributes "
            "of the same thing: a new detail or a related task.",
            "same": f"`new` repeats the value that `earlier[{index}]` gave, unchanged.",
            "follows": "`new` reports a later, separate event or step in the same matter: "
            "another meeting, the next milestone, a further action. What "
            f"`earlier[{index}]` reports still stands as it was.",
            "update": "`new` gives the present value of the very thing whose value "
            f"`earlier[{index}]` gave: the same deadline moved, the same measurement "
            "taken again, the same count grown, the same amount or choice changed. "
            "The earlier value is no longer the current one.",
        },
    )


_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DETAIL = re.compile(
    rf"{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?(?:, \d{{4}})?"  # March 29, April 6, 2024
    r"|[$€£]\s?\d(?:[\d,]*\d)?(?:\.\d+)?\s?[kKmM]?\b"  # $6,200
    r"|\d(?:[\d,]*\d)?(?:\.\d+)?\s?%"  # 25%
    r"|\d(?:[\d,]*\d)?(?:\.\d+)?(?:[-–]\d(?:[\d,]*\d)?(?:\.\d+)?)?"  # 165, 5-7, 2.3
    r"(?: ?(?:ms|s|sec|seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|"
    r"GB|MB|KB|TB|k|K|x))?\b"
)


def stated_details(text: str, *, limit: int = 12) -> list[str]:
    """The numbers, amounts and dates in a message, outside its code.

    Version numbers and other dotted identifiers (``2.3.1``, ``v0.6.2``) are
    left out: they name things, they are not values of them.
    """
    prose = _CODE.sub(" ", text)
    found: list[str] = []
    for match in _DETAIL.finditer(prose):
        detail = match.group(0).strip()
        before = prose[max(0, match.start() - 1) : match.start()]
        after = prose[match.end() : match.end() + 2]
        if before in (".", "v", "V") or re.match(r"\.\d", after):
            continue
        if not any(ch.isdigit() for ch in detail) or detail in found:
            continue
        found.append(detail)
    return found[:limit]


def digits_of(detail: str) -> list[str]:
    """The numbers in a detail, without thousands separators: ``$6,200`` gives ``6200``."""
    return re.findall(r"\d+(?:\.\d+)?", detail.replace(",", ""))


def mentions_detail(text: str, detail: str) -> bool:
    """Whether ``text`` contains every number of ``detail`` as a number of its own."""
    numbers = set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))
    wanted = digits_of(detail)
    return bool(wanted) and all(number in numbers for number in wanted)


#: Names that every statement contains and that therefore say nothing.
_UNINFORMATIVE_NAMES = frozenset({"user", "the user", "assistant", "the assistant"})


def entities_named_in_texts(
    texts: dict[str, str], names: dict[str, str], *, min_chars: int = 3
) -> list[tuple[str, str]]:
    """Which entities each text names: ``(text id, entity id)`` pairs.

    An entity is named where its name appears as whole words, ignoring case.
    Names are indexed by their first word, so each text is compared only with
    the names that could start at one of its words.
    """
    by_first_word: dict[str, list[tuple[str, str, re.Pattern[str]]]] = {}
    for entity_id, name in names.items():
        name = name.strip().lower()
        words = re.findall(r"\w+", name)
        if len(name) < min_chars or not words or name in _UNINFORMATIVE_NAMES:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
        by_first_word.setdefault(words[0], []).append((entity_id, name, pattern))
    pairs: list[tuple[str, str]] = []
    for text_id, text in texts.items():
        lowered = text.lower()
        for word in sorted(set(re.findall(r"\w+", lowered))):
            for entity_id, name, pattern in by_first_word.get(word, ()):
                if name in lowered and pattern.search(lowered):
                    pairs.append((text_id, entity_id))
    return pairs


def topic_spans(
    topic_start: Sequence[float | None],
    *,
    threshold: float = 0.5,
    shortest: int = 4,
    longest: int = 20,
) -> list[tuple[int, int]]:
    """Cut a conversation into stretches at its topic changes.

    ``topic_start[i]`` is the probability that message ``i`` opens a new topic
    (None for a message that was not judged, such as an assistant's reply). A
    stretch begins at a message whose probability is at least ``threshold``,
    provided the stretch before it is at least ``shortest`` messages long; a
    stretch longer than ``longest`` is cut into equal parts. Returns
    ``(first, last)`` message positions, covering every message.
    """
    count = len(topic_start)
    if count == 0:
        return []
    starts = [0]
    for position in range(1, count):
        probability = topic_start[position]
        if probability is not None and probability >= threshold:
            if position - starts[-1] >= shortest:
                starts.append(position)
    spans: list[tuple[int, int]] = []
    for start, stop in zip(starts, [*starts[1:], count], strict=True):
        length = stop - start
        parts = -(-length // longest)
        size = -(-length // parts)
        for first in range(start, stop, size):
            spans.append((first, min(first + size, stop) - 1))
    # A short tail joins the stretch before it.
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] + 1 < shortest:
        tail = spans.pop()
        spans[-1] = (spans[-1][0], tail[1])
    return spans


def _date_of(timestamp: str | None) -> str | None:
    """The calendar date of an ISO timestamp, ``YYYY-MM-DD``."""
    return timestamp[:10] if timestamp and len(timestamp) >= 10 else None


def _valid_date(value: str | None) -> str | None:
    """``value`` when it is a plausible ``YYYY-MM-DD`` date, else None."""
    if not value or len(value) != 10 or value[4] != "-" or value[7] != "-":
        return None
    year, month, day = value[:4], value[5:7], value[8:]
    if not (year.isdigit() and month.isdigit() and day.isdigit()):
        return None
    if not (1 <= int(month) <= 12 and 1 <= int(day) <= 31):
        return None
    return value
