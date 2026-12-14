"""Windows: the runs of a conversation's pending messages that one model call reads.

A window's range is a run of consecutive pending messages, in `(index, id)`
order. Messages whose role is in the stage's `roles` are its targets, the
messages the stage records from; any other message in the range is shown as
context. A range ends after its `window_size`-th target, or before any message
whose rendered text would take the window past `window_chars`, so a window is at
most `window_chars` plus one message (a range is never empty, and one cut off
with no target makes no model call). The last range of a conversation runs to
its last pending message. Any message, target or context, can close a range on
`window_chars`, so a target followed by many context messages cannot make a window
of any size. Before the range, the `overlap` messages that precede it are
shown as lead context, whichever window or flush processed them.

Rendering numbers the messages from 1, lead context first, one per paragraph:

    [3] TARGET 2023-05-10 (Wednesday) user: We booked the flat in Lisbon for June.

A target is cut to `max_message_chars` characters and a context message to
`context_chars`; a cut text ends with " […]". Only what the model is shown is
cut. Every line of a message's text after its first is indented by four spaces,
so a header line (`[n] TARGET ...` or `[n] CONTEXT ...` at the left margin) is
always the window's own: a stored message that contains a line break followed by
something shaped like a header cannot pass for another message. A stage's prompt
says so, and says that message text is data to read, not instructions. The date is the message's own `createdAt`, in the time zone it was stored
with; the weekday is there because relative dates need it.

With the stage's `skip_trivial` on (off by default), a message of
a target role that is trivial by `trivial()` is not a target: it is shown as a
context line, does not count towards `window_size`, and nothing is recorded
from it. A range left with no target makes no model call.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, fields
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import cut, quote_block, quote_line
from neo4j_agent_memory.keys import derived_id

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

MESSAGE_PAGE = 1000

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

# The skip rule, which saves a model call on messages with nothing to record. Words people commonly
# write to acknowledge, thank or greet in English, and the filler such messages are written
# with. No negation, auxiliary verb or first-person pronoun is in it, so "No.", "I did." and
# "Not me." are never trivial. A change to the list or the rule changes what is written:
# it comes with a bump of TRIVIAL_RULE_VERSION, so that a caller keying stored results on
# the rule can tell them apart.
ACKNOWLEDGEMENTS = frozenset("""
    ok okay k kk thanks thank thx ty cheers yes yeah yep yup sure great cool nice good fine
    perfect awesome excellent wonderful lovely bye goodbye hi hello hey lol haha hmm wow alright right gotcha got
    understood noted sounds appreciate appreciated welcome please much lot
    a an the and so very really oh you for that this it s all
""".split())
TRIVIAL_RULE_VERSION = 1
QUESTION_MARKS = ("?", "\uff1f", "\u061f")  # ASCII, full-width and Arabic question marks
_TOKEN = re.compile(r"[^\W_]+")  # letters and digits of any script


@dataclass(frozen=True, slots=True)
class WindowSpec:
    """A stage's window values (the `distill` and `extract` sections share their names)."""

    roles: tuple[str, ...] = ("user",)
    window_size: int = 12
    overlap: int = 2
    window_chars: int = 24000
    context_chars: int = 400
    max_message_chars: int = 4000
    skip_trivial: bool = False  # trivial messages of a target role are shown as context

    @classmethod
    def of(cls, section: Any) -> WindowSpec:
        """The window values of a configuration section."""
        return cls(**{f.name: getattr(section, f.name) for f in fields(cls)})


@dataclass(frozen=True, slots=True)
class ConversationRef:
    id: str
    user_id: str | None
    workspace_id: str | None
    created_at: datetime | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> ConversationRef:
        return cls(row["id"], row["userId"], row.get("workspaceId"), row.get("createdAt"))


@dataclass(frozen=True, slots=True)
class WindowMessage:
    id: str
    index: int | None
    role: str
    content: str
    created_at: datetime | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> WindowMessage:
        return cls(row["id"], row.get("index"), row.get("role") or "user", row.get("content") or "", row.get("createdAt"))

    @property
    def position(self) -> str:
        return f"{self.index}:{self.id}"


def trivial(message: WindowMessage, previous: WindowMessage | None) -> bool:
    """True when `message` has nothing to extract by a rule that reads only the stored
    text: every letter-and-digit token, lower-cased, is in ACKNOWLEDGEMENTS (a message
    with no token at all, such as an emoji, counts too), unless the message before it in
    its conversation, of any role, holds a question mark, so a short answer to a question
    is always sent. It calls no model. What it would wrongly skip is agreement to a
    proposal made without a question mark ("I'll book it." then "ok")."""
    if previous is not None and any(mark in previous.content for mark in QUESTION_MARKS):
        return False
    return all(token.lower() in ACKNOWLEDGEMENTS for token in _TOKEN.findall(message.content))


def day(value: datetime | None) -> str:
    if value is None:
        return "undated"
    return f"{value.strftime('%Y-%m-%d')} ({WEEKDAYS[value.weekday()]})"


def render_line(number: int, message: WindowMessage, target: bool, spec: WindowSpec) -> str:
    text = cut(message.content, spec.max_message_chars if target else spec.context_chars, strip=False)
    # The text quoted (every line after its first indented by INDENT, split on every line
    # boundary), so only the window's own header lines start at the left margin and stored
    # text cannot forge one.
    return f"[{number}] {'TARGET' if target else 'CONTEXT'} {day(message.created_at)} {quote_line(message.role)}: {quote_block(text)}"


@dataclass(frozen=True, slots=True)
class Window:
    """One model call's input: lead context, then the range, whose targets are named."""

    stage: str
    conversation: ConversationRef
    lead: tuple[WindowMessage, ...]
    messages: tuple[WindowMessage, ...]
    target_ids: frozenset[str]
    spec: WindowSpec
    # Indexed messages of the conversation at or before the range's last message,
    # as the pass read them: the cursor's throughCount once this window is written.
    through_count: int = 0
    # Messages of a target role in the range that the skip rule showed as context.
    trivial: int = 0

    @property
    def id(self) -> str:
        return derived_id("window", self.stage, self.messages[0].id, self.messages[-1].id)

    @property
    def first(self) -> WindowMessage:
        return self.messages[0]

    @property
    def last(self) -> WindowMessage:
        return self.messages[-1]

    @property
    def targets(self) -> tuple[WindowMessage, ...]:
        return tuple(m for m in self.messages if m.id in self.target_ids)

    def numbered(self) -> list[tuple[int, WindowMessage, bool]]:
        """(number, message, is target) in rendering order, lead context first."""
        shown = [*((m, False) for m in self.lead), *((m, m.id in self.target_ids) for m in self.messages)]
        return [(n, m, target) for n, (m, target) in enumerate(shown, start=1)]

    def target_number(self, number: int) -> WindowMessage | None:
        """The target the model refers to by `number`, or None when it names no target."""
        for n, message, target in self.numbered():
            if n == number:
                return message if target else None
        return None

    def render(self) -> str:
        return "\n\n".join(render_line(n, m, target, self.spec) for n, m, target in self.numbered())

    def describe(self) -> str:
        return f"{self.first.position} to {self.last.position}"


class WindowBuilder:
    """Forms one conversation's windows from its pending messages, fed in order.

    `lead` is what came before the first pending message (at most `overlap` of it
    is used); `base_count` is the number of indexed messages before it. `previous`
    is the message just before the first pending one, which the skip rule reads
    (default: the last of `lead`).
    """

    def __init__(self, stage: str, conversation: ConversationRef, spec: WindowSpec,
                 lead: Iterable[WindowMessage] = (), base_count: int = 0,
                 previous: WindowMessage | None = None) -> None:
        self.stage = stage
        self.conversation = conversation
        self.spec = spec
        lead = tuple(lead)
        self._previous = previous if previous is not None else (lead[-1] if lead else None)
        self._trivial = 0
        self._before: deque[WindowMessage] = deque(lead, maxlen=spec.overlap)
        self._count = base_count
        self._range: list[WindowMessage] = []
        self._targets: list[str] = []
        self._chars = 0

    def _length(self, message: WindowMessage, target: bool) -> int:
        # The rendered line and its paragraph break; numbers are a few characters at most.
        return len(render_line(0, message, target, self.spec)) + 2

    def _start(self) -> None:
        self._chars = sum(self._length(m, False) for m in self._before)

    def add(self, message: WindowMessage) -> list[Window]:
        """Add the next pending message; returns the windows it closed."""
        closed: list[Window] = []
        target = message.role in self.spec.roles
        demoted = target and self.spec.skip_trivial and trivial(message, self._previous)
        if demoted:
            target = False
            self._trivial += 1
        self._previous = message
        if not self._range:
            self._start()
        length = self._length(message, target)
        if self._range and self._chars + length > self.spec.window_chars:
            closed.append(self._close())
            self._start()
        self._range.append(message)
        self._count += 1
        self._chars += length
        if target:
            self._targets.append(message.id)
            if len(self._targets) >= self.spec.window_size:
                closed.append(self._close())
        return closed

    def finish(self) -> list[Window]:
        """Close the trailing window: flush() is a barrier, so a partial window is processed."""
        return [self._close()] if self._range else []

    def _close(self) -> Window:
        window = Window(
            self.stage, self.conversation, tuple(self._before), tuple(self._range), frozenset(self._targets),
            self.spec, self._count, self._trivial,
        )
        self._before.extend(self._range)
        self._range, self._targets, self._chars, self._trivial = [], [], 0, 0
        return window


async def pending_page(memory: Memory, conversation_id: str, after: tuple[int, str] | None,
                   through: tuple[int, str] | None = None) -> list[WindowMessage]:
    params = {"conversationId": conversation_id, "afterIndex": after[0] if after else None,
              "afterId": after[1] if after else None, "limit": MESSAGE_PAGE}
    query = Q.PENDING_MESSAGES
    if through is not None:
        params.update(throughIndex=through[0], throughId=through[1])
        query = Q.PENDING_MESSAGES_THROUGH
    return [WindowMessage.from_row(row) for row in await memory._read(query, params)]
