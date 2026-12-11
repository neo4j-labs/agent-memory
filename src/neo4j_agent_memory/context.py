"""Context assembly (DESIGN.md 8.2): what `Memory.context()` returns.

One section so far, Excerpts: raw messages with their dates. How it is built,
every step set by the `context` section of MemoryConfig:

1. The message legs of `search` run at the scope, each to `leg_depth` hits.
   The fulltext leg asks its index for `leg_depth * search.fulltext_overfetch`
   rows; at `fulltext_weight` 0 it does not run.
2. The legs are fused: `interleave` is `search()`'s own merge, `rrf` is
   reciprocal rank fusion with the fulltext leg weighted by `fulltext_weight`.
3. The fused list is walked in rank order, at most `max_items` messages. With
   excerpts on, the first `whole_top` are kept whole if they fit the budget;
   after them a message longer than its role's excerpt length
   (`user_excerpt_chars`, `assistant_excerpt_chars`) is cut to the window that
   holds the most distinct query terms (`excerpt`). The walk stops at the
   first message that would take the rendered context past `token_budget`.
4. The chosen messages are rendered oldest first, each as
   `[YYYY-MM-DD] role: content`, separated by blank lines.

The order is the message's own: its `createdAt`, then its conversation, then
its `index` within the conversation, then its id. `Conversation.createdAt` is
when the conversation was first written, not when it was held, so it is never
used. Two conversations whose messages carry the same time are kept apart (by
conversation id), not interleaved.

No model is called beyond the query embedding. With every value at its
default the Excerpts section holds exactly the top 20 hits of
`search(query, scope, kinds=["message"], k=20)`, whole, oldest first.

Two more sections, each off by default, draw on the same `_Budget`:

- **Guidance** (`context.guidance`, ADR 0065): the fixed note `GUIDANCE`, or
  `GUIDANCE_WITHOUT_DISAGREEMENT` with `context.guidance_disagreement` off,
  first, when the context holds anything else.
- **Timeline** (`context.timeline`): the user's own turns that best match the
  query, a few from each conversation, in conversation order, before the
  excerpts. The vector leg runs once, to `timeline_pool` hits; the excerpts
  use its first `leg_depth`. A user turn enters when it is in the pool's fused
  top `leg_depth` or its vector score is at least `timeline_floor` times the
  pool's best. Each conversation keeps its `timeline_per_session` best by
  fused rank (RRF over the pool, whatever `fusion` is); they are taken round by
  round (every conversation's best, then every conversation's second, ...)
  while they fit both the budget and `timeline_share` of it, each cut to the
  head of `timeline_chars` characters. With no budget there is no share, and
  every selected turn enters, as every fused hit does in the excerpts when
  `max_items` is None. Turns in the timeline are left out of the excerpts; the
  excerpts' `whole_top` still counts them by their fused rank.

Conversations are ordered by their earliest message's time, then by
`Conversation.createdAt` (when it was written) only to break a tie, then id
(`CONVERSATION_STARTS`); "session N" is a conversation's place in that order
among all of the scope user's conversations, and "turn M" a message's `index`
plus one. Timeline lines, and excerpts with `context.session_labels`, are
rendered `[YYYY-MM-DD, session N, turn M] role: content`.

Three sections read what the write path stores, each off by default, each
within its share of the same `_Budget` (no share without a budget), and each
filled in the order it is rendered, before the excerpts take the rest:

- **Instructions** (`context.instructions`): the scope user's standing
  instructions and preferences (`Statement:Preference` of a kind in
  `instructions_kinds`), whatever the query; repeats as one line, the kinds in
  priority order and newest first while they fit, shown oldest first.
- **Statements** (`context.statements`):
  statements matching the query, from vector and fulltext legs over
  `Statement` fused as the excerpts' legs are, each with when it was said, its
  kind and the event date distillation resolved; shown oldest first.
- **Entities** (`context.entities`): the
  entities the query names (a name or alias occurring in the query's words, the
  candidates from the entity fulltext index), then those the first
  `entities_from_hits` message hits and the shown statements mention, read
  through tombstones to the live entity, each with its type, relations and the
  statements about it. `context.entity_leg` adds the messages and statements
  linked to the entities the query names as one more fused leg, `entity`.

A statement line's sources are the statement's id and then its source
messages'; an entity line's, the entity's id and then the statements it shows
(ADR 0085). Rendered in DESIGN.md 8.2's order: Guidance,
Instructions, Traces, Statements, Timeline, Contradictions, Entities,
Paths, Communities, Outline, Excerpts. With nothing distilled
or extracted these sections render nothing and call no model.

The graph legs (`graph_legs`, imported only when one of their values is on): a
second round of fusion adds the `community`, `spread` and `pagerank` legs built
from the first round's hits, and a Communities section of community summaries,
for a query the router judges broad, renders after Entities and before Excerpts.

- **Traces** (`context.traces`):
  the scope user's completed reasoning traces most similar to the query (vector and
  fulltext legs over the task), successful
  ones first, then those with no recorded outcome, each on one line with its task, the
  steps that mattered with their tool calls, the tools used and the outcome, within a
  share of the budget; a failed one at most as a one-line warning after them. A line's
  kind is `trace`, its sources the trace's id and then the steps it shows (ADR 0097).
  The read, order and rendering are `trace_lines`, which `Memory.recall_traces` shares
  (ADR 0143). With `outcome.enabled` (ADR 0144) a trace with no recorded outcome is
  ordered by the verdict the outcome stage judged, and its line says a model judged it.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import collapse, quote_block, quote_line
from neo4j_agent_memory._render import (
    Statement, dated, entity_head, is_user, newest, relation_text, said_order, sentence,
)
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.config import ContextConfig
from neo4j_agent_memory.keys import normalise_name
from neo4j_agent_memory.model_calls import estimate_tokens
from neo4j_agent_memory.models import Context, ContextLine, ContextSection, Hit, LegReport, Message
from neo4j_agent_memory.schema.v1 import NAMS_FALLBACK_RELATION
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.search import (
    FULLTEXT, NO_TERMS, VECTOR, _interleaved_ids, _used, forgetting_reports, fulltext_leg, interleave, lookup_fetch,
    query_embedding, reciprocal_rank_fusion, run_legs,
)

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

EXCERPTS = "excerpts"
TIMELINE = "timeline"
GUIDANCE_SECTION = "guidance"
INSTRUCTIONS = "instructions"
STATEMENTS = "statements"
ENTITIES = "entities"
ENTITY = "entity"  # the entity-anchored leg, and the kind of an entity's line
STATEMENT = "statement"  # the internal search kind over every statement, and a statement line's kind
ELLIPSIS = "…"

# The Guidance section's text: fixed, general, not varied by the query (ADR 0065).
# It describes how this module renders a context and how to treat later and
# disagreeing statements; it names no task, question type or scoring criterion,
# so it holds for any reader of the context. A change to it is checked against
# ADR 0065. Every sentence must stay true of what `assemble` renders. The first
# says the lines run "in the order they were said within each section", which
# also holds where a caller gives the messages an order of its own (ADR 0066).
_GUIDANCE_FIRST = (
    "Each memory below is a past message or an excerpt of one (… marks a cut), with its date and speaker, "
    "in the order they were said within each section."
)
REPLACES = "A later statement by the user replaces an earlier one it changes."
_GUIDANCE_ARRANGEMENT = _GUIDANCE_FIRST + " " + REPLACES
_GUIDANCE_DISAGREEMENT = (
    "If memories disagree and neither replaces the other, point out the disagreement rather than silently picking one."
)
# The note with its third sentence (`context.guidance_disagreement`, the default)
# and without it.
GUIDANCE = _GUIDANCE_ARRANGEMENT + " " + _GUIDANCE_DISAGREEMENT
GUIDANCE_WITHOUT_DISAGREEMENT = _GUIDANCE_ARRANGEMENT


DISAGREEMENT = _GUIDANCE_DISAGREEMENT


def guidance_note(config: ContextConfig) -> str:
    """The Guidance section's text for this configuration."""
    return GUIDANCE if config.guidance_disagreement else GUIDANCE_WITHOUT_DISAGREEMENT


# The composed note (`context.guidance_compose`, ADR 0065): each sentence is general and true of
# what `assemble` renders. One fixed sentence per kind of section present,
# naming its lines by how they look (the rendered context has no headings), then the two rules.
# Nothing varies by the query.
NOTE_INSTRUCTIONS = (
    'The first lines below, each with a kind such as "instruction" or "preference" and most with a date, '
    "are the user's standing instructions and preferences, included whatever is asked."
)
NOTE_TRACES = (
    'A line beginning "Past run" describes an earlier run of a similar task: the steps taken, the tools called '
    'and, where it was recorded, how the run ended; a line beginning "Warning" describes a similar run that failed.'
)
NOTE_STATEMENTS = (
    'A line with a kind such as "fact" or "decision" before a colon is a statement the memory holds; a date in '
    'brackets before it, where one is known, is when it was said or recorded, and "event date" or "takes effect" '
    "after it gives the date it concerns; these lines are in the order they were said."
)
NOTE_CONTRADICTIONS = (
    'A line containing "It disagrees with:" pairs two statements that disagree, the earlier one first; '
    "neither has been replaced by a later statement."
)
NOTE_ENTITIES = (
    "A line that starts with a name and then brackets holding its type, where one is known, and any other names, "
    'such as "(person)", tells what the memory holds about that person, place or thing, such as what it is, its '
    "relations and facts about it; these lines are in order of relevance, not of time."
)
# The Paths section, the connecting paths between entities (`context.paths`; section and line
# kind under ADR 0106), so
# that a composed note has a sentence for every section `assemble` renders.
NOTE_PATHS = (
    'A line beginning "[path]" shows how two people, places or things the memory holds are connected, '
    "one relation after another; it is undated."
)
NOTE_COMMUNITIES = (
    'A line beginning "[topic]" summarizes a group of related people, places and things the memory holds, '
    "and names some of them; it is undated."
)
# The last clause says how `summaries.section` orders the lines (grouped by label in
# `context.outline_kinds` order, oldest first within each), not how they are chosen (by relevance).
NOTE_OUTLINE = (
    'A line that starts with a date, a span of dates or "undated" in brackets, then "conversation summary", '
    '"part of a conversation", "period summary" or "recurring", summarizes past conversations; these lines are '
    "grouped by that label and run oldest first within each group."
)
NOTE_MESSAGES = (
    'A line with a date and then a speaker, such as "user" or "assistant", is a past message or an excerpt of '
    "one (… marks a cut); those that do not name a session are in the order they were said."
)
NOTE_LABELS = (
    "Where a line names a session and a turn, sessions are numbered in the order they began and turns in the "
    "order they were said within a session."
)
# Two line marks, each only while a rendered line carries it: the replaced mark (`supersession.Replaced
# .mark`, on statement lines and an entity line's facts) and the archived mark
# (`retention.MARK`, ADR 0112). Whether a line carries one is decided from what was marked, not
# from any line's text.
NOTE_REPLACED = (
    'A statement or fact followed by "(replaced on …)" or "(replaced)" was replaced by a later one, said on the '
    "date given where there is one."
)
# With "flag" the later statement is not brought in for a marked one, so the note says it may be
# missing; "mark" keeps NOTE_REPLACED.
NOTE_REPLACED_FLAG = NOTE_REPLACED[:-1] + "; the later one is shown only if it was retrieved on its own."
NOTE_ARCHIVED = 'A statement or message followed by "(archived)" is one the memory has set aside but still holds.'
# ADR 0147's timeline mark (`context.timeline_outcomes`), sent only while a rendered line carries it,
# as decided from the sessions the timeline marked; general wording, held to ADR 0065's rule that
# the note names no task, question type or scoring criterion.
NOTE_OUTCOMES = (
    'A timeline line followed by "(… what the user wanted was done, as judged by a model)" or '
    '"(… was not fully done, …)" reports whether the user\'s request in that session was accomplished, as a '
    "model judged it; it says nothing about whether what was said there is true."
)
REPLACED_MARK, ARCHIVED_MARK, OUTCOME_MARK = "replaced", "archived", "outcome"
# In this order in the note (not the order the sections render in).
_NOTE_ORDER = (("instructions", NOTE_INSTRUCTIONS), ("traces", NOTE_TRACES), ("statements", NOTE_STATEMENTS),
               ("contradictions", NOTE_CONTRADICTIONS), ("entities", NOTE_ENTITIES), ("paths", NOTE_PATHS),
               ("communities", NOTE_COMMUNITIES), ("outline", NOTE_OUTLINE))


def composed_note(kinds: Any, config: ContextConfig, marks: Any = ()) -> str:
    """The note for a context holding sections of these kinds (their names) and lines with these
    marks (`REPLACED_MARK`, `ARCHIVED_MARK`). A context of Excerpts alone, or of nothing, gets the
    existing note, `guidance_note(config)`, which has no sentence for either mark."""
    kinds = set(kinds)
    if kinds <= {EXCERPTS}:
        return guidance_note(config)
    parts = [text for kind, text in _NOTE_ORDER if kind in kinds]
    if EXCERPTS in kinds or TIMELINE in kinds:
        parts.append(NOTE_MESSAGES)
    if TIMELINE in kinds or (EXCERPTS in kinds and config.session_labels):
        parts.append(NOTE_LABELS)
    if REPLACED_MARK in marks:
        flagged = "flag" in (config.statements_superseded, config.instructions_superseded)
        parts.append(NOTE_REPLACED_FLAG if flagged else NOTE_REPLACED)
    if ARCHIVED_MARK in marks:
        parts.append(NOTE_ARCHIVED)
    if OUTCOME_MARK in marks:
        parts.append(NOTE_OUTCOMES)
    parts.append(REPLACES)
    if config.guidance_disagreement:
        parts.append(DISAGREEMENT)
    return " ".join(parts)


def _marks_shown(sections: Any, marks: Mapping[str, str], fact_marks: set[str], view: Any) -> set[str]:
    """The line marks the rendered sections carry: the replaced mark on a statement line (its
    first source among `marks`) or an entity line's fact (`fact_marks`), and, with a retention view
    under "include", the archived mark. From what was marked, not from any line's text."""
    shown = set()
    for section in sections:
        if section is None:
            continue
        for line in section.lines:
            if line.kind == STATEMENT and line.sources and marks.get(line.sources[0]):
                shown.add(REPLACED_MARK)
    if fact_marks:
        shown.add(REPLACED_MARK)
    if view is not None and view.archived_shown([s for s in sections if s is not None]):
        shown.add(ARCHIVED_MARK)
    return shown


def _possible_marks(config: ContextConfig) -> set[str]:
    """Every line mark this configuration can render, for the note's upper bound."""
    marks = set()
    if {"mark", "flag"} & {config.statements_superseded, config.instructions_superseded, config.entities_superseded}:
        marks.add(REPLACED_MARK)
    if config.retention == "include":
        marks.add(ARCHIVED_MARK)
    if config.timeline and config.timeline_outcomes:
        marks.add(OUTCOME_MARK)
    return marks


def _possible_kinds(config: ContextConfig) -> set[str]:
    """Every kind of section this configuration can render, for the note's upper bound."""
    kinds = {EXCERPTS}
    for kind, on in (("instructions", config.instructions), ("traces", config.traces),
                     ("statements", config.statements), (TIMELINE, config.timeline),
                     ("contradictions", config.contradictions and (config.instructions or config.statements)),
                     ("entities", config.entities), ("paths", config.paths), ("communities", config.communities),
                     ("outline", config.outline)):
        if on:
            kinds.add(kind)
    return kinds

# A small, fixed list of English function words, left out of the query terms
# an excerpt window is chosen by. The single letters are contraction tails
# ("it's", "don't", "I'll").
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being below between
    both but by can could did do does doing down during each few for from further had has have having he her
    here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
    now of off on once only or other our ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your yours yourself yourselves
    s t d m ll re ve
    """.split()
)

_TOKEN = re.compile(r"[^\W_]+")  # letters and digits of any script
_SLACK = 0.15  # a cut moves to a paragraph or line boundary at most this share of the excerpt length away


def query_terms(query: str) -> frozenset[str]:
    """The lowercased letter-and-digit tokens of the query that are not stopwords."""
    return frozenset(token.lower() for token in _TOKEN.findall(query)) - STOPWORDS


def excerpt(text: str, limit: int, terms: Iterable[str]) -> tuple[str, bool]:
    """`text`, or when it is longer than `limit` characters, the window of at
    most `limit` characters holding the most distinct `terms` (the earliest such
    window; the head when no term occurs), with an ellipsis marking each cut.
    Returns the text and whether it was cut.

    A cut falls on a paragraph or line boundary when one lies within 15% of
    `limit`, and otherwise between words, but never where it would drop a term
    the best window holds: moving the start back to a boundary moves the end
    back with it, so both moves stop short of the window's terms."""
    if len(text) <= limit:
        return text, False
    slack = int(limit * _SLACK)
    found = _occurrences(text, frozenset(terms))
    start = _best_start(found, limit)
    need = _reach(found, start, limit)  # the excerpt must run at least to here to keep the window's terms
    floor = max(0, need - limit)  # the earliest start whose excerpt still reaches `need`
    if start <= slack and floor == 0:
        start = 0
    else:
        start = _snap_start(text, start, max(floor, start - slack))
    end = min(len(text), start + limit)
    if end < len(text):
        end = _snap_end(text, start, end, slack, limit, need)
    body = text[start:end].strip()
    return f"{ELLIPSIS + ' ' if start > 0 else ''}{body}{' ' + ELLIPSIS if end < len(text) else ''}", True


def _occurrences(text: str, terms: frozenset[str]) -> list[tuple[int, int, str]]:
    """Each occurrence of a term in `text`: its start, its end and the term."""
    if not terms:
        return []
    found = [(m.start(), m.end(), m.group().lower()) for m in _TOKEN.finditer(text)]
    return [hit for hit in found if hit[2] in terms]


def _reach(found: Sequence[tuple[int, int, str]], start: int, limit: int) -> int:
    """How far a cut starting at `start` must run to keep every distinct term of
    the window `[start, start + limit)`: the end of the latest first occurrence."""
    first: dict[str, int] = {}
    for at, end, term in found:
        if at >= start and end <= start + limit:
            first.setdefault(term, end)
    return max(first.values(), default=start)


def _best_start(found: Sequence[tuple[int, int, str]], limit: int) -> int:
    """Where the window with the most distinct terms starts: at a term's first
    character (any best window can be moved right to start at its first term)."""
    if not found:
        return 0
    counts: dict[str, int] = {}
    best_start, best = 0, 0
    j = 0
    for i, (start, _, _) in enumerate(found):
        if j < i:
            j = i  # occurrence i - 1 did not fit a window on its own; nothing is counted
        while j < len(found) and found[j][1] <= start + limit:
            counts[found[j][2]] = counts.get(found[j][2], 0) + 1
            j += 1
        if len(counts) > best:
            best_start, best = start, len(counts)
        if i < j:  # occurrence i was counted; the next window starts after it
            term = found[i][2]
            counts[term] -= 1
            if not counts[term]:
                del counts[term]
    return best_start


def _snap_start(text: str, start: int, lo: int) -> int:
    """The latest paragraph or line start in `[lo, start]`, else `start`."""
    paragraph = text.rfind("\n\n", lo, start)
    if paragraph != -1:
        return paragraph + 2
    line = text.rfind("\n", lo, start)
    return line + 1 if line != -1 else start  # `start` is a token's first character


def _snap_end(text: str, start: int, end: int, slack: int, limit: int, need: int) -> int:
    """The latest paragraph or line break in `[end - slack, end]`, else the latest
    space; never before `need`, so no term of the window is cut off."""
    lo = max(start + 1, end - slack, need)
    paragraph = text.rfind("\n\n", lo, end)
    if paragraph != -1:
        return paragraph
    line = text.rfind("\n", lo, end)
    if line != -1:
        return line
    if text[end].isspace() or text[end - 1].isspace():
        return end
    for i in range(end - 1, max(start + limit // 2, need - 1), -1):
        if text[i].isspace():
            return i
    return end  # one word longer than half the excerpt: cut inside it


def render_message(message: Message, content: str | None = None) -> str:
    """How a message appears in the context: `[YYYY-MM-DD] role: content`, the content
    quoted (`quote_block`: every line after its first indented)."""
    text = message.content if content is None else content
    return f"[{message.created_at.strftime('%Y-%m-%d')}] {quote_line(message.role)}: {quote_block(text)}"


def render_labelled(message: Message, content: str | None = None, session: int | None = None) -> str:
    """A message with its conversation's ordinal and its place in it:
    `[YYYY-MM-DD, session N, turn M] role: content`. A part that is not known
    (no ordinal, no stored index) is left out."""
    text = message.content if content is None else content
    parts = [message.created_at.strftime("%Y-%m-%d")]
    if session is not None:
        parts.append(f"session {session}")
    if message.index is not None:
        parts.append(f"turn {message.index + 1}")
    return f"[{', '.join(parts)}] {quote_line(message.role)}: {quote_block(text)}"


def message_order(message: Message) -> tuple[datetime, str, int, str]:
    """When the message was said, then its conversation, then its place in it."""
    return (message.created_at, message.conversation_id, -1 if message.index is None else message.index, message.id)


class _Sessions:
    """The scope user's conversations in order (`CONVERSATION_STARTS`): by
    their earliest message's time, then when each was written, then id."""

    def __init__(self, rows: Sequence[dict]) -> None:
        def key(row: dict) -> tuple:
            created = row.get("createdAt")
            return (row["startedAt"], created is None, created or row["startedAt"], row["id"])

        ordered = sorted((row for row in rows if row.get("startedAt") is not None), key=key)
        self._rank = {row["id"]: n for n, row in enumerate(ordered)}

    def ids(self) -> list[str]:
        return list(self._rank)

    def ordinal(self, message: Message) -> int | None:
        """The message's conversation's place among the user's, from 1."""
        n = self._rank.get(message.conversation_id)
        return None if n is None else n + 1

    def order(self, message: Message) -> tuple:
        """Conversation order, then the message's own order within it."""
        n = self._rank.get(message.conversation_id, len(self._rank))
        return (n, message.conversation_id, message.created_at, -1 if message.index is None else message.index, message.id)


async def _sessions(memory: Memory, scope: Scope) -> _Sessions:
    return _Sessions(await memory.store.read(Q.CONVERSATION_STARTS, {"userId": scope.params()["userId"]}))


class _Budget:
    """The context's text as pieces are added, each separated from the one
    before by a blank line, against a budget in estimated tokens. The estimate
    depends only on the length, so it is `estimate_tokens` of the final text
    whatever order the pieces are rendered in."""

    def __init__(self, tokens: int | None) -> None:
        self.tokens = tokens
        self.chars = 0
        self.pieces = 0
        self.reserved = 0  # characters kept back for a later section (`context.excerpts_share`)

    def fits(self, piece: str) -> bool:
        if self.tokens is None:
            return True
        chars = self.chars + self.reserved + len(piece) + (2 if self.pieces else 0)
        return estimate_tokens(" " * chars) <= self.tokens

    def take(self, piece: str) -> None:
        self.chars += len(piece) + (2 if self.pieces else 0)
        self.pieces += 1

    def give(self, piece: str) -> None:
        """The inverse of `take`, for a piece taken earlier (also with no budget)."""
        self.pieces -= 1
        self.chars -= len(piece) + (2 if self.pieces else 0)


def _excerpts(ranked: Sequence[Hit], config: ContextConfig, terms: frozenset[str], budget: _Budget,
              skip: frozenset[str] = frozenset(), sessions: _Sessions | None = None,
              mark: Any = None) -> ContextSection:
    """`skip`: messages another section already shows. `sessions`: label each line
    with its conversation's ordinal and its turn (`context.session_labels`). `mark`: what a
    message's line ends with (`context.retention = "include"`)."""
    if sessions is None:
        plain = render_message
    else:
        def plain(message: Message, content: str | None = None) -> str:
            return render_labelled(message, content, sessions.ordinal(message))

    def render(message: Message, content: str | None = None) -> str:
        return plain(message, content) + (mark(message.id) if mark is not None else "")
    chosen: list[tuple[Message, ContextLine]] = []
    for rank, hit in enumerate(ranked):
        if config.max_items is not None and len(chosen) >= config.max_items:
            break
        message: Message = hit.item  # type: ignore[assignment]
        if message.id in skip:
            continue
        limit = config.user_excerpt_chars if message.role == "user" else config.assistant_excerpt_chars
        whole = render(message)
        if limit is None or rank < config.whole_top:
            if budget.fits(whole):
                budget.take(whole)
                chosen.append((message, ContextLine(whole, (message.id,))))
                continue
            if limit is None:
                break
        content, cut = excerpt(message.content, limit, terms)
        line = render(message, content) if cut else whole
        if not budget.fits(line):
            break
        budget.take(line)
        chosen.append((message, ContextLine(line, (message.id,), whole=not cut)))
    chosen.sort(key=lambda pair: message_order(pair[0]))
    return ContextSection(EXCERPTS, tuple(line for _, line in chosen))


def outcome_mark(session: int | None, verdict: str) -> str:
    """ADR 0147: what the first shown timeline line of a past session ends with. It describes whether
    the user's request in that session was accomplished, never the reliability of what was said."""
    where = f"session {session}" if session is not None else "an earlier session"
    # "Failed" also covers a request done in part (outcome-v1's rule 3), so "not fully done".
    done = "was done" if verdict == "succeeded" else "was not fully done"
    return f" ({where}: what the user wanted {done}, as judged by a model)"


async def session_outcomes(memory: Memory, scope: Scope, sessions: _Sessions) -> dict[str, str]:
    """ADR 0147: the judged outcome (`succeeded` or `failed`) of each of the scope user's past
    sessions, a conversation other than the scope's, whose judgement is current; read only with
    `context.timeline_outcomes` on."""
    ids = sorted(cid for cid in sessions.ids() if cid != scope.conversation_id)
    if not ids:
        return {}
    rows = await memory.store.read(Q.CONVERSATION_JUDGEMENTS, {"ids": ids, "roles": list(memory.config.outcome.roles)})
    return {row["id"]: row["verdict"] for row in rows if row["current"] and row["verdict"] in ("succeeded", "failed")}


def _timeline(legs: Sequence[tuple[str, list[dict]]], config: ContextConfig, budget: _Budget,
              sessions: _Sessions, mark: Any = None, outcomes: Mapping[str, str] | None = None,
              marked: set[str] | None = None) -> ContextSection:
    """The Timeline section (module docstring), from the full-depth legs. `outcomes`: a past
    session's judged outcome, ending the session's first shown line (ADR 0147); its characters are
    counted when the session's first line is taken, and a mark that does not fit is left out while
    the line is kept. `marked` collects the sessions marked, for the composed note."""
    pool = reciprocal_rank_fusion("message", list(legs), config.rrf_k, {FULLTEXT: config.fulltext_weight})
    best = max((hit.scores[VECTOR] for hit in pool if VECTOR in hit.scores), default=None)
    groups: dict[str, list[tuple[int, Message]]] = {}
    for rank, hit in enumerate(pool):
        message: Message = hit.item  # type: ignore[assignment]
        if message.role != "user":
            continue
        score = hit.scores.get(VECTOR)
        if rank >= config.leg_depth and (score is None or best is None or score < config.timeline_floor * best):
            continue
        group = groups.setdefault(message.conversation_id, [])
        if len(group) < config.timeline_per_session:
            group.append((rank, message))
    # Round by round: every conversation's best turn, by fused rank, then every second best, ...
    queue = sorted((round_, rank, message) for group in groups.values()
                   for round_, (rank, message) in enumerate(group))
    share = _Budget(None if budget.tokens is None else max(1, int(budget.tokens * config.timeline_share)))
    chosen: list[tuple[Message, ContextLine]] = []
    tagged: dict[str, str] = {}  # session -> its mark, counted against the budgets already
    for _, _, message in queue:
        content, cut = excerpt(message.content, config.timeline_chars, ())
        line = render_labelled(message, content, sessions.ordinal(message)) + (mark(message.id) if mark else "")
        verdict = outcomes.get(message.conversation_id) if outcomes else None
        if verdict is not None and message.conversation_id not in tagged:
            tag = outcome_mark(sessions.ordinal(message), verdict)
            if budget.fits(line + tag) and share.fits(line + tag):
                budget.take(line + tag)
                share.take(line + tag)
                tagged[message.conversation_id] = tag
                chosen.append((message, ContextLine(line, (message.id,), whole=not cut)))
                continue
        if not (budget.fits(line) and share.fits(line)):
            break
        budget.take(line)
        share.take(line)
        chosen.append((message, ContextLine(line, (message.id,), whole=not cut)))
    chosen.sort(key=lambda pair: sessions.order(pair[0]))
    if tagged:  # each mark on its session's first line as shown, whichever line paid for it
        lines, done = [], set()
        for message, line in chosen:
            tag = tagged.get(message.conversation_id)
            if tag is not None and message.conversation_id not in done:
                done.add(message.conversation_id)
                line = ContextLine(line.text + tag, line.sources, kind=line.kind, whole=line.whole)
            lines.append(line)
        if marked is not None:
            marked.update(done)
        return ContextSection(TIMELINE, tuple(lines))
    return ContextSection(TIMELINE, tuple(line for _, line in chosen))


# --- Sections over what the write path stores -------------------------------------------


def render_statement(statement: Statement) -> str:
    """`[YYYY-MM-DD] kind: text`: the date it was said, then the date it is about
    when distillation resolved one; a preference or instruction with its category."""
    label = str(statement.kind)
    if statement.category and statement.kind in ("preference", "instruction", "rule"):
        label += f" ({statement.category})"
    return dated(statement, statement.text, label) + statement.mark


def _share(budget: _Budget, share: float) -> _Budget:
    return _Budget(None if budget.tokens is None else max(1, int(budget.tokens * share)))


async def _read(memory: Memory, cypher: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    return await memory.store.read(cypher, _used(cypher, params))


OUTLINE_LEG = "outline"  # the Outline's summary-anchored message leg


def _fuse(kind: str, legs: Sequence[tuple[str, list[dict]]], config: ContextConfig) -> list[Hit]:
    """The excerpts' fusion, for any kind; the entity leg weighs `entity_leg_weight` in RRF,
    the outline leg `outline_leg_weight`."""
    if config.fusion == "rrf":
        return reciprocal_rank_fusion(kind, list(legs), config.rrf_k,
                                      {FULLTEXT: config.fulltext_weight, ENTITY: config.entity_leg_weight,
                                       OUTLINE_LEG: config.outline_leg_weight,
                                       "community": config.community_leg_weight, "spread": config.spread_leg_weight,
                                       "pagerank": config.pagerank_leg_weight, "salience": config.salience_weight,
                                       "structural": config.structural_leg_weight,
                                       "structural_feature": config.structural_feature_weight,
                                       "path": config.path_leg_weight, "betweenness": config.betweenness_weight})
    return interleave(kind, list(legs), sum(len(rows) for _, rows in legs))


STANDING_SCAN_ROWS = 2000  # rows of one kind `context.instructions_complete` reads at most


async def _all_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return rows


async def _standing_rows(memory: Memory, scope: Scope, config: ContextConfig, keep: Any,
                         reports: list[LegReport] | None) -> list[dict[str, Any]]:
    """`context.instructions_complete`: the first read,
    then, kind by kind in priority order while the distinct statements of that kind and the
    kinds before it number fewer than `instructions_max`, further pages of the kind past the
    first read's last row (only when the first read was full), then its statements with no
    saidAt. `keep` filters each page (the reconciled block's "hide"). Rows in reading order."""
    limit = 4 * config.instructions_max
    params = {**scope.params(), "kinds": list(config.instructions_kinds), "limit": limit}
    first = await _read(memory, Q.for_user(scope, user=Q.STANDING_STATEMENTS_USER, shared=Q.STANDING_STATEMENTS_SHARED),
                        params)
    out = list(await keep(first))
    keys: dict[str, set] = {}

    def note(page: Sequence[Mapping[str, Any]]) -> None:
        for row in page:
            statement = Statement.of(row)
            if statement.text and statement.kind in config.instructions_kinds:
                keys.setdefault(statement.kind, set()).add(statement.key)

    note(out)
    dated_page = Q.for_user(scope, user=Q.STANDING_KIND_PAGE_USER, shared=Q.STANDING_KIND_PAGE_SHARED)
    undated = Q.for_user(scope, user=Q.STANDING_UNDATED_PAGE_USER, shared=Q.STANDING_UNDATED_PAGE_SHARED)
    before = 0
    for kind in config.instructions_kinds:
        def short() -> bool:
            return before + len(keys.get(kind, ())) < config.instructions_max

        read, stopped = 0, False
        if len(first) == limit and short():
            after = first[-1]
            while short():
                page = await _read(memory, dated_page, {**scope.params(), "kind": kind, "afterSaidAt": after["saidAt"],
                                                   "afterId": after["id"], "limit": limit})
                read += len(page)
                kept = list(await keep(page))
                out += kept
                note(kept)
                if len(page) < limit:
                    break
                after = page[-1]
                if read >= STANDING_SCAN_ROWS:
                    stopped = True
                    break
        after_id = None
        while not stopped and short():
            page = await _read(memory, undated, {**scope.params(), "kind": kind, "afterId": after_id, "limit": limit})
            read += len(page)
            kept = list(await keep(page))
            out += kept
            note(kept)
            if len(page) < limit:
                break
            after_id = page[-1]["id"]
            if read >= STANDING_SCAN_ROWS:
                stopped = True
        if stopped and reports is not None:
            reports.append(LegReport("instruction", "standing", "ran", read,
                                     reason=f"read stopped at {STANDING_SCAN_ROWS} rows of kind {kind}"))
        before += len(keys.get(kind, ()))
    return out


async def _instructions(memory: Memory, scope: Scope, config: ContextConfig, budget: _Budget,
                        reports: list[LegReport] | None = None, view: Any = None) -> list[Statement]:
    """The always-on block's statements, oldest first.
    `view`: the retention states (archived rows left out or marked)."""
    if config.instructions_complete:
        keep = _all_rows if view is None else (lambda page: view.keep_rows(STATEMENT, page))
        rows = await _standing_rows(memory, scope, config, keep, reports)
    else:
        cypher = Q.for_user(scope, user=Q.STANDING_STATEMENTS_USER, shared=Q.STANDING_STATEMENTS_SHARED)
        rows = await _read(memory, cypher, {**scope.params(), "kinds": list(config.instructions_kinds),
                                            "limit": 4 * config.instructions_max})
        if view is not None:
            rows = await view.keep_rows(STATEMENT, rows)
    latest: dict[tuple[str, str], Statement] = {}
    for row in rows:  # newest first: the first of each repeat is kept
        statement = Statement.of(row)
        if statement.text and statement.kind in config.instructions_kinds:
            latest.setdefault(statement.key, statement)
    priority = {kind: n for n, kind in enumerate(config.instructions_kinds)}
    ordered = sorted(latest.values(), key=lambda s: (priority[s.kind], newest(s)))
    share = _share(budget, config.instructions_share)
    chosen: list[Statement] = []
    for statement in ordered[:config.instructions_max]:
        line = render_statement(statement)
        if not (budget.fits(line) and share.fits(line)):
            break
        budget.take(line)
        share.take(line)
        chosen.append(statement)
    return sorted(chosen, key=said_order)


def _select_statements(ranked: Sequence[Hit], config: ContextConfig, budget: _Budget,
                       shown: Sequence[Statement]) -> list[Statement]:
    """The Statements section's statements, oldest first."""
    share = _share(budget, config.statements_share)
    skip = {s.id for s in shown}
    seen = {s.key for s in shown}
    chosen: list[Statement] = []
    for hit in ranked:
        if len(chosen) >= config.statements_max:
            break
        statement = Statement.of(hit.item)  # type: ignore[arg-type]
        if statement.id in skip or statement.key in seen or not statement.text:
            continue
        line = render_statement(statement)
        if not (budget.fits(line) and share.fits(line)):
            break
        budget.take(line)
        share.take(line)
        seen.add(statement.key)
        chosen.append(statement)
    return sorted(chosen, key=said_order)


async def _statement_sources(memory: Memory, scope: Scope, statements: Sequence[Statement]) -> dict[str, tuple[str, ...]]:
    """Each statement's source messages, in the messages' own order."""
    if not statements:
        return {}
    rows = await _read(memory, Q.STATEMENT_SOURCE_MESSAGES, {**scope.params(), "ids": [s.id for s in statements]})
    found: dict[str, list[dict]] = {}
    for row in rows:
        found.setdefault(row["statementId"], []).append(row)
    order = lambda r: (r["createdAt"] is None, r["createdAt"] or 0, -1 if r["index"] is None else r["index"], r["messageId"])  # noqa: E731
    return {sid: tuple(dict.fromkeys(r["messageId"] for r in sorted(group, key=order))) for sid, group in found.items()}


def _statement_section(name: str, statements: Sequence[Statement], sources: Mapping[str, tuple[str, ...]],
                       marks: Mapping[str, str] | None = None) -> ContextSection:
    """`marks`: what a superseded statement's line ends with ("mark")."""
    marks = marks or {}
    return ContextSection(name, tuple(ContextLine(render_statement(s) + marks.get(s.id, ""), (s.id, *sources.get(s.id, ())),
                                                  kind=STATEMENT) for s in statements))


# --- Superseded statements on the read side ------------------------------------------------
#
# Used only while one of the `*_superseded` values is on; with every value at its default the
# functions above run alone and `neo4j_agent_memory.supersession` is not imported.

CONTRADICTIONS = "contradictions"


async def _instructions_reconciled(memory: Memory, scope: Scope, config: ContextConfig, budget: _Budget,
                                   marks: dict[str, str], reports: list[LegReport] | None = None,
                                   view: Any = None) -> list[Statement]:
    """The always-on block with `context.instructions_superseded` at "mark", "flag" or "hide".
    The block pulls no replacement in, so "flag" reads as "mark" here."""
    from neo4j_agent_memory.supersession import superseded

    if config.instructions_complete:
        info: dict[str, Any] = {}

        async def keep(page: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if view is not None:
                page = await view.keep_rows(STATEMENT, page)
            found = await superseded(memory, scope, [row["id"] for row in page])
            info.update(found)
            return [row for row in page if row["id"] not in found] if config.instructions_superseded == "hide" else page

        rows = await _standing_rows(memory, scope, config, keep, reports)
    else:
        cypher = Q.for_user(scope, user=Q.STANDING_STATEMENTS_USER, shared=Q.STANDING_STATEMENTS_SHARED)
        rows = await _read(memory, cypher, {**scope.params(), "kinds": list(config.instructions_kinds),
                                            "limit": 4 * config.instructions_max})
        if view is not None:
            rows = await view.keep_rows(STATEMENT, rows)
        info = await superseded(memory, scope, [row["id"] for row in rows])
        if config.instructions_superseded == "hide":
            rows = [row for row in rows if row["id"] not in info]
    latest: dict[tuple[str, str], Statement] = {}
    for row in rows:
        statement = Statement.of(row)
        if statement.text and statement.kind in config.instructions_kinds:
            latest.setdefault(statement.key, statement)
    priority = {kind: n for n, kind in enumerate(config.instructions_kinds)}
    ordered = sorted(latest.values(), key=lambda s: (priority[s.kind], newest(s)))
    share = _share(budget, config.instructions_share)
    chosen: list[Statement] = []
    for statement in ordered[:config.instructions_max]:
        mark = info[statement.id].mark() if statement.id in info else ""
        line = render_statement(statement) + mark
        if not (budget.fits(line) and share.fits(line)):
            break
        budget.take(line)
        share.take(line)
        if mark:
            marks[statement.id] = mark
        chosen.append(statement)
    return sorted(chosen, key=said_order)


async def _select_statements_reconciled(memory: Memory, scope: Scope, ranked: Sequence[Hit], config: ContextConfig,
                                        budget: _Budget, shown: Sequence[Statement], marks: dict[str, str],
                                        view: Any = None) -> list[Statement]:
    """The Statements section with `context.statements_superseded` at "mark" (a superseded line
    marked, its replacement taken right after it), "flag" (the line marked, nothing taken for
    it) or "hide" (the replacement in its place)."""
    from neo4j_agent_memory.supersession import superseded

    rows: list[Mapping[str, Any]] = [hit.item for hit in ranked]  # type: ignore[misc]
    info = await superseded(memory, scope, [row["id"] for row in rows])
    if view is not None and view.filters and info:  # an archived replacement is no replacement
        await view.load(STATEMENT, [i.replacement["id"] for i in info.values()])
        info = {k: i for k, i in info.items() if not view.is_archived(STATEMENT, i.replacement["id"])}
    if config.statements_superseded == "hide":
        present = {row["id"] for row in rows if row["id"] not in info}
        kept: list[Mapping[str, Any]] = []
        for row in rows:
            if row["id"] not in info:
                kept.append(row)
            elif info[row["id"]].replacement["id"] not in present:
                kept.append(info[row["id"]].replacement)
                present.add(info[row["id"]].replacement["id"])
        rows = kept
    share = _share(budget, config.statements_share)
    skip = {s.id for s in shown}
    seen = {s.key for s in shown}
    taken: set[str] = set()
    chosen: list[Statement] = []

    def take(statement: Statement, mark: str = "") -> bool:
        line = render_statement(statement) + mark
        if not (budget.fits(line) and share.fits(line)):
            return False
        budget.take(line)
        share.take(line)
        seen.add(statement.key)
        taken.add(statement.id)
        if mark:
            marks[statement.id] = mark
        chosen.append(statement)
        return True

    for row in rows:
        if len(chosen) >= config.statements_max:
            break
        statement = Statement.of(row)
        if statement.id in skip or statement.id in taken or statement.key in seen or not statement.text:
            continue
        replaced = info.get(statement.id) if config.statements_superseded in ("mark", "flag") else None
        if not take(statement, replaced.mark() if replaced else ""):
            break
        if replaced is not None and config.statements_superseded == "mark" and len(chosen) < config.statements_max:
            successor = Statement.of(replaced.replacement)
            if (successor.id not in skip and successor.id not in taken and successor.key not in seen
                    and successor.text and not take(successor)):
                break
    return sorted(chosen, key=said_order)


async def _contradictions(memory: Memory, scope: Scope, config: ContextConfig, budget: _Budget,
                          ids: Sequence[str], view: Any = None) -> ContextSection:
    """The Contradictions section (DESIGN.md 8.2): both sides of each recorded conflict that
    bears on the query, dated, one line each, in the order of the earlier statement."""
    from neo4j_agent_memory.supersession import CONTRADICTION, DISAGREES, contradictions

    pairs = await contradictions(memory, scope, ids)
    if view is not None and pairs:  # a pair with an archived side is left out, or marked
        sides = [row for pair in pairs for row in pair]
        kept = {row["id"] for row in await view.keep_rows(STATEMENT, sides)}
        pairs = [(e, l) for e, l in pairs if e["id"] in kept and l["id"] in kept]
    if not pairs:
        return ContextSection(CONTRADICTIONS, ())
    ordered = sorted(((Statement.of(e), Statement.of(l)) for e, l in pairs), key=lambda p: (said_order(p[0]), p[1].id))
    sources = await _statement_sources(memory, scope, [s for pair in ordered for s in pair])
    share = _share(budget, config.contradictions_share)
    lines: list[ContextLine] = []
    for earlier, later in ordered[:config.contradictions_max]:
        line = render_statement(earlier) + DISAGREES + render_statement(later)
        if not (budget.fits(line) and share.fits(line)):
            break
        budget.take(line)
        share.take(line)
        lines.append(ContextLine(line, (earlier.id, later.id, *sources.get(earlier.id, ()), *sources.get(later.id, ())),
                                 kind=CONTRADICTION))
    return ContextSection(CONTRADICTIONS, tuple(lines))


_WORD = re.compile(r"[^\W_]+")


def _words(text: str | None) -> list[str]:
    return _WORD.findall(text.lower()) if text else []


def _contains_run(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    n = len(needle)
    return bool(n) and any(list(haystack[i:i + n]) == list(needle) for i in range(len(haystack) - n + 1))


def _entity_names(entity: Mapping[str, Any]) -> list[list[str]]:
    """The word sequences an entity is recognised by: its name and aliases, normalised."""
    names = [normalise_name(entity.get("name") or ""), *(normalise_name(a) for a in entity.get("aliases") or ()
                                                           if isinstance(a, str))]
    return [words for words in (_words(name) for name in names) if words]


async def _anchors(memory: Memory, query: str, scope: Scope, config: ContextConfig, reports: list[LegReport]) -> list[str]:
    """The live entities the query names: candidates from the entity fulltext index whose
    name or alias occurs as a run of the query's words; in the index's order."""
    if config.anchor_names:
        found = await _fulltext_anchors(memory, query, scope, config, reports)
        return found + await _name_anchors(memory, query, scope, found, reports)
    return await _fulltext_anchors(memory, query, scope, config, reports)


async def _fulltext_anchors(memory: Memory, query: str, scope: Scope, config: ContextConfig,
                            reports: list[LegReport]) -> list[str]:
    rows, report = await fulltext_leg(memory.store, memory.config, ENTITY, Q.ENTITY_FULLTEXT_PAGED, scope.params(),
                                      query, config.leg_depth)
    if report.status != "ran":
        reports.append(report)
        return []
    words = _words(query)
    anchors = [row["id"] for row in rows
               if not is_user(row) and any(_contains_run(words, name) for name in _entity_names(row))]
    reports.append(replace(report, hits=len(anchors)))
    return list(dict.fromkeys(anchors))


ANCHOR_RUN_WORDS = 5  # the longest name, in words, `context.anchor_names` looks up
ANCHOR_QUERY_WORDS = 256  # the query words it reads at most


def _query_norms(query: str) -> list[str]:
    """Every run of 1 to ANCHOR_RUN_WORDS consecutive query words, as the query writes it
    from the first word's start to the last word's end, normalised as names are; in the
    order of each norm's first run, empty ones dropped."""
    spans = [(m.start(), m.end()) for m in list(_WORD.finditer(query))[:ANCHOR_QUERY_WORDS]]
    norms: dict[str, int] = {}
    for i, (start, _) in enumerate(spans):
        for j in range(i, min(i + ANCHOR_RUN_WORDS, len(spans))):
            norm = normalise_name(query[start:spans[j][1]])
            if norm:
                norms.setdefault(norm, len(norms))
    return list(norms)


async def _name_anchors(memory: Memory, query: str, scope: Scope, found: Sequence[str],
                        reports: list[LegReport]) -> list[str]:
    """The live entities a run of the query's words names exactly, by name (a tombstone's
    name reaches the entity it was merged into) or by an Alias node; those `found` already
    has and the user's own entity left out; by the position of the name in the query."""
    norms = _query_norms(query)
    if not norms:
        reports.append(LegReport(ENTITY, "name", "skipped", reason=NO_TERMS))
        return []
    position = {norm: n for n, norm in enumerate(norms)}
    params = {**scope.params(), "norms": norms}
    rows = [*await _read(memory, Q.ANCHOR_NORM_ENTITIES, params), *await _read(memory, Q.ANCHOR_ALIAS_ENTITIES, params)]
    seen = set(found)
    rest: dict[str, int] = {}
    for row in rows:
        if row["id"] in seen or is_user(row):
            continue
        at = position.get(row["norm"], len(norms))
        rest[row["id"]] = min(at, rest.get(row["id"], at))
    out = sorted(rest, key=lambda i: (rest[i], i))
    reports.append(LegReport(ENTITY, "name", "ran", len(out)))
    return out


async def _anchored(memory: Memory, scope: Scope, anchors: Sequence[str], kind: str, k: int) -> tuple[list[dict], LegReport]:
    """The entity-anchored leg for messages or statements."""
    if not anchors:
        return [], LegReport(kind, ENTITY, "skipped", reason="the query names no stored entity")
    if kind == "message":
        cypher = Q.for_user(scope, user=Q.ANCHORED_MESSAGES_USER, shared=Q.ANCHORED_MESSAGES_SHARED)
    else:
        cypher = Q.for_user(scope, user=Q.ANCHORED_STATEMENTS_USER, shared=Q.ANCHORED_STATEMENTS_SHARED)
    rows = await _read(memory, cypher, {**scope.params(), "entityIds": list(anchors), "k": k})
    return rows, LegReport(kind, ENTITY, "ran", len(rows))


def render_entity(entity: Mapping[str, Any], relations: Sequence[str], facts: Sequence[Statement],
                  marks: Mapping[str, str] | None = None) -> str:
    """`Name (type, also called A, B): description. Relations: ...; .... Facts: [date] text ...`;
    `marks`: what a superseded fact's sentence ends with (`context.entities_superseded` "mark").
    The name, type and aliases are one line each (`quote_line`); the description and the facts
    are quoted (`quote_block`)."""
    head = entity_head(entity)
    description = entity.get("description")
    text = f"{head}: {quote_block(sentence(description))}" if description else f"{head}."
    if relations:
        text += " Relations: " + "; ".join(relations) + "."
    if facts:
        marks = marks or {}
        text += " Facts: " + " ".join(dated(fact, sentence(fact.text)) + marks.get(fact.id, "") for fact in facts)
    return text


async def _entities(memory: Memory, scope: Scope, config: ContextConfig, budget: _Budget, anchors: Sequence[str],
                    ranked: Sequence[Hit], shown: Sequence[Statement], view: Any = None,
                    fact_marks: set[str] | None = None) -> ContextSection:
    """The Entities section, most relevant first."""
    order: list[str] = list(anchors)
    hits = [hit.id for hit in ranked[:config.entities_from_hits]]
    for cypher, key, ids in ((Q.MESSAGE_ENTITIES, "messageIds", hits), (Q.STATEMENT_ENTITIES, "ids", [s.id for s in shown])):
        if not ids:
            continue
        linked: dict[str, list[str]] = {}
        for row in await _read(memory, cypher, {**scope.params(), key: ids}):
            linked.setdefault(row["sourceId"], []).append(row["entityId"])
        order += [entity for source in ids for entity in sorted(linked.get(source, ()))]
    order = list(dict.fromkeys(order))
    if not order:
        return ContextSection(ENTITIES, ())
    rows = {row["id"]: row for row in await _read(memory, Q.CONTEXT_ENTITIES, {**scope.params(), "entityIds": order})}
    chosen = [rows[i] for i in order if i in rows and not is_user(rows[i])][:config.entities_max]
    if not chosen:
        return ContextSection(ENTITIES, ())
    ids = [row["id"] for row in chosen]
    types = [*memory.config.long_term.allowed_relations, NAMS_FALLBACK_RELATION]
    relations: dict[str, list[dict]] = {}
    for row in await _read(memory, Q.CONTEXT_ENTITY_RELATIONS, {**scope.params(), "entityIds": ids, "relationTypes": types}):
        relations.setdefault(row["entityId"], []).append(row)
    cypher = Q.for_user(scope, user=Q.CONTEXT_ENTITY_STATEMENTS_USER, shared=Q.CONTEXT_ENTITY_STATEMENTS_SHARED)
    facts: dict[str, dict[str, Statement]] = {}
    shown_ids = {s.id for s in shown}
    about_rows = await _read(memory, cypher, {**scope.params(), "entityIds": ids})
    if view is not None:  # an archived statement is not shown on an entity's line
        about_rows = await view.keep_rows(STATEMENT, about_rows) if view.filters else about_rows
    for row in about_rows:
        if row["id"] not in shown_ids:
            facts.setdefault(row["entityId"], {})[row["id"]] = Statement.of(row)
    marks: dict[str, str] = {}
    if config.entities_superseded != "show":
        from neo4j_agent_memory.supersession import superseded

        info = await superseded(memory, scope, [i for about in facts.values() for i in about])
        if config.entities_superseded == "hide":
            facts = {e: {i: f for i, f in about.items() if i not in info} for e, about in facts.items()}
        else:
            marks = {i: replaced.mark() for i, replaced in info.items()}

    def recent(row: Mapping[str, Any]) -> tuple:
        seen = row.get("lastSeenAt")
        return (not isinstance(seen, datetime), -seen.timestamp() if isinstance(seen, datetime) else 0.0,
                row["type"], row.get("otherName") or "", row["otherId"], not row["outgoing"])

    share = _share(budget, config.entities_share)
    lines: list[ContextLine] = []
    for entity in chosen:
        rendered = [relation_text(entity, row) for row in sorted(relations.get(entity["id"], ()), key=recent)]
        about = sorted(sorted(facts.get(entity["id"], {}).values(), key=newest)[:config.entity_facts], key=said_order)
        line = render_entity(entity, list(dict.fromkeys(rendered))[:config.entity_relations], about,
                             marks if marks else None)
        if not (budget.fits(line) and share.fits(line)):
            break
        budget.take(line)
        share.take(line)
        lines.append(ContextLine(line, (entity["id"], *(fact.id for fact in about)), kind=ENTITY))
        if fact_marks is not None and marks:
            fact_marks.update(fact.id for fact in about if fact.id in marks)
    return ContextSection(ENTITIES, tuple(lines))


async def _outline(memory: Memory, query: str, scope: Scope, config: ContextConfig, budget: _Budget,
                   ranked: list[Hit], legs: Sequence[tuple[str, list[dict]]], embedding: list[float] | None,
                   reports: list[LegReport], view: Any = None) -> tuple[ContextSection | None, list[Hit]]:
    """The Outline section, and the excerpts' fusion with its leg when that is on."""
    from neo4j_agent_memory import summaries

    if config.outline_when == "always":
        broad = True
    elif scope.conversation_id is not None:
        broad = False  # the message legs search one conversation: never spread
    else:
        starts = await memory.store.read(Q.CONVERSATION_STARTS, {"userId": scope.params()["userId"]})
        broad = summaries.is_broad(ranked, sum(1 for row in starts if row.get("startedAt") is not None), config)
    share_value = config.outline_share if broad else config.outline_detail_share
    if share_value == 0:
        return None, ranked
    # The summaries are the scope user's, from all of the user's conversations, as the
    # Statements and Instructions sections read the user's statements, also for a scope with
    # a conversation (which only "always" reaches); the leg below keeps to that conversation.
    read = await summaries.read(memory, scope, config.outline_kinds)
    if view is not None and view.filters:  # archived observations leave the Outline
        observations = [{"id": s.id} for s in read if s.kind == "observation"]
        kept = {row["id"] for row in await view.keep_rows("observation", observations)}
        read = [s for s in read if s.kind != "observation" or s.id in kept]
    found = summaries.rank(read, embedding, query_terms(query))
    section = summaries.section(found, config, budget, _share(budget, share_value))
    if not (config.outline_leg and broad):
        return section, ranked
    ids = summaries.leg_message_ids(found, config.leg_depth)
    rows = {row["id"]: row for row in await _read(memory, Q.MESSAGES_BY_ID, {**scope.params(), "ids": ids})} if ids else {}
    turns = [rows[i] for i in ids if i in rows and rows[i]["role"] == "user"
             and (scope.conversation_id is None or rows[i]["conversationId"] == scope.conversation_id)][:config.leg_depth]
    leg = [{**row, "score": 1.0 / (n + 1)} for n, row in enumerate(turns)]
    reports.append(LegReport("message", OUTLINE_LEG, "ran", len(leg)))
    return section, (_fuse("message", [*legs, (OUTLINE_LEG, leg)], config) if leg else ranked)


# --- The Traces section ---------------------------------------------------------------------


def clip(text: str, limit: int) -> str:
    """At most `limit` characters: cut at the last space before the limit (when it is not
    too far back) and ended with an ellipsis."""
    if len(text) <= limit:
        return text
    cut = text[: max(0, limit - 1)]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip() + ELLIPSIS


def compact(value: Any, payload_format: Any = None) -> str:
    """A stored tool input or output as compact JSON (keys sorted), or the string itself."""
    if value is None:
        return ""
    if isinstance(value, str):
        if payload_format != "json":
            return value
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


def _end(text: str) -> str:
    return text if not text or text.endswith((".", "!", "?", ELLIPSIS)) else text + "."


def steps_that_mattered(steps: Sequence[Mapping[str, Any]], limit: int) -> list[Mapping[str, Any]]:
    """Steps with a call or an action; beyond `limit`, the last step and, for
    each tool, the last step that called it; then the last `limit` of those."""
    kept = [s for s in steps if s.get("toolCalls") or collapse(s.get("actionTaken"))]
    if len(kept) <= limit:
        return kept
    last = kept[-1]
    latest: dict[str, int] = {}
    for n, step in enumerate(kept[:-1]):
        for call in step.get("toolCalls") or ():
            latest[str(call.get("toolName"))] = n
    chosen = [kept[n] for n in sorted(set(latest.values()))] + [last]
    return chosen[-limit:]


def _call_text(call: Mapping[str, Any]) -> str:
    """`[tool(input) -> status: result]`; the tool name ("unknown" when the call has none) and the
    status one line each, the input and the result collapsed."""
    head = f"{quote_line(str(call.get('toolName') or 'unknown'))}({clip(collapse(compact(call.get('input'), call.get('payloadFormat'))), 80)})"
    status = quote_line(str(call.get("status") or "unknown"))
    if call.get("error"):
        result = clip(collapse(call.get("error")), 120)
    else:
        result = clip(collapse(compact(call.get("output"), call.get("payloadFormat"))), 120)
    return f"[{head} -> {status}{': ' + result if result else ''}]"


# How a line says what its outcome is when the outcome stage judged it (ADR 0144); only with
# `outcome.enabled` on, and never for a trace whose `success` the caller recorded.
JUDGED_STATUS = {"succeeded": "succeeded, as judged by a model", "failed": "failed, as judged by a model",
                 "cannot_tell": "outcome not recorded; a model could not tell"}
JUDGED_WARNING = "Warning, a similar past run failed, as judged by a model:"


def trace_verdict(trace: Mapping[str, Any], judged: bool) -> tuple[str, str | None]:
    """A trace's verdict for the order, `succeeded`, `unknown` or `failed`, and whose it is: what the
    caller recorded in `success` (`"recorded"`); otherwise, with `judged` (outcome.enabled), the
    outcome stage's verdict while the trace is as it was judged (`"judged"`; "cannot tell" is
    unknown); otherwise unknown (None)."""
    if trace.get("success") is True:
        return "succeeded", "recorded"
    if trace.get("success") is False:
        return "failed", "recorded"
    verdict = trace.get("judgedVerdict") if judged else None
    if verdict in ("succeeded", "failed"):
        return verdict, "judged"
    if verdict == "cannot_tell":
        return "unknown", "judged"
    return "unknown", None


def _judged_reason(trace: Mapping[str, Any], limit: int) -> str:
    reason = collapse(trace.get("judgedReason"))
    return f"Judged: {_end(clip(reason, limit))}" if reason else ""


def render_trace(trace: Mapping[str, Any], steps: Sequence[Mapping[str, Any]], config: ContextConfig,
                 judged: bool = False) -> tuple[str, tuple[str, ...], bool]:
    """A trace line: its text, the ids of the steps it shows, and whether it is whole.
    With `judged` (outcome.enabled, ADR 0144), a verdict the outcome stage judged is named as a
    model's and its reason ends the line."""
    verdict, whose = trace_verdict(trace, judged)
    if whose == "judged":
        status = JUDGED_STATUS["cannot_tell" if verdict == "unknown" else verdict]
    else:
        status = "succeeded" if trace.get("success") is True else "outcome not recorded"
    chain = tool_chain_of(steps)
    shown = steps_that_mattered(steps, config.traces_steps)
    whole = True

    def render(task_limit: int, outcome_limit: int, shown: Sequence[Mapping[str, Any]]) -> str:
        parts = [f"Past run ({status}): {_end(clip(collapse(trace.get('task')), task_limit))}"]
        rendered = []
        for n, step in enumerate(shown, start=1):
            action = clip(collapse(step.get("actionTaken")), 140)
            calls = " ".join(_call_text(c) for c in step.get("toolCalls") or ())
            rendered.append(f"{n}. " + " ".join(p for p in (action, calls) if p))
        if rendered:
            parts.append("Steps: " + "; ".join(rendered) + ".")
        return " ".join(parts + _trace_tail(chain, trace, outcome_limit))

    line = render(200, 200, shown)
    if whose == "judged":
        # The judged reason ends the line and gives way first (ADR 0144): whole when the line has
        # room for it, else cut to the room left, else left out, before any step is dropped.
        room = config.traces_chars - len(line) - 1
        reason = _judged_reason(trace, 200)
        if reason and len(reason) <= room:
            return line + " " + reason, tuple(str(s["id"]) for s in shown), whole
        if reason and room >= len("Judged: ") + 40:
            cut = _judged_reason(trace, room - len("Judged: ") - 1)
            if len(cut) <= room:
                return line + " " + cut, tuple(str(s["id"]) for s in shown), False
        whole = whole and not reason
    while len(line) > config.traces_chars and len(shown) > 1:
        shown, whole = shown[1:], False
        line = render(200, 200, shown)
    if len(line) > config.traces_chars:
        line, whole = render(100, 100, shown), False
    if len(line) > config.traces_chars:
        line, whole = clip(line, config.traces_chars), False
    return line, tuple(str(s["id"]) for s in shown), whole


def _trace_tail(chain: Sequence[str], trace: Mapping[str, Any], outcome_limit: int) -> list[str]:
    """What ends a trace line: the tools used, each name one line, and the outcome cut to `outcome_limit`."""
    parts = []
    if chain:
        parts.append("Tools used: " + ", ".join(quote_line(tool) for tool in chain) + ".")
    outcome = collapse(trace.get("outcome"))
    if outcome:
        parts.append(f"Outcome: {_end(clip(outcome, outcome_limit))}")
    return parts


def render_trace_warning(trace: Mapping[str, Any], steps: Sequence[Mapping[str, Any]], config: ContextConfig,
                         judged: bool = False) -> tuple[str, bool]:
    _, whose = trace_verdict(trace, judged)
    head = JUDGED_WARNING if whose == "judged" else "Warning, a similar past run failed:"
    parts = [f"{head} {_end(clip(collapse(trace.get('task')), 200))}", *_trace_tail(tool_chain_of(steps), trace, 200)]
    if whose == "judged":
        reason = _judged_reason(trace, 200)
        if reason:
            parts.append(reason)
    line = " ".join(parts)
    if len(line) > config.traces_chars:
        return clip(line, config.traces_chars), False
    return line, True


def tool_chain_of(steps: Sequence[Mapping[str, Any]]) -> list[str]:
    """Distinct tool names in the order of their first call."""
    out: dict[str, None] = {}
    for step in steps:
        for call in step.get("toolCalls") or ():
            if call.get("toolName") is not None:
                out.setdefault(str(call["toolName"]), None)
    return list(out)


TRACES = "traces"
TRACE = "trace"


async def trace_lines(memory: Memory, query: str, scope: Scope, config: ContextConfig, embedding: list[float] | None,
                      reports: list[LegReport], budget: _Budget, share: _Budget) -> tuple[ContextLine, ...]:
    """The scope user's most similar completed traces as lines, successful first, then those
    with no recorded outcome (at most `config.traces_max`), a failed one only as a warning
    after them; each line taken while it fits both `budget` and `share`. The one reader of
    `context()`'s Traces section and of `Memory.recall_traces` (ADR 0143): vector and fulltext
    reads, merged rank by rank, then one batched read of the found traces' steps.

    With `outcome.enabled` on (ADR 0144) the reads also return the outcome stage's verdicts of
    traces unchanged since they were judged, and the order is: runs the caller recorded as
    successful, then runs a model judged successful, then runs with no verdict or "cannot tell",
    similarity order within each group and the judged score not used; failed runs, recorded or
    judged, as warnings. A recorded `success` is never replaced by a verdict. With it off the
    statements do not read verdicts and the order uses the recorded `success` alone."""
    judged = memory.config.outcome.enabled
    reports_ = []
    if not memory.config.search.vector:
        reports_.append(LegReport(TRACE, VECTOR, "off", reason="search.vector is off"))
    elif embedding is None:
        reports_.append(LegReport(TRACE, VECTOR, "skipped", reason="no embedder is configured"))
    vector_rows: list[dict[str, Any]] = []
    if not reports_:
        if judged:
            cypher = Q.for_user(scope, user=Q.CONTEXT_TRACES_JUDGED_USER, shared=Q.CONTEXT_TRACES_JUDGED_SHARED)
        else:
            cypher = Q.for_user(scope, user=Q.CONTEXT_TRACES_USER, shared=Q.CONTEXT_TRACES_SHARED)
        vector_rows = await _read(memory, cypher, {**scope.params(), "embedding": embedding, "k": config.traces_pool,
                                                   "fetch": lookup_fetch(config.traces_pool, memory.config)})
        reports_.append(LegReport(TRACE, VECTOR, "ran", len(vector_rows)))
    fulltext_cypher = Q.CONTEXT_TRACES_FULLTEXT_JUDGED_PAGED if judged else Q.CONTEXT_TRACES_FULLTEXT_PAGED
    fulltext_rows, fulltext_report = await fulltext_leg(
        memory.store, memory.config, TRACE, fulltext_cypher, scope.params(), query, config.traces_pool,
    )
    reports_.append(fulltext_report)
    reports.extend(reports_)
    legs = [(VECTOR, vector_rows)] if reports_[0].status == "ran" else []
    if fulltext_report.status == "ran":
        legs.append((FULLTEXT, fulltext_rows))
    by_id = {row["id"]: row for _, rows in legs for row in rows}
    rows = [by_id[id_] for id_ in _interleaved_ids(legs)][:config.traces_pool]
    if not rows:
        return ()
    steps: dict[str, list[dict[str, Any]]] = {}
    for row in await _read(memory, Q.TRACES_STEPS, {**scope.params(), "ids": [r["id"] for r in rows]}):
        steps.setdefault(row["traceKey"], []).append(row)
    if judged:
        # The order (ADR 0144): runs the caller marked successful, then runs a model judged
        # successful, then runs with no verdict or "cannot tell", each group in similarity order; failed
        # runs, recorded or judged, as warnings.
        verdicts = {r["id"]: trace_verdict(r, True) for r in rows}
        ordered = [r for r in rows if verdicts[r["id"]] == ("succeeded", "recorded")]
        ordered += [r for r in rows if verdicts[r["id"]] == ("succeeded", "judged")]
        ordered += [r for r in rows if verdicts[r["id"]][0] == "unknown"]
        failed = [r for r in rows if verdicts[r["id"]][0] == "failed"]
    else:
        ordered = [r for r in rows if r.get("success") is True] + [r for r in rows if r.get("success") is None]
        failed = [r for r in rows if r.get("success") is False]
    lines: list[ContextLine] = []
    seen: set[tuple[str, ...]] = set()

    def take(line: str) -> bool:
        if not (budget.fits(line) and share.fits(line)):
            return False
        budget.take(line)
        share.take(line)
        return True

    for row in ordered:
        if len(lines) >= config.traces_max:
            break
        own = steps.get(row["id"], [])
        chain = tuple(tool_chain_of(own))
        if config.traces_dedupe and chain and chain in seen:
            continue
        text, shown, whole = render_trace(row, own, config, judged) if judged else render_trace(row, own, config)
        if not take(text):
            break
        seen.add(chain)
        lines.append(ContextLine(text, (row["id"], *shown), kind=TRACE, whole=whole))
    if config.traces_failed == "warn":
        warned = 0
        for row in failed:
            if warned >= config.traces_warnings:
                break
            own = steps.get(row["id"], [])
            chain = tuple(tool_chain_of(own))
            if config.traces_dedupe and chain and chain in seen:
                continue
            text, whole = render_trace_warning(row, own, config, judged) if judged else render_trace_warning(row, own, config)
            if not take(text):
                break
            seen.add(chain)
            warned += 1
            lines.append(ContextLine(text, (row["id"],), kind=TRACE, whole=whole))
    return tuple(lines)


async def _traces(memory: Memory, query: str, scope: Scope, config: ContextConfig, budget: _Budget,
                  embedding: list[float] | None, reports: list[LegReport]) -> ContextSection:
    """The Traces section: `trace_lines` within the context's budget and the section's share of it."""
    share = _share(budget, config.traces_share)
    return ContextSection(TRACES, await trace_lines(memory, query, scope, config, embedding, reports, budget, share))


def _forgetting_context_reports(config: ContextConfig, anchors_on: bool) -> list[LegReport]:
    """Every leg the call has enabled, skipped without reading user data for a pending forget."""
    reports = forgetting_reports(("message",))

    def add(kind: str, *legs: str) -> None:
        reports.extend(forgetting_reports((kind,), legs))

    if anchors_on:
        add(ENTITY, FULLTEXT)
        if config.anchor_names:
            add(ENTITY, "name")
    kinds = ["message", *(["statement"] if config.statements else [])]
    for kind in kinds:
        if kind == STATEMENT:
            reports.extend(forgetting_reports((STATEMENT,)))
        if config.entity_leg:
            add(kind, ENTITY)
        for on, leg in ((config.community_leg, "community"), (config.spread_leg, "spread"),
                        (config.pagerank_leg, "pagerank"), (config.structural_leg, "structural"),
                        (config.path_leg, "path"), (config.salience, "salience"),
                        (config.structural_feature, "structural_feature"),
                        (config.betweenness_feature, "betweenness")):
            if on:
                add(kind, leg)
    if config.traces:
        reports.extend(forgetting_reports(("trace",)))
    if config.paths:
        add("path", "connect")
    if config.communities:
        add("community", "route")
    if config.outline_leg:
        add("message", OUTLINE_LEG)
    return reports


async def assemble(
    memory: Memory, query: str, scope: Scope, token_budget: int | None = None, *, forgotten: bool | None = None
) -> Context:
    """The context for `query` in `scope` (see the module docstring)."""
    if not isinstance(query, str):
        raise TypeError(f"query must be a string, got {type(query).__name__}")
    check_count(token_budget, "token_budget", optional=True)
    config = memory.config.context
    tokens = token_budget if token_budget is not None else config.token_budget
    # The graph legs and the Communities section;
    # nothing of them is imported or read while all four values are off.
    graph_on = config.community_leg or config.communities or config.spread_leg or config.pagerank_leg
    # The salience, structural and path legs and the paths section.
    salience_or_paths_on = (config.salience or config.paths or config.structural_leg or config.structural_feature
                or config.path_leg)
    anchors_on = (config.entities or config.entity_leg or graph_on or config.paths or config.structural_leg
                  or config.structural_feature or config.path_leg)
    graph_on = graph_on or salience_or_paths_on or config.betweenness_feature  # the betweenness feature leg
    if graph_on:
        from neo4j_agent_memory import graph_legs

        if config.pagerank_leg:
            await graph_legs.require_gds(memory)
    forgotten = await memory._forgetting(scope) if forgotten is None else forgotten
    if forgotten:
        return Context("", (), tuple(_forgetting_context_reports(config, anchors_on)), 0, tokens)
    view = None  # the retention view; nothing read while off
    if config.retention != "ignore" or config.recency:
        from neo4j_agent_memory import retention as _retention

        view = _retention.View(memory, scope)

    async def fuse(kind: str, legs_: Sequence[tuple[str, list[dict]]]) -> list[Hit]:
        hits = _fuse(kind, legs_, config)
        return hits if view is None else await view.rank(kind, hits)
    embedding = await query_embedding(memory.embedder, memory.config, query, memory.calls)
    fulltext_off = "context.fulltext_weight is 0" if config.fulltext_weight == 0 else None
    # The timeline draws on a deeper vector leg; the same query serves the excerpts' first `leg_depth`.
    vector_depth = max(config.leg_depth, config.timeline_pool) if config.timeline else None
    full, reports = await run_legs(memory.store, memory.config, query, scope, "message", config.leg_depth, embedding,
                                   fulltext_off=fulltext_off, vector_k=vector_depth)
    if view is not None and view.filters:  # archived rows out; a leg that lost some is asked again, deeper
        full, reports = await view.refill(
            "message", full, reports, config.leg_depth, {VECTOR: vector_depth or config.leg_depth},
            lambda o: run_legs(memory.store, memory.config, query, scope, "message", config.leg_depth * o, embedding,
                               fulltext_off=fulltext_off, vector_k=vector_depth * o if vector_depth else None))
    legs = [(leg, rows[:config.leg_depth] if leg == VECTOR else rows) for leg, rows in full]
    reports = list(reports)
    # The entities the query names, for the Entities section and the entity-anchored leg.
    anchors = await _anchors(memory, query, scope, config, reports) if anchors_on else []
    if config.entity_leg:
        rows, report = await _anchored(memory, scope, anchors, "message", config.leg_depth)
        reports.append(report)
        if report.status == "ran":
            legs.append((ENTITY, rows))
    ranked = await fuse("message", legs)
    graph = None
    if graph_on:  # a second round of fusion, with the graph legs built from the first round's hits
        graph = graph_legs.GraphRead(memory, scope, config, anchors, ranked)
        graph.embedding = embedding
        await graph.prepare()
        extra = await graph.legs("message", reports)
        if extra:
            legs = [*legs, *extra]  # the outline leg, when on, is fused with these too
            ranked = await fuse("message", legs)
        if graph_legs.features_on(config):  # the feature legs reorder what the legs above found
            extra = await graph_legs.feature_legs(memory, scope, config, "message", legs, reports, anchors, ranked)
            if extra:
                legs = [*legs, *extra]
                ranked = await fuse("message", legs)
    sessions = await _sessions(memory, scope) if config.timeline or config.session_labels else None
    budget = _Budget(tokens)
    if config.excerpts_share and tokens is not None:  # kept for the Excerpts until they are filled
        budget.reserved = int(config.excerpts_share * tokens) * 4
    note = guidance_note(config) if config.guidance else GUIDANCE
    compose = config.guidance and config.guidance_compose
    if compose:  # reserve the longest note this configuration can need: which sections render is not known yet
        note = max(guidance_note(config), composed_note(_possible_kinds(config), config, _possible_marks(config)),
                   key=len)
    guidance = ContextSection(GUIDANCE_SECTION, (ContextLine(note, (), kind="guidance"),))
    noted = False
    if config.guidance:
        if budget.fits(note):
            budget.take(note)  # reserved first; dropped below if nothing else is in the context
            noted = True
        else:
            guidance = ContextSection(GUIDANCE_SECTION, ())
    # The sections over statements and entities, each filled in the order it is rendered.
    marks: dict[str, str] = {}  # "mark": what a superseded statement's line ends with
    if config.instructions and config.instructions_superseded != "show":
        standing = await _instructions_reconciled(memory, scope, config, budget, marks, reports, view)
    else:
        standing = await _instructions(memory, scope, config, budget, reports, view) if config.instructions else []
    traces = await _traces(memory, query, scope, config, budget, embedding, reports) if config.traces else None
    matching: list[Statement] = []
    fused_statements: list[Hit] = []
    if config.statements:
        statement_legs, statement_reports = await run_legs(
            memory.store, memory.config, query, scope, STATEMENT, config.statements_depth, embedding, fulltext_off=fulltext_off)
        if view is not None and view.filters:
            statement_legs, statement_reports = await view.refill(
                STATEMENT, statement_legs, statement_reports, config.statements_depth, None,
                lambda o: run_legs(memory.store, memory.config, query, scope, STATEMENT, config.statements_depth * o,
                                   embedding, fulltext_off=fulltext_off))
        reports.extend(statement_reports)
        if config.entity_leg:
            rows, report = await _anchored(memory, scope, anchors, STATEMENT, config.statements_depth)
            reports.append(report)
            if report.status == "ran":
                statement_legs.append((ENTITY, rows))
        first_statements: list[Hit] = []
        if graph is not None and (config.structural_leg or config.structural_feature):
            # The structural leg's statement seeds include the section's own first-round hits.
            first_statements = _fuse(STATEMENT, statement_legs, config)
            graph.statement_ranked = first_statements
        if graph is not None:
            statement_legs += await graph.legs(STATEMENT, reports)
        if graph is not None and graph_legs.features_on(config):
            statement_legs += await graph_legs.feature_legs(memory, scope, config, STATEMENT, statement_legs, reports,
                                                            anchors, ranked, statements=first_statements)
        fused_statements = await fuse(STATEMENT, statement_legs)
        if config.statements_superseded != "show":
            matching = await _select_statements_reconciled(memory, scope, fused_statements, config, budget, standing, marks,
                                                           view)
        else:
            matching = _select_statements(fused_statements, config, budget, standing)
    sources = await _statement_sources(memory, scope, [*standing, *matching])
    instructions = _statement_section(INSTRUCTIONS, standing, sources, marks) if config.instructions else None
    statements = _statement_section(STATEMENTS, matching, sources, marks) if config.statements else None
    mark = view.message_mark if view is not None and view.mode == "include" else None
    outcomes = (await session_outcomes(memory, scope, sessions)
                if config.timeline and config.timeline_outcomes and sessions is not None else None)
    outcome_marked: set[str] = set()
    timeline = (_timeline(full, config, budget, sessions, mark, outcomes, outcome_marked) if outcomes is not None
                else _timeline(full, config, budget, sessions, mark)) if config.timeline and sessions is not None else None
    contradictions = None
    if config.contradictions and (config.instructions or config.statements):
        bearing = [*(s.id for s in standing), *(hit.id for hit in fused_statements)]
        contradictions = await _contradictions(memory, scope, config, budget, bearing, view)
    fact_marks: set[str] = set()  # the entity facts shown with the replaced mark
    entities = (await _entities(memory, scope, config, budget, anchors, ranked, [*standing, *matching], view,
                                fact_marks=fact_marks) if config.entities else None)
    paths = await graph_legs.connecting_paths(memory, scope, config, anchors, budget, reports) if config.paths else None
    communities = await graph.section(budget, reports) if graph is not None and config.communities else None
    outline = None
    if config.outline:
        outline, fused = await _outline(memory, query, scope, config, budget, ranked, legs, embedding, reports, view)
        if view is not None and fused is not ranked:  # fused again with the outline leg
            fused = await view.rank("message", fused)
        ranked = fused
    if compose and noted:  # give the bound back; take the note for what is present plus the Excerpts
        present = {section.name for section in (instructions, traces, statements, timeline, contradictions, entities,
                                                paths, communities, outline) if section is not None and section.lines}
        budget.give(note)
        # The Excerpts are not filled yet: an archived mark is reserved for while it is possible.
        seen = _marks_shown((instructions, statements, entities), marks, fact_marks, None)
        if ARCHIVED_MARK in _possible_marks(config):
            seen.add(ARCHIVED_MARK)
        if outcome_marked:
            seen.add(OUTCOME_MARK)
        note = composed_note(present | {EXCERPTS}, config, seen)
        budget.take(note)
    shown = frozenset(timeline.sources) if timeline is not None else frozenset()
    if config.statements_replace_excerpts:
        shown |= {source for statement in matching for source in sources.get(statement.id, ())}
    budget.reserved = 0
    excerpts = _excerpts(ranked, config, query_terms(query), budget, skip=shown,
                         sessions=sessions if config.session_labels else None, mark=mark)
    memories = tuple(section for section in (instructions, traces, statements, timeline, contradictions, entities,
                                             paths, communities, outline, excerpts)
                     if section is not None and section.lines)
    if compose and noted:  # the note for exactly the sections present; never longer than reserved
        shown_marks = _marks_shown(memories, marks, fact_marks, view)
        if outcome_marked and timeline in memories:  # only a mark that is in the final text
            shown_marks.add(OUTCOME_MARK)
        guidance = ContextSection(GUIDANCE_SECTION, (ContextLine(composed_note({m.name for m in memories}, config,
                                                                               shown_marks), (), kind="guidance"),))
    sections = ((guidance,) if config.guidance and memories and guidance.lines else ()) + memories
    text = "\n\n".join(section.text for section in sections)
    if view is not None:
        view.count_marks(sections)
        reports.extend(view.reports())
    context = Context(text, sections, tuple(reports), estimate_tokens(text), tokens)
    retention = memory.config.retention
    if retention.record_retrievals and retention.enabled and not memory.read_only:  # otherwise no store call
        from neo4j_agent_memory import retention as _recorder

        _recorder.record(memory, scope, context)
    return context
