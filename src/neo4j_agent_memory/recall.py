"""`Memory.recall_procedures(task, scope, k, char_budget)` (DESIGN.md 8.3). The shape it
returns is ADR 0097's.

Candidates come from the legs of the kinds `procedures.slots` needs: skills (a vector
leg over `idx_skill_embedding` with the
user and `status = 'published'` filters after it, and a fulltext leg over the skill's
name and description), verbatim rules and decisions (the statement legs with the label
`Rule` or `Decision`). Each kind's legs are fused by reciprocal rank fusion. A skill
gives up to three items (its procedure, its anti-patterns, its success criteria), a rule
one, a decision one (a precedent). Items are taken one per kind in `procedures.slots`
order, then the best-scored of any kind in the slots until there are `k`. Each item is
rendered within `char_budget` characters, including a mark for any omitted pieces.

`Memory.recall_traces(task, scope, k, char_budget)` (ADR 0143; DESIGN.md 8.3)
returns past runs rather than what `learn` distilled from them: `context()`'s Traces section
on its own, read by the same function (`context.trace_lines`), with `k` in the place of
`context.traces_max` and `char_budget` in the place of `context.traces_chars`, and no
context budget to share.

Nothing here imports pydantic or the write path, and no model is called beyond the
query embedding.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import collapse, quote_line
from neo4j_agent_memory.checks import check_count
from neo4j_agent_memory.context import ELLIPSIS, TRACES, _Budget, _end, clip, trace_lines
from neo4j_agent_memory.model_calls import estimate_tokens
from neo4j_agent_memory.models import Context, ContextLine, ContextSection, LegReport
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.search import forgetting_reports, query_embedding, run_legs

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

SECTION = "procedures"
SKILL_KINDS = ("procedure", "anti_pattern", "success_criteria")


@dataclass
class Item:
    kind: str
    id: str
    score: float
    pieces: list[str]
    sources: tuple[str, ...]
    steps: int | None = None  # procedure step count, zero for prose, None for other items


def _fused(legs: Sequence[tuple[str, list[dict[str, Any]]]], rrf_k: int) -> list[tuple[dict[str, Any], float]]:
    """Every row of every leg with its reciprocal-rank score (each leg weighs 1), best first;
    ties go to the better vector rank, then the id."""
    rows: dict[str, dict[str, Any]] = {}
    score: dict[str, float] = {}
    vector_rank: dict[str, int] = {}
    for leg, found in legs:
        for rank, row in enumerate(found, start=1):
            rows.setdefault(row["id"], row)
            score[row["id"]] = score.get(row["id"], 0.0) + 1.0 / (rrf_k + rank)
            if leg == "vector":
                vector_rank[row["id"]] = rank
    order = sorted(rows, key=lambda i: (-score[i], vector_rank.get(i, 1 << 30), i))
    return [(rows[i], score[i]) for i in order]


def _omission(kept: int, total: int, steps: int | None) -> str:
    """A procedure has a head, numbered steps or one prose piece, then optional criteria."""
    if steps is None:
        return " [more left out]"
    missing = []
    if kept <= steps:  # counting the head, kept is also the first omitted step number
        missing.append(f"step {steps}" if kept == steps else f"steps {kept} to {steps}")
    elif steps == 0 and kept == 1:
        missing.append("procedure")
    if total > 1 + max(1, steps):
        missing.append('"Done when"')
    return f" [{' and '.join(missing)} left out]"


def render(pieces: Sequence[str], budget: int, *, steps: int | None = None) -> tuple[str, bool]:
    """Keep the longest prefix that fits with its omission mark, or clip the first piece."""
    size = sum(map(len, pieces))
    if size <= budget:
        return "".join(pieces), True
    for kept in range(len(pieces) - 1, 0, -1):
        size -= len(pieces[kept])
        if size <= budget:
            mark = _omission(kept, len(pieces), steps)
            if size + len(mark) <= budget:
                return "".join(pieces[:kept]) + mark, False
    # Even when the head alone fits, it must signal the omitted pieces.
    return clip(pieces[0] + ELLIPSIS, budget), False


def _runs_phrase(successes: int, failures: int, unknown: int) -> str:
    parts = [f"{n} {word}" for n, word in ((successes, "succeeded"), (failures, "failed"), (unknown, "not recorded")) if n]
    return ", ".join(parts)


async def _skill_items(memory: Memory, scope: Scope, legs: Sequence[tuple[str, list[dict[str, Any]]]]) -> list[Item]:
    config = memory.config.procedures
    fused = [(row, score) for row, score in _fused(legs, config.rrf_k) if row.get("versionId")][: config.pool]
    if not fused:
        return []
    versions = [row["versionId"] for row, _ in fused]
    steps: dict[str, list[dict[str, Any]]] = {}
    components: dict[str, list[dict[str, Any]]] = {}
    members: dict[str, list[dict[str, Any]]] = {}
    for cypher, into in ((Q.RECALL_SKILL_STEPS, steps), (Q.RECALL_SKILL_COMPONENTS, components),
                         (Q.RECALL_SKILL_MEMBERS, members)):
        for row in await memory.store.read(cypher, {"versionIds": versions}):
            into.setdefault(row["versionId"], []).append(row)
    evidence = config.evidence
    items: list[Item] = []
    for row, score in fused:
        vid = row["versionId"]
        name = collapse(row.get("name"))
        own_members = members.get(vid, [])
        trace_ids = [m["traceId"] for m in own_members]
        sources = (row["id"], vid, *trace_ids)
        n = len(own_members)
        later_s = next((m.get("laterSuccesses") for m in own_members if m.get("laterSuccesses") is not None), None)
        later_f = next((m.get("laterFailures") for m in own_members if m.get("laterFailures") is not None), None)
        head_note = ""
        if evidence and n:
            note = (f"learned from {_past_runs(n)}: " + _runs_phrase(
                sum(1 for m in own_members if m.get("success") is True),
                sum(1 for m in own_members if m.get("success") is False),
                sum(1 for m in own_members if m.get("success") is None)))
            later = (later_s or 0) + (later_f or 0)
            if later:
                note += f"; later runs: {later_s or 0} of {later} succeeded"
            head_note = f" ({note})"
        own_steps = steps.get(vid, [])
        parts = [f"Procedure \"{name}\"{head_note}: {_end(collapse(row.get('description')))}"]
        member_set = set(trace_ids)
        for i, step in enumerate(own_steps, start=1):
            tag = []
            if step.get("tool"):
                tag.append(f"tool {quote_line(str(step['tool']))}")
            grounded = [t for t in dict.fromkeys(step.get("groundedTraces") or ()) if t in member_set]
            if evidence and step.get("groundedTraces"):
                tag.append(f"in {len(grounded)} of {n} runs")
            text = f"{i}. {collapse(step.get('name'))}: {collapse(step.get('description'))}"
            if tag:
                text += f" ({'; '.join(tag)})"
            parts.append((" Steps: " if i == 1 else "; ") + text)
        own_components = components.get(vid, [])
        if not own_steps:
            prose = [c for c in own_components if c.get("kind") == "procedure"]
            if prose:
                parts.append(" Procedure: " + " ".join(collapse(c.get("content")) for c in prose))
        criteria = [collapse(c.get("content")) for c in own_components if c.get("kind") == "success_criteria"]
        if criteria and len(parts) > 1:
            parts.append(" Done when: " + " ".join(criteria))
        if len(parts) > 1:
            items.append(Item("procedure", row["id"], score, parts, sources, steps=len(own_steps)))
        prefix = f" (from {_past_runs(n)})" if evidence and n else ""
        avoid = [collapse(c.get("content")) for c in own_components if c.get("kind") == "anti_pattern"]
        for kind, label, texts in (("anti_pattern", "Avoid", avoid), ("success_criteria", "Done well", criteria)):
            if texts:
                items.append(Item(kind, row["id"], score, _listed(f"{label}, in \"{name}\"{prefix}: ", texts), sources))
    return items


def _past_runs(n: int) -> str:
    return f"{n} past run{'s' if n != 1 else ''}"


def _listed(head: str, texts: Sequence[str]) -> list[str]:
    """The pieces of an item listing `texts`: the first after `head`, each later one after a space."""
    return [head + texts[0], *(" " + text for text in texts[1:])]


async def _links(memory: Memory, scope: Scope, ids: Sequence[str], types: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    if not ids:
        return out
    for row in await memory.store.read(Q.RECALL_STATEMENT_LINKS, {**scope.params(), "ids": list(ids), "types": list(types)}):
        out.setdefault(row["statementId"], []).append(row)
    return out


def _by_time(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(rows, key=lambda r: (r.get("createdAt") is None, str(r.get("createdAt")), str(r.get("targetId"))))


async def _rule_items(memory: Memory, scope: Scope, legs: Sequence[tuple[str, list[dict[str, Any]]]]) -> list[Item]:
    config = memory.config.procedures
    fused = _fused(legs, config.rrf_k)[: config.pool]
    links = await _links(memory, scope, [row["id"] for row, _ in fused], ["GROUNDED_IN"])
    items = []
    for row, score in fused:
        text = collapse(row.get("text"))
        if not text:
            continue
        topic = collapse(row.get("category")) or "general"
        sources = (row["id"], *(r["targetId"] for r in _by_time(links.get(row["id"], []))))
        items.append(Item("rule", row["id"], score, [f"Policy ({topic}): {text}"], sources))
    return items


async def _precedent_items(memory: Memory, scope: Scope, legs: Sequence[tuple[str, list[dict[str, Any]]]]) -> list[Item]:
    config = memory.config.procedures
    fused = _fused(legs, config.rrf_k)[: config.pool]
    ids = [row["id"] for row, _ in fused]
    if not ids:
        return []
    details = {row["id"]: row for row in await memory.store.read(Q.RECALL_DECISIONS, {**scope.params(), "ids": ids})}
    items = []
    for row, score in fused:
        d = details.get(row["id"])
        if d is None:
            continue
        # The decision legs' rows carry the decision's links (`queries._DECISION_FIELDS`), so they
        # are not read again (`_links`).
        own = row["links"]
        rules = [r for r in own if r["type"] == "GOVERNED_BY"]
        precedents = sorted((r for r in own if r["type"] == "HAS_PRECEDENT"),
                            key=lambda r: (r.get("method") != "explicit", -(r.get("score") or 0.0), r["targetId"]))
        from neo4j_agent_memory._lookup import publication

        prefix = publication(d.get("agent")) + " " if d.get("curated") else ""
        pieces = [f"{prefix}Past decision: {_end(collapse(d.get('text')))}"]
        chosen = collapse(d.get("chosen"))
        if chosen:
            alternatives = [collapse(a) for a in d.get("alternatives") or () if collapse(a)]
            pieces.append(f" Chose: {chosen}" + (f"; not: {', '.join(alternatives)}." if alternatives else "."))
        if collapse(d.get("reason")):
            pieces.append(f" Because: {_end(collapse(d.get('reason')))}")
        for rule in rules:
            if collapse(rule.get("targetText")):
                pieces.append(f" Under the rule: \"{collapse(rule['targetText'])}\".")
        if collapse(d.get("outcome")):
            pieces.append(f" Outcome: {_end(collapse(d.get('outcome')))}")
        if precedents and collapse(precedents[0].get("targetText")):
            prior = precedents[0]
            mark = publication(prior.get("agent")) + " " if prior.get("curated") else ""
            pieces.append(f" It followed: {mark}{collapse(prior['targetText'])}")
        grounded = [r["targetId"] for r in _by_time([r for r in own if r["type"] in ("GROUNDED_IN", "EXTRACTED_FROM")])]
        sources = (row["id"], *grounded, *(r["targetId"] for r in rules))
        items.append(Item("precedent", row["id"], score, pieces, sources))
    return items


def choose(items: Sequence[Item], slots: Sequence[str], k: int) -> list[Item]:
    """One item per kind in `slots` order, then the best-scored of any kind in the slots
    (ties: the kind earlier in `slots`, then the id) until there are `k`."""
    order = {kind: n for n, kind in enumerate(slots)}
    pool = sorted((i for i in items if i.kind in order), key=lambda i: (-i.score, order[i.kind], i.id))
    taken: list[Item] = []
    for kind in slots:
        if len(taken) >= k:
            break
        best = next((i for i in pool if i.kind == kind and i not in taken), None)
        if best is not None:
            taken.append(best)
    for item in pool:
        if len(taken) >= k:
            break
        if item not in taken:
            taken.append(item)
    return taken


def _check_arguments(task: Any, k: Any, char_budget: Any) -> None:
    if not isinstance(task, str):
        raise TypeError(f"task must be a string, got {type(task).__name__}")
    check_count(k, "k")
    check_count(char_budget, "char_budget", optional=True)


# The slot kinds each kind of search serves, and the search kinds in the order their reports are
# made. `_ITEM_BUILDERS` maps a search kind to the items it yields.
_SLOT_KINDS = {**{kind: "skill" for kind in SKILL_KINDS}, "rule": "rule", "precedent": "decision"}
_SEARCH_KINDS = ("skill", "rule", "decision")
_ITEM_BUILDERS = {"skill": _skill_items, "rule": _rule_items, "decision": _precedent_items}


def procedure_searches(slots: Sequence[str]) -> tuple[str, ...]:
    wanted = {_SLOT_KINDS[slot] for slot in slots}
    return tuple(kind for kind in _SEARCH_KINDS if kind in wanted)


async def recall_procedures(
    memory: Memory, task: str, scope: Scope, k: int = 3, char_budget: int | None = None
) -> Context:
    _check_arguments(task, k, char_budget)
    config = memory.config.procedures
    budget = char_budget if char_budget is not None else config.char_budget
    searches = procedure_searches(config.slots)

    async def read() -> Context:
        embedding = await query_embedding(memory.embedder, memory.config, task, memory.calls)
        reports: list[LegReport] = []
        lines = await procedure_lines(memory, task, scope, k, budget, searches, embedding, reports)
        if not lines:
            return Context("", (), tuple(reports), 0, None)
        section = ContextSection(SECTION, lines)
        return Context(section.text, (section,), tuple(reports), estimate_tokens(section.text), None)

    return await memory._read_scope(
        scope, read, hidden=Context("", (), tuple(forgetting_reports(searches)), 0, None),
    )


async def procedure_lines(memory: Memory, task: str, scope: Scope, k: int, budget: int,
                          searches: Sequence[str], embedding: list[float] | None,
                          reports: list[LegReport]) -> tuple[ContextLine, ...]:
    """Read and render the same ranked lines inside the caller's scope and embedding pass."""
    config = memory.config.procedures
    items: list[Item] = []

    async def one_kind(kind: str) -> tuple[list[LegReport], list[Item]]:
        """One search kind's leg reports and items; the kinds run together, in this order."""
        legs, kind_reports = await run_legs(memory.store, memory.config, task, scope, kind, config.pool, embedding)
        return kind_reports, await _ITEM_BUILDERS[kind](memory, scope, legs)

    for kind_reports, kind_items in await asyncio.gather(*(one_kind(kind) for kind in searches)):
        reports.extend(kind_reports)
        items += kind_items
    lines = []
    for item in choose(items, config.slots, k):
        text, whole = render(item.pieces, budget, steps=item.steps)
        lines.append(ContextLine(text, item.sources, kind=item.kind, whole=whole))
    return tuple(lines)


async def recall_traces(
    memory: Memory, task: str, scope: Scope, k: int = 3, char_budget: int | None = None
) -> Context:
    """ADR 0143: the scope user's completed traces most similar to `task`, successful
    first, then those with no recorded outcome, at most `k` (and at most what the leg's
    `context.traces_pool` hits hold); failed ones after them as warnings, not counted in `k`
    (`context.traces_failed`, `context.traces_warnings`). Each line is cut to `char_budget`
    characters (default `context.traces_chars`) with no floor. One section, `traces`, or none.
    With `outcome.enabled` (ADR 0144) a trace with no recorded outcome is placed by the verdict the
    outcome stage judged (`context.trace_lines`)."""
    _check_arguments(task, k, char_budget)
    return await memory._read_scope(
        scope, lambda: _recall_traces(memory, task, scope, k, char_budget),
        hidden=Context("", (), tuple(forgetting_reports(("trace",))), 0, None),
    )


async def _recall_traces(memory: Memory, task: str, scope: Scope, k: int, char_budget: int | None) -> Context:
    base = memory.config.context
    config = replace(base, traces_max=k, traces_chars=char_budget if char_budget is not None else base.traces_chars)
    embedding = await query_embedding(memory.embedder, memory.config, task, memory.calls)
    reports: list[LegReport] = []
    lines = await trace_lines(memory, task, scope, config, embedding, reports, _Budget(None), _Budget(None))
    if not lines:
        return Context("", (), tuple(reports), 0, None)
    section = ContextSection(TRACES, lines)
    return Context(section.text, (section,), tuple(reports), estimate_tokens(section.text), None)
