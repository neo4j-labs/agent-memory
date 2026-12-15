"""The read side of summaries: the Outline section and its leg.

Summaries are read from the scope user's conversations: their observations and live
reflections, and the user-level reflections grounded in them (one or two GROUNDED_IN hops
back), so orphans are never shown and no new index is needed. They are ranked by the
query: with a query embedding, by the cosine on the (1 + cosine) / 2 scale, computed here
over the user's few summaries; without one, by the number of distinct query terms the
summary holds (a summary with none is left out). Ties: the higher level first, then the
newer end, then id. A summary already covered by one taken (a conversation reflection
covers its observations, a period the summaries it was drawn from) is skipped.

A query is judged broad by where its best matches lie, not by its words
(`is_broad`): among the first `outline_probe` fused message hits, the distinct
conversations number at least `min(outline_spread, C)`, with `C >= 2` the user's
conversations that hold messages. The Communities section's routing can call it.

Imported by `context.py` only while `context.outline` is on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory._quote import collapse
from neo4j_agent_memory.config import ContextConfig
from neo4j_agent_memory.models import ContextLine, ContextSection, Hit
from neo4j_agent_memory.scope import Scope

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory

OUTLINE = "outline"
SUMMARY = "summary"  # an Outline line's kind (ADR 0092)
LEVEL = {"recurring": 3, "period": 2, "conversation": 1, "observation": 0}
LABEL = {"recurring": "recurring", "period": "period summary", "conversation": "conversation summary",
         "observation": "part of a conversation"}


def is_broad(ranked: Sequence[Hit], conversations: int, config: ContextConfig) -> bool:
    """True when the query's best message matches are spread over the user's history."""
    if conversations < 2:
        return False
    spread = {getattr(hit.item, "conversation_id", None) for hit in ranked[:config.outline_probe]} - {None}
    return len(spread) >= min(config.outline_spread, conversations)


@dataclass
class _Summary:
    id: str
    kind: str
    content: str
    start: datetime | None
    end: datetime | None
    sources: tuple[str, ...]
    embedding: Sequence[float] | None
    score: float = 0.0

    def order(self) -> tuple:
        return (-self.score, -LEVEL[self.kind], -(self.end.timestamp() if self.end else 0.0), self.id)

    def render(self) -> str:
        first = self.start.strftime("%Y-%m-%d") if self.start else None
        last = self.end.strftime("%Y-%m-%d") if self.end else None
        span = f"{first} to {last}" if first and last and first != last else (first or last or "undated")
        return f"[{span}] {LABEL[self.kind]}: {collapse(self.content)}"  # one line: every line boundary removed


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return (1 + dot / (na * nb)) / 2 if na and nb else 0.0


async def read(memory: Memory, scope: Scope, kinds: Sequence[str], embedding: Sequence[float] | None = None) -> list[_Summary]:
    """The scope user's summaries of the given kinds (two reads at most), from all of the
    user's conversations whatever the scope's conversation: summaries are user memory, as
    statements are."""
    user = scope.params()["userId"]
    cypher = Q.SUMMARY_NODES_SHARED if scope.shared else Q.SUMMARY_NODES_USER
    out: list[_Summary] = []
    by_vector = memory.config.agents.enabled and embedding is not None
    if by_vector:
        from neo4j_agent_memory._scope_filter import SUMMARY_VECTORS
        from neo4j_agent_memory.search import lookup_fetch

        depth = max(memory.config.context.outline_max, memory.config.context.leg_depth)
        params = {"embedding": list(embedding), "k": depth, "fetch": lookup_fetch(depth, memory.config)}
        rows = []
        for label, query in SUMMARY_VECTORS.items():
            if label == "Observation" and "observation" not in kinds:
                continue
            if label == "Reflection" and not set(kinds) - {"observation"}:
                continue
            rows.extend(await memory.store.read(query, params))
    else:
        rows = await memory.store.read(cypher, {"userId": user})
    for row in rows:
        labels = row.get("labels") or ()
        if "Observation" in labels:
            kind, sources = "observation", tuple(row.get("sourceMsgIds") or ())
        elif "Reflection" in labels:
            kind = row.get("kind") or "conversation"
            sources = tuple(row.get("sourceObsIds") or row.get("sourceIds") or ())
        else:
            continue
        if kind in kinds and (row.get("content") or "").strip():
            out.append(_Summary(row["id"], kind, row["content"], row.get("startTime"), row.get("endTime"), sources,
                                row.get("embedding")))
    if not by_vector and (not scope.shared or memory.config.agents.enabled) and ({"period", "recurring"} & set(kinds)):
        for row in await memory.store.read(Q.OUTLINE_USER_SUMMARIES, {"userId": user}):
            if row.get("kind") in kinds and (row.get("content") or "").strip():
                out.append(_Summary(row["id"], row["kind"], row["content"], row.get("startTime"), row.get("endTime"),
                                    tuple(row.get("sourceIds") or ()), row.get("embedding")))
    return out


def rank(summaries: list[_Summary], embedding: Sequence[float] | None, terms: frozenset[str]) -> list[_Summary]:
    ranked: list[_Summary] = []
    for s in summaries:
        if embedding is not None and s.embedding:
            s.score = _cosine(embedding, s.embedding)
        else:
            words = {w.lower() for w in _words(s.content)}
            s.score = float(len(terms & words))
            if not s.score:
                continue
        ranked.append(s)
    return sorted(ranked, key=_Summary.order)


def _words(text: str) -> list[str]:
    import re

    return re.findall(r"[^\W_]+", text)


def section(ranked: Sequence[_Summary], config: ContextConfig, budget: Any, share: Any,
            annotate: Callable[[ContextLine], ContextLine] = lambda line: line) -> ContextSection:
    """The Outline's lines: walked in rank order while they fit, covered ones skipped, then
    rendered by kind in `outline_kinds` order, oldest first within each."""
    chosen: list[tuple[_Summary, ContextLine]] = []
    covered: set[str] = set()
    for s in ranked:
        if len(chosen) >= config.outline_max:
            break
        if s.id in covered:
            continue
        line = annotate(ContextLine(s.render(), (s.id, *s.sources), kind=SUMMARY))
        if not budget.admit(OUTLINE, line.text, share):
            break
        chosen.append((s, line))
        if s.kind in ("conversation", "period"):
            covered |= set(s.sources)
    position = {kind: n for n, kind in enumerate(config.outline_kinds)}
    chosen.sort(key=lambda pair: (position[pair[0].kind], pair[0].start.timestamp() if pair[0].start else 0.0, pair[0].id))
    return ContextSection(OUTLINE, tuple(line for _, line in chosen))


def leg_message_ids(ranked: Sequence[_Summary], limit: int) -> list[str]:
    """The summary-anchored leg's candidates: the messages behind the best-ranked
    observations, in rank order (the caller keeps the user turns)."""
    out: list[str] = []
    for s in ranked:
        if s.kind == "observation":
            out.extend(i for i in s.sources if i not in out)
        if len(out) >= 4 * limit:
            break
    return out
