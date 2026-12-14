"""Printing helpers every notebook uses."""

from __future__ import annotations

import json
import textwrap
from typing import Any, Mapping, Sequence

from neo4j_agent_memory import Context, FlushResult, SearchResult


def show_flush(result: FlushResult, *, width: int | None = None) -> None:
    """One line per stage that ran, in run order: the windows it wrote, the model calls it made
    (cache hits included) and what it wrote, with the failed and skipped windows when there are
    any. With `width`, what each stage wrote goes on indented lines below it, as "name count"
    pairs wrapped at `width`."""
    if not result.stages:
        print("(no stage ran)")
        return
    for report in result.stages:
        written = dict(sorted(report.written.items()))
        extra = (f", failed {len(report.failed)}" if report.failed else "") + (
            f", skipped {len(report.skipped)}" if report.skipped else "")
        head = f"{report.stage}: {report.windows} window(s), {report.model_calls} model call(s)"
        if width is None:
            print(f"{head}, wrote {written}{extra}")
            continue
        print(head + extra)
        pairs = ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in written.items()) or "nothing"
        print(textwrap.fill("wrote " + pairs, width, initial_indent="  ", subsequent_indent="    "))


def _cell(value: Any, width: int) -> str:
    if isinstance(value, float):
        text = f"{value:.3f}"
    elif isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, sort_keys=True, default=str)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def show_rows(rows: Sequence[Mapping[str, Any]], *, limit: int = 20, width: int = 60) -> None:
    """Print the rows a `graph-view` cell read with `await memory.store.read(cypher, params)`: a
    header of the first row's column names, one line per row with its values separated by " | "
    (each cut to `width` characters), at most `limit` rows, then the row count. The order is the
    query's: sort in Cypher where order is not the point."""
    if not rows:
        print("(0 rows)")
        return
    columns = list(rows[0])
    print(" | ".join(columns))
    for row in rows[:limit]:
        print(" | ".join(_cell(row.get(column), width) for column in columns))
    more = f", {len(rows) - limit} not shown" if len(rows) > limit else ""
    print(f"({len(rows)} row{'s' if len(rows) != 1 else ''}{more})")


def _hit_text(kind: str, item: Any) -> str:
    # Each kind keeps its text under a different attribute.
    if kind == "message":
        return f"{item.role}: {item.content}"
    if kind == "preference":
        return f"{item.kind} ({item.category}): {item.preference}"
    if kind == "entity":
        return f"{item.name} ({item.type})"
    if kind == "trace":
        state = {True: "succeeded", False: "failed"}.get(item.success, "outcome not recorded")
        return f"{item.task} ({state})"
    if kind in ("fact", "decision"):
        return item.text
    return repr(item)


def _cut(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def show_hits(result: SearchResult, *, limit: int = 20, width: int = 100) -> None:
    """Print the hits of a search (`Memory.search`, `short_term.search_messages`,
    `reasoning.get_precedents`, ...): one line per hit with its kind, the legs that found it and its
    text cut to `width` characters, at most `limit` hits; then each leg that did not run, with why."""
    if not result.hits:
        print("(no hits)")
    for hit in result.hits[:limit]:
        print(f"{hit.kind:<10} {'+'.join(hit.legs):<16} {_cut(_hit_text(hit.kind, hit.item), width)}")
    if len(result.hits) > limit:
        print(f"({len(result.hits) - limit} more not shown)")
    for leg in result.skipped():
        print(f"skipped {leg.kind}/{leg.leg}: {leg.reason or leg.status}")


def show_context(context: Context, *, text: bool = True, legs: bool = False,
                 only: Sequence[str] | None = None, width: int = 100) -> None:
    """Print what `Memory.context()` (or `recall_procedures`, `recall_traces`) assembled: a first
    line with each section and its line count, and the tokens used of the budget; with `text`, each
    section (or those named in `only`) and its lines, wrapped at `width`; with `legs`, what each
    search leg did."""
    if not context.sections:
        print("(no sections)")
    else:
        counts = " ".join(f"{section.name}({len(section.lines)})" for section in context.sections)
        tokens = (f"{context.tokens} of {context.token_budget} tokens" if context.token_budget is not None
                  else f"{context.tokens} tokens")
        print(f"sections: {counts}, {tokens}")
    if text:
        for section in context.sections:
            if only is not None and section.name not in only:
                continue
            print(f"--- {section.name}")
            for line in section.lines:
                print(textwrap.fill(line.text, width, initial_indent="  ", subsequent_indent="    "))
    if legs:
        for leg in context.legs:
            reason = f" ({leg.reason})" if leg.reason else ""
            print(f"leg {leg.kind}/{leg.leg}: {leg.status}, {leg.hits} hit(s){reason}")
