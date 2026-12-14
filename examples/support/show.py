"""Printing helpers every notebook uses."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from neo4j_agent_memory import FlushResult


def show_flush(result: FlushResult) -> None:
    """One line per stage that ran, in run order: the windows it wrote, the model calls it made
    (cache hits included) and what it wrote, with the failed and skipped windows when there are
    any."""
    if not result.stages:
        print("(no stage ran)")
        return
    for report in result.stages:
        line = (f"{report.stage}: {report.windows} window(s), {report.model_calls} model call(s), "
                f"wrote {dict(sorted(report.written.items()))}")
        if report.failed:
            line += f", failed {len(report.failed)}"
        if report.skipped:
            line += f", skipped {len(report.skipped)}"
        print(line)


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
