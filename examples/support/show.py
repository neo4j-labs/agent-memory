"""Printing helpers every notebook uses."""

from __future__ import annotations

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
