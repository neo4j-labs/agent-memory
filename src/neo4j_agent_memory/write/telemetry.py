"""Only names, counts and timings leave the flush reports through logging."""

from dataclasses import replace
import logging

from neo4j_agent_memory.models import FlushResult, StageReport

_LOG = logging.getLogger("neo4j_agent_memory.write")


def failure(stage: str, error_type: str) -> None:
    fields = {"stage": stage, "error_type": error_type}
    _LOG.warning("Processing failed stage=%(stage)s error_type=%(error_type)s", fields, extra=fields)


def stage_finished(report: StageReport) -> None:
    # Count values only. Labels, reasons and individual report lines can contain user data.
    fields = {
        "stage": report.stage, "windows": report.windows, "model_calls": report.model_calls,
        "written": sum(report.written.values()), "dropped": sum(report.dropped.values()),
        "failed": len(report.failed), "skipped": len(report.skipped), "elapsed_seconds": report.elapsed_seconds,
    }
    _LOG.info("Finished stage=%(stage)s windows=%(windows)d model_calls=%(model_calls)d "
              "written=%(written)d dropped=%(dropped)d failed=%(failed)d skipped=%(skipped)d "
              "elapsed_seconds=%(elapsed_seconds)s", fields, extra=fields)


def finish_flush(result: FlushResult, elapsed_seconds: float) -> FlushResult:
    fields = {
        "passes": result.passes, "deferred": result.deferred, "held": len(result.held),
        "elapsed_seconds": elapsed_seconds,
    }
    _LOG.info("Finished flush passes=%(passes)d deferred=%(deferred)s held=%(held)d "
              "elapsed_seconds=%(elapsed_seconds)s", fields, extra=fields)
    return replace(result, elapsed_seconds=elapsed_seconds)
