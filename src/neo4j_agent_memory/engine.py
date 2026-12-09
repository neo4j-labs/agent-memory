"""Public entries for running and resetting individual write stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory.errors import ProcessingError
from neo4j_agent_memory.models import FlushResult, StageReport
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write import runner
from neo4j_agent_memory.write.llm import ModelCallError, OutputError, WindowAbandoned

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def _stage_processing_error(stage: str, error: ModelCallError | OutputError | WindowAbandoned) -> ProcessingError:
    """Give a single-stage model failure the same public error shape as flush()."""
    result = FlushResult(stages=(StageReport(stage=stage, failed=(str(error),)),))
    return ProcessingError(result)


async def reset_stage(memory: Memory, stage: str, scope: Scope) -> int:
    """Delete a stage's cursors in the scope and return how many were deleted."""
    if not isinstance(stage, str):
        raise TypeError("reset_stage needs a stage name; stage objects are internal to write.runner")
    return await runner.reset_stage(memory, stage, scope)


async def run_stage(memory: Memory, stage: str, scope: Scope, message_ids: Sequence[str]) -> StageReport:
    """Run one named stage over the given messages without reading or writing a cursor."""
    if not isinstance(stage, str):
        raise TypeError("run_stage needs a stage name; stage objects are internal to write.runner")
    try:
        return await runner.run_stage(memory, stage, scope, message_ids)
    except (ModelCallError, OutputError, WindowAbandoned) as error:
        raise _stage_processing_error(stage, error) from error
