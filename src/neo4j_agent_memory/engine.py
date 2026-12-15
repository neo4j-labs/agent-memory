"""Public entries for running and resetting individual write stages."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Sequence

from neo4j_agent_memory.errors import ConfigError, ProcessingError
from neo4j_agent_memory.models import FlushResult, StageReport
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write import analyse, runner
from neo4j_agent_memory.write.discovery import FlushSelection
from neo4j_agent_memory.write.llm import ModelCallError, OutputError, WindowAbandoned

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


_ANALYSIS_VALUES = {
    "entity_structure": "resolve.structure",
    "node_similarity": "resolve.node_similarity",
    "resolve_structure": "resolve.structure, resolve.clusters, or resolve.node_similarity (with resolve.enabled)",
    "communities": "communities.enabled",
    "community_summaries": "communities.summaries",
    "salience": "salience.enabled",
    "structural": "structural.enabled",
    "path_embeddings": "path_embeddings.enabled",
    "link_prediction": "link_prediction.enabled",
    "betweenness": "betweenness.enabled",
    "retention": "retention.enabled",
}
assert tuple(_ANALYSIS_VALUES) == analyse.ORDER


def _stage_processing_error(stage: str, error: ModelCallError | OutputError | WindowAbandoned) -> ProcessingError:
    """Give a single-stage model failure the same public error shape as flush()."""
    result = FlushResult(stages=(StageReport(stage=stage, failed=(str(error),)),))
    return ProcessingError(result)


async def reclaim(memory: Memory) -> int:
    """Finish every pending whole-user forget job and return how many were finished."""
    memory._writable()
    return await memory._forget.reclaim(lambda scope, generation: memory._erase_user(scope, generation=generation))


async def reset_stage(memory: Memory, stage: str, scope: Scope) -> int:
    """Delete a stage's cursors in the scope and return how many were deleted."""
    if not isinstance(stage, str):
        raise TypeError("reset_stage needs a stage name; stage objects are internal to write.runner")
    return await runner.reset_stage(memory, stage, scope)


async def run_stage(memory: Memory, stage: str, scope: Scope, message_ids: Sequence[str] = ()) -> StageReport:
    """Run a message stage, requested skill jobs or curation without moving a cursor."""
    if not isinstance(stage, str):
        raise TypeError("run_stage needs a stage name; stage objects are internal to write.runner")
    if stage == "curation":
        if not memory.config.curation.enabled:
            raise ConfigError("the curation stage requires curation.enabled")
        if memory.config.local.enabled:
            from neo4j_agent_memory.errors import LocalStoreError

            raise LocalStoreError("curation is not available on a local cache")
        if message_ids:
            raise ValueError("curation selects its own candidates and takes no message ids")
        if not isinstance(scope, Scope):
            raise TypeError("curation needs a Scope")
        from neo4j_agent_memory.write.curation import execute

        memory._writable()
        async with memory._flush_lock(), memory._forget.flush():
            return await execute(memory, scope)
    if stage == "skills" and memory.config.agents.enabled:
        from neo4j_agent_memory.write.skills import execute

        async with memory._flush_lock(), memory._forget.flush():
            return await execute(memory, scope, message_ids)
    try:
        return await runner.run_stage(memory, stage, scope, message_ids)
    except (ModelCallError, OutputError, WindowAbandoned) as error:
        raise _stage_processing_error(stage, error) from error


async def run_analysis(memory: Memory, step: str, scope: Scope) -> StageReport:
    """Run one enabled after-pass analysis step for one user or the shared scope.

    A step that consumes another step's in-memory handoff cannot run alone while that
    prerequisite is enabled: an earlier flush's record is not a same-pass handoff.
    """
    if not isinstance(step, str):
        raise TypeError("run_analysis needs a step name; step objects are internal to write.analyse")
    if not isinstance(scope, Scope):
        raise TypeError(f"scope must be a Scope, got {type(scope).__name__}")
    scope._check_enabled(memory.config)
    if scope.conversation_id is not None:
        raise ValueError("run_analysis needs a user or shared Scope, not a conversation scope")
    if step not in analyse.ORDER:
        values = ", ".join(_ANALYSIS_VALUES.values())
        raise ConfigError(f"no analysis step named {step!r}; the steps' configuration values are: {values}")
    chosen = next((candidate for candidate in analyse.after_pass_steps(memory) if candidate.name == step), None)
    if chosen is None:
        raise ConfigError(f"analysis step {step!r} is disabled; enable {_ANALYSIS_VALUES[step]}")
    if step == "resolve_structure" and memory.config.resolve.node_similarity:
        raise ConfigError(
            "resolve_structure needs node_similarity's same-pass pairs; "
            "run flush() with resolve.node_similarity instead of running resolve_structure alone"
        )
    if step == "community_summaries" and memory.config.communities.enabled:
        raise ConfigError(
            "community_summaries needs communities' same-pass users_run; "
            "run flush() with communities.enabled instead of running community_summaries alone"
        )
    memory._writable()
    async with memory._forget.flush():
        await memory._refuse_forgetting(scope)
        runner.check_stages(memory, [chosen])
        try:
            await analyse.preflight(memory, [chosen])
            reports = await analyse.run_after_pass(
                memory, [chosen], asyncio.Semaphore(memory.config.flush.concurrency), selection=FlushSelection(scope)
            )
            report = reports[0]
            result = FlushResult(stages=(report,))
            if not result.complete:
                raise ProcessingError(result)
            return report
        except (ModelCallError, OutputError, WindowAbandoned) as error:
            raise _stage_processing_error(step, error) from error
