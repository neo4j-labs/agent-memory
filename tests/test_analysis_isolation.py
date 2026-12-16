"""A malformed graph must never reach a projection or write, even with Python -O."""

import asyncio
import subprocess
import sys

import pytest

from graph_seed import RecordingStore, entity
from neo4j_agent_memory import Memory, ProcessingError
from neo4j_agent_memory.write import analyse, betweenness, communities, link_prediction, node_similarity, path_embeddings
from neo4j_agent_memory.write.stage_run import StageRun
from support.recording import dump


@pytest.mark.parametrize(("step", "builder", "subject"), [
    pytest.param(communities, "build_graph", "an edge", id="communities"),
    pytest.param(path_embeddings, "build_graph", "an edge", id="path_embeddings"),
    pytest.param(link_prediction, "build_graph", "an edge", id="link_prediction"),
    pytest.param(betweenness, "bridge_graph", "a node", id="betweenness"),
    pytest.param(node_similarity, "bipartite", "a pair", id="node_similarity"),
])
async def test_foreign_endpoint(store, config, monkeypatch, step, builder, subject):
    recording = RecordingStore(store)
    memory = Memory(recording, config=config)
    await memory.setup()
    own = await entity(memory, "alice", "Ana")
    foreign = await entity(memory, "bob", "Bob")
    before = await dump(store)
    recording.reset()

    # The builders normally filter out unknown endpoints. Corrupt their result
    # after the real scoped reads, before the step can project or write it.
    def corrupt(entities, *args):
        if {row["id"] for row in entities} != {own}:
            pytest.fail("the test needs only Alice's entity")
        nodes, edges = [own, foreign], [[0, 1, 1.0]]
        return (nodes, [], edges) if step is betweenness else (nodes, edges)

    monkeypatch.setattr(step, builder, corrupt)
    message = f"{subject} reached an entity of another user"
    with pytest.raises(ProcessingError, match=message) as caught:
        if step is communities:
            run = StageRun(memory, communities.CommunitiesStep(), asyncio.Semaphore(1))
            await communities._run_user(run, "alice", 1, [], analyse.AfterPass(), "config")
        elif step is path_embeddings:
            run = StageRun(memory, path_embeddings.PathEmbeddingsStep(memory), asyncio.Semaphore(1))
            await path_embeddings.user_paths(run, "alice", config.path_embeddings, "config", 1)
        elif step is link_prediction:
            await link_prediction.suggestions(memory, "alice", config.link_prediction)
        elif step is betweenness:
            await betweenness.compute(memory, "alice", config.betweenness)
        else:
            await node_similarity.offered_pairs(memory, "alice", config.resolve)

    # Explicit failures also run in the optimized interpreter below.
    report = caught.value.result.stage(step.__name__.rsplit(".", 1)[-1])
    if report is None or report.failed != (message,):
        pytest.fail("missing the stage and its original isolation failure")
    if recording.writes or recording.gds or await dump(store) != before:
        pytest.fail("foreign endpoint reached a projection or write")


def test_optimized_python_keeps_isolation_checks():
    result = subprocess.run(
        [sys.executable, "-O", "-m", "pytest", "-q", "--assert=plain",
         f"{__file__}::test_foreign_endpoint", "-k", "relate"],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode:
        pytest.fail(result.stdout + result.stderr)
