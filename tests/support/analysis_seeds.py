"""Seed analysis results without running the scheduler or calling a model."""

from neo4j_agent_memory.write.betweenness import betweenness_ops
from neo4j_agent_memory.write.entity_structure import neighbourhood_ops
from neo4j_agent_memory.write.link_prediction import suggestion_ops
from neo4j_agent_memory.write.structural import structure_ops


async def write_neighbourhoods(memory, user, vectors, *, config="given", size=0):
    return await memory._write_for_user(user, neighbourhood_ops(memory, user, vectors, config, size))


async def write_structure(memory, user, vectors, edges, *, config="given", size=0):
    return await memory._write_for_user(user, structure_ops(memory, user, vectors, edges, config, size))


async def write_suggestions(memory, user, rows, *, config="given", size=0):
    return await memory._write_for_user(user, suggestion_ops(memory, user, rows, config, size))


async def write_betweenness(memory, user, scores, *, config="given", size=0):
    return await memory._write_for_user(user, betweenness_ops(memory, user, scores, config, size))
