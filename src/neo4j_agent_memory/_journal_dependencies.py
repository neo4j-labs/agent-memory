"""References shared by journal persistence, delivery, and replay admission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory


def _id(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


@dataclass(frozen=True, slots=True)
class References:
    operation: str | None
    conversation: str | None
    agent: str | None
    user: str | None
    step: str | None
    trace: str | None

    @classmethod
    def from_fields(cls, operation: object, scope: Mapping, args: Mapping) -> References:
        return cls(_id(operation), _id(scope.get("conversation_id")), _id(scope.get("agent_id")),
                   _id(scope.get("user_id")), _id(args.get("step_id")), _id(args.get("trace_id")))

    @classmethod
    def from_envelope(cls, data: dict) -> References:
        scope, args = data.get("scope"), data.get("args")
        return cls.from_fields(data.get("op"), scope if isinstance(scope, dict) else {},
                               args if isinstance(args, dict) else {})

    def keys(self, traces: Mapping[str, str]) -> set[tuple[str, str]]:
        trace = self.trace or (traces.get(self.step) if self.step else None)
        return {(kind, value) for kind, value in (
            ("conversation", self.conversation), ("trace", trace), ("step", self.step)) if value}

    def step_record(self, traces: Mapping[str, str]) -> dict[str, str]:
        if self.operation == "reasoning.add_step" and self.step and self.trace:
            return {"stepId": self.step, "traceId": self.trace}
        if self.operation == "reasoning.record_tool_call" and self.step in traces:
            return {"traceId": traces[self.step]}
        return {}


async def step_traces(memory: Memory, operations: Sequence[References], agent: str | None) -> dict[str, str]:
    """Include steps accepted in an earlier request and steps not yet created."""
    traces = {op.step: op.trace for op in operations if op.operation == "reasoning.add_step" and op.step and op.trace}
    refs = [{"step": op.step, "user": op.user} for op in operations
            if op.operation == "reasoning.record_tool_call" and op.agent == agent and op.step and op.user]
    if refs:
        found = await memory._read(
            "UNWIND $refs AS ref MATCH (s:AgentStep {id:ref.step})<-[:HAS_STEP]-(t:ReasoningTrace {userId:ref.user}) "
            "MATCH (:Conversation {id:t.conversationId, agentId:$agent}) RETURN s.id AS step, t.id AS trace",
            {"refs": refs, "agent": agent},
        )
        traces.update((row["step"], row["trace"]) for row in found)
    return traces
