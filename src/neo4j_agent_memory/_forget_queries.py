"""A forget operation in its transactional, bounded-write and bounded-read forms."""

from dataclasses import dataclass
from functools import cached_property

from neo4j_agent_memory._scope_filter import scoped


@dataclass(frozen=True)
class ForgetStep:
    match: str
    target: str
    action: str
    scoped_match: bool = False

    def _statement(self, tail: str) -> str:
        statement = f"{self.match} {tail}"
        return scoped(statement) if self.scoped_match else statement

    @cached_property
    def statement(self) -> str:
        return self._statement(self.action)

    @cached_property
    def bounded(self) -> str:
        return self._statement(f"WITH {self.target} LIMIT $batchNodes {self.action}")

    @cached_property
    def remaining(self) -> str:
        return self._statement(f"WITH {self.target} LIMIT $batchNodes RETURN count({self.target}) AS n")
