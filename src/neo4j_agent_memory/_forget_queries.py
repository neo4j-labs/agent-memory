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
    revisions: bool = False
    versions: bool = False

    def _before_limit(self) -> str:
        # A memory can have more revisions than fit in a single batch. Take
        # only its revisions until none remain, then take the owner on the
        # following pass. A crash cannot leave an unreachable revision.
        if not self.revisions:
            return ""
        # The transactional skill match already yields versions alongside
        # their owner. In a bounded job only the children are safe to erase
        # while any revision or concurrent head remains.
        if self.versions:
            return (f"OPTIONAL MATCH ({self.target})-[:EARLIER_REVISION|HAS_VERSION]->(prior) "
                    f"WHERE prior:MemoryRevision OR prior:SkillVersion "
                    f"WITH DISTINCT coalesce(prior, {self.target}) AS {self.target} ")
        return (f"OPTIONAL MATCH ({self.target})-[:EARLIER_REVISION]->(prior:MemoryRevision) "
                f"WITH coalesce(prior, {self.target}) AS {self.target} ")

    def _statement(self, tail: str) -> str:
        statement = f"{self.match} {tail}"
        return scoped(statement) if self.scoped_match else statement

    @cached_property
    def statement(self) -> str:
        if self.revisions:
            return self._statement(delete_with_revisions(self.target))
        return self._statement(self.action)

    def _batch(self) -> str:
        order = f" ORDER BY {self.target}.id" if self.revisions else ""
        return self._before_limit() + f"WITH {self.target}{order} LIMIT $batchNodes "

    @cached_property
    def bounded(self) -> str:
        if self.revisions:
            return self._statement(
                self._before_limit() + f"WITH DISTINCT {self.target} WHERE any(row IN $batchRows WHERE "
                f"size(labels({self.target})) = size(row.labels) AND all(label IN row.labels WHERE label IN labels({self.target})) "
                f"AND CASE WHEN {self.target}:MemoryRevision THEN {self.target}.identifier = row.identifier "
                f"AND {self.target}.rev = row.rev ELSE {self.target}.id = row.id END) " + self.action
            )
        return self._statement(self._batch() + self.action)

    @cached_property
    def remaining(self) -> str:
        refs = ""
        if self.revisions:
            v = self.target
            refs = (f", collect({{id:{v}.id, labels:labels({v}), "
                    f"identifier:CASE WHEN {v}:MemoryRevision THEN {v}.identifier END, "
                    f"rev:CASE WHEN {v}:MemoryRevision THEN {v}.rev END}}) AS batchRows, "
                    f"collect(CASE WHEN {v}.identifier IS NOT NULL AND NOT {v}:MemoryRevision THEN "
                    f"{{identifier: {v}.identifier, space: {v}.space}} END) AS refs")
        return self._statement(self._batch() + f"RETURN count({self.target}) AS n" + refs)


def delete_with_revisions(target: str) -> str:
    """A transactional delete can remove all heads and history at once."""
    return (f"OPTIONAL MATCH ({target})-[:EARLIER_REVISION]->(prior:MemoryRevision) "
            f"DETACH DELETE prior, {target}")
