"""A forget operation in its transactional, bounded-write and bounded-read forms."""

from dataclasses import dataclass
from functools import cached_property

from neo4j_agent_memory._scope_filter import scoped


@dataclass(frozen=True)
class RevisionOwner:
    label: str
    scope: str
    versions: bool = False

    def keyed_match(self, index: int) -> str:
        node = f"head{index}"
        children = "[:EARLIER_REVISION|HAS_VERSION]" if self.versions else "[:EARLIER_REVISION]"
        scope = self.scope.replace("owner.", f"{node}.").replace("(owner)", f"({node})")
        return (f"OPTIONAL MATCH ({node}:{self.label} {{id:row.id}}) "
                f"WHERE NOT 'MemoryRevision' IN row.labels AND {scope} "
                f"AND NOT EXISTS {{ MATCH ({node})-{children}->() }} ")

    def owns_revision(self) -> str:
        return f"EXISTS {{ MATCH (prior)<-[:EARLIER_REVISION]-(owner:{self.label}) WHERE {self.scope} }}"


@dataclass(frozen=True)
class ForgetStep:
    match: str
    target: str
    action: str
    scoped_match: bool = False
    owners: tuple[RevisionOwner, ...] = ()

    @property
    def revisions(self) -> bool:
        return bool(self.owners)

    def _before_limit(self) -> str:
        # A memory can have more revisions than fit in a single batch. Take
        # only its revisions until none remain, then take the owner on the
        # following pass. A crash cannot leave an unreachable revision.
        if not self.revisions:
            return ""
        # The transactional skill match already yields versions alongside
        # their owner. In a bounded job only the children are safe to erase
        # while any revision or concurrent head remains.
        if any(owner.versions for owner in self.owners):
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
            heads = []
            for index, owner in enumerate(self.owners):
                heads.append(f"CASE WHEN '{owner.label}' IN row.labels THEN head{index} END")
            revision_owners = " OR ".join(owner.owns_revision() for owner in self.owners)
            matches = "".join(owner.keyed_match(index) for index, owner in enumerate(self.owners))
            statement = (
                "UNWIND $batchRows AS row "
                "OPTIONAL MATCH (prior:MemoryRevision {identifier:row.identifier, rev:row.rev}) "
                f"WHERE 'MemoryRevision' IN row.labels AND ({revision_owners}) "
                f"{matches}WITH row, coalesce(prior, {', '.join(heads)}) AS {self.target} "
                f"WHERE size(labels({self.target})) = size(row.labels) "
                f"AND all(label IN row.labels WHERE label IN labels({self.target})) "
                f"WITH DISTINCT {self.target} " + self.action
            )
            return scoped(statement) if self.scoped_match else statement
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
