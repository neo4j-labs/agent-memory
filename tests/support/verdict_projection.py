"""Compare bounded verdict reads with the full history on both stores."""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from neo4j_agent_memory import Memory
from neo4j_agent_memory.namespaces.verdicts import history
from neo4j_agent_memory.queries import VERDICT_HISTORY
from support.scale_metrics import MeteredStore

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class VerdictMeter(MeteredStore):
    """Measure only verdict reads, independently of selection and evidence rows."""

    _measuring = False

    @contextmanager
    def projection(self, ids, *later, returned=None):
        self.verdicts = MeteredStore(self.inner)
        self.requested, self.returned = [], []
        self._measuring = True
        try:
            yield
        finally:
            self._measuring = False
        groups = (ids, *later)
        requested = [cid for group in groups for cid in group]
        expected = requested if returned is None else returned
        assert self.verdicts.statements == sum((len(group) + 999) // 1000 for group in groups)
        assert self.verdicts.list_lengths.get("ids", []) == [
            min(1000, len(group) - i) for group in groups for i in range(0, len(group), 1000)]
        assert sorted(self.requested) == sorted(requested)
        assert self.verdicts.rows == len(expected)
        assert sorted(self.returned) == sorted(expected)

    async def read(self, cypher, params):
        # Discovery counts votes per statement. Only the subsequent lookup
        # with selected run ids projects verdicts.
        if not self._measuring or ":Verdict" not in cypher or "ids" not in params:
            return await super().read(cypher, params)
        assert cypher != VERDICT_HISTORY
        self.requested.extend(params["ids"])
        rows = await self.verdicts.read(cypher, params)
        for row in rows:
            self.returned.append(row["id"])
            assert row["id"] in params["ids"]
            assert row.keys() <= {"id", "effective", "n"}
            assert isinstance(row.get("n", 0), int)
            value = row["effective"]
            if isinstance(value, dict):
                assert value.keys() == {"value", "score", "source"}
                assert all(isinstance(v, (str, float, type(None))) for v in value.values())
            else:
                assert isinstance(value, (str, float, type(None)))
        return rows


async def seeded(store, config, *, runs=1, count=1):
    """Two statements share every source message. Verdict ids break timestamp ties."""
    memory = Memory(VerdictMeter(store), config=config.with_values({"agents.enabled": True, "curation.enabled": True}))
    await memory.setup()
    ids = [f"run-{i:04d}" for i in range(runs)]
    await store.write(
        "CREATE (s:Statement {id:'first', agentId:'a', space:'agent:a'}), "
        "(t:Statement {id:'second', agentId:'a', space:'agent:a'}) WITH s,t UNWIND $ids AS cid "
        "CREATE (c:Conversation {id:cid, userId:'u', agentId:'a', space:'user:u', createdAt:$now})"
        "-[:HAS_MESSAGE]->(m:Message {id:cid, index:0, role:'user', content:'ask', space:'user:u'}) "
        "CREATE (s)-[:EXTRACTED_FROM]->(m) CREATE (t)-[:EXTRACTED_FROM]->(m) "
        "WITH c UNWIND $suffixes AS suffix "
        "CREATE (c)-[:HAS_VERDICT]->(:Verdict {id:c.id+suffix, createdAt:$now, source:'human', value:'success', "
        "score:0.8, rationale:'private'})",
        {"ids": ids, "now": NOW, "suffixes": [f"-{i:04d}" for i in range(count)]})
    return memory, ids


async def mixed_histories(store, config):
    cases = [
        [],
        [("judge", "cannot_tell", .1, 1)],
        [("judge", "partial", .3, 1), ("judge", "cannot_tell", .2, 2)],
        [("human", "success", .7, 1), ("judge", "failure", .1, 2)],
        [("human", "failure", .2, 1), ("human", "cannot_tell", None, 2)],
        [("human", "failure", .1, 1), ("human", "success", None, 1)],
        [("judge", "success", .9, 1), ("judge", "failure", None, 1)],
    ]
    m, ids = await seeded(store, config, runs=len(cases), count=0)
    await store.write(
        "UNWIND $rows AS row MATCH (c:Conversation {id:row.run}) "
        "CREATE (c)-[:HAS_VERDICT]->(v:Verdict) SET v += row.props",
        {"rows": [dict(run=cid, props=dict(id=f"{cid}-{i}", source=source, value=value, score=score,
                                          createdAt=NOW + timedelta(seconds=second)))
                  for cid, entries in zip(ids, cases)
                  for i, (source, value, score, second) in enumerate(entries)]})
    records = await history(m, ids)
    assert [len(records[cid]) for cid in ids] == [len(entries) for entries in cases]
    return m, records
