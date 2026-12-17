"""Measure and check bounded run reports on both stores."""

import gc
from weakref import ref

from neo4j_agent_memory._batching import BATCH_SIZE
from support.scale_metrics import MeteredStore


class _RunId(str):
    """A weak-referenceable value to detect retained ids or measurements."""


class RunPageMeter(MeteredStore):
    """Each selected page feeds a detail query before the next page is read."""

    def reset(self, *, check_release=True):
        super().reset()
        self.check_release = check_release
        self.pending = None
        self.pages = []
        self.projections = set()
        self.first_id = None

    async def measure(self, report, *, check_release=True):
        self.reset(check_release=check_release)
        result = await report
        assert self.pending is None
        assert all(n <= BATCH_SIZE for sizes in self.list_lengths.values() for n in sizes)
        return result, self.rows

    async def read(self, cypher, params):
        if "excluded" in params and "limit" in params:
            assert self.pending is None
            assert params["limit"] <= BATCH_SIZE
            if len(self.pages) == 2 and self.first_id is not None:
                gc.collect()  # Bolt driver results may still be in reference cycles.
                assert self.first_id() is None
            result = await super().read(cypher, params)
            if "cursor" in params:
                assert len(result) == 1 and result[0].keys() == {"runs", "startedAt"}
                rows = result[0]["runs"]
                assert isinstance(rows, list)
            else:
                rows = result
                assert all("runs" not in row and "startedAt" in row for row in rows)
            assert len(rows) <= params["limit"]
            self.projections.update(frozenset(row) for row in rows)
            if rows:
                if not self.pages and self.check_release:
                    rows[0]["id"] = _RunId(rows[0]["id"])
                    self.first_id = ref(rows[0]["id"])
                self.pending = [r["id"] for r in rows]
                self.pages.append(len(rows))
            return result
        rows = await super().read(cypher, params)
        if self.pending is not None and params.get("ids") == self.pending:
            self.pending = None
        return rows


async def seed_runs(store, agent, prefix, n, when):
    await store.write(
        "UNWIND range(1, $n) AS i CREATE (:Conversation {id:$prefix+toString(i), space:'user:u', "
        "userId:'u', agentId:$agent, success:false, createdAt:$when, startedAt:CASE WHEN i % 2 = 0 THEN $when END})",
        {"n": n, "agent": agent, "prefix": prefix, "when": when})
