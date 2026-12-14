"""Verify local slice reapplication independently of transport."""

from datetime import timedelta

import pytest

from neo4j_agent_memory import LocalStoreError
from neo4j_agent_memory._slice_format import read
from support.hostile_slices import payload
from support.recording import dump


async def assert_reissued_refused(cache, clock, path, reason):
    # Give a previously valid body a fresh timestamp to exercise the cache's
    # own deletion records independently of the older-slice check.
    before = await dump(cache.store)
    clock.now += timedelta(minutes=1)
    header, rows = read(path)
    path.write_bytes(payload(dict(header, issuedAt=clock.now), rows))
    with pytest.raises(LocalStoreError, match=reason):
        await cache.slices.apply(path)
    assert await dump(cache.store) == before
