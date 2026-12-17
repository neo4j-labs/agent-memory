"""Test that a group of independent reads overlaps and joins before its caller returns."""

import asyncio

import pytest

from neo4j_agent_memory import StoreError


class ReadBarrier:
    def __init__(self, count, outcome):
        self.count = count
        self.outcome = outcome
        self.started = set()
        self.finished = set()
        self.ready = asyncio.Event()
        self.error = StoreError("read failed")

    async def wait(self, query, *, fail):
        """Let the selected read fail only after all its siblings have started."""
        self.started.add(query)
        if len(self.started) == self.count:
            self.ready.set()
        try:
            await self.ready.wait()
            if self.outcome == "error" and fail:
                raise self.error
            if self.outcome != "success":
                await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)  # Cleanup must finish even when the caller cancels.
            self.finished.add(query)

    async def check(self, operation):
        async with asyncio.timeout(5):
            if self.outcome == "cancel":
                task = asyncio.create_task(operation)
                try:
                    await self.ready.wait()
                finally:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
            elif self.outcome == "error":
                with pytest.raises(StoreError) as caught:
                    await operation
                assert caught.value is self.error
            else:
                await operation
        assert len(self.started) == self.count
        assert self.finished == self.started
