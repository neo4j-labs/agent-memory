"""The protocol and JSON types do not depend on a particular HTTP library."""

import json

import pytest

from neo4j_agent_memory.remote import Ack, MemoryRemote, PullRequest, RemoteInfo
from neo4j_agent_memory.slices import SliceBudget


@pytest.mark.parametrize("value", [
    PullRequest(),
    PullRequest(["alice"], True, ["node"], SliceBudget(0, 10)),
    RemoteInfo("1.0", "1.2", 2, None, 16, "store:local", "desk", ["*"]),
    Ack("one", "duplicate"),
    Ack("two", "blocked", "dependency"),
])
def test_wire_round_trip(value):
    wire = json.loads(json.dumps(value.to_dict()))
    assert type(value).from_dict(wire) == value


@pytest.mark.parametrize("bad", [
    {"users": "alice"}, {"users": [""]}, {"personal_vectors": "false"}, {"budget": {"max_items": 1}},
    {"budget": {"max_items": -1, "max_bytes": 1}}, {"pinned": [1]}, {"agent_id": "other"},
])
def test_invalid_pull_request(bad):
    with pytest.raises((TypeError, ValueError)):
        PullRequest.from_dict(bad)


def test_unknown_ack():
    with pytest.raises(ValueError):
        Ack.from_dict({"entry_id": "one", "result": "unknown"})


def test_protocol():
    class Offline:
        async def identify(self): ...
        async def pull(self, request, target): ...
        async def push(self, entries): ...

    assert isinstance(Offline(), MemoryRemote)
    assert not isinstance(object(), MemoryRemote)
