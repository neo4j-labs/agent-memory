"""Compare runs with the eight committed compatibility recordings.

Statement history lives in `recording_statements.py`; translation lives in
`recording_translation.py`. This module keeps the recording tests' established imports and owns
loading, optionally rewriting, and comparing their fixtures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from neo4j_agent_memory import queries as Q
from support.recording_identity import normalise_minted
from support.recording_statements import (
    RECALL_SKILL_VECTOR_PAGE,
    RECORDING_ADDED,
    RECORDING_AFTER,
    RECORDING_BEFORE,
    RECORDING_CHANGED,
    RECORDING_STATEMENTS,
    RECORDING_STORE,
    RECORDINGS,
    EXACT_RECORDINGS,
    Added,
    After,
    Before,
    Changed,
    Placed,
    Replacement,
    StoredNode,
)
from support.recording_translation import before_overfetch, old_statement, translate

__all__ = [
    "RECALL_SKILL_VECTOR_PAGE",
    "RECORDING_ADDED",
    "RECORDING_AFTER",
    "RECORDING_BEFORE",
    "RECORDING_CHANGED",
    "RECORDING_STATEMENTS",
    "RECORDING_STORE",
    "RECORDINGS",
    "Added",
    "After",
    "Before",
    "Changed",
    "Placed",
    "Replacement",
    "StoredNode",
    "assert_as_recorded",
    "before_overfetch",
    "expected_recording",
    "old_statement",
    "translate",
]



def before_forget_guards(calls: list[Any]) -> list[Any]:
    """Exclude guard reads for the older reconciliation call digest."""
    return [call for call in calls if not (call[0] == "read" and call[1] in (Q.FORGET_JOB, Q.FORGET_JOBS))]


def raw_recording(fixture: Path, recording: dict, env: str, backend: str | None = None) -> dict:
    """Load the exact recording, rewriting only the requested engine in recording mode."""
    if os.environ.get(env) == "1":
        if backend is None:
            saved: Any = recording
        else:
            saved = json.loads(fixture.read_text()) if fixture.is_file() else {}
            saved[backend] = recording
        fixture.parent.mkdir(exist_ok=True)
        fixture.write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    loaded = json.loads(fixture.read_text())
    return loaded if backend is None else loaded[backend]


def expected_recording(name: str, fixture: Path, recording: dict, env: str, backend: str | None = None) -> dict:
    loaded = raw_recording(fixture, recording, env, backend)
    return loaded if name in EXACT_RECORDINGS else translate(name, loaded)


def assert_as_recorded(recording: dict, expected: dict) -> None:
    """The run holds the recording's parts, and each is equal to the recorded one."""
    recording, expected = normalise_minted(recording), normalise_minted(expected)
    assert sorted(recording) == sorted(expected)
    for key in expected:
        assert recording[key] == expected[key], key
