"""Shared fakes and canned Neo4j rows for context assembly tests."""

from __future__ import annotations

import asyncio
from typing import Any

from neo4j_agent_memory.judge import Judgement, YesNo


class FakeClient:
    """Answers each read from canned rows, chosen by a marker in the query."""

    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        self.rows = rows
        self.queries: list[str] = []

    async def execute_read(self, query: str, parameters: dict[str, Any] | None = None, **_: Any):
        self.queries.append(query)
        for marker, rows in self.rows.items():
            if marker in query:
                return [dict(row) for row in rows]
        return []


class FakeEmbedder:
    async def embed(self, text: str) -> list[float]:
        return [0.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


def _session_rows() -> dict[str, list[dict[str, Any]]]:
    messages = [
        {
            "id": f"m{i}",
            "role": "user" if i % 2 == 0 else "assistant",
            "chars": 40,
            "timestamp": "2024-03-15T00:00:00Z",
        }
        for i in range(8)
    ]
    return {
        "RETURN count(m) AS messages": [{"messages": len(messages)}],
        "size(m.content) AS chars": messages,
        "message_embedding_idx": [{"id": "m4", "score": 0.9}, {"id": "m0", "score": 0.8}],
        "RETURN m.id AS id, m.content AS content": [
            {"id": f"m{i}", "content": f"content {i}"} for i in range(8)
        ],
        "fact_embedding_idx": [
            {
                "id": "f1",
                "text": "The user has never used Docker.",
                "message_index": 4,
                "said_at": "2024-03-15",
                "event_date": None,
                "score": 0.9,
            },
            {
                "id": "f2",
                "text": "The user deployed with Docker.",
                "message_index": 0,
                "said_at": "2024-03-15",
                "event_date": "2024-03-10",
                "score": 0.8,
            },
        ],
        "SUPERSEDED_BY|CONTRADICTS": [
            {
                "type": "CONTRADICTS",
                "source": "f1",
                "target": "f2",
                "id": "f2",
                "text": "The user deployed with Docker.",
                "message_index": 0,
                "said_at": "2024-03-15",
                "event_date": "2024-03-10",
            },
        ],
        "MATCH (p:Preference": [
            {
                "id": "p1",
                "text": "The user wants version numbers always included.",
                "kind": "instruction",
                "message_index": 2,
                "score": 0.7,
            },
        ],
        "MATCH (s:Summary": [
            {
                "start_index": 0,
                "end_index": 7,
                "text": "- Docker deployment.",
                "start_time": "2024-03-15T00:00:00Z",
            },
        ],
    }


class FakeJudge:
    """Answers each question through ``answer(name, question, state)``."""

    name = "fake-judge"

    def __init__(self, answer: Any = None) -> None:
        self.answer = answer or (lambda *_: None)
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    async def judge(self, state: Any, questions: dict[str, Any]) -> dict[str, Judgement]:
        self.calls.append((state, dict(questions)))
        answers: dict[str, Judgement] = {}
        for name, question in questions.items():
            given = self.answer(name, question, state)
            if isinstance(question, YesNo):
                answers[name] = Judgement(float(given or 0.0))
            else:
                probabilities = given or {next(iter(question.options)): 1.0}
                choice = max(probabilities, key=probabilities.get)
                answers[name] = Judgement(probabilities[choice], choice, probabilities)
        return answers


def _decision_rows() -> list[dict[str, Any]]:
    return [
        {
            "id": "d1",
            "text": "The user decided to hash passwords with Argon2.",
            "chosen": "Argon2",
            "alternatives": ["bcrypt"],
            "reason": "faster logins",
            "status": "decided",
            "message_index": 2,
            "said_at": "2024-03-15",
            "event_date": None,
            "changed_at": None,
            "score": 0.8,
        },
        {
            "id": "d2",
            "text": "The user decided to use Bootstrap.",
            "chosen": "Bootstrap",
            "alternatives": [],
            "reason": None,
            "status": "considering",
            "message_index": 4,
            "said_at": "2024-03-15",
            "event_date": None,
            "changed_at": 6,
            "score": 0.6,
        },
    ]


def _typed_rows() -> dict[str, list[dict[str, Any]]]:
    """A session whose entities carry domain types, mentioned by the user."""
    rows = _session_rows()
    rows["MENTIONS]->(e:Entity)"] = [
        {
            "id": "e1",
            "name": "Todoist",
            "type": "OBJECT",
            "subtype": "SOFTWARE",
            "message_ids": ["m0", "m4"],
        },
        {
            "id": "e2",
            "name": "Asana",
            "type": "OBJECT",
            "subtype": "SOFTWARE",
            "message_ids": ["m2"],
        },
        {
            "id": "e3",
            "name": "Excel",
            "type": "OBJECT",
            "subtype": "SOFTWARE",
            "message_ids": ["m1"],
        },
        {
            "id": "e4",
            "name": "Joshua",
            "type": "PERSON",
            "subtype": None,
            "message_ids": ["m0", "m2"],
        },
        {"id": "e5", "name": "Linda", "type": "PERSON", "subtype": None, "message_ids": ["m6"]},
    ]
    rows["entity_embedding_idx"] = [{"id": "e1", "score": 0.9}, {"id": "e4", "score": 0.6}]
    return rows


class RecordingClient(FakeClient):
    """A fake client that also keeps the parameters of each read."""

    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        super().__init__(rows)
        self.parameters: list[tuple[str, dict[str, Any]]] = []

    async def execute_read(self, query: str, parameters: dict[str, Any] | None = None, **_: Any):
        self.parameters.append((query, parameters or {}))
        return await super().execute_read(query, parameters)

    def asked(self, marker: str) -> list[dict[str, Any]]:
        return [params for query, params in self.parameters if marker in query]


class ConcurrentSessionClient(RecordingClient):
    """Hold the three skeleton reads until all of them have started."""

    MARKERS = (
        "size(m.content) AS chars",
        "collect(DISTINCT m.id) AS message_ids",
        "coalesce(r.source_message_ids, []) AS message_ids",
    )

    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        super().__init__(rows)
        self.active = 0
        self.max_active = 0
        self.started: list[str] = []
        self.release = asyncio.Event()

    async def execute_read(self, query: str, parameters: dict[str, Any] | None = None, **_: Any):
        marker = next((marker for marker in self.MARKERS if marker in query), None)
        if marker is None:
            return await super().execute_read(query, parameters)
        self.started.append(marker)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if len(self.started) == len(self.MARKERS):
            self.release.set()
        try:
            await self.release.wait()
            return await super().execute_read(query, parameters)
        finally:
            self.active -= 1


def _thread(identifier: str, title: str, summary: str, score: float, **more: Any) -> dict[str, Any]:
    return {
        "id": identifier,
        "level": 0,
        "title": title,
        "summary": summary,
        "messages": [0, 2, 6],
        "first_index": 0,
        "last_index": 6,
        "ancestors": [],
        "score": score,
        **more,
    }


def _related_rows() -> dict[str, list[dict[str, Any]]]:
    """The typed session, with relationships between its entities."""
    rows = _typed_rows()
    rows["coalesce(r.source_message_ids, []) AS message_ids"] = [
        {"a": "e4", "b": "e1", "type": "USES", "support": 3, "message_ids": ["m2"]},
        {"a": "e1", "b": "e2", "type": "REPLACES", "support": 1, "message_ids": ["m6"]},
        {"a": "e5", "b": "e3", "type": "USES", "support": 1, "message_ids": []},
    ]
    return rows
