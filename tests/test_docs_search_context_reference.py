"""Checks that keep the search legs and context sections reference true to the code.

The reference pages (docs/modules/ROOT/pages/reference/search-legs.adoc and
context-sections.adoc) include partials that docs/tools/generate_search_context_reference.py
writes from the code and from docs/tools/search_context_notes.toml:

- the committed partials must equal what the generator writes now;
- the generator must stop when the code has a leg, a section or a `search.*` or `context.*`
  configuration value that the notes do not describe, so a new one fails here until the
  reference has it;
- every reason the notes quote for a leg's status must be a string of the code.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "docs" / "tools"
SOURCES = [ROOT / "src" / "neo4j_agent_memory" / f"{name}.py" for name in ("search", "context", "graph_legs", "retention")]


def _generator():
    spec = importlib.util.spec_from_file_location("generate_search_context_reference",
                                                  TOOLS / "generate_search_context_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATOR = _generator()


def test_reference_is_what_the_code_generates():
    for path, text in GENERATOR.render().items():
        assert path.read_text(encoding="utf-8") == text, (
            f"{path.name} is stale: run `uv run python docs/tools/generate_search_context_reference.py`")


def test_every_leg_and_section_of_the_code_is_described():
    notes = GENERATOR.load_notes()
    assert set(GENERATOR.code_legs()) == set(notes["legs"])
    assert GENERATOR.section_order() == [entry["variable"] for entry in notes["sections"].values()]


def _without(notes: dict, path: tuple[str, ...]) -> dict:
    changed = copy.deepcopy(notes)
    target = changed
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return changed


@pytest.mark.parametrize("path", [("legs", "pagerank"), ("sections", "timeline"), ("reports", "recency")],
                         ids=lambda p: ".".join(p))
def test_a_leg_section_or_value_missing_from_the_notes_stops_the_generator(path):
    with pytest.raises(SystemExit):
        GENERATOR.check(_without(GENERATOR.load_notes(), path))


def test_a_value_claimed_twice_stops_the_generator():
    notes = copy.deepcopy(GENERATOR.load_notes())
    notes["context_general"]["values"].append("context.timeline")
    with pytest.raises(SystemExit):
        GENERATOR.check(notes)


def _code_strings() -> set[str]:
    """Every string literal of the sources, and every f-string with `{}` for each part it fills in."""
    found = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.JoinedStr):
                found.add("".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                found.add(node.value)
    return found


def _quoted_reasons() -> list[tuple[str, str]]:
    notes = GENERATOR.load_notes()
    out = []
    for group in ("legs", "reports"):
        for name, entry in notes[group].items():
            for key in ("off", "skipped", "reasons"):
                out += [(f"{group}.{name}.{key}", text) for text in entry.get(key, ())]
    return out


@pytest.mark.parametrize("where,text", _quoted_reasons(), ids=lambda value: value if "." in value else None)
def test_every_quoted_reason_is_a_string_of_the_code(where, text):
    assert text in _code_strings(), f"{where}: {text!r} is not a string of {', '.join(p.name for p in SOURCES)}"


# --- What the pages say in prose, against the code ----------------------------------------------


def test_search_merges_rank_by_rank_in_the_order_the_legs_ran():
    """search-legs.adoc, "In `search()`": the first row of each leg, then the second of each, in
    the order the legs ran; a repeated item keeps its first place and adds its score."""
    from types import SimpleNamespace

    from neo4j_agent_memory import search

    legs = [(search.VECTOR, [{"id": "a", "score": 0.9}, {"id": "b", "score": 0.8}]),
            (search.FULLTEXT, [{"id": "c", "score": 3.0}, {"id": "a", "score": 2.0}, {"id": "d", "score": 1.0}])]
    hits = search._merge("message", SimpleNamespace(build=dict), legs, 10)
    assert [hit.id for hit in hits] == ["a", "c", "b", "d"]
    assert hits[0].scores == {search.VECTOR: 0.9, search.FULLTEXT: 2.0}
    assert [hit.id for hit in search._merge("message", SimpleNamespace(build=dict), legs, 2)] == ["a", "c"]


def test_search_runs_the_vector_leg_before_the_fulltext_leg():
    """The order the merge follows: `run_legs` returns the vector leg's rows first."""
    import asyncio

    from neo4j_agent_memory import MemoryConfig, Scope, search

    class Store:
        async def read(self, cypher, params):
            return [{"pageSize": 0, "rows": []}]  # a paged statement's one row, empty

    legs, reports = asyncio.run(search.run_legs(
        Store(), MemoryConfig(), "hotel", Scope("alice"), "message", 10, [0.0] * 8))
    assert [leg for leg, _ in legs] == [search.VECTOR, search.FULLTEXT]
    assert [report.leg for report in reports] == [search.VECTOR, search.FULLTEXT]


def test_a_leg_the_code_reports_and_the_notes_lack_stops_the_generator(monkeypatch):
    monkeypatch.setattr(GENERATOR, "code_report_legs", lambda: GENERATOR.noted_report_legs(GENERATOR.load_notes()) | {"brandnew"})
    with pytest.raises(SystemExit, match="brandnew"):
        GENERATOR.check(GENERATOR.load_notes())


def test_every_leg_name_the_code_reports_is_described():
    notes = GENERATOR.load_notes()
    assert GENERATOR.code_report_legs() <= GENERATOR.noted_report_legs(notes)


def test_the_token_estimate_is_what_the_pages_say():
    """The pages say a token is estimated as a fixed number of characters, rounded up, and write
    that number from the numbers partial; a change to `estimate_tokens` changes the partial
    (and fails test_reference_is_what_the_code_generates) or stops the generator."""
    from neo4j_agent_memory.model_calls import estimate_tokens

    per_token = {"four": 4}.get(GENERATOR.numbers()["chars-per-token"])
    assert per_token is not None, "the partial no longer says four: check every page that writes {chars-per-token}"
    for text in ("", "a", "abcd", "abcde", "x" * 401):
        assert estimate_tokens(text) == -(-len(text) // per_token)


_NUMBER_PHRASES = ("divided by four", "about four characters", "1.65 times", "add up to 1.65")


def test_pages_do_not_type_the_numbers_the_code_decides():
    """A number the numbers partial holds is written as its attribute, never typed."""
    pages = ROOT / "docs" / "modules" / "ROOT"
    found = []
    for path in [*pages.joinpath("pages").rglob("*.adoc"), *pages.joinpath("partials").rglob("*.adoc")]:
        if "generated" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        found += [f"{path.relative_to(pages)}: {phrase!r}" for phrase in _NUMBER_PHRASES if phrase in text]
    assert not found, "write these with the attributes of partials/generated/search-context-numbers.adoc: " + "; ".join(found)
