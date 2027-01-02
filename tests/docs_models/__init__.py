"""Scripted stand-ins for the models of the documentation's model-backed examples.

A model-backed example (docs/README.md, "Add a model-backed example") imports its embedder
and LLM from `models.py`, the file a reader saves from one of the page's provider tabs
(`models_openai.py`, `models_ollama.py`). The tests never call a model: they write a
`models.py` into the run directory that imports the same names from a module of this
package, `default` unless the group's `group.toml` names another (`stand_in = "..."`).

Every stand-in here is deterministic, needs no key, no network and no server, and
subclasses neo4j-graphrag's own interface, so the library takes the same code path it
takes with the provider's class (an `Embedder` with only `embed_query`, as
`OpenAIEmbeddings` is; an `LLMInterfaceV2` returning `LLMResponse`). Output recorded
with them is marked as scripted on the pages (tests/support/docs_examples.py, `SCRIPTED`).

A group whose stages need replies the default cannot give adds its own module here,
`tests/docs_models/<group>.py`, defining the same names as its provider files:

    from docs_models import ScriptedEmbedder, ScriptedLLM, scripted_embedding

    EMBEDDING = scripted_embedding()
    embedder = ScriptedEmbedder()
    llm = ScriptedLLM({"Distilled": lambda input: '{"items": [...]}'})
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping

from neo4j_agent_memory.testing import ScriptedEmbedder, scripted_embedding
from neo4j_agent_memory.testing import ScriptedLLM as ShippedLLM

DIMENSIONS = 256


def last_message(input: Any) -> str:
    """The text of the last message sent (or the whole prompt, when one string is sent)."""
    if isinstance(input, str):
        return input
    return input[-1]["content"]


# The words that make the scripted distiller read a message as each kind of item. A real model
# reads meaning; these only make sure every kind the distill stage can write (fact, preference,
# instruction, decision) appears where a real model would write it, so an example that prints
# what distill wrote is run against each kind it will meet with a real model.
_INSTRUCTION = re.compile(r"\b(from now on|in future|please always|please never)\b", re.I)
_DECISION = re.compile(r"\b(let's book|we'll take|i'll take|we chose|i chose|decided)\b", re.I)
_PREFERENCE = re.compile(r"\b(prefer|prefers|always|never|love|loves|like|likes|favourite|hate)\b", re.I)
_TRAVEL = re.compile(r"\b(seat|seats|fly|flight|flights|train|hotel|airline|river)\b", re.I)
_FOOD = re.compile(r"\b(eat|food|vegetarian|vegan|restaurant|restaurants|dish|dishes)\b", re.I)


def _category(body: str) -> str:
    return "travel" if _TRAVEL.search(body) else "food" if _FOOD.search(body) else "general"


def distilled_items(text: str) -> list[dict[str, Any]]:
    """The items the scripted distiller gives for one window, from each TARGET line alone (so
    what a message yields does not depend on its window): an instruction or a decision when
    the line reads as one; a preference when it says what the user likes or always does, with
    a fact as well when it also holds a number; otherwise one fact, "The user said: <line>"."""
    from write_fakes import item, said, targets  # the library's own test fakes, tests/write_fakes.py

    items: list[dict[str, Any]] = []
    for n, _, body in targets(text):
        if _INSTRUCTION.search(body):
            items.append(item("instruction", n, f"The user asked: {body}", category="assistant"))
        elif _DECISION.search(body):
            items.append(item("decision", n, f"The user decided: {body}", chosen=body))
        elif _PREFERENCE.search(body):
            if re.search(r"\d", body):
                items.append(said(n, body))
            items.append(item("preference", n, f"The user prefers: {body}", category=_category(body)))
        else:
            items.append(said(n, body))
    return items


def _distilled(input: Any) -> str:
    import json

    from write_fakes import rendered

    return json.dumps({"items": distilled_items(rendered(input))})


class ScriptedLLM(ShippedLLM):
    """Only answer the formats a guide expects, even when the package knows more."""

    def __init__(
        self, replies: Mapping[str, Callable[[Any], str]] | None = None, *, model_name: str = "scripted-llm"
    ) -> None:
        allowed = {"Distilled": _distilled, **(replies or {})}
        super().__init__(allowed, model_name=model_name)
        self._replies = allowed
