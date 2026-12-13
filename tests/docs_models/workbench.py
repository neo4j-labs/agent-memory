"""Scripted structured replies for the skill and entity review guides."""

import json
from typing import Any

from docs_models import ScriptedLLM, last_message


def _extract(prompt: Any) -> str:
    from write_fakes import ent

    text = last_message(prompt)
    stations = ("Oriente Station", "Oriente Stn")
    entities = [ent(name, "location") for name in stations if name in text]
    return json.dumps({"entities": entities, "relations": []})


def _learn(prompt: Any) -> str:
    from write_fakes import learned, rendered_calls, skill_, step_

    calls = rendered_calls(last_message(prompt))
    sources = [call["ref"] for call in calls if call["tool"] == "departures"]
    step = step_("departures", sources, "departures", "Check departures for the destination.")
    return learned(skill_("check-departures", [step]))


llm = ScriptedLLM({"Extracted": _extract, "Learned": _learn})
