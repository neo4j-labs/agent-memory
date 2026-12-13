"""The text of every configured prompt name and shipped ontology is fixed for that name."""

from __future__ import annotations

import hashlib
from importlib.resources import files

import pytest
from neo4j_graphrag.generation.prompts import ERExtractionTemplate

from neo4j_agent_memory import config
from neo4j_agent_memory.write.communities import PROMPTS as COMMUNITY_PROMPTS
from neo4j_agent_memory.write.criteria import PROMPT as CRITERIA_PROMPT
from neo4j_agent_memory.write.distill import PROMPTS as DISTILL_PROMPTS
from neo4j_agent_memory.write.extract import PROMPTS as EXTRACT_PROMPTS
from neo4j_agent_memory.write.graphrag_extract import CORE_TEMPLATE
from neo4j_agent_memory.write.learn import PROMPTS as LEARN_PROMPTS
from neo4j_agent_memory.write.outcome import PROMPTS as OUTCOME_PROMPTS
from neo4j_agent_memory.write.reconcile import PROMPTS as RECONCILE_PROMPTS
from neo4j_agent_memory.write.resolve import PROMPTS as RESOLVE_PROMPTS
from neo4j_agent_memory.write.summarize import PROMPT_SETS as SUMMARIZE_PROMPTS

# summarize-v1 names a set of four prompts, so each member has its own suffixed entry.
PROMPT_DIGESTS = {
    "distill-v3": "3e128f2e4e72781630a602607293645e59bf64c08a87c19170d87c561abfc167",
    "outcome-criteria-v1": "d426c62631c0b950f86debefae22b637f64d38f4cb9c5ef5840fcbb287fdb82a",
    "distill-v1": "4c2898db352438f111f7e96363626fa358e15745bf9da2ffa5b0ff8f8b910366",
    "distill-v2": "9d03ec7e6af189670f44788b8848bb7cb7870b0c424a7211e610413d09932cf6",
    "extract-v1": "a4adbd0d301c7b8080efa4bd2e99741e591d36f8dd16f15d94b8d71649b5b607",
    "core": "7a3ae961c8aa883807943b8fb4b41affccfafab8530b1a74ff0405c6777ed9c8",
    "graphrag": "88a499b08802b3288acf4961b8c01c902659f165cd04acfe3fae34526eb3691b",
    "judge-v1": "5aca24b528fc444139793449b2fda34ec13f72a07566b9e477b0e72ae107ee6b",
    "judge-v2": "c3015f091a5804496c45fd5583a1e467caed3722596640005b0c51f0d92c655d",
    "same-name-v1": "87ecbba338c42e8b52f86c6f1d7c3ee00068f874513bad0211e21a9566e66bfa",
    "same-name-properties-v1": "37040754e299c99c92e4bd457371d6f1dc5dc419297450e2780fee907d9279af",
    "reconcile-v1": "df7dccdb61ca7711f8acb4d69d1ec7a72475e4fab6a2916971a4b17733560733",
    "reconcile-v2": "6a94f8c25948c09c39d3083f8af29a05bd74e307c75a24f0a6e57971c5a3246e",
    "reconcile-v3": "54ceaedfb8101192a284e6dea4f1b73c604c3364273d178229072364b488a541",
    "summarize-v1:observe": "375f9cd2e7725f0908adc5c93746487fd815097dda0c910c1ea18bc312c59ef0",
    "summarize-v1:reflect": "0f5bc50337495b65bfb84a136f667fef7f2ff650fee5058e021fe30467c59def",
    "summarize-v1:period": "48df7f45c1c2b0ddeef53395241b3a981df829ab445a765af3da7360d8aa5796",
    "summarize-v1:recurring": "8fc44dd7cc9c869bbe4591f0fe6f45e480a9a2c9e881f5fade64a85ab8cfd61e",
    "outcome-v1": "8f91a0cca249c479394e4eccbeba4493f6df9916f7442808ef436cf70f589932",
    "outcome-v2": "c0ac348825be3c81e62723be50495a04a6c79cff4f591acfdc49d98a9799ff25",
    "outcome-v3": "cf7e8f566881182148f1465de5b31dd16256e06e616e4db92a1784f9f91b0d8e",
    "community-summary-v1": "318fc0c3a24a92effa1b021971f217c5c7e150748e230bf2f6d7a2c946a2d879",
    "community-summary-v2": "318fc0c3a24a92effa1b021971f217c5c7e150748e230bf2f6d7a2c946a2d879",
    "skills-v1": "0a3699518f9cbbc645ace26c4ce8ec839c84bd286f8a7ebb43758c86717b7fef",
    "skills-v2": "0a3699518f9cbbc645ace26c4ce8ec839c84bd286f8a7ebb43758c86717b7fef",
}

ONTOLOGY_DIGESTS = {
    "general.json": "25f6929b217e4329d30563915cfafe854cdc1eca032cc9072a1148bcfe3f704c",
    "general_properties.json": "99e5c3c2ef1b1a8e78506f65356493b1e6bde40e0ac68d5e0931a2a337132476",
}

# Names derived from one source constant share a test: changing that constant then has exactly
# one matching test failure. The summarize prompt set is one configured name for the same reason.
PROMPT_GROUPS = (
    pytest.param({"distill-v1": DISTILL_PROMPTS["distill-v1"]}, id="distill-v1"),
    pytest.param({"distill-v2": DISTILL_PROMPTS["distill-v2"]}, id="distill-v2"),
    pytest.param({"distill-v3": DISTILL_PROMPTS["distill-v3"]}, id="distill-v3"),
    pytest.param({"outcome-criteria-v1": CRITERIA_PROMPT}, id="outcome-criteria-v1"),
    pytest.param({"extract-v1": EXTRACT_PROMPTS["extract-v1"]}, id="extract-v1"),
    pytest.param({"core": CORE_TEMPLATE}, id="core"),
    pytest.param({"graphrag": ERExtractionTemplate().template}, id="graphrag"),
    pytest.param({name: RESOLVE_PROMPTS[name] for name in ("judge-v1", "judge-v2")}, id="judge-v1-v2"),
    pytest.param({"same-name-v1": RESOLVE_PROMPTS["same-name-v1"]}, id="same-name-v1"),
    pytest.param({"same-name-properties-v1": RESOLVE_PROMPTS["same-name-properties-v1"]}, id="same-name-properties-v1"),
    pytest.param({"reconcile-v3": RECONCILE_PROMPTS["reconcile-v3"]}, id="reconcile-v3"),
    pytest.param(
        {f"summarize-v1:{part}": text for part, text in SUMMARIZE_PROMPTS["summarize-v1"].items()},
        id="summarize-v1",
    ),
    pytest.param({"outcome-v1": OUTCOME_PROMPTS["outcome-v1"]}, id="outcome-v1"),
    pytest.param({name: OUTCOME_PROMPTS[name] for name in ("outcome-v2", "outcome-v3")}, id="outcome-v2-v3"),
    pytest.param(dict(COMMUNITY_PROMPTS), id="community-summary-v1-v2"),
    pytest.param(dict(LEARN_PROMPTS), id="skills-v1-v2"),
)


@pytest.mark.parametrize("texts", PROMPT_GROUPS)
def test_named_prompt_texts_are_fixed(texts):
    for name, text in texts.items():
        actual = hashlib.sha256(text.encode()).hexdigest()
        assert actual == PROMPT_DIGESTS[name], f"{name}: changed text needs a new prompt name, not a new digest"


def test_every_configured_prompt_name_has_a_digest():
    configured = (
        *config.DISTILL_PROMPTS,
        *config.EXTRACT_PROMPTS,
        *config.GRAPHRAG_PROMPTS,
        *config.JUDGE_PROMPTS,
        *config.SAME_NAME_PROMPTS,
        *config.RECONCILE_PROMPTS,
        *config.SUMMARIZE_PROMPTS,
        *config.OUTCOME_PROMPTS,
        config.OutcomeConfig().criteria_prompt,
        *config.COMMUNITY_PROMPTS,
        *config.LEARN_PROMPTS,
    )
    missing = [
        name for name in configured
        if name not in PROMPT_DIGESTS and not any(key.startswith(f"{name}:") for key in PROMPT_DIGESTS)
    ]
    assert missing == []


@pytest.mark.parametrize(("name", "expected"), ONTOLOGY_DIGESTS.items(), ids=ONTOLOGY_DIGESTS)
def test_ontology_text_is_fixed(name, expected):
    data = files("neo4j_agent_memory.ontologies").joinpath(name).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    assert actual == expected, f"{name}: changed text needs a new ontology name, not a new digest"
