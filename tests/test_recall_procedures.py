"""`Memory.recall_procedures`: the learned skills and policy rules that fit a task, keyword and
vector legs, grounding, and the render's slots, on both backends."""

from __future__ import annotations

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import EmbeddingConfig, Memory, MemoryConfig, Scope
from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.recall import Item, choose, render
from test_learn import ALL, BASE, BOOKING, ON, POLICY, Embedder, make, record
from support.recording import RecordingStore

RULES = ON.with_values({"learn.rules": True, "learn.prompt": "skills-v2"})


async def learned(store, cfg=RULES, n=2, failed=False):
    memory = await make(store, cfg)
    for i in range(n):  # each conversation with the same system prompt, the trusted text (ADR 0103)
        await record(memory, "u1", f"c{i}", f"Change booking {i}", BOOKING, policy=POLICY)
    if failed:
        await record(memory, "u1", "cf", "Change booking", BOOKING, success=False)
    await memory.learn(Scope("u1"))
    return memory


async def test_nothing_learned_gives_an_empty_context_and_writes_nothing(store):
    recording = RecordingStore(store)
    memory = Memory(recording, Embedder(), BASE)
    await memory.setup()
    recording.calls.clear()
    found = await memory.recall_procedures("change my booking", Scope("u1"))
    assert found.sections == () and found.text == "" and found.token_budget is None
    assert {(leg.kind, leg.leg) for leg in found.legs} == {("skill", "vector"), ("skill", "fulltext"), ("rule", "vector"),
                                                          ("rule", "fulltext")}
    assert all(call[0] == "read" for call in recording.calls)


async def test_one_item_per_slot_kind_with_kinds_and_sources(store):
    memory = await learned(store, failed=True)
    found = await memory.recall_procedures("change my booking", Scope("u1"))
    [section] = found.sections
    assert section.name == "procedures"
    assert [line.kind for line in section.lines] == ["procedure", "rule", "anti_pattern"]
    procedure, rule, avoid = section.lines
    assert procedure.text.startswith('Procedure "use-find-booking": How to use find booking. Steps: 1. use find_booking:')
    assert "(tool change_booking)" in procedure.text and "Done when: The task is done." in procedure.text
    assert rule.text.startswith("Policy (general): ")
    assert avoid.text.startswith('Avoid, in "use-find-booking": ')
    skill = (await memory.store.read("MATCH (sk:Skill) RETURN sk.id AS id, sk.publishedVersionId AS v", {}))[0]
    traces = {r["id"] for r in await memory.store.read("MATCH (rt:ReasoningTrace) RETURN rt.id AS id", {})}
    assert procedure.sources[:2] == (skill["id"], skill["v"]) and set(procedure.sources[2:]) == traces
    rule_row = (await memory.store.read("MATCH (s:Statement) WHERE s:Rule RETURN s.id AS id", {}))[0]
    grounds = await memory.store.read("MATCH (s:Statement)-[:GROUNDED_IN]->(m:Message) RETURN m.id AS id", {})
    assert rule.sources[0] == rule_row["id"] and set(rule.sources[1:]) == {r["id"] for r in grounds} and len(grounds) == 2
    assert found.tokens > 0


async def test_a_missing_kind_goes_to_the_next_best_and_k_bounds_the_items(store):
    memory = await learned(store)  # no failed run: no anti-pattern
    found = await memory.recall_procedures("change my booking", Scope("u1"))
    assert [line.kind for line in found.sections[0].lines] == ["procedure", "rule"]  # only kinds in the slots
    other = Memory(memory.store, Embedder(), memory.config.with_values(
        {"procedures.slots": ["procedure", "anti_pattern", "success_criteria"]}))
    filled = await other.recall_procedures("change my booking", Scope("u1"))
    assert [line.kind for line in filled.sections[0].lines] == ["procedure", "success_criteria"]
    one = await memory.recall_procedures("change my booking", Scope("u1"), k=1)
    assert [line.kind for line in one.sections[0].lines] == ["procedure"]


async def test_the_char_budget_drops_steps_from_the_end_and_cuts_a_rule(store):
    memory = await learned(store)
    small = await memory.recall_procedures("change my booking", Scope("u1"), char_budget=140)
    procedure, rule = small.sections[0].lines[:2]
    assert rule.whole
    assert not procedure.whole and procedure.text.endswith(' [steps 1 to 2 and "Done when" left out]')
    assert "1. use find_booking" not in procedure.text and len(procedure.text) <= 140
    larger = await memory.recall_procedures("change my booking", Scope("u1"), char_budget=157)
    first = larger.sections[0].lines[0]
    assert "1. use find_booking" in first.text and first.text.endswith(' [step 2 and "Done when" left out]')
    assert len(first.text) == 157 and not first.whole
    tiny = await memory.recall_procedures("change my booking", Scope("u1"), char_budget=30)
    assert all(len(line.text) <= 30 and not line.whole for line in tiny.sections[0].lines)
    with pytest.raises(ValueError):
        await memory.recall_procedures("x", Scope("u1"), char_budget=0)
    with pytest.raises(ValueError):
        await memory.recall_procedures("x", Scope("u1"), k=0)


async def test_published_skill_marks_only_reach_authorized_readers(store, config):
    from neo4j_agent_memory import Grant, VisibilityError
    from neo4j_agent_memory.spaces import grants_user_agent
    from support.skill_scenarios import W, draft_skill, session

    memory, skill, _ = await draft_skill(store, config, agent="a", conversations=["one", "two"])
    await memory.skills.publish(W, skill, audience="agent")
    direct = await memory.recall_procedures("booking", Scope("u", agent_id="a"), char_budget=100)
    authorized = session(memory, grants_user_agent("u", "a"))
    assert (await authorized.recall_procedures("booking", char_budget=100)).sections == direct.sections
    assert direct.text.endswith(" [step 2 left out]") and not direct.sections[0].lines[0].whole
    assert not (await memory.recall_procedures("booking", Scope("u", agent_id="b"), char_budget=100)).sections
    restricted = session(memory, (Grant("user:u", "read"),))
    assert not (await restricted.recall_procedures("booking", char_budget=100)).sections
    with pytest.raises(VisibilityError):
        await session(memory, ()).recall_procedures("booking", char_budget=100)


async def test_no_embedder_reports_the_vector_legs_and_still_uses_fulltext(store):
    memory = await learned(store)
    plain = Memory(memory.store, None, memory.config)
    found = await plain.recall_procedures("booking", Scope("u1"))
    assert {(leg.kind, leg.status) for leg in found.legs if leg.leg == "vector"} == {("skill", "skipped"), ("rule", "skipped")}
    assert found.sections and found.sections[0].lines[0].kind == "procedure"


def test_skill_recall_filters_after_the_index():
    inside = Q.RECALL_SKILL_VECTOR_PAGED.split("SEARCH sk IN (", 1)[1].split(")", 1)[0]
    assert "WHERE" not in inside
    for statement in (Q.RECALL_SKILL_VECTOR_PAGED, Q.RECALL_SKILL_FULLTEXT_PAGED):
        assert "namespace" not in statement and "sk.userId" in statement and "sk.status" in statement


def test_slots_reserve_one_item_per_kind_then_the_best():
    items = [Item("procedure", "a", 0.9, ["p"], ("a",)), Item("procedure", "b", 0.8, ["p"], ("b",)),
             Item("rule", "r", 0.1, ["r"], ("r",)), Item("anti_pattern", "a", 0.9, ["x"], ("a",)),
             Item("precedent", "d", 0.95, ["d"], ("d",))]
    chosen = choose(items, ("procedure", "rule", "anti_pattern"), 4)
    assert [(i.kind, i.id) for i in chosen] == [("procedure", "a"), ("rule", "r"), ("anti_pattern", "a"), ("procedure", "b")]
    assert render(["head", " one", " two"], 8) == ("head…", False)
    assert render(["head", " one"], 100) == ("head one", True)


async def test_evidence_shows_the_runs_and_the_steps_grounding(store):
    memory = await learned(store, ALL.with_values({"procedures.evidence": True}), n=3)
    found = await memory.recall_procedures("change my booking", Scope("u1"), char_budget=2000)
    procedure = found.sections[0].lines[0].text
    assert procedure.startswith('Procedure "use-find-booking" (learned from 3 past runs: 3 succeeded): ')
    assert "(tool find_booking; in 1 of 3 runs)" in procedure
    off = Memory(memory.store, Embedder(), ALL)
    assert "learned from" not in (await off.recall_procedures("change my booking", Scope("u1"))).text
    cut = await memory.recall_procedures("change my booking", Scope("u1"), char_budget=140)
    assert "learned from 3 past runs" in cut.sections[0].lines[0].text  # the head is never dropped for steps


async def test_a_precedent_slot_recalls_decisions(store):
    cfg = ALL.with_values({"procedures.slots": ["procedure", "rule", "precedent"]})
    memory = await learned(store, cfg)
    found = await memory.recall_procedures("Chose to call find_booking", Scope("u1"), char_budget=600)
    [precedent] = [line for line in found.sections[0].lines if line.kind == "precedent"]
    assert precedent.text.startswith("Past decision: Chose to call find_booking. Chose: find_booking; not: not calling it.")
    assert 'Under the rule: "' in precedent.text
    decision = precedent.sources[0]
    row = await memory.store.read("MATCH (d:Statement {id: $id}) WHERE d:Decision RETURN d.origin AS o", {"id": decision})
    assert row == [{"o": "learn"}] and len(precedent.sources) >= 3


# --- The vector skill leg is crowded by the fulltext legs' rule (ADR 0258), on both engines ---------
#
# The user and status filters run after the vector index and
# other users' skills can fill its page. The leg's statement returns the page size with its rows, so
# it reads deeper by itself, ten times at each step, up to the deepest multiple of the pool within
# `search.MAX_SKILL_FETCH` rows, and a leg still short there is reported `crowded`, as a fulltext leg
# is. The count read the leg sent when it came back short is gone.


class Toward:
    """Every query's embedding is axis 0: the other users' skills below match it exactly."""

    def embed_query(self, text: str) -> list[float]:
        return axis(0)


SKILLS = MemoryConfig(embedding=EmbeddingConfig(model="test-embedder", dimensions=DIM))
TASK = "plan the route"  # no skill's name or description holds these words: the fulltext leg finds none


async def crowded_skills(store, others: int, config: MemoryConfig = SKILLS) -> Memory:
    """Alice's published skill, and `others` other users' published skills nearer every query."""
    memory = Memory(store, Toward(), config)
    await memory.setup()
    rows = [{"id": f"sk-{i:04d}", "props": {"userId": f"other-{i}", "name": "unrelated", "status": "published",
                                            "publishedVersionId": f"v-{i}", "embedding": axis(0)}} for i in range(others)]
    rows.append({"id": "sk-own", "props": {"userId": "alice", "name": "alice's", "status": "published",
                                           "publishedVersionId": "v-own", "embedding": axis(0, tilt=0.5)}})
    await store.write("UNWIND $rows AS row CREATE (sk:Skill {id: row.id}) SET sk += row.props", {"rows": rows})
    return memory


async def skill_legs(memory: Memory, task: str = TASK):
    from neo4j_agent_memory.search import query_embedding, run_legs

    recording = RecordingStore(memory.store)
    legs, reports = await run_legs(recording, memory.config, task, Scope("alice"), "skill",
                                   memory.config.procedures.pool, await query_embedding(memory.embedder, memory.config, task))
    fetches = [call[2]["fetch"] for call in recording.calls if call[1] == Q.RECALL_SKILL_VECTOR_PAGED]
    vector = next(r for r in reports if r.leg == "vector")
    return [row["id"] for row in dict(legs)["vector"]], vector, fetches, recording.calls


async def test_a_crowded_vector_skill_leg_reads_deeper_and_finds_the_users_skill(store):
    memory = await crowded_skills(store, 150)
    ids, report, fetches, calls = await skill_legs(memory)
    assert ids == ["sk-own"] and fetches == [100, 1000]  # a pool of 10, over-fetched ten times, then ten times more
    assert (report.status, report.hits, report.crowded, report.reason) == ("ran", 1, False, None)
    assert all("count(sk)" not in call[1] for call in calls)  # no count read


async def test_a_vector_skill_leg_still_short_at_the_ceiling_is_reported_crowded(store, monkeypatch):
    from dataclasses import replace

    from neo4j_agent_memory import search

    # A ceiling of 125 rows: the deepest multiple of the pool within it is 120.
    monkeypatch.setitem(search.INTERNAL_KINDS, "skill", replace(search.INTERNAL_KINDS["skill"], max_fetch=125))
    memory = await crowded_skills(store, 150)
    ids, report, fetches, _ = await skill_legs(memory)
    assert ids == [] and fetches == [100, 120]
    assert (report.status, report.hits, report.crowded, report.reason) == (
        "ran", 0, True, "possibly crowded: 0 of the index's first 120 rows are in scope")
    context = await memory.recall_procedures(TASK, Scope("alice"))
    assert [(r.leg, r.crowded) for r in context.legs if r.kind == "skill"] == [("vector", True), ("fulltext", False)]


async def test_a_vector_skill_leg_uses_the_lower_configured_ceiling(store, monkeypatch):
    from dataclasses import replace

    from neo4j_agent_memory import search

    monkeypatch.setitem(search.INTERNAL_KINDS, "skill", replace(search.INTERNAL_KINDS["skill"], max_fetch=125))
    memory = await crowded_skills(store, 150, SKILLS.with_values({"search.vector_max_fetch": 110}))
    ids, report, fetches, _ = await skill_legs(memory)
    assert ids == [] and fetches == [100, 110]
    assert (report.status, report.hits, report.crowded, report.reason) == (
        "ran", 0, True, "possibly crowded: 0 of the index's first 110 rows are in scope")


async def test_a_fulltext_skill_leg_uses_the_lower_configured_ceiling(store, monkeypatch):
    from dataclasses import replace

    from neo4j_agent_memory import search

    monkeypatch.setitem(search.INTERNAL_KINDS, "skill", replace(search.INTERNAL_KINDS["skill"], max_fetch=125))
    memory = await crowded_skills(store, 150, SKILLS.with_values({"search.fulltext_max_fetch": 110}))
    _, _, _, calls = await skill_legs(memory, "unrelated")
    assert [call[2]["fetch"] for call in calls if call[1] == Q.RECALL_SKILL_FULLTEXT_PAGED] == [100, 110]


async def test_a_short_vector_skill_leg_from_a_page_that_is_not_full_reads_once(store):
    memory = await crowded_skills(store, 40)  # 41 skills: the first page of 100 is not full
    ids, report, fetches, _ = await skill_legs(memory)
    assert ids == ["sk-own"] and fetches == [100] and not report.crowded


@pytest.mark.own_cypher  # runs the statements the starting commit sent, as written
async def test_the_paged_vector_skill_statement_returns_what_the_two_it_replaced_did(store):
    """The old vector statement's rows and the old count read's `n`, against the paged statement's
    `rows` and `pageSize`, for every scope shape, crowded or not, ties included (the other users'
    skills all score the same): the leg's rows at each fetch are the same, and so is its decision
    to read deeper, so with the same sequence of fetches it returns the same rows."""
    from support.fulltext import bound
    from support.recording_compatibility import RECALL_SKILL_VECTOR_PAGE, old_statement

    memory = await crowded_skills(store, 150)
    await store.write("MATCH (sk:Skill) WHERE sk.id IN ['sk-0003', 'sk-0007'] SET sk.status = 'draft'", {})
    await store.write("MATCH (sk:Skill {id: 'sk-0004'}) SET sk.userId = null", {})
    # Run the original pair on the current index. All these skills lack a namespace.
    retired = " WHERE sk.namespace IS NULL"
    old = old_statement(Q.RECALL_SKILL_VECTOR_PAGED).replace(retired, "")
    page = RECALL_SKILL_VECTOR_PAGE.replace(retired, "")
    for user in ("alice", "other-5", "other-3", None):
        for k, fetch in ((10, 100), (10, 1000), (3, 30), (10, 151), (5, 7)):
            params = {"userId": user, "embedding": axis(0), "k": k, "fetch": fetch}
            before = await store.read(old, bound(old, params))
            (count,) = await store.read(page, bound(page, params))
            (after,) = await store.read(Q.RECALL_SKILL_VECTOR_PAGED, bound(Q.RECALL_SKILL_VECTOR_PAGED, params))
            assert after["rows"] == before and after["pageSize"] == count["n"], (user, k, fetch)
