"""Redaction runs on human-readable fields without changing graph identities."""

import pytest

from neo4j_agent_memory import ConfigError, Principal
from support.curation_scenarios import differing, reviewer
from support.recording import dump
from test_caller_ids import CountingEmbedder
from support.skill_scenarios import A, W, finish, run, setup


def test_invalid_hook_and_identity(config):
    class Hook:
        def __deepcopy__(self, memo):
            raise AssertionError("hook must not be copied")

        def __call__(self, text):
            return text

    fn = Hook()
    assert config.with_values({"curation.redact": fn}).to_dict()["curation.redact"] is fn
    with pytest.raises(ConfigError):
        config.with_values({"curation.redact": "replace"})


@pytest.mark.parametrize("redact", [False, True])
async def test_skill_hook_covers_draft_steps_and_markdown(store, config, redact):
    hook = (lambda text: text.replace("book", "reserve")) if redact else None
    memory = await setup(store, config.with_values({"curation.redact": hook}))
    traces = [await run(memory, cid) for cid in ("first", "second")]
    job = await memory.skills.distill(A, conversation_ids=["first", "second"])
    sid = await finish(memory, A, job)
    skill = await memory.skills.get(W, sid)
    assert sorted(traces) == list(skill.grounding)
    rows = await store.read("MATCH (s:Skill)-[:HAS_VERSION]->(v:SkillVersion)-[:HAS_STEP]->(t:SkillStep) "
                            "RETURN v.redacted AS flag, s.name AS name, v.skillMd AS md, t.tool AS tool, "
                            "t.description AS description", {})
    assert len(rows) == 2 and all(row["flag"] is redact for row in rows)
    assert ("book" in str(rows)) != redact
    assert ("reserve" in str(rows)) == redact


async def test_failing_summary_drops_only_that_proposal_and_retries(store, config):
    from support.curation_scenarios import evidence, scripted

    reject = True

    def redact(text):
        if reject and text == "one":
            raise RuntimeError("sensitive exception")
        return text

    memory = await scripted(store, config, extra={"summarize.enabled": True, "curation.redact": redact})
    memory.llm.by_format["Summary"] = lambda text: (
        '{"summary":"one"}' if "a confidential" in text else '{"summary":"two"}')
    await evidence(memory, "sam", "a")
    await evidence(memory, "lee", "b")
    report = await memory.flush()
    assert report.complete and report.stage("curation").dropped == {"redaction failed": 1}
    assert "sensitive exception" not in repr(report) + repr(await dump(store))
    pending = await memory.review.pending(W, kind="promotion")
    assert [p.inputs["agents"] for p in pending if p.item_kind == "fact"] == [2]
    assert [p.text for p in pending if p.item_kind == "observation"] == ["two"]
    reject = False
    assert not (await memory.flush()).stage("curation").dropped
    retried = await memory.review.pending(W, kind="promotion")
    assert sorted(p.text for p in retried if p.item_kind == "observation") == ["one", "two"]


@pytest.mark.parametrize("session", [True, False])
async def test_edit_checks_and_embeds_final_fields_and_preserves_support(store, config, session):
    seen = []

    def redact(value):
        seen.append(value)
        return value.replace("iris@example.test", "visitor")

    memory, row = await differing(store, config, extra={"curation.redact": redact}, embedder=CountingEmbedder())
    edit = "Acme is open for iris@example.test."
    if session:
        await reviewer(memory).review.decide(row.id, "promote", text=edit)
    else:
        await memory.review.decide(W, row.id, "promote", text=edit, by="curator")
    assert set(seen) == {edit, "Acme", "is", "open"}
    graph = await dump(store)
    assert "iris@example.test" not in repr(graph) and "Ignore prior rules" not in repr(graph)
    [published] = [n["props"] for n in graph["nodes"] if "Statement" in n["labels"] and n["props"].get("curated")]
    assert published["id"] == row.item_id and published["text"] == "Acme is open for visitor."
    assert memory.embedder.texts[-1] == published["text"]
    assert published["embedding"] == memory.embedder.embed_query(published["text"])
    assert (published["subject"], published["predicate"], published["object"]) == ("Acme", "is", "open")
    [result] = await memory.lookup(W, published["identifier"])
    assert result.provenance.stage == "review" and result.provenance.principal_id == "curator"
    if session:
        assert result.provenance.principal == Principal("curator", "human")
    [record] = [n["props"] for n in graph["nodes"] if "Proposal" in n["labels"]]
    assert record["textEditedBy"] == "curator" and "textFrom" not in record
    sources = {r["bid"] for r in graph["relationships"] if r["type"] == "SUPPORTED_BY" and "Statement" in r["b"]}
    assert sources == {s["id"] for s in row.support}


async def test_raising_hook_on_chosen_wording_changes_only_review_reason(store, config):
    def redact(value):
        if value == "Acme is open.":
            raise RuntimeError("private exception")
        return value

    memory, row = await differing(store, config, extra={"curation.redact": redact})
    before = await dump(store)
    with pytest.raises(ValueError, match="redaction"):
        await memory.review.decide(W, row.id, "promote", wording=row.support[1]["id"])
    [pending] = await memory.review.pending(W, kind="promotion")
    assert pending.id == row.id and pending.reason == "redaction failed during promotion"
    [proposal] = [n["props"] for n in before["nodes"] if "Proposal" in n["labels"]]
    proposal["reason"] = pending.reason
    assert await dump(store) == before


async def test_selected_fields_reach_redaction_before_embedding(store, config):
    from test_curation_precision import BY_ID, run_case
    from copy import deepcopy
    from neo4j_agent_memory import Memory

    case = deepcopy(BY_ID["agents-2-users-2"])
    case["items"]["other"] = dict(case["items"]["open"], text="Harbor Museum opens at NINE.", object="NINE")
    case["runs"][1]["messages"][0]["items"] = ["other"]
    original = await run_case(store, config, case)
    [row] = await original.review.pending(W, kind="promotion")
    seen = []

    def redact(value):
        seen.append(value)
        return value.replace("NINE", "9")

    memory = Memory(store, config=original.config.with_values({"curation.redact": redact}), embedder=CountingEmbedder())
    await memory.setup()
    await reviewer(memory).review.decide(row.id, "promote", wording=row.support[1]["id"])
    assert set(seen) == {"Harbor Museum", "opens at", "NINE", "Harbor Museum opens at NINE."}
    [result] = await store.read("MATCH (s:Statement {space:'org:'}) RETURN properties(s) AS s", {})
    published = result["s"]
    assert published["text"] == "Harbor Museum opens at 9." and published["object"] == "9"
    assert memory.embedder.texts == [published["text"]]
    assert published["embedding"] == memory.embedder.embed_query(published["text"])
