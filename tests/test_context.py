"""`Memory.context()`: its default excerpts, the fusion of legs, the note and guidance, the
superseded options, and the errors and argument checks, on both backends."""

from __future__ import annotations

import random
import re
from datetime import datetime, timedelta, timezone

import pytest

from conftest import DIM, axis
from neo4j_agent_memory import Context, Memory, MemoryConfig, Scope
from neo4j_agent_memory import search as S
from neo4j_agent_memory.context import (
    ELLIPSIS, GUIDANCE, GUIDANCE_WITHOUT_DISAGREEMENT, STOPWORDS, excerpt, message_order, query_terms, render_labelled, render_message,
)
from neo4j_agent_memory.model_calls import estimate_tokens
from neo4j_agent_memory.models import Message

# --- Excerpts and query terms (no database) ---------------------------------------


def test_query_terms_are_lowercased_tokens_without_stopwords():
    assert query_terms("What did I say about my Budget for the 2026 trip?") == {"say", "budget", "2026", "trip"}
    assert query_terms("it's what I'll do") == frozenset()  # contraction tails are stopwords too
    assert "the" in STOPWORDS and "budget" not in STOPWORDS
    assert query_terms("Café crème") == {"café", "crème"}  # letters of any script


def test_a_short_text_is_not_cut():
    assert excerpt("short text", 100, {"text"}) == ("short text", False)
    assert excerpt("x" * 100, 100, set()) == ("x" * 100, False)


def test_the_window_with_the_most_distinct_query_terms_is_kept():
    filler = " ".join(["lorem"] * 200)  # 1,199 characters
    text = f"budget at the start. {filler} the budget for the trip to lisbon is here. {filler} trip again"
    cut, was_cut = excerpt(text, 120, {"budget", "trip", "lisbon"})
    assert was_cut
    assert cut.startswith(ELLIPSIS + " ") and cut.endswith(" " + ELLIPSIS)
    body = cut[2:-2]
    assert len(body) <= 120
    assert "budget for the trip to lisbon" in body  # three distinct terms, not the first match alone
    assert body.startswith("budget for the trip")  # a window starts at its first term
    assert text.find(body) > 0  # a contiguous slice of the message


def test_with_no_query_term_the_head_is_kept_and_cut_between_words():
    text = "alpha beta gamma delta " * 50
    cut, was_cut = excerpt(text, 50, {"zebra"})
    assert was_cut and not cut.startswith(ELLIPSIS) and cut.endswith(" " + ELLIPSIS)
    body = cut[: -2]
    assert len(body) <= 50 and text.startswith(body)
    assert body.split()[-1] in ("alpha", "beta", "gamma", "delta")  # no word cut in half


def test_cuts_fall_on_a_line_boundary_within_fifteen_percent():
    lines = [f"line {i} " + "word " * 8 for i in range(40)]  # each line under 50 characters, so under 15% of 400
    text = "\n".join(lines[:20] + ["the budget is 6200 dollars " + "word " * 10] + lines[20:])
    cut, was_cut = excerpt(text, 400, {"budget"})
    body = cut.removeprefix(ELLIPSIS + " ").removesuffix(" " + ELLIPSIS)
    assert was_cut and body.startswith("the budget is 6200")  # the term's line starts a line
    following = text[text.find(body) + len(body):]
    assert following.lstrip(" ").startswith("\n")  # and the window ends at a line break (trailing space stripped)


def test_a_window_near_the_start_becomes_the_head():
    text = "intro words then budget " + "padding " * 100  # the term starts at character 17
    cut, _ = excerpt(text, 200, {"budget"})
    assert cut.startswith("intro words")  # within 15% of 200 from the start: no leading cut
    cut, _ = excerpt(text, 100, {"budget"})
    assert cut.startswith(ELLIPSIS + " budget")  # 15% of 100 is 15 characters: cut


def test_a_term_longer_than_the_window_does_not_break_the_search():
    text = "budget" + "x" * 500 + " budget trip"
    cut, was_cut = excerpt(text, 50, {"budget" + "x" * 500, "budget", "trip"})
    assert was_cut and "budget trip" in cut


def _best_window_terms(text: str, limit: int, terms: set[str]) -> int:
    """Brute force: the most distinct terms any window of `limit` characters holds whole."""
    found = [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"[^\W_]+", text) if m.group().lower() in terms]
    return max(len({t for a, e, t in found if a >= s and e <= s + limit}) for s in range(len(text)))


def test_snapping_a_cut_to_a_boundary_never_drops_a_term_of_the_best_window():
    """Moving the start back to a line break moves the end back with it; neither move
    may push a term of the best window out of the excerpt."""
    rng = random.Random(1)
    vocab = ["budget", "trip", "lisbon", "plan", "hotel"] + [f"w{i}" for i in range(30)]
    checked = 0
    for _ in range(400):
        words = []
        for _ in range(rng.randint(30, 160)):
            words += [rng.choice(vocab), rng.choice([" ", " ", " ", "\n", "\n\n", ", "])]
        text, limit = "".join(words), rng.randint(40, 300)
        terms = set(rng.sample(vocab[:5], rng.randint(1, 5)))
        if len(text) <= limit:
            continue
        cut, was_cut = excerpt(text, limit, terms)
        body = cut.removeprefix(ELLIPSIS + " ").removesuffix(" " + ELLIPSIS)
        assert was_cut and len(body) <= limit and body in text
        kept = {m.group().lower() for m in re.finditer(r"[^\W_]+", body)} & terms
        assert len(kept) == _best_window_terms(text, limit, terms), (text, limit, terms)
        checked += 1
    assert checked > 300


def test_a_line_break_just_before_the_window_does_not_cost_its_last_term():
    # The best window starts at "budget"; a line break 10 characters before it is within
    # 15% of 100, but snapping the start to it would leave "lisbon" 10 characters past the end.
    text = "x " * 60 + "\n" + "w " * 5 + "budget " + "w " * 43 + "lisbon " + "x " * 60
    cut, _ = excerpt(text, 100, {"budget", "lisbon"})
    assert "budget" in cut and "lisbon" in cut


# --- Fusion (no database) ------------------------------------------------------------


def _row(i: str, score: float = 0.5) -> dict:
    return {"id": i, "conversationId": "c", "userId": "u", "role": "user", "content": i, "metadata": None,
            "index": 0, "createdAt": datetime(2026, 1, 1, tzinfo=timezone.utc), "score": score}


def test_interleave_is_the_search_merge():
    legs = [(S.VECTOR, [_row("a"), _row("b"), _row("c")]), (S.FULLTEXT, [_row("x"), _row("a"), _row("y")])]
    assert [h.id for h in S.interleave("message", legs, 4)] == ["a", "x", "b", "c"]
    assert [h.id for h in S.interleave("message", legs, 10)] == [h.id for h in S._merge("message", S.KINDS["message"], legs, 10)]


def test_rrf_scores_every_leg_beyond_the_cut_and_breaks_ties_by_vector_rank():
    vector = [_row(f"v{i}") for i in range(30)]
    fulltext = [_row("v25"), _row("f1"), _row("v0")]
    fused = [h.id for h in S.reciprocal_rank_fusion("message", [(S.VECTOR, vector), (S.FULLTEXT, fulltext)], 60, {})]
    assert fused[0] == "v0"  # rank 1 and 3: the highest sum
    assert fused.index("v25") < fused.index("v1")  # rank 26 + rank 1 beats rank 2 alone
    # f1 (fulltext rank 2) and v1 (vector rank 2) score the same; the vector rank decides.
    assert fused.index("v1") < fused.index("f1")
    assert set(fused) == {r["id"] for r in vector + fulltext}  # nothing cut
    hit = next(h for h in S.reciprocal_rank_fusion("message", [(S.VECTOR, vector), (S.FULLTEXT, fulltext)], 60, {})
               if h.id == "v25")
    assert set(hit.scores) == {S.VECTOR, S.FULLTEXT}


def test_rrf_weights_the_fulltext_leg():
    vector = [_row("a"), _row("b")]
    fulltext = [_row("b"), _row("z")]
    even = [h.id for h in S.reciprocal_rank_fusion("message", [(S.VECTOR, vector), (S.FULLTEXT, fulltext)], 60, {})]
    assert even[0] == "b"
    light = S.reciprocal_rank_fusion("message", [(S.VECTOR, vector), (S.FULLTEXT, fulltext)], 60, {S.FULLTEXT: 0.01})
    assert [h.id for h in light][:2] == ["a", "b"]


def test_messages_order_by_their_own_time_then_conversation_then_index():
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    m = lambda i, c, idx, t: Message(i, c, "user", i, t, index=idx)  # noqa: E731
    messages = [m("x", "c2", 0, t0), m("y", "c1", 1, t0), m("z", "c1", 0, t0), m("w", "c0", 5, t0 + timedelta(days=1))]
    assert [x.id for x in sorted(messages, key=message_order)] == ["z", "y", "x", "w"]
    assert render_message(messages[0]) == "[2026-01-01] user: x"
    assert render_message(messages[0], "cut") == "[2026-01-01] user: cut"
    assert message_order(Message("n", "c", "user", "n", t0)) < message_order(m("o", "c", 0, t0))  # no index sorts first


# --- On both backends ------------------------------------------------------------------

ALICE = Scope("alice")
DAY = datetime(2026, 3, 1, tzinfo=timezone.utc)


class LookupEmbedder:
    """Known texts get the vector given for them; anything else, the last axis. Counts its calls."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self.vectors.get(text, axis(DIM - 1))


def _content(n: int) -> str:
    role_word = "said" if n % 2 == 0 else "replied"
    return f"note {n} {role_word} about the budget"


@pytest.fixture
async def seeded(store, config):
    """Alice: three conversations on three days, 30 messages in all, user and
    assistant in turn. Every message mentions the budget; message n's vector is
    tilted n steps away from the query's, so the vector leg ranks them 0, 1, 2, ...
    Bob has one message that matches everything, and must never be seen."""
    vectors = {_content(n): axis(0, tilt=0.05 * n) for n in range(30)}
    vectors["budget"] = axis(0)
    vectors["bob budget"] = axis(0)
    embedder = LookupEmbedder(vectors)
    memory = Memory(store, embedder=embedder, config=config)
    await memory.setup()
    for day in range(3):
        scope = Scope("alice", conversation_id=f"alice-{day}")
        rows = [
            {"id": f"m{n:02d}", "role": "user" if n % 2 == 0 else "assistant", "content": _content(n),
             "created_at": DAY + timedelta(days=day)}
            for n in range(day * 10, day * 10 + 10)
        ]
        await memory.short_term.add_messages(scope, rows)
    await memory.short_term.add_message(Scope("bob", conversation_id="bob-0"), "user", "bob budget", message_id="bob")
    return memory, embedder


def _with(memory: Memory, **values) -> Memory:
    config = memory.config.with_values({f"context.{k}": v for k, v in values.items()})
    return Memory(memory.store, embedder=memory.embedder, config=config, read_only=True)


async def test_at_the_defaults_the_context_is_the_search_top_20_oldest_first(seeded):
    memory, _ = seeded
    hits = (await memory.search("budget", ALICE, kinds=["message"], k=20)).items()
    context = await memory.context("budget", ALICE)
    assert isinstance(context, Context)
    assert set(context.sources) == {m.id for m in hits} and len(context.sources) == 20
    expected = sorted(hits, key=lambda m: (m.created_at, m.conversation_id, m.index, m.id))
    assert context.text == "\n\n".join(f"[{m.created_at:%Y-%m-%d}] {m.role}: {m.content}" for m in expected)
    assert [s.name for s in context.sections] == ["excerpts"]
    assert all(line.whole for line in context.sections[0].lines)
    assert context.tokens == estimate_tokens(context.text) and context.token_budget is None
    assert {(leg.leg, leg.status) for leg in context.legs} == {("vector", "ran"), ("fulltext", "ran")}
    assert "bob" not in context.sources


async def test_rrf_reaches_beyond_the_twentieth_vector_hit(seeded):
    memory, _ = seeded
    vector_only = memory.config.with_values({"search.fulltext": False})
    deep = Memory(memory.store, embedder=memory.embedder, config=vector_only.with_values(
        {"context.fusion": "rrf", "context.leg_depth": 25, "context.max_items": None}))
    context = await deep.context("budget", ALICE)
    assert set(context.sources) == {f"m{n:02d}" for n in range(25)}  # the vector leg's first 25, exactly
    shallow = await Memory(memory.store, embedder=memory.embedder, config=vector_only).context("budget", ALICE)
    assert set(shallow.sources) == {f"m{n:02d}" for n in range(20)}


async def test_hybrid_rrf_keeps_both_legs_hits(seeded):
    memory, _ = seeded
    fused = await _with(memory, fusion="rrf", leg_depth=30, max_items=None).context("budget", ALICE)
    assert set(fused.sources) == {f"m{n:02d}" for n in range(30)}  # both legs, every alice message, no bob
    assert {(leg.leg, leg.status) for leg in fused.legs} == {("vector", "ran"), ("fulltext", "ran")}


async def test_a_fulltext_weight_of_zero_runs_no_fulltext_leg(seeded):
    memory, _ = seeded
    context = await _with(memory, fusion="rrf", fulltext_weight=0).context("budget", ALICE)
    fulltext = next(leg for leg in context.legs if leg.leg == "fulltext")
    assert fulltext.status == "off" and "fulltext_weight" in fulltext.reason
    assert set(context.sources) == {f"m{n:02d}" for n in range(20)}


async def test_the_budget_stops_at_the_first_message_that_does_not_fit(seeded):
    memory, _ = seeded
    ranked = [h.item for h in S.interleave("message", (await S.run_legs(
        memory.store, memory.config, "budget", ALICE, "message", 20, axis(0)))[0], 40)]
    lines = [render_message(m) for m in ranked]
    budget = estimate_tokens("\n\n".join(lines[:7])) + 1  # seven fit, eight do not
    assert estimate_tokens("\n\n".join(lines[:8])) > budget
    context = await memory.context("budget", ALICE, token_budget=budget)
    assert set(context.sources) == {m.id for m in ranked[:7]}
    assert context.tokens <= budget and context.token_budget == budget
    configured = await _with(memory, token_budget=budget).context("budget", ALICE)
    assert configured.sources == context.sources


async def test_a_long_assistant_turn_is_cut_to_the_window_with_the_query_terms(store, config):
    long_reply = ("Here is a general overview of many topics. " * 60) + "Your budget for lisbon is 6200 euros. " + (
        "More general filler text follows here. " * 60)
    embedder = LookupEmbedder({"budget lisbon": axis(0), long_reply: axis(0, tilt=0.1), "my budget for lisbon?": axis(0, tilt=0.2)})
    memory = Memory(store, embedder=embedder, config=config.with_values({
        "context.assistant_excerpt_chars": 200, "context.user_excerpt_chars": 2000}))
    await memory.setup()
    scope = Scope("alice", conversation_id="c")
    await memory.short_term.add_messages(scope, [
        {"id": "q", "role": "user", "content": "my budget for lisbon?", "created_at": DAY},
        {"id": "a", "role": "assistant", "content": long_reply, "created_at": DAY},
    ])
    context = await memory.context("budget lisbon", ALICE)
    lines = {line.sources[0]: line for line in context.sections[0].lines}
    assert lines["q"].whole and lines["q"].text == "[2026-03-01] user: my budget for lisbon?"
    cut = lines["a"]
    assert not cut.whole and cut.text.startswith(f"[2026-03-01] assistant: {ELLIPSIS} ")
    assert "budget for lisbon is 6200" in cut.text and len(cut.text) < 260
    assert context.text.index("user: my budget") < context.text.index("assistant:")  # index order within a day
    whole = await Memory(store, embedder=embedder, config=config.with_values({
        "context.assistant_excerpt_chars": 200, "context.whole_top": 2})).context("budget lisbon", ALICE)
    assert all(line.whole for line in whole.sections[0].lines)  # the first two fused hits are kept whole
    assert embedder.calls == 2 + 2  # two writes, then one query embedding per context() call


async def test_order_is_by_message_time_not_by_when_a_conversation_was_written(store, config):
    """The later conversation is written first, so its Conversation.createdAt is earlier."""
    embedder = LookupEmbedder({})
    memory = Memory(store, embedder=embedder, config=config)
    await memory.setup()
    await memory.short_term.add_messages(Scope("alice", conversation_id="late"), [
        {"id": "late-0", "role": "user", "content": "budget later", "created_at": DAY + timedelta(days=5)},
        {"id": "late-1", "role": "assistant", "content": "budget later reply", "created_at": DAY + timedelta(days=5)},
    ])
    await memory.short_term.add_messages(Scope("alice", conversation_id="early"), [
        {"id": "early-0", "role": "user", "content": "budget earlier", "created_at": DAY},
        {"id": "early-1", "role": "assistant", "content": "budget earlier reply", "created_at": DAY},
    ])
    # Two conversations held at the same moment are kept apart, each in its own order.
    for name in ("same-b", "same-a"):
        await memory.short_term.add_messages(Scope("alice", conversation_id=name), [
            {"id": f"{name}-{i}", "role": "user", "content": f"budget same {i}", "created_at": DAY + timedelta(days=2)}
            for i in range(3)
        ])
    context = await memory.context("budget", ALICE)
    assert list(context.sources) == [
        "early-0", "early-1", "same-a-0", "same-a-1", "same-a-2", "same-b-0", "same-b-1", "same-b-2", "late-0", "late-1",
    ]


async def test_a_read_only_memory_assembles_and_the_scope_holds(seeded):
    memory, embedder = seeded
    reader = Memory(memory.store, embedder=embedder, config=memory.config, read_only=True)
    before = embedder.calls
    context = await reader.context("budget", Scope("bob"))
    assert context.sources == ("bob",)
    assert embedder.calls == before + 1  # the query embedding, and no other model call
    conversation = await reader.context("budget", Scope("alice", conversation_id="alice-1"))
    assert set(conversation.sources) == {f"m{n:02d}" for n in range(10, 20)}


async def test_no_embedder_assembles_from_the_fulltext_leg(store, config):
    memory = Memory(store, config=config)
    await memory.setup()
    await memory.short_term.add_message(Scope("alice", conversation_id="c"), "user", "my budget is tight", message_id="x")
    context = await memory.context("budget", ALICE)
    assert context.sources == ("x",)
    assert next(leg for leg in context.legs if leg.leg == "vector").status == "skipped"
    empty = await memory.context("zebra", ALICE)
    assert empty.text == "" and empty.sections == () and empty.tokens == 0


@pytest.mark.parametrize("budget", [0, -1, 2.5, True])
async def test_a_bad_budget_is_refused(store, config, budget):
    memory = Memory(store, config=config)
    with pytest.raises(ValueError):
        await memory.context("budget", ALICE, token_budget=budget)


# --- Timeline, session labels and guidance ---------------------------------------------------


def test_a_labelled_line_names_its_session_and_turn():
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    message = Message("x", "c", "user", "hello", t0, index=4)
    assert render_labelled(message, session=2) == "[2026-01-01, session 2, turn 5] user: hello"
    assert render_labelled(message, "cut", None) == "[2026-01-01, turn 5] user: cut"
    assert render_labelled(Message("y", "c", "assistant", "hi", t0), session=1) == "[2026-01-01, session 1] assistant: hi"


def test_the_guidance_is_short_fixed_and_names_no_benchmark():
    for note in (GUIDANCE, GUIDANCE_WITHOUT_DISAGREEMENT):
        assert estimate_tokens(note) < 100
        lowered = note.lower()
        for word in ("benchmark", "beam", "question", "rubric", "answer", "conflict", "contradiction", "update", "score"):
            assert word not in lowered, word
        assert ELLIPSIS in note  # it describes the cut marker the excerpts use


def test_the_guidance_wording_as_the_owner_decided_it():
    """2026-11-27: the first sentence says "in the order they were said within each section",
    and the third sentence is measured both ways."""
    first, second = ("Each memory below is a past message or an excerpt of one (… marks a cut), with its date and "
                     "speaker, in the order they were said within each section.",
                     "A later statement by the user replaces an earlier one it changes.")
    third = "If memories disagree and neither replaces the other, point out the disagreement rather than silently picking one."
    assert GUIDANCE == f"{first} {second} {third}"
    assert GUIDANCE_WITHOUT_DISAGREEMENT == f"{first} {second}"
    assert "oldest first" not in GUIDANCE


async def test_with_the_new_switches_off_their_values_change_nothing(seeded):
    """Timeline, label and guidance values are read only when their switch is on."""
    memory, _ = seeded
    today = await memory.context("budget", ALICE)
    tuned = await _with(memory, timeline_pool=500, timeline_per_session=1, timeline_chars=5, timeline_share=0.1,
                        timeline_floor=0.0).context("budget", ALICE)
    assert tuned == today
    assert next(leg for leg in tuned.legs if leg.leg == "vector").hits == 20


async def test_the_guidance_note_heads_todays_context_and_changes_nothing_else(seeded):
    memory, _ = seeded
    today = await memory.context("budget", ALICE)
    guided = await _with(memory, guidance=True).context("budget", ALICE)
    assert guided.text == GUIDANCE + "\n\n" + today.text
    assert [s.name for s in guided.sections] == ["guidance", "excerpts"]
    assert guided.sections[1] == today.sections[0]
    assert guided.sources == today.sources  # the note has no source
    assert guided.section("guidance").lines[0].kind == "guidance"
    assert guided.tokens == estimate_tokens(guided.text)
    budget = today.tokens  # the note is inside the budget: something has to give way to it
    tight = await _with(memory, guidance=True).context("budget", ALICE, token_budget=budget)
    assert tight.tokens <= budget and len(tight.sources) < len(today.sources)


async def test_the_guidance_without_its_third_sentence(seeded):
    memory, _ = seeded
    today = await memory.context("budget", ALICE)
    short = await _with(memory, guidance=True, guidance_disagreement=False).context("budget", ALICE)
    assert short.text == GUIDANCE_WITHOUT_DISAGREEMENT + "\n\n" + today.text
    assert short.sections[1:] == today.sections and short.sources == today.sources
    # With the guidance off, the variant's value changes nothing.
    assert await _with(memory, guidance_disagreement=False).context("budget", ALICE) == today


async def test_an_empty_context_gets_no_guidance(store, config):
    memory = Memory(store, config=config.with_values({"context.guidance": True}))
    await memory.setup()
    empty = await memory.context("zebra", ALICE)
    assert empty.text == "" and empty.sections == ()


FAR = {"s-b": {4: 3.0, 6: 3.5}, "s-c": {0: 3.0, 2: 3.5, 6: 4.0}}  # tilts far from the query: below any floor
NEAR = {"s-a": 0.0, "s-b": 0.10, "s-c": 0.20}  # each conversation's turns start here, 0.01 apart


def _session_text(cid: str, i: int) -> str:
    return f"{cid} {'user' if i % 2 == 0 else 'assistant'} {i} budget"


@pytest.fixture
async def sessions(store, config):
    """Alice's three conversations, written s-b, s-a, s-c but held s-a (day 0), s-b
    (day 2), s-c (day 4): eight messages each, user and assistant in turn. The query
    "budget" is axis 0; each conversation's turns lie close to it in index order,
    except the FAR user turns, which lie far off."""
    vectors = {"budget": axis(0)}
    for cid in NEAR:
        for i in range(8):
            tilt = FAR.get(cid, {}).get(i, NEAR[cid] + 0.01 * i)
            vectors[_session_text(cid, i)] = axis(0, tilt=tilt)
    memory = Memory(store, embedder=LookupEmbedder(vectors), config=config.with_values({"context.fulltext_weight": 0}))
    await memory.setup()
    for cid, day in (("s-b", 2), ("s-a", 0), ("s-c", 4)):
        await memory.short_term.add_messages(Scope("alice", conversation_id=cid), [
            {"id": f"{cid}-{i}", "role": "user" if i % 2 == 0 else "assistant", "content": _session_text(cid, i),
             "created_at": DAY + timedelta(days=day)}
            for i in range(8)
        ])
    return memory


def _line(cid: str, i: int, session: int) -> str:
    day = {"s-a": 0, "s-b": 2, "s-c": 4}[cid]
    return f"[{(DAY + timedelta(days=day)):%Y-%m-%d}, session {session}, turn {i + 1}] {'user' if i % 2 == 0 else 'assistant'}: {_session_text(cid, i)}"


async def test_the_timeline_takes_each_sessions_best_user_turns_in_session_order(sessions):
    memory = _with(sessions, timeline=True, leg_depth=6)
    context = await memory.context("budget", ALICE)
    assert [s.name for s in context.sections] == ["timeline", "excerpts"]
    timeline = context.section("timeline")
    # Three a session at most (s-a's fourth user turn is left out), user turns only, none
    # under the floor (s-b's turns 4 and 6, s-c's 0, 2 and 6), ordered by when each session
    # was held, not written.
    assert [line.sources[0] for line in timeline.lines] == ["s-a-0", "s-a-2", "s-a-4", "s-b-0", "s-b-2", "s-c-4"]
    assert timeline.lines[0].text == _line("s-a", 0, 1)
    assert timeline.lines[3].text == _line("s-b", 0, 2) and timeline.lines[5].text == _line("s-c", 4, 3)
    assert all(line.whole for line in timeline.lines)
    # The excerpts come from the vector leg's first six, without the timeline's turns.
    assert set(context.section("excerpts").sources) == {"s-a-1", "s-a-3", "s-a-5"}
    assert not set(timeline.sources) & set(context.section("excerpts").sources)
    assert next(leg for leg in context.legs if leg.leg == "vector").hits == 24  # one query, to the pool's depth


async def test_the_floor_and_the_quota_are_values(sessions):
    open_floor = await _with(sessions, timeline=True, leg_depth=6, timeline_floor=0.0).context("budget", ALICE)
    assert [line.sources[0] for line in open_floor.section("timeline").lines] == [
        "s-a-0", "s-a-2", "s-a-4", "s-b-0", "s-b-2", "s-b-4", "s-c-0", "s-c-2", "s-c-4"]
    one_each = await _with(sessions, timeline=True, leg_depth=6, timeline_per_session=1).context("budget", ALICE)
    assert [line.sources[0] for line in one_each.section("timeline").lines] == ["s-a-0", "s-b-0", "s-c-4"]


async def test_a_turn_in_the_fused_top_passes_whatever_its_score(sessions):
    """s-c's turn 0 is far from the query; at a leg depth covering every message it is in
    the fused top and enters below the floor."""
    context = await _with(sessions, timeline=True, leg_depth=24).context("budget", ALICE)
    assert "s-c-0" in context.section("timeline").sources


async def test_a_tight_share_takes_every_sessions_best_turn_first(sessions):
    first_round = [_line("s-a", 0, 1), _line("s-b", 0, 2), _line("s-c", 4, 3)]
    share = estimate_tokens("\n\n".join(first_round))
    context = await _with(sessions, timeline=True, leg_depth=6, timeline_share=0.5).context(
        "budget", ALICE, token_budget=2 * share)
    timeline = context.section("timeline")
    assert [line.text for line in timeline.lines] == first_round
    assert context.tokens <= 2 * share and context.section("excerpts") is not None


async def test_with_no_budget_the_timeline_is_bounded_by_its_quota_alone(sessions):
    """No budget means no share to take (as the excerpts have no ceiling with `max_items`
    None): every selected turn enters, at most `timeline_per_session` from each conversation."""
    context = await _with(sessions, timeline=True, leg_depth=6, timeline_floor=0.0,
                          timeline_per_session=4).context("budget", ALICE)
    assert context.token_budget is None
    assert [line.sources[0] for line in context.section("timeline").lines] == [
        f"{cid}-{i}" for cid in ("s-a", "s-b", "s-c") for i in (0, 2, 4, 6)]


async def test_every_section_runs_oldest_first_as_the_guidance_note_says(sessions):
    """The note's first sentence is a claim about the core's rendering: within each section
    the lines run by date, then session, then turn. The conversations are written in another
    order (s-b, s-a, s-c) than they were held."""
    context = await _with(sessions, timeline=True, guidance=True, session_labels=True, leg_depth=12,
                          timeline_floor=0.0, timeline_per_session=2).context("budget", ALICE)
    assert [s.name for s in context.sections] == ["guidance", "timeline", "excerpts"]
    label = re.compile(r"^\[(\d{4}-\d{2}-\d{2}), session (\d+), turn (\d+)\] ")
    for section in context.sections[1:]:
        keys = [(m.group(1), int(m.group(2)), int(m.group(3)))
                for m in (label.match(line.text) for line in section.lines)]
        assert len(keys) > 1 and keys == sorted(keys), section.name


async def test_a_long_turn_is_cut_to_its_head_and_not_counted_whole(store, config):
    long_turn = "I moved to Lisbon in May. " + "Some more about the move and the flat. " * 30
    embedder = LookupEmbedder({"move": axis(0), long_turn: axis(0, tilt=0.1)})
    memory = Memory(store, embedder=embedder, config=config.with_values({
        "context.timeline": True, "context.timeline_chars": 60, "context.fulltext_weight": 0}))
    await memory.setup()
    await memory.short_term.add_messages(Scope("alice", conversation_id="c"), [
        {"id": "u", "role": "user", "content": long_turn, "created_at": DAY}])
    context = await memory.context("move", ALICE)
    line = context.section("timeline").lines[0]
    assert not line.whole and line.text.startswith("[2026-03-01, session 1, turn 1] user: I moved to Lisbon in May.")
    assert line.text.endswith(" " + ELLIPSIS) and len(line.text) < 60 + 45
    assert context.section("excerpts") is None  # the turn is shown once


async def test_session_labels_mark_the_excerpts_too(sessions):
    context = await _with(sessions, session_labels=True, leg_depth=6).context("budget", ALICE)
    assert [s.name for s in context.sections] == ["excerpts"]
    assert context.section("excerpts").lines[0].text == _line("s-a", 0, 1)
    plain = await _with(sessions, leg_depth=6).context("budget", ALICE)
    assert plain.sources == context.sources and plain.text != context.text


async def test_sessions_held_at_the_same_time_are_numbered_in_the_order_they_were_written(store, config):
    ticks = iter(DAY + timedelta(minutes=n) for n in range(100))
    memory = Memory(store, embedder=LookupEmbedder({}), config=config.with_values({
        "context.session_labels": True, "context.fulltext_weight": 0}), clock=lambda: next(ticks))
    await memory.setup()
    for cid in ("tie-z", "tie-a"):  # written z first: z is session 1 though its id sorts last
        await memory.short_term.add_messages(Scope("alice", conversation_id=cid), [
            {"id": f"{cid}-0", "role": "user", "content": f"{cid} budget", "created_at": DAY}])
    context = await memory.context("budget", ALICE)
    labels = {line.sources[0]: line.text.split("]")[0] for line in context.section("excerpts").lines}
    assert labels == {"tie-z-0": "[2026-03-01, session 1, turn 1", "tie-a-0": "[2026-03-01, session 2, turn 1"}


async def test_the_timeline_runs_with_both_legs_and_with_guidance(seeded):
    memory, _ = seeded
    context = await _with(memory, timeline=True, guidance=True, fusion="rrf", leg_depth=30, max_items=None,
                          token_budget=400).context("budget", ALICE)
    assert [s.name for s in context.sections] == ["guidance", "timeline", "excerpts"]
    assert context.text.startswith(GUIDANCE + "\n\n[")
    timeline = context.section("timeline")
    assert timeline.lines and all("] user: " in line.text for line in timeline.lines)
    assert estimate_tokens(timeline.text) <= 100  # a quarter of the budget
    assert context.tokens <= 400 and "bob" not in context.sources
    assert {(leg.leg, leg.status) for leg in context.legs} == {("vector", "ran"), ("fulltext", "ran")}


# --- The composed note (context.guidance_compose) ---------------------------------------------------

from neo4j_agent_memory import context as C  # noqa: E402

SENTENCES = (C.NOTE_INSTRUCTIONS, C.NOTE_TRACES, C.NOTE_STATEMENTS, C.NOTE_CONTRADICTIONS, C.NOTE_ENTITIES,
             C.NOTE_COMMUNITIES, C.NOTE_OUTLINE, C.NOTE_MESSAGES, C.NOTE_LABELS, C.REPLACES, C.DISAGREEMENT)
MESSAGE_LINE = re.compile(r"^\[\d{4}-\d{2}-\d{2}(, session \d+)?(, turn \d+)?\] (user|assistant|system|tool): ")


def test_the_existing_notes_are_unchanged_by_the_composed_sentences():
    assert GUIDANCE == C._GUIDANCE_FIRST + " " + C.REPLACES + " " + C.DISAGREEMENT
    assert GUIDANCE_WITHOUT_DISAGREEMENT == C._GUIDANCE_FIRST + " " + C.REPLACES


def test_the_composed_note_names_no_benchmark():
    for sentence in SENTENCES:
        lowered = sentence.lower()
        for word in ("benchmark", "beam", "question", "rubric", "answer", "conflict", "contradiction", "update", "score"):
            assert word not in lowered, (word, sentence)
        assert len(sentence) <= 300


def test_the_note_names_each_kind_present_in_a_fixed_order():
    config = MemoryConfig().context.__class__(guidance=True, guidance_compose=True)
    assert C.composed_note({"excerpts"}, config) == GUIDANCE  # Excerpts alone: the existing note
    assert C.composed_note(set(), config) == GUIDANCE
    quiet = config.__class__(guidance=True, guidance_compose=True, guidance_disagreement=False)
    assert C.composed_note({"excerpts"}, quiet) == GUIDANCE_WITHOUT_DISAGREEMENT
    assert C.composed_note({"timeline", "excerpts"}, config) == " ".join(
        [C.NOTE_MESSAGES, C.NOTE_LABELS, C.REPLACES, C.DISAGREEMENT])
    every = {"outline", "communities", "entities", "contradictions", "timeline", "statements", "traces", "instructions",
             "excerpts"}
    assert C.composed_note(every, quiet) == " ".join([*SENTENCES[:9], C.REPLACES])
    assert C.composed_note({"statements", "excerpts"}, config) == " ".join(
        [C.NOTE_STATEMENTS, C.NOTE_MESSAGES, C.REPLACES, C.DISAGREEMENT])
    labelled = config.__class__(guidance=True, guidance_compose=True, session_labels=True)
    assert C.NOTE_LABELS in C.composed_note({"statements", "excerpts"}, labelled)


async def test_a_message_only_context_gets_the_existing_note(seeded):
    memory, _ = seeded
    for disagreement in (True, False):
        plain = await _with(memory, guidance=True, guidance_disagreement=disagreement).context("budget", ALICE)
        composed = await _with(memory, guidance=True, guidance_disagreement=disagreement,
                               guidance_compose=True).context("budget", ALICE)
        assert composed == plain


async def test_compose_off_changes_nothing(seeded):
    memory, _ = seeded
    today = await memory.context("budget", ALICE)
    assert await _with(memory, guidance_compose=True).context("budget", ALICE) == today  # guidance off
    guided = await _with(memory, guidance=True).context("budget", ALICE)
    assert guided.text.startswith(GUIDANCE + "\n\n")


async def test_the_timeline_gets_the_composed_note_true_of_its_lines(sessions):
    memory = sessions
    for labels in (False, True):
        composed = await _with(memory, timeline=True, guidance=True, guidance_compose=True,
                               session_labels=labels).context("budget", ALICE)
        assert [s.name for s in composed.sections][:2] == ["guidance", "timeline"]
        assert composed.section("guidance").lines[0].text == C.composed_note(
            {s.name for s in composed.sections[1:]}, memory.config.context.__class__(
                guidance=True, guidance_compose=True, session_labels=labels))
        assert composed.section("guidance").lines[0].text.startswith(C.NOTE_MESSAGES + " " + C.NOTE_LABELS)
        for section in composed.sections[1:]:
            for line in section.lines:
                assert MESSAGE_LINE.match(line.text), line.text  # a date and then a speaker
        # Unlabelled message lines are in the order they were said; labelled ones number their sessions.
        unlabelled = [line for s in composed.sections[1:] for line in s.lines if ", session" not in line.text.split("]")[0]]
        assert [line.text[1:11] for line in unlabelled] == sorted(line.text[1:11] for line in unlabelled)
        assert composed.tokens == estimate_tokens(composed.text)


async def test_the_composed_note_is_within_the_budget(sessions):
    memory = sessions
    full = await _with(memory, timeline=True, guidance=True, guidance_compose=True).context("budget", ALICE)
    for budget in (full.tokens, full.tokens // 2, 200):
        tight = await _with(memory, timeline=True, guidance=True, guidance_compose=True).context(
            "budget", ALICE, token_budget=budget)
        assert tight.tokens <= budget
    tiny = await _with(memory, timeline=True, guidance=True, guidance_compose=True).context("budget", ALICE, token_budget=40)
    assert "guidance" not in [s.name for s in tiny.sections]


@pytest.mark.parametrize("compose", [False, True])
async def test_statement_and_entity_lines_match_their_sentences(store, config, compose):
    """NOTE_STATEMENTS, NOTE_INSTRUCTIONS and NOTE_ENTITIES describe their lines' form: a kind,
    after a date where one is known; a name followed by brackets."""
    memory = Memory(store, embedder=LookupEmbedder({}), config=config.with_values({
        "context.guidance": True, "context.guidance_compose": compose, "context.statements": True,
        "context.instructions": True, "context.entities": True, "context.traces": True}))
    await memory.setup()
    await memory.remember(Scope("alice", conversation_id="c"), [{"role": "user", "content": "Grace sets the budget."}])
    await memory.long_term.add_preference(ALICE, "travel", "Prefers trains to planes")
    await memory.long_term.add_fact(ALICE, "user", "HAS_BUDGET", "6200 euros")
    await memory.long_term.add_entity(ALICE, "Grace", "person", description="my sister")
    await memory.long_term.add_entity(ALICE, "Budget plan", "object")
    scope = Scope("alice", conversation_id="c")
    run = await memory.reasoning.start_trace(scope, "Grace budget")
    await memory.reasoning.complete_trace(scope, run.id, outcome="Done", success=True)
    context = await memory.context("Grace budget", ALICE)
    names = [s.name for s in context.sections]
    note = context.section("guidance").lines[0].text
    assert {"instructions", "entities", "statements", "traces"} <= set(names), names
    assert C.NOTE_TRACES in note and C.NOTE_STATEMENTS in note and C._GUIDANCE_FIRST not in note
    assert note == C.composed_note(set(names[1:]), memory.config.context)
    assert C.NOTE_INSTRUCTIONS in note and C.NOTE_ENTITIES in note
    statement = re.compile(r"^(\[\d{4}-\d{2}-\d{2}\] )?[a-z_]+( \([^)]*\))?: ")
    for name in ("instructions", "statements"):
        if name in names:
            assert all(statement.match(line.text) for line in context.section(name).lines), name
    if "entities" in names:
        assert all(re.match(r"^.+? \([^)]*\)[:.]", line.text) for line in context.section("entities").lines)
