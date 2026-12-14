"""Resolution's after-pass decisions: an after-pass step of `flush()`, run while any of
`resolve.structure`, `resolve.clusters` and `resolve.node_similarity` is on.

The cascade decides during the passes, before any after-pass step has run, so this step decides,
after them, the pairs structure can bear on. For each user whose graph changed at all since the
step last ran, or whom `node_similarity` handed pairs, the candidate pairs are, each unordered
pair of live entities of one lower-cased type once, the user's own entity never:

1. every pending `SAME_AS` without a judge's verdict (with `resolve.judge` on, also those the
   judge left pending), each end mapped to its live survivor;
2. with `resolve.clusters` (GDS's weakly connected components over the merge links and the
   pending and confirmed `SAME_AS`), the undecided pairs inside each group of 2 to
   `cluster_max_size` live members of one type; a larger group is noted and not examined, and
   no component is ever merged as a whole;
3. with `resolve.node_similarity`, the pairs that step handed on;

minus the pairs a decision settled, in that order, then by id, at most `resolve.structure_pairs`.
Each pair is scored by the cascade's own scoring (`ResolveStage.score_pair`), moved by the
structural terms (`resolve.structure`'s neighbourhood cosine, node similarity's Jaccard),
and decided by the cascade's own table: a merge, a review edge or a judge call write exactly
what they write in the `resolve` stage, and judge calls are ledgered under stage `resolve`. No
pair whose name score is below the review band is decided, whatever its structure.

Imported only while one of the three values is on. Only the clusters call GDS.
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from neo4j_agent_memory import queries as Q
from neo4j_agent_memory.keys import normalise_name
from neo4j_agent_memory.scope import Scope
from neo4j_agent_memory.write.llm import UserForgotten
from neo4j_agent_memory.write import analyse
from neo4j_agent_memory._render import is_user

if TYPE_CHECKING:
    from neo4j_agent_memory.memory import Memory
    from neo4j_agent_memory.write.stage_run import StageRun

RESOLVE_STRUCTURE = "resolve_structure"
SOURCES = ("pending", "cluster", "node_similarity")


class ResolveStructureStep:
    """The runner's view of the step. It calls the judge's model (under stage `resolve`) only
    while `resolve.judge` is on, and embeds names the cascade compares, as the stage does."""

    name = RESOLVE_STRUCTURE
    prompt = RESOLVE_STRUCTURE
    structured_output = True
    embeds = True
    portable_alternative = None

    def __init__(self, memory: Memory) -> None:
        self.config = memory.config.resolve
        self.calls_model = self.config.judge
        self.model = self.config.model
        self.gds_value = "resolve.clusters" if self.config.clusters else None

    def run_config(self, memory: Memory) -> str:
        c = self.config
        values = {name: getattr(c, name) for name in c.__dataclass_fields__}
        # The same-name values (ADR 0154) join the fingerprint only away from their defaults, so a
        # configuration that leaves them at their defaults keeps the fingerprint it has without
        # them, and its stored analysis records stay valid.
        for name, default in (("same_name_prompt", "same-name-v1"), ("same_name_reopen", 2)):
            if values[name] == default:
                del values[name]
        values["relations"] = list(memory.config.long_term.allowed_relations)
        return analyse.fingerprint(values)

    async def run(self, run: StageRun, after: analyse.AfterPass) -> None:
        from neo4j_agent_memory.write.resolve import ResolveStage
        from neo4j_agent_memory.write.stage_run import StageRun as Run

        memory = run.memory
        config = self.run_config(memory)
        resolver = ResolveStage(memory)
        sizes = await analyse.user_sizes(memory, run.selection)
        known = await analyse.records(memory, RESOLVE_STRUCTURE, run.selection)
        users = run.selection.users([*sizes, *after.pairs])
        for user in users:
            if not run.checkpoint():
                break
            if user not in after.pairs and analyse.is_current(known.get(user), config, sizes.get(user, 0), 0.0):
                run.count("users_current")
                continue
            record = await run.claim_user(user)
            if record is None:
                continue
            if user not in after.pairs and analyse.is_current(record, config, sizes.get(user, 0), 0.0):
                run.count("users_current")
                continue
            # The judge's calls and the names' embeddings are the `resolve` stage's.
            inner = Run(memory, resolver, run.semaphore, run.selection, run.budget)
            inner.lease_stage = run.lease_stage
            try:
                with inner.user_work(user):
                    if not await decide_user(inner, resolver, user, after.pairs.get(user, [])):
                        continue  # a later pair starts on the next flush; this user's record is not written
                size = (await analyse.user_sizes(memory, run.selection)).get(user, 0)  # after the decisions
                links = await memory._read(Q.USER_SAME_AS_LINKS, {"userId": user})
                ops = [analyse.lock_op(memory, RESOLVE_STRUCTURE, user),
                       analyse.record_op(memory, RESOLVE_STRUCTURE, user, config, size, _digest(links))]
                if user in after.pairs and after.pairs_config:  # node_similarity's pairs are decided now
                    ops += [analyse.lock_op(memory, "node_similarity", user),
                            analyse.record_op(memory, "node_similarity", user, after.pairs_config, size, "decided")]
                if not await run.write_for_user(user, ops):
                    continue
                run.windows += 1
                run.count("users_run")
            except UserForgotten:
                run.drop("the user is being forgotten")
            except Exception as error:  # noqa: BLE001 - one user's failure leaves it as it was; the others go on
                run.failed.append(f"user {user}: {type(error).__name__}: {error}"[:analyse.ERROR_CHARS])
            finally:
                run.absorb(inner)


def _digest(links: Sequence[Mapping[str, Any]]) -> str:
    """The final decisions, not this call's counts: a deferred run records what an unbounded one would."""
    rows = [dict(row) for row in links]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _kind(row: Mapping[str, Any]) -> str:
    return str(row.get("type") or "").strip().lower()


async def decide_user(run: Any, resolver: Any, user: str, handed: Sequence[tuple[str, str, Mapping[str, Any]]]) -> bool:
    """For one user: gather the candidate pairs, then decide them one by one. False when deferred."""
    from neo4j_agent_memory.write.node_similarity import decided, live_map
    from neo4j_agent_memory.write.resolve import _judged

    memory, config = run.memory, resolver.config
    scope = Scope(user)
    entities = await memory._read(Q.COMMUNITY_GRAPH_ENTITIES, {"userId": user})
    live = live_map(entities)
    kinds = {row["id"]: _kind(row) for row in entities}
    links = await memory._read(Q.USER_SAME_AS_LINKS, {"userId": user})
    settled = decided(links, live)
    # A confirmed or rejected edge between the two settles the pair for every source, a pending one beside it too.
    final = decided([row for row in links if row["status"] in ("confirmed", "rejected")], live)
    pairs: dict[frozenset[str], tuple[int, list[dict[str, Any]], float | None]] = {}

    def offer(a: str | None, b: str | None, source: int, item: Mapping[str, Any] | None = None) -> None:
        if a is None or b is None or a == b or not kinds.get(a) or kinds.get(a) != kinds.get(b):
            return
        key = frozenset((a, b))
        if key in final or (source > 0 and key in settled):
            return
        found = pairs.get(key)
        if found is None:
            found = pairs[key] = (source, [], None)
        if item is not None:
            similarity = float(item["score"]) if item.get("method") == "node_similarity" else found[2]
            if item.get("method") != "node_similarity":
                found[1].append(dict(item))
            pairs[key] = (found[0], found[1], similarity)

    for row in links:  # source 1: the review edges, mapped to their survivors
        if row["status"] == "pending" and (config.judge or not _judged(row["evidence"])):
            offer(live.get(row["a"]), live.get(row["b"]), 0)
    if config.clusters:  # source 2
        for group in await clusters(run, entities, links, live, kinds):
            for a, b in combinations(group, 2):
                offer(a, b, 1, {"method": "cluster", "size": len(group)})
    for a, b, item in handed:  # source 3
        offer(live.get(a), live.get(b), 2, item)
    ordered = sorted(pairs.items(), key=lambda kv: (kv[1][0], sorted(kv[0])))[:config.structure_pairs]
    run.count("pairs", len(ordered))
    pending = {frozenset((row["a"], row["b"])) for row in links if row["status"] == "pending"}
    judged = {frozenset((row["a"], row["b"])) for row in links if row["status"] == "pending" and _judged(row["evidence"])}
    for key, (_, items, similarity) in ordered:
        if not run.checkpoint():
            return False
        a, b = sorted(key)
        # Only an edge between the two themselves is theirs: one left on a tombstone is not, although
        # source 1 of the module docstring maps its ends to their survivors to offer the pair.
        outcome = await decide_pair(run, resolver, scope, a, b, items, similarity, pending=pending, judged=judged)
        if outcome == "unchanged":  # merges, reviews and the judge's verdicts are counted by the resolver
            run.count("unchanged")
    return True


async def decide_pair(run: Any, resolver: Any, scope: Scope, a: str, b: str, items: Sequence[Mapping[str, Any]],
                      similarity: float | None, *, pending: set[frozenset[str]], judged: set[frozenset[str]]) -> str:
    """One pair, `a` (the smaller id) as the examined entity: scored, moved by structure, decided
    by the cascade's table. Returns what happened, for the report."""
    memory, config = run.memory, resolver.config
    params = scope.params()
    rows = {}
    for entity_id in (a, b):
        found = await memory._read(Q.RESOLVE_ENTITY, {**params, "entityId": entity_id})
        if not found or found[0]["mergedInto"] or is_user(found[0]):
            return "unchanged"  # merged earlier in this step
        rows[entity_id] = found[0]
    e, x = rows[a], rows[b]
    scored, semantic_ran = await resolver.score_pair(run, scope, e, x)
    if scored is None:
        return "unchanged"  # the entities' property facts block the pair
    scored = (await resolver._structured(memory, scope, a, [scored], {b: similarity} if similarity is not None else None))[0]
    scored.evidence.extend(items)
    key = frozenset((a, b))
    norm = e["normName"] or normalise_name(e["name"] or "")
    kind = _kind(e)
    if scored.combined < config.review:
        return "unchanged"
    from neo4j_agent_memory.write.resolve import Action

    done = await resolver._act(run, scope, e, norm, kind, scored, semantic_ran,
                               {b} if key in pending else set(), judge=key not in judged)
    return done.value if done in (Action.MERGE, Action.JUDGE, Action.REVIEW) else "unchanged"


async def clusters(run: Any, entities: Sequence[Mapping[str, Any]], links: Sequence[Mapping[str, Any]],
                   live: Mapping[str, str], kinds: Mapping[str, str]) -> list[list[str]]:
    """The groups of 2 to `cluster_max_size` live members of one type in the components of
    the merge links and the pending and confirmed `SAME_AS`; a larger group is counted and noted."""
    from neo4j_agent_memory.analytics import projected_edges

    memory, config = run.memory, run.memory.config.resolve
    ids = sorted(row["id"] for row in entities)
    index = {entity_id: i for i, entity_id in enumerate(ids)}
    edges = set()
    for row in entities:
        if row.get("mergedInto") in index:
            edges.add(tuple(sorted((index[row["id"]], index[row["mergedInto"]]))))
    for row in links:
        if row["status"] in ("pending", "confirmed") and row["a"] in index and row["b"] in index and row["a"] != row["b"]:
            edges.add(tuple(sorted((index[row["a"]], index[row["b"]]))))
    if not edges:
        return []
    bounds = memory.config.analytics
    components: dict[int, set[str]] = {}
    async with projected_edges(memory.store, [[i, j, 1.0] for i, j in sorted(edges)], timeout=bounds.timeout_seconds,
                               grace=bounds.grace_seconds) as graph:
        rows = [] if graph is None else await graph.read(Q.GdsGraph.WCC_STREAM, {})
    for row in rows:
        node = int(row["nodeId"])
        member = live.get(ids[node]) if 0 <= node < len(ids) else None
        if member is not None:
            components.setdefault(int(row["componentId"]), set()).add(member)
    groups = []
    for members in components.values():
        by_kind: dict[str, list[str]] = {}
        for member in sorted(members):
            by_kind.setdefault(kinds.get(member, ""), []).append(member)
        for kind, group in sorted(by_kind.items()):
            if not kind or len(group) < 2:
                continue
            if len(group) > config.cluster_max_size:
                run.count("components_too_large")
                note = f"a component of {len(group)} live {kind} entries is above resolve.cluster_max_size; not examined"
                if note not in run.notes:
                    run.notes.append(note)
                continue
            run.count("components")
            groups.append(group)
    return sorted(groups)
