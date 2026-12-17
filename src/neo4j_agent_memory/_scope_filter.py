"""The scope filter's two fragments, and the statements that hold them.

The query module writes one statement for every shape of scope. The user half of its filter is
`in_user(v)`, `(v.userId = $userId OR ($userId IS NULL AND v.userId IS NULL))`, and the
conversation half `in_conversation(v, prop)`, `($conversationId IS NULL OR v.prop =
$conversationId)`. Neither engine plans an index seek for a disjunction over a parameter, so a
statement written that way scans its label.

A statement that holds a fragment is declared where it is written, with `scoped(...)`: it is then
a `ScopedStatement`, a `str` that also carries its variants, one per shape of the parameters it
can be sent with. In a variant the user half is `(v.userId = $userId)` for a user and
`(v.userId IS NULL)` for the shared scope, and the conversation half `(v.prop =
$conversationId)` for one conversation and `(true)` for any; a half whose parameter is not sent
stays as written, so a missing parameter fails as it would have.

`RelateStore` and `Neo4jStore` run `text_to_run(cypher, params)`, the variant for the parameters,
in the one place each runs a statement. Any other text, such as a caller's own Cypher sent through
`store.read` or `store.write`, is a plain `str` and runs exactly as sent, whatever it holds. A
store that wraps a shipped one records the statement as the library sent it; another `GraphStore`
runs the statement as written, with the same rows. A statement derived from a scoped one (`str(q)`,
`q + "..."`, an f-string, a join) is a plain `str`, and runs unbound with the same rows: in the test
suite such a string reaching a shipped store fails the test (`tests/conftest.py`).

The variant selects the same rows. The conversation half, and the user half for a user, have the
same value as the fragment in every case (`x OR false` is `x`). For the shared scope the fragment is
null where the variant is false (a node with a userId); the two differ only under a negation,
beside an OR, or as a returned value, and no statement of the query module uses a fragment so
(`tests/test_scoped_bind.py` runs every one written and bound in the shared shapes and compares).

All targeted Cypher rewrites go through `_rewrite`. An edit to a canned statement
that would silently lose a guard must fail at import or before the statement runs,
including with Python optimizations enabled.

This module imports nothing of the package: the query module and the stores both depend on it.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Callable, Literal, Mapping


def _rewrite(text: str, old: str | re.Pattern[str], new: str | Callable[[re.Match[str]], str],
             *, count: int = 1, at_least: int | None = None) -> str:
    """Replace every match of a known target. Expect one unless an exact or minimum count is given."""
    target = old if isinstance(old, str) else old.pattern
    if isinstance(old, str) and isinstance(new, str):
        found = text.count(old)
        result = text.replace(old, new)
    else:
        try:
            result, found = re.subn(old, new, text)
        except KeyError as error:
            raise RuntimeError(f"Unknown name {error} rewriting {target!r} in {text[:80]}") from error
    valid = found == count if at_least is None else found >= at_least
    if not valid:
        expected = str(count) if at_least is None else f"at least {at_least}"
        raise RuntimeError(f"Cypher rewrite expected {expected} matches of {target!r}, found {found} in {text[:80]}")
    return result


def in_user(v: str) -> str:
    """The user half of a scope filter. Shared items have no userId at all."""
    return f"({v}.userId = $userId OR ($userId IS NULL AND {v}.userId IS NULL))"


def in_conversation(v: str, prop: str = "conversationId") -> str:
    """No filter when the scope has no conversation."""
    return f"($conversationId IS NULL OR {v}.{prop} = $conversationId)"


class UserHalf(Enum):
    """What the user half of a scope filter is bound to, by the `userId` sent."""

    USER = "user"  # a user id: (v.userId = $userId)
    SHARED = "shared"  # null, the shared scope: (v.userId IS NULL)
    UNSENT = "unsent"  # no `userId` parameter: left as written


class ConversationHalf(Enum):
    """What the conversation half of a scope filter is bound to, by the `conversationId` sent."""

    ONE = "one"  # a conversation id: (v.prop = $conversationId)
    ANY = "any"  # null, no conversation: (true)
    UNSENT = "unsent"  # no `conversationId` parameter: left as written


def halves(params: Mapping[str, Any]) -> tuple[UserHalf, ConversationHalf]:
    """The shape of the scope the parameters describe."""
    user = UserHalf.UNSENT if "userId" not in params else (
        UserHalf.SHARED if params["userId"] is None else UserHalf.USER)
    conversation = ConversationHalf.UNSENT if "conversationId" not in params else (
        ConversationHalf.ANY if params["conversationId"] is None else ConversationHalf.ONE)
    return user, conversation


_NAME = r"[A-Za-z_][A-Za-z0-9_]*"


_VARIABLE, _PROPERTY = "VARIABLE", "PROPERTY"  # placeholders, each matched as one name and captured by its own name


def _pattern(template: str) -> re.Pattern[str]:
    """A regex matching `template` with each placeholder standing for one name, captured in the
    group of the placeholder's name; a placeholder that occurs again must be the same name."""
    out: list[str] = []
    seen: set[str] = set()
    for part in re.split(f"({_VARIABLE}|{_PROPERTY})", template):
        if part in (_VARIABLE, _PROPERTY):
            out.append(f"(?P={part})" if part in seen else f"(?P<{part}>{_NAME})")
            seen.add(part)
        else:
            out.append(re.escape(part))
    return re.compile("".join(out))


# What each fragment looks like, whatever its variable and property: built from the two functions'
# own output, so a change to their text changes what is found.
USER_FRAGMENT = _pattern(in_user(_VARIABLE))
CONVERSATION_FRAGMENT = _pattern(in_conversation(_VARIABLE, _PROPERTY))

# Each bound form, written with the fragment's own placeholders (a replacement refers to a group by name).
_V, _P = rf"\g<{_VARIABLE}>", rf"\g<{_PROPERTY}>"
_USER_FORMS = {UserHalf.USER: f"({_V}.userId = $userId)", UserHalf.SHARED: f"({_V}.userId IS NULL)"}
_CONVERSATION_FORMS = {ConversationHalf.ONE: f"({_V}.{_P} = $conversationId)", ConversationHalf.ANY: "(true)"}


def holds_fragment(text: str) -> bool:
    return USER_FRAGMENT.search(text) is not None or CONVERSATION_FRAGMENT.search(text) is not None


class ScopedStatement(str):
    """A statement of the query module that holds a scope fragment, with its variants (at most
    nine, each made once, on first use)."""

    def __new__(cls, text: str) -> ScopedStatement:
        if not holds_fragment(text):
            raise ValueError("a scoped statement holds `in_user` or `in_conversation`")
        statement = super().__new__(cls, text)
        statement._variants = {}
        return statement

    _variants: dict[tuple[UserHalf, ConversationHalf], str]

    def variant(self, user: UserHalf, conversation: ConversationHalf) -> str:
        """The statement with each half bound as given (a plain `str`)."""
        key = (user, conversation)
        if key not in self._variants:
            text = str(self)
            if user is not UserHalf.UNSENT and USER_FRAGMENT.search(text):
                text = _rewrite(text, USER_FRAGMENT, _USER_FORMS[user], at_least=1)
            if conversation is not ConversationHalf.UNSENT and CONVERSATION_FRAGMENT.search(text):
                text = _rewrite(text, CONVERSATION_FRAGMENT, _CONVERSATION_FORMS[conversation], at_least=1)
            self._variants[key] = text
        return self._variants[key]


class ExactStatement(str):
    """A dependency lookup scoped by an exact key already selected by the caller."""


def scoped(text: str, *, exact: bool = False) -> ScopedStatement | ExactStatement:
    """Declare a binding template or a fixed query scoped by a previously authorized key."""
    if exact:
        if holds_fragment(text) or "$" not in text:
            raise ValueError("an exact dependency query must take a key and no scope fragments")
        return ExactStatement(text)
    return ScopedStatement(text)


def text_to_run(cypher: str, params: Mapping[str, Any]) -> str:
    """What a shipped store runs for `cypher` sent with `params`: a scoped statement's variant for
    the parameters' shape; any other text as it came."""
    if isinstance(cypher, ScopedStatement):
        return cypher.variant(*halves(params))
    return cypher


# Only library reads sent through SpaceReader reach these variants. In particular, the
# caller's own Cypher and writes never pass here. The label and index names below come from
# the declared statements. Keys, users and prefixes are always parameters.
_VECTOR = re.compile(
    r"^CYPHER 25 MATCH \((\w+):(\w+)\) SEARCH \1 IN \(VECTOR INDEX (\w+) "
    r"FOR \$embedding(?: WHERE [^)]*)? LIMIT \$fetch\) SCORE AS score "
)
_DIRECT = re.compile(r"(\w+)\.userId (?:= \$userId|IS NULL)")
# Catch spacing changes even when the exact fragment patterns no longer match.
_DIRECT_TARGET = re.compile(r"\.\s*userId(?:\s*=\s*\$userId|\s+(?i:IS\s+NULL))\b")
_USER_TAIL = re.compile(r"\$userId\s+IS\s+NULL\s+AND\b")
_USER_EQUALITY = re.compile(r"\buserId\s*=\s*\$userId\b")
_USER_MAP = re.compile(r"\{\s*userId\s*:\s*\$userId\s*\}")
_TYPED = re.compile(r"\((\w+):(\w+)")


def vector_label(cypher: str) -> str | None:
    """The vector index's label. Don't accidentally accept a new, unfiltered SEARCH shape."""
    vector = _VECTOR.match(cypher)
    if not vector and " IN (VECTOR INDEX " in cypher:
        raise ValueError("unrecognised vector read")
    return vector[2] if vector else None


def selected_spaces(var: str, label: str) -> str:
    """Seek a batch of exact, already authorized slice spaces before projecting payloads or links."""
    return f"UNWIND $spaces AS s MATCH ({var}:{label} {{space:s}}) WITH {var}"


def distinct_spaces(label: str) -> str:
    """Expand wildcard grants only for the index about to be searched."""
    return f"MATCH (n:{label}) WHERE n.space STARTS WITH $prefix RETURN DISTINCT n.space AS space ORDER BY space"


PERSONAL_ENTITY = "MATCH (e:Entity {userId: $userId}) WHERE e.space = $space RETURN e.id AS id LIMIT 1"


class SpaceFilter:
    """A library read's filter for each label, including the targets of graph traversals."""

    def __init__(self, keys: Mapping[str, tuple[str, ...]], bound: tuple[str, ...], excluded: set[str],
                 conversation: str | None):
        self.keys = keys
        self.bound = bound
        self.excluded = excluded
        self.conversation = conversation
        self.params: dict[str, Any] = {"conversationId": conversation}
        self._names: dict[str, str] = {}

    def _parameter(self, space: str) -> str:
        name = self._names.setdefault(space, f"space{len(self._names)}")
        self.params[name] = space.removesuffix("*")
        return "$" + name

    def _binding(self, var: str, label: str) -> str:
        prop = "userId" if label in ("Observation", "Reflection") else "boundUserId"
        value = f"{var}.{prop}"
        if "*" in self.bound:
            if not self.excluded:
                return ""
            self.params["pendingUsers"] = sorted(self.excluded)
            return f"({value} IS NULL OR NOT {value} IN $pendingUsers)"
        if not self.bound:
            return f"{value} IS NULL"
        self.params["boundUsers"] = list(self.bound)
        return f"({value} IS NULL OR {value} IN $boundUsers)"

    def visible(self, var: str, label: str, *, exact: bool = False) -> str:
        """Union of the readable keys, applied after a fulltext index or in an ordinary MATCH."""
        tests = []
        for space in self.keys[label]:
            op = "STARTS WITH" if space.endswith(":*") else "="
            test = f"{var}.space {op} {self._parameter(space)}"
            if space == "user:*" and self.excluded:
                self.params["pendingSpaces"] = ["user:" + user for user in sorted(self.excluded)]
                test += f" AND NOT {var}.space IN $pendingSpaces"
            if space.startswith("agent:") and (binding := self._binding(var, label)):
                test += " AND " + binding
            if label in ("Observation", "Reflection") and space.startswith(("org:", "team:")):
                test += f" AND {var}.curated = true"
            tests.append(test)
        union = "(" + (" OR ".join(tests) or "false") + ")"
        if label == "Statement" and not exact:
            return f"({union} AND {var}.mergedInto IS NULL)"
        return union

    def _vector(self, vector: re.Match[str], keys: tuple[str, ...]) -> str:
        """One equality per readable key. The outer ORDER BY breaks ties across all branches."""
        var, label, index = vector.groups()
        branches = []
        for key in keys:
            where = f"{var}.space = {self._parameter(key)}"
            if self.conversation and label in ("Message", "ReasoningTrace"):
                where += f" AND {var}.conversationId = $conversationId"
            branch = (f"MATCH ({var}:{label}) SEARCH {var} IN (VECTOR INDEX {index} FOR $embedding "
                      f"WHERE {where} LIMIT $fetch) SCORE AS score ")
            if key.startswith("agent:") and (binding := self._binding(var, label)):
                branch += f"WITH {var}, score WHERE {binding} "
            if label in ("Observation", "Reflection") and key.startswith(("org:", "team:")):
                branch += f"WITH {var}, score WHERE {var}.curated = true "
            if label == "Statement":
                branch += f"WITH {var}, score WHERE {var}.mergedInto IS NULL "
            branches.append(branch + f"RETURN {var}, score")
        return "CYPHER 25 CALL () { " + " UNION ALL ".join(branches) + f" }} WITH {var}, score "

    def bind(self, cypher: str, vector_keys: tuple[str, ...] = ()) -> str:
        """The bound statement. Variant parameters are in self.params after binding."""
        labels = dict(_TYPED.findall(cypher))
        # n in nodes(path) in RELATED_ENTITIES and in the quantified path of connecting_paths.
        labels.setdefault("n", "Entity")
        text = str(cypher)
        prefix = ""
        if vector := _VECTOR.match(text):
            text = _rewrite(text, vector[0], "")
            prefix = self._vector(vector, vector_keys)
        if USER_FRAGMENT.search(text):
            text = _rewrite(text, USER_FRAGMENT, lambda m: self.visible(m[_VARIABLE], labels[m[_VARIABLE]]), at_least=1)
        # Check before _DIRECT can mistake the two halves of a leftover fragment for direct predicates.
        _rewrite(text, _USER_TAIL, "", count=0)
        # Count before binding. Observation and reflection guards can themselves add userId IS NULL.
        expected = len(_DIRECT_TARGET.findall(text))
        text = _rewrite(text, _DIRECT, lambda m: self.visible(m[1], labels[m[1]]), count=expected)
        _rewrite(text, _USER_EQUALITY, "", count=0)
        if CONVERSATION_FRAGMENT.search(text):
            shape = ConversationHalf.ONE if self.conversation is not None else ConversationHalf.ANY
            text = _rewrite(text, CONVERSATION_FRAGMENT, _CONVERSATION_FORMS[shape], at_least=1)
        if "SEARCH rt IN (FULLTEXT INDEX" in cypher and self.conversation is not None:
            text = _rewrite(text, "hit.score AS score WHERE ", "hit.score AS score WHERE rt.conversationId = $conversationId AND ")
        if "SEARCH " in cypher:
            for var in ("s", "e"):
                if labels.get(var) in ("Statement", "Entity"):
                    # Paged searches collect maps. All other searches project columns.
                    if " AS pageSize" in cypher:
                        text = _rewrite(text, f"collect({{id: {var}.id,", f"collect({{conflictId: {var}.conflictId, id: {var}.id,")
                    else:
                        text = _rewrite(text, f"RETURN {var}.id AS id,", f"RETURN {var}.conflictId AS conflictId, {var}.id AS id,")
        return _rewrite(prefix + text, USER_FRAGMENT, "", count=0)

    def seek_spaces(self, text: str, var: str, label: str) -> str:
        """Seek each exact key, preserving the bound-user guard and one global order and limit."""
        spaces = self.keys[label]
        start = f"MATCH ({var}:{label}) WHERE "
        if not text.startswith(start) or not spaces or any(key.endswith(":*") for key in spaces):
            return text
        keys = ", ".join(self._parameter(key) for key in spaces)
        return _rewrite(text, start, f"UNWIND [{keys}] AS candidateSpace MATCH ({var}:{label} {{space: candidateSpace}}) "
                        f"WITH {var} WHERE ")

    def visible_ids(self, label: str) -> str:
        return f"{seek_ids('n', label)} WHERE {self.visible('n', label)} RETURN n.id AS id"


def seek_ids(var: str, label: str, param: str = "ids") -> str:
    """Keep list membership semantics while seeking ids before checking a union of spaces."""
    return (f"UNWIND ${param} AS candidateId WITH DISTINCT candidateId "
            f"MATCH ({var}:{label} {{id: candidateId}}) WITH {var}")


# Agent outlines rank observations and reflections within each readable agent space.
# The user-level outline still ranks its small set of summaries in Python.
SUMMARY_VECTORS = {
    label: (f"CYPHER 25 MATCH (x:{label}) SEARCH x IN (VECTOR INDEX idx_{label.lower()}_embedding "
            "FOR $embedding LIMIT $fetch) SCORE AS score WHERE x.supersededById IS NULL "
            "RETURN x.id AS id, labels(x) AS labels, x.kind AS kind, x.content AS content, "
            "x.startTime AS startTime, x.endTime AS endTime, x.embedding AS embedding, "
            "x.sourceMsgIds AS sourceMsgIds, x.sourceObsIds AS sourceObsIds, x.sourceIds AS sourceIds, score "
            "ORDER BY score DESC, endTime DESC, id LIMIT $k")
    for label in ("Observation", "Reflection")
}


# A quarantined run retains its user id for retry. Check its current space
# before paging it or exposing its existence through a verdict read.
RUN_SPACE = "c.space = 'user:' + c.userId"


PENDING_SKILL_JOBS = (
    "MATCH (j:DistillationRun {stage:'selecting'}) "
    "WHERE $agentId IS NULL OR j.agentId = $agentId RETURN j.id AS id ORDER BY j.createdAt, id"
)


_START = "coalesce(c.startedAt,c.createdAt)"
_INSTANT = "datetime({datetime:" + _START + ", timezone:'UTC'})"
RunFields = Literal["summary", "metrics", "outcome", "ids"]
RunSeek = Literal["all", "mixed", "since", "daily"]
_RUN_FIELDS = {
    "summary": ("userId", "agentId", "completedAt", "durationMs", "success", "kind", "subject", "task", "outcome"),
    "metrics": ("completedAt", "success"),
    "outcome": ("success",),
    "ids": (),
}


def _run_guards(*, filter_users: bool, exact: bool, agent: str | None) -> str:
    guards = ["c.userId IS NOT NULL", RUN_SPACE, "NOT c.userId IN $excluded"]
    if filter_users:
        guards.append("c.userId = $userId" if exact else "c.userId IN $users")
    if agent is not None:
        guards.append("c.agentId = $agentId" if agent else "coalesce(c.agentId, '') = $agentId")
    return " WHERE " + " AND ".join(guards)


def run_lookup_query(*, exact: bool, wildcard: bool, agent: str | None) -> str:
    guards = _run_guards(filter_users=not wildcard, exact=exact, agent=agent)
    return "MATCH (c:Conversation {id: $conversationId})" + guards + " RETURN " + _run_columns("summary")


def run_page_query(*, exact: bool, wildcard: bool, agent: str | None, after: bool = False,
                   seek: RunSeek = "all", fields: RunFields = "summary") -> str:
    """Select flat rows for an ordinary list or report."""
    if fields not in _RUN_FIELDS:
        raise ValueError("unknown flat run projection")
    base, join = _run_seek(exact=exact, wildcard=wildcard, agent=agent, seek=seek)
    if after:
        base += join + "(" + _run_boundary("$afterTime", "$afterId") + ")"
    return base + " RETURN " + _run_columns(fields) + _RUN_ORDER


def _run_seek(*, exact: bool, wildcard: bool, agent: str | None, seek: RunSeek) -> tuple[str, str]:
    """Keep the same grants on each seek, with one cursor and limit across the union."""
    by_user = not wildcard and not exact and not agent
    match = "UNWIND $users AS u MATCH (c:Conversation {userId:u})" if by_user else "MATCH (c:Conversation)"
    base = match + _run_guards(filter_users=not wildcard and not by_user, exact=exact, agent=agent)
    since = seek in ("since", "daily")
    if since:
        base += f" AND {_INSTANT} >= datetime({{datetime:$since, timezone:'UTC'}})"
    if seek == "daily":
        base += f" AND {_INSTANT} < datetime({{datetime:$end, timezone:'UTC'}})"

    if seek == "mixed":
        # UNION collapses a run reached through both the agent and an exact grant.
        users = "UNWIND $exactUsers AS u MATCH (c:Conversation {userId:u})" + _run_guards(
            filter_users=False, exact=False, agent=None)
        base = "CALL () { " + base + " RETURN c UNION " + users + " RETURN c } WITH c"
    elif since and agent:
        # Seek the composite range for recorded starts. Missing starts have no
        # entry there, so seek the agent alone and check creation time instead.
        recorded = base + " AND c.startedAt >= $prev" + (" AND c.startedAt < $end" if seek == "daily" else "")
        created = base + " AND c.startedAt IS NULL"
        base = "CALL () { " + recorded + " RETURN c UNION ALL " + created + " RETURN c } WITH c"
    join = " WHERE " if seek == "mixed" or (since and agent) else " AND "
    return base, join


_RUN_ORDER = " ORDER BY datetime({datetime:startedAt, timezone:'UTC'}) DESC, id LIMIT $limit"


def _run_columns(fields: RunFields) -> str:
    return ", ".join(["c.id AS id", f"{_START} AS startedAt", *(f"c.{key} AS {key}" for key in _RUN_FIELDS[fields])])


def _run_boundary(time: str, identifier: str) -> str:
    boundary = f"datetime({{datetime:{time}, timezone:'UTC'}})"
    return f"{_INSTANT} < {boundary} OR ({_INSTANT} = {boundary} AND c.id > {identifier})"


def criteria_query(*, exact: bool, wildcard: bool, agent: str | None, since: bool) -> str:
    base, join = _run_seek(exact=exact, wildcard=wildcard, agent=agent, seek="since" if since else "all")
    # Keep the same map parameter and query plan on every page. Pack after
    # LIMIT so the driver decodes one cursor timestamp per page.
    return (base + join + "($cursor.time IS NULL OR " + _run_boundary("$cursor.time", "$cursor.id") +
            f") WITH c.id AS id, {_START} AS startedAt, c.agentId AS agentId" + _RUN_ORDER +
            " RETURN collect({id:id, agentId:agentId}) AS runs, last(collect(startedAt)) AS startedAt")


def run_sets_query(workspace: bool) -> str:
    match = "MATCH (s:RunSet)" if workspace else "UNWIND $agents AS agent MATCH (s:RunSet {agentId:agent})"
    return (
        match + " OPTIONAL MATCH (s)-[:INCLUDES]->(c:Conversation) WHERE NOT c.userId IN $excluded "
        "WITH s, c ORDER BY c.id "
        "WITH s, collect(CASE WHEN c IS NOT NULL THEN {id:c.id, agentId:c.agentId} END) AS runs "
        "RETURN properties(s) AS item, runs ORDER BY s.createdAt, s.id"
    )


def skill_ids(visibility: SpaceFilter) -> str:
    query = (
        "MATCH (s:Skill) WHERE s.agentId IS NOT NULL AND coalesce(s.retiredReason, '') <> 'forgotten' AND "
        + visibility.visible("s", "Skill") +
        " RETURN s.id AS id ORDER BY s.createdAt DESC, id LIMIT $limit"
    )
    return visibility.seek_spaces(query, "s", "Skill")


def observation_query(visibility: SpaceFilter, *, linked: bool, since: bool = False) -> str:
    if linked:
        match = "UNWIND $ids AS id MATCH (o:Observation {conversationId:id}) WHERE "
    else:
        match = "MATCH (o:Observation) WHERE o.conversationId IS NULL AND "
        if since:
            match += "datetime({datetime:o.createdAt, timezone:'UTC'}) >= datetime({datetime:$since, timezone:'UTC'}) AND "
    query = (
        match + visibility.visible("o", "Observation") +
        " AND ($agentId IS NULL OR o.agentId = $agentId) AND o.supersededById IS NULL "
        "RETURN o.id AS id, o.conversationId AS run, o.content AS content, o.createdAt AS at"
    )
    return visibility.seek_spaces(query, "o", "Observation")


def stage_space(cypher: str, *, statements: bool = False) -> str:
    """Bind a write-stage partition to one exact key instead of a user id.

    The original parameter slot carries the full space key, including its prefix.
    A statement stage may follow ABOUT to entities, never to another agent's
    statements. The GDS projection uses the same directed boundary.
    """
    labels = dict(_TYPED.findall(cypher))

    def owner(var: str) -> str:
        if statements and labels.get(var) == "Entity":
            return f"{var}.space = 'org:'"
        return f"{var}.space = $userId"

    text = str(cypher)
    if USER_FRAGMENT.search(text):
        text = _rewrite(text, USER_FRAGMENT, lambda m: owner(m[_VARIABLE]), at_least=1)
    _rewrite(text, _USER_TAIL, "", count=0)
    if CONVERSATION_FRAGMENT.search(text):
        text = _rewrite(text, CONVERSATION_FRAGMENT, _CONVERSATION_FORMS[ConversationHalf.ANY], at_least=1)
    # Only PATHS_WRITE and COMMUNITIES_WRITE create these partitions.
    for v, label in (("p", "EntityPath"), ("c", "Community")):
        assignment = f"{v}.userId = $userId, {v}.space = coalesce('user:' + $userId, 'org:')"
        if f"MERGE ({v}:{label} " in text or assignment in text:
            text = _rewrite(text, assignment, f"{v}.space = $userId")
    projection = "gds.graph.project" in text and "Statement|Entity|Message" in text
    if projection and statements:
        # PROJECT_USER_ANALYSIS and PROJECT_USER_ANALYSIS_FEATURES both bind t as an Entity
        # in the alias arm. Preserve their org target explicitly before dropping that arm.
        text = _rewrite(text, "s:Statement|Entity|Message", "s:Statement")
        text = _rewrite(text, "t:Statement|Entity|Message AND t.userId = $userId",
                        "t:Statement|Entity|Message AND t.space = 'org:'")
        text = _rewrite(text, re.compile(r"UNION ALL .*?(?=RETURN gds\.graph\.project)"), "} ")
    elif projection:
        text = _rewrite(text, "Statement|Entity|Message", "Entity", count=2)
    if ".userId = $userId" in text:
        text = _rewrite(text, re.compile(r"(\w+)\.userId = \$userId"), lambda m: owner(m[1]), at_least=1)
    if "{userId: $userId}" in text:
        text = _rewrite(text, "{userId: $userId}", "{space: $userId}", at_least=1)
    _rewrite(text, USER_FRAGMENT, "", count=0)
    _rewrite(text, _USER_EQUALITY, "", count=0)
    return _rewrite(text, _USER_MAP, "", count=0)
