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

This module imports nothing of the package: the query module and the stores both depend on it.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Mapping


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
            if user is not UserHalf.UNSENT:
                text = USER_FRAGMENT.sub(_USER_FORMS[user], text)
            if conversation is not ConversationHalf.UNSENT:
                text = CONVERSATION_FRAGMENT.sub(_CONVERSATION_FORMS[conversation], text)
            self._variants[key] = text
        return self._variants[key]


def scoped(text: str) -> ScopedStatement:
    """Declares a statement that holds a scope fragment, so the shipped stores bind it."""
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
_TYPED = re.compile(r"\((\w+):(\w+)")


def vector_label(cypher: str) -> str | None:
    """The vector index's label. Don't accidentally accept a new, unfiltered SEARCH shape."""
    vector = _VECTOR.match(cypher)
    if not vector and " IN (VECTOR INDEX " in cypher:
        raise ValueError("unrecognised vector read")
    return vector[2] if vector else None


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
            text = text[vector.end():]
            prefix = self._vector(vector, vector_keys)
        text = USER_FRAGMENT.sub(lambda m: self.visible(m[_VARIABLE], labels[m[_VARIABLE]]), text)
        text = _DIRECT.sub(lambda m: self.visible(m[1], labels[m[1]]), text)
        if self.conversation is not None:
            text = CONVERSATION_FRAGMENT.sub(_CONVERSATION_FORMS[ConversationHalf.ONE], text)
        else:
            text = CONVERSATION_FRAGMENT.sub(_CONVERSATION_FORMS[ConversationHalf.ANY], text)
        if "SEARCH rt IN (FULLTEXT INDEX" in cypher and self.conversation is not None:
            text = text.replace("hit.score AS score WHERE ", "hit.score AS score WHERE rt.conversationId = $conversationId AND ")
        if "SEARCH " in cypher:
            for var in ("s", "e"):
                if labels.get(var) in ("Statement", "Entity"):
                    text = text.replace(f"RETURN {var}.id AS id,", f"RETURN {var}.conflictId AS conflictId, {var}.id AS id,")
                    text = text.replace(f"collect({{id: {var}.id,", f"collect({{conflictId: {var}.conflictId, id: {var}.id,")
        return prefix + text

    def seek_spaces(self, text: str, var: str, label: str) -> str:
        """Seek each exact key, preserving the bound-user guard and one global order and limit."""
        spaces = self.keys[label]
        start = f"MATCH ({var}:{label}) WHERE "
        if not text.startswith(start) or not spaces or any(key.endswith(":*") for key in spaces):
            return text
        keys = ", ".join(self._parameter(key) for key in spaces)
        return (f"UNWIND [{keys}] AS candidateSpace MATCH ({var}:{label} {{space: candidateSpace}}) "
                f"WITH {var} WHERE " + text[len(start):])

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


def run_query(*, mode: str, exact: bool, wildcard: bool, agent: bool, after: bool) -> str:
    """Select a run or one keyset page. Only pre-validated query shapes are interpolated."""
    pattern = "(c:Conversation {id: $conversationId})" if mode == "get" else "(c:Conversation)"
    instant = "datetime({datetime:coalesce(c.startedAt,c.createdAt), timezone:'UTC'})"
    predicates = ["c.userId IS NOT NULL", RUN_SPACE, "NOT c.userId IN $excluded"]
    if not wildcard:
        predicates.append("c.userId = $userId" if exact else "c.userId IN $users")
    if agent:
        predicates.append("(coalesce(c.agentId, '') = $agentId OR c.userId IN $exactUsers)")
    if after:
        boundary = "datetime({datetime:$afterTime, timezone:'UTC'})"
        predicates.append(f"({instant} < {boundary} OR ({instant} = {boundary} AND c.id > $afterId))")
    suffix = " ORDER BY started DESC, id LIMIT $limit" if mode == "list" else ""
    return (f"MATCH {pattern} WHERE " + " AND ".join(predicates)
            + f" RETURN c.id AS id, {instant} AS started, properties(c) AS run" + suffix)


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

    text = USER_FRAGMENT.sub(lambda m: owner(m[_VARIABLE]), str(cypher))
    text = CONVERSATION_FRAGMENT.sub(_CONVERSATION_FORMS[ConversationHalf.ANY], text)
    # Creation of a partition or an embedded path assigns its space once.
    for v in ("p", "c"):
        text = text.replace(f"{v}.userId = $userId, {v}.space = coalesce('user:' + $userId, 'org:')",
                            f"{v}.space = $userId")
    text = re.sub(r"(\w+)\.userId = \$userId", lambda m: owner(m[1]), text)
    text = text.replace("{userId: $userId}", "{space: $userId}")
    if "gds.graph.project" in text and "s:Statement|Entity|Message" in text:
        if statements:
            # Only an agent statement can introduce a workspace entity here.
            text = text.replace("s:Statement|Entity|Message", "s:Statement")
            text = text.replace("t:Statement|Entity|Message AND t.space = $userId",
                                "((t:Statement AND t.space = $userId) OR "
                                "(t:Entity AND t.space = 'org:' AND type(r) = 'ABOUT'))")
            text = text[:text.index("UNION ALL")] + "} " + text[text.index("RETURN gds.graph.project"):]
        else:
            text = text.replace("Statement|Entity|Message", "Entity")
    return text
