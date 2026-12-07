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
