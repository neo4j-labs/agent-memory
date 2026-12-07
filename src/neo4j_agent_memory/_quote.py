"""How stored text is put into text a model reads: the context, recall's lines and every
write-stage prompt.

Stored text comes from callers and tools the application may not control. Each renderer
gives its own lines a fixed shape (`[2026-04-02] user: ...`, `[3] TARGET ...`, `Entry A`)
that starts at the left margin, so stored text must never start a line there: a stored
line that did would read as one of the renderer's own. Two functions decide how a stored
value is rendered, and every renderer of stored text uses one of them:

- `quote_block` for text that may span lines (a message, a statement, a description, a
  summary): every line after the first is indented by `INDENT`, so the value's own lines
  keep their structure but none can pass for a line of its own;
- `quote_line` for a field that is one line by its nature (a name, a type, an alias, a
  category, a role, a tool name, a status): each line boundary becomes one space.

A line boundary is every character or pair `str.splitlines()` splits on: `\\n`, `\\r`,
`\\r\\n`, vertical tab, form feed, the separators `\\x1c` to `\\x1e`, `\\x85`, U+2028 and
U+2029. A model's tokenizer may treat any of them as the end of a line. Text with no
line boundary is returned unchanged, so a renderer's output for one-line text is the
same as without quoting.

Where a renderer already collapses white space (`collapse`), every boundary is removed
with it: `str.split()` splits on every character `str.isspace()` accepts, which includes
each boundary above.

Quoting keeps a stored line from passing for a line of the context or of a prompt. It
does not make stored text trustworthy: a single stored line can still address the model.
"""

from __future__ import annotations

import re
from typing import Any

INDENT = "    "  # before every line of a stored value after its first

# Every line boundary `str.splitlines()` knows; "\r\n" is one boundary.
_BOUNDARY = re.compile("\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def quote_block(text: str) -> str:
    """`text` with every line after its first indented by `INDENT`. A boundary at the end
    leaves an indented empty line, as a line break inside the text does, so a value's
    continuation lines never touch the margin whatever follows it."""
    return ("\n" + INDENT).join(_BOUNDARY.split(text))


def indent_block(text: str) -> str:
    """Every line of `text` indented by `INDENT`: a stored value shown below a header of the
    prompt's own (the summarize and outcome inputs)."""
    return INDENT + quote_block(text)


def quote_line(text: str) -> str:
    """`text` with each line boundary replaced by one space."""
    return _BOUNDARY.sub(" ", text)


def collapse(text: Any) -> str:
    """White space, every line boundary included, collapsed to single spaces; '' for None."""
    return " ".join(str(text).split()) if text is not None else ""


CUT_MARK = " […]"  # what ends a stored value cut short in a write stage's prompt


def cut(text: str, limit: int, mark: str = CUT_MARK, *, within: bool = False, strip: bool = True) -> str:
    """`text`, or when it is longer than `limit` characters, its head followed by `mark`. The head
    is the first `limit` characters, or with `within` the first `limit` less the mark's length so
    that the result fits in `limit` (every limit given with `within` is at least the mark's length:
    the configuration refuses a smaller one). Its trailing white space is removed, except with `strip` False (the write
    windows, which keep it), and it never ends in the first half of a surrogate pair: a lone high
    surrogate at the cut is dropped (text holding one cannot be stored, so stored text never does).
    Applied before quoting, so a cut never lands in an indent."""
    if len(text) <= limit:
        return text
    kept = text[:max(0, limit - len(mark)) if within else limit]
    if kept and "\ud800" <= kept[-1] <= "\udbff":
        kept = kept[:-1]
    return (kept.rstrip() if strip else kept) + mark


def cut_at_sentence(text: str, limit: int, mark: str = CUT_MARK) -> tuple[str, bool]:
    """`text` when it fits in `limit` characters; otherwise its head up to the last ".", "!" or "?"
    within `limit` (after the first character), or with none `cut` with `mark`; and whether it was
    cut. White space is the caller's to normalise first."""
    if len(text) <= limit:
        return text, False
    head = text[:limit]
    end = max(head.rfind("."), head.rfind("!"), head.rfind("?"))
    return (head[:end + 1] if end > 0 else cut(text, limit, mark)), True
