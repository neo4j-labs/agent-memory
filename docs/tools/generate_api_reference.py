"""Generate the API reference from the code.

    uv run python docs/tools/generate_api_reference.py          # writes the partials
    uv run python docs/tools/generate_api_reference.py --check  # exits 1 if one is stale
    uv run python docs/tools/generate_api_reference.py --audit  # counts the public objects and their docstrings

`api_inventory.py` finds the public objects (its docstring draws the line), `api_exceptions.py`
follows the source for what they raise, and `api_render.py` writes the pages.

From the code it takes every name, signature, parameter, default, type and return type, whether
a callable is a coroutine, each result's fields, the error hierarchy, each tool's schema, the
exceptions a callable raises and the scope fields it requires. The exceptions come from the
source: the `raise` statements of the callable and of every function of the package it calls,
followed through the call graph (`Raises`). The descriptions are hand-written in
`api_reference_notes.toml`, keyed by each object's qualified name, because many docstrings in
the code are written for the project's own maintainers. The notes must describe every public
object, every parameter and field, and every exception the source raises (or say, in `ignore`,
why it cannot reach a caller); a note for an object or exception that is not there is an error.

The output is one AsciiDoc partial per reference page, `partials/generated/api-<page>.adoc`,
with a tag around each object so that a page can place prose and examples between them.
`tests/test_docs_api_reference.py` fails when a committed partial differs from what this script
writes.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The sibling modules are imported by name, also when a test loads this script by its path.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import neo4j_agent_memory as nam

# The tests also read `_namespaces`, `all_entries`, `anchor` and `inventory` through this script.
from api_exceptions import Raises
from api_inventory import PAGES, _namespaces, all_entries, anchor, audit, inventory
from api_render import Renderer, _walk_strings, check_note_text

NOTES = HERE / "api_reference_notes.toml"
OUT_DIR = HERE.parent / "modules" / "ROOT" / "partials" / "generated"
SRC = Path(nam.__file__).resolve().parent


# --- Entry points ----------------------------------------------------------------------------


def render() -> dict[str, str]:
    """Every partial's path name and text. Raises SystemExit listing every problem."""
    notes = tomllib.loads(NOTES.read_text(encoding="utf-8"))
    pages = inventory()
    renderer = Renderer(notes, Raises(SRC, namespaces=_namespaces()))
    # The errors page last: each error lists the calls that raise it, found while rendering the others.
    order = [page for page in pages if page != "errors"] + ["errors"]
    out = {f"api-{page}.adoc": renderer.page(page, pages[page]) for page in order}
    problems = renderer.problems
    for page, entries in pages.items():
        anchors = [entry.anchor for entry in all_entries({page: entries})]
        for twice in sorted({a for a in anchors if anchors.count(a) > 1}):
            problems.append(f"page {page}: two objects have the anchor {twice}")
    keys = {entry.key for entry in all_entries(pages) if entry.kind not in ("field", "attribute")}
    for extra in sorted(set(notes) - keys):
        problems.append(f"[\"{extra}\"]: a note for an object that is not in the public API")
    for key, note in notes.items():
        for text in _walk_strings(note):
            check_note_text(key, text, problems)
    if problems:
        raise SystemExit("API reference:\n  " + "\n  ".join(dict.fromkeys(problems)))
    return out


def main(argv: list[str]) -> int:
    if argv[1:] == ["--audit"]:
        print(audit(), end="")
        return 0
    texts = render()
    if argv[1:] == ["--check"]:
        stale = [name for name, text in texts.items()
                 if not (OUT_DIR / name).exists() or (OUT_DIR / name).read_text(encoding="utf-8") != text]
        if stale:
            print(f"stale: {', '.join(stale)}: run `uv run python docs/tools/generate_api_reference.py`", file=sys.stderr)
            return 1
        return 0
    if argv[1:]:
        print("usage: generate_api_reference.py [--check | --audit]", file=sys.stderr)
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (OUT_DIR / name).write_text(text, encoding="utf-8")
        print(f"wrote {OUT_DIR / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
