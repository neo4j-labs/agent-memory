"""Parse documentation listings and resolve Antora example includes."""

from __future__ import annotations

import ast
import json
import re
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

CODE_BLOCK_PATTERN = re.compile(
    r"""
    (?:\.(?P<title>[^\n]+)\n)?            # Optional title (e.g., .Example title)
    \[source,[ \t]*(?P<language>\w+)(?:,[^\n]*)?\]  # [source,language]
    \n                                    # Newline
    (?P<fence>-{4,})(?!-)\n              # Opening delimiter
    (?P<code>.*?)                         # Code content (non-greedy)
    \n(?P=fence)-*[ \t]*(?=\n|$)          # Matching or longer closing delimiter
    """,
    re.DOTALL | re.VERBOSE,
)


MARKDOWN_BLOCK_PATTERN = re.compile(
    r"^[ \t]*(?P<fence>(?P<char>[`~])(?P=char){2,})(?!(?P=char))[ \t]*"
    r"(?P<language>[^ \t\n]*)[^\n]*\n(?P<code>.*?)^[ \t]*(?P=fence)(?P=char)*[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def code_blocks(content: str, file_path: Path):
    """Yield raw listings before any Antora expansion, including non-Python listings."""
    if file_path.suffix == ".md":
        blocks = (
            (m, None, textwrap.dedent(m["code"].removesuffix("\n")))
            for m in MARKDOWN_BLOCK_PATTERN.finditer(content)
        )
    else:
        blocks = ((m, m["title"], m["code"]) for m in CODE_BLOCK_PATTERN.finditer(content))
    for match, title, code in blocks:
        yield content.count("\n", 0, match.start()) + 1, title, match["language"].lower(), code


def check_python_syntax(code: str, filename: str) -> None:
    """Compile the displayed listing as written, allowing notebook-style top-level await."""
    compile(code, filename, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


@dataclass(frozen=True)
class ExampleRegion:
    """One resolved directive. A whole-file include has no line selection."""

    source: Path
    directive: str
    lines: frozenset[int] | None


@dataclass
class ExampleIncludes:
    """Track source dependencies even if reading or selecting a region fails."""

    sources: set[Path] = field(default_factory=set)
    regions: list[ExampleRegion] = field(default_factory=list)
    authored: bool = False


def expand_example_includes(
    code: str,
    file_path: Path,
    *,
    includes: ExampleIncludes | None = None,
    read_source: Callable[[Path], str] | None = None,
) -> str:
    """Resolve the full Antora example resources used by maintained programs.

    Callers comparing snapshots can supply a reader and collect the resolved
    directives and presence of authored lines. Only validated paths reach the reader.
    Missing files and unsupported include options fail visibly instead of
    silently certifying a block that contains only an include directive.
    """
    if includes is None:
        includes = ExampleIncludes()
    if read_source is None:
        read_source = partial(Path.read_text, encoding="utf-8")

    module = next((parent for parent in file_path.parents if parent.name == "pages"), None)
    if module is None or "include::example$" not in code:
        includes.authored = bool(code.strip())
        return code
    examples = (module.parent / "examples").resolve()
    docs_root = module.parents[2]
    manifest = docs_root / "extensions/example-files.json"
    external_examples = (
        json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    )
    repository = docs_root.parent.resolve()

    def expand_line(line: str) -> str:
        match = re.fullmatch(r"include::example\$([^\[]+)\[([^\]]*)\]", line)
        if not match:
            if line.strip():
                includes.authored = True
            return line
        target, options = match.groups()
        tags = None
        if options:
            option = re.fullmatch(r"tags?=([\w;-]+)", options)
            if not option:
                raise ValueError(f"Unsupported example include options in {file_path}: {options}")
            tags = set(option[1].split(";"))
        source = (examples / target).resolve()
        if not source.is_relative_to(examples):
            raise ValueError(f"Example include escapes module examples: {target}")
        if target in external_examples:
            source = (repository / external_examples[target]).resolve()
            if not source.is_relative_to(repository):
                raise ValueError(f"Registered example escapes repository: {target}")
        includes.sources.add(source)
        text = read_source(source)
        if tags is None:
            includes.regions.append(ExampleRegion(source, match[0], None))
            return text.rstrip()
        active: set[str] = set()
        found: set[str] = set()
        selected = {}
        for number, line in enumerate(text.splitlines(), 1):
            marker = re.search(r"(?:#|//)\s*(tag|end)::([\w-]+)\[\]", line)
            if marker:
                if marker[1] == "tag":
                    active.add(marker[2])
                    found.add(marker[2])
                else:
                    active.discard(marker[2])
                continue
            if active & tags:
                selected[number] = line
        if tags - found:
            raise ValueError(f"Missing example tags in {source}: {sorted(tags - found)}")
        if tags & active:
            raise ValueError(f"Unclosed example tags in {source}: {sorted(tags & active)}")
        includes.regions.append(ExampleRegion(source, match[0], frozenset(selected)))
        return "\n".join(selected.values()).rstrip()

    return "\n".join(expand_line(line) for line in code.split("\n"))
