"""The README's runnable samples: each ```python block that follows a line holding only
`<!-- readme-test -->` is run as a script, on embedded Relate, in its own temporary
directory. Those blocks need no model and no server; the others are not run here. A sample
that stops working fails the suite."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
MARK = "<!-- readme-test -->"
BLOCK = re.compile(r"^" + re.escape(MARK) + r"\n```python\n(.*?)\n```$", re.S | re.M)


def blocks() -> list[tuple[int, str]]:
    """(line number, code) of every marked block."""
    text = README.read_text(encoding="utf-8")
    return [(text.count("\n", 0, m.start()) + 2, m.group(1)) for m in BLOCK.finditer(text)]


def test_every_mark_is_followed_by_a_python_block():
    """A mark line with stray white space, or one not followed by a ```python block, would
    otherwise be skipped silently: every line that reads as the mark must start a block."""
    marks = [line for line in README.read_text(encoding="utf-8").splitlines() if line.strip() == MARK]
    assert len(marks) == len(blocks()) >= 1


@pytest.mark.parametrize(("line", "code"), [pytest.param(line, code, id=f"line-{line}") for line, code in blocks()])
def test_readme_block_runs(line, code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the samples open ./memory.rl
    exec(compile(code, f"README.md, block at line {line}", "exec"), {"__name__": "__main__"})


def test_readme_covers_workbench_methods():
    """The workbench overview lists each namespace and every method available on a session."""
    from neo4j_agent_memory.session import _WORKBENCH

    documented = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        row = re.match(r"^\| `memory\.(\w+)` \| ([^|]+)\|", line)
        if row:
            documented.setdefault(row[1], set()).update(re.findall(r"`(\w+)`", row[2]))
    for namespace, methods in _WORKBENCH.items():
        assert documented.get(namespace, set()) == set(methods), namespace
