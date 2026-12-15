"""Release drafting preserves inline Python syntax and reports actionable positions."""

import pytest

from scripts.python_release import editorial

SOURCE = "https://github.com/neo4j-labs/agent-memory/pull/123"


def example(text):
    draft = {name: [] for name in editorial.FIELDS}
    draft["changelog"] = [
        {"section": "Added", "text": "Add an API.", "evidence": [SOURCE]},
        {"section": "Added", "text": text, "evidence": [SOURCE]},
    ]
    draft["highlights"] = [{"text": "New API.", "evidence": [SOURCE]}]
    return draft


@pytest.mark.parametrize(
    "text",
    [
        "The optional `TypeSafeJudge` requires the `[typesafe]` extra.",
        "Install `neo4j-agent-memory[typesafe]` and inspect `items[0]`.",
        "Use ``mapping[`key`]`` with `list[dict[str, int]]`.",
        r"Two slashes \\`[extra]`.",
    ],
)
def test_inline_code_survives_rendering(text):
    draft = example(text)
    editorial.validate(draft, {SOURCE})
    changelog, _ = editorial.render("", draft)
    assert text in changelog


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Plain [typesafe]", "square brackets"),
        ("See [guide](README.md).", "square brackets"),
        ("See [`guide`](README.md).", "square brackets"),
        ("Use `data[0]`, then [guide][ref].", "square brackets"),
        ("Unclosed `data[0]", "square brackets"),
        ("Mismatched ``data[0]`", "square brackets"),
        (r"Escaped \`[guide](README.md)`", "square brackets"),
        ("See `[docs](https://example.org)`.", "URL"),
        ("See `issue[#123]`.", "issue number"),
        ("Commit `refs[abcdef0]`.", "commit ID"),
        ("Use `values[<tag>]`.", "angle bracket"),
        ("Use `a[0]\nnext`.", "one line"),
        (" ", "nonempty"),
    ],
)
def test_unsupported_text_reports_entry_without_echoing_it(text, reason):
    with pytest.raises(editorial.DraftError) as error:
        editorial.validate(example(text), {SOURCE})
    assert "changelog entry 2" in str(error.value)
    assert reason in str(error.value)


def test_unknown_reference_reports_both_positions():
    draft = example("Good text.")
    draft["highlights"][0]["evidence"].append("untrusted")
    with pytest.raises(editorial.DraftError, match="highlights entry 1.*evidence item 2") as error:
        editorial.validate(draft, {SOURCE})
    assert "untrusted" not in str(error.value)
