"""Read the Markdown frontmatter used by the ADR vault and its guide queries."""

from pathlib import Path

import yaml


def read_note(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path}: missing frontmatter"
    header, end, body = text[4:].partition("\n---\n")
    assert end, f"{path}: unclosed frontmatter"
    try:
        fields = yaml.safe_load(header)
    except yaml.YAMLError as error:
        raise AssertionError(f"{path}: invalid YAML in frontmatter") from error
    assert isinstance(fields, dict), f"{path}: frontmatter must be a mapping"
    return fields, body
