"""Read the Markdown frontmatter used by the ADR vault and its guide queries."""

import re
from pathlib import Path

import yaml


def parse_note(path: Path, text: str) -> tuple[dict, str]:
    assert text.startswith("---\n"), f"{path}: missing frontmatter"
    header, end, body = text[4:].partition("\n---\n")
    assert end, f"{path}: unclosed frontmatter"
    try:
        fields = yaml.safe_load(header)
    except yaml.YAMLError as error:
        raise AssertionError(f"{path}: invalid YAML in frontmatter") from error
    assert isinstance(fields, dict), f"{path}: frontmatter must be a mapping"
    return fields, body


def reason_text(body: str) -> str | None:
    """Distinguish absent legacy sections from empty ones."""
    reason = re.search(r"^## Reason[ \t]*\n(.*?)(?=^#|\Z)", body, re.M | re.S)
    if not reason:
        return None
    text = re.sub(r"<!--.*?-->", "", reason[1], flags=re.S)
    return text if re.search(r"\w", text) else ""
