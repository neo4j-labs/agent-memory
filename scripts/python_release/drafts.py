"""Load generated JSON drafts that can safely be rendered as UTF-8."""

from __future__ import annotations

import json
from pathlib import Path


def load(path: Path):
    """Return a JSON value, or None when the draft is absent or unusable."""
    try:
        source = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return None
    except UnicodeError:
        return None
    try:
        value = json.loads(source)
        json.dumps(value, ensure_ascii=False).encode("utf-8")
        return value
    except (json.JSONDecodeError, UnicodeError, ValueError, RecursionError):
        return None
