"""Plumbing only `03-organisational-memory.ipynb` uses: searching stored text and reading
slice files. None of it makes the calls the notebook teaches; the notebook makes those in its
own cells. It re-exports the shared `LoopbackServer`, `find_text` and `refused` that the
notebook imports from here."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from support.plumbing import LoopbackServer, find_text, refused

__all__ = ["LoopbackServer", "find_text", "hit_text", "labels_naming", "refused", "slice_records"]


def labels_naming(rows: Sequence[Mapping[str, Any]], needle: str) -> dict[str, int]:
    """For the same rows: the number of nodes naming `needle` anywhere in their text, by label."""
    counts: Counter = Counter()
    for row in rows:
        if find_text([row], [needle])[needle]:
            counts[":".join(sorted(row["labels"]))] += 1
    return dict(sorted(counts.items()))


def hit_text(hit: Any) -> str:
    """The readable text of a search hit: a fact's or message's text, a preference, a name."""
    item = hit.item
    for field in ("text", "content", "preference", "name"):
        value = getattr(item, field, None)
        if isinstance(value, str) and value:
            return value
    return hit.kind


def slice_records(path: str | Path) -> tuple[dict, Counter]:
    """Read a slice file: its header (the first line) and a count of its records, nodes by
    (space, label) and every other record by its type."""
    lines = Path(path).read_text().splitlines()
    header = json.loads(lines[0])
    counts: Counter = Counter()
    for line in lines[1:]:
        record = json.loads(line)
        kind = record.get("t", "record")
        if kind == "checksum":
            break
        if kind == "node":
            labels = record.get("labels") or [record.get("label", "?")]
            counts[(record.get("props", {}).get("space") or "-", labels[0])] += 1
        else:
            counts[("", kind)] += 1
    return header, counts
