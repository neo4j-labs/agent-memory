"""The random fields the library adds to W0 calls and graph dumps."""

import json
from typing import Any

MINTED_KEYS = ("identifier", "rev", "parentRevs", "tombstoneId")


def normalise_minted(value: Any) -> Any:
    """Keep property presence, parents' cardinality and all non-random results."""
    if isinstance(value, list):
        return [normalise_minted(item) for item in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if key not in MINTED_KEYS:
            out[key] = normalise_minted(item)
        elif key == "parentRevs":
            out[key] = ["<rev>" for _ in item]
        else:
            out[key] = f"<{key}>"
    if out.get("labels") == ["Tombstone"]:
        out["props"]["id"] = "<tombstoneId>"
    if set(out) == {"nodes", "relationships"}:
        for rows in out.values():
            rows.sort(key=lambda row: json.dumps(row, sort_keys=True))
    return out
