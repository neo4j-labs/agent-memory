"""Assign whole test files to library jobs and check their downloaded reports.

The initial weights in library_timings.json average the elapsed progress-line
times for each file in the listed Actions jobs. Later updates can sum testcase
times by file from the retained JUnit reports.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from check_junit import outcomes


def assign(file_counts: Counter[str], timings: dict[str, float], count: int) -> dict[str, int]:
    """Place the longest files first, breaking ties by path and shard index."""
    measured = {path: timings[path] for path in file_counts if path in timings}
    seconds_per_case = (
        sum(measured.values()) / sum(file_counts[path] for path in measured) if measured else 1.0
    )
    weights = {path: measured.get(path, cases * seconds_per_case) for path, cases in file_counts.items()}
    loads = [0.0] * count
    assignment = {}
    for path in sorted(weights, key=lambda file: (-weights[file], file)):
        slot = min(range(count), key=loads.__getitem__)
        assignment[path] = slot + 1
        loads[slot] += weights[path]
    return assignment


def compare_ids(actual: Counter[str], expected: Counter[str], label: str) -> None:
    missing = sorted((expected - actual).elements())
    extra = sorted((actual - expected).elements())
    if missing or extra:
        raise ValueError(f"{label}: {len(missing)} missing {missing[:3]}, {len(extra)} duplicate or unexpected {extra[:3]}")


def read_ids(manifest: dict, key: str, path: Path) -> Counter[str]:
    ids = manifest[key]
    if not isinstance(ids, list) or not ids or any(not isinstance(test, str) or not test for test in ids):
        raise ValueError(f"{path}: {key} must be a nonempty list of test IDs")
    counts = Counter(ids)
    if len(ids) != len(counts):
        raise ValueError(f"{path}: {key} contains duplicate test IDs")
    return counts


def check(mode: str, count: int, directory: Path) -> int:
    """Require the same full collection and one reported result per selected test."""
    manifest_name = f"library-{mode}-shard.json"
    report_name = f"junit-library-{mode}.xml"
    manifests = sorted(directory.rglob(manifest_name))
    reports = set(directory.rglob(report_name))
    if reports != {path.with_name(report_name) for path in manifests}:
        raise ValueError("every shard manifest must have one JUnit report beside it")

    if len(manifests) != count:
        raise ValueError(f"expected {count} shard manifests, found {len(manifests)}")

    indices = set()
    collection: Counter[str] = Counter()
    selected = Counter()
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        index = manifest["index"]
        if (
            manifest["mode"] != mode
            or manifest["count"] != count
            or type(index) is not int
            or not 1 <= index <= count
            or index in indices
        ):
            raise ValueError(f"{path}: invalid or duplicate shard {index}")
        indices.add(index)
        full = read_ids(manifest, "collected", path)
        if not collection:
            collection = full
        else:
            compare_ids(full, collection, f"shard {index} full collection")
        shard = read_ids(manifest, "selected", path)
        reported = Counter(test_id for test_id, _, _ in outcomes(path.with_name(report_name)))
        compare_ids(reported, shard, f"shard {index} JUnit report")
        selected.update(shard)

    compare_ids(selected, collection, "combined shard assignments")
    return sum(selected.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("relate", "neo4j"))
    parser.add_argument("count", type=int)
    parser.add_argument("directory", type=Path, help="download directory containing the shard artifact folders")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("count must be positive")
    try:
        tests = check(args.mode, args.count, args.directory)
    except (KeyError, OSError, TypeError, ValueError, ET.ParseError) as error:
        print(f"Library shard coverage failed: {error}", file=sys.stderr)
        return 1
    print(f"{tests} {args.mode} library tests reported exactly once across {args.count} shards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
