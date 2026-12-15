"""Project resolved documentation replacements for attribution and draft refresh."""

import os
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from itertools import accumulate

from .docs_plan import Replacement


def _affected(span):
    """Exclude unchanged context used only to locate a replacement."""
    start = span.start
    # A line appended before an existing terminator owns its own newline.
    tail = ""
    if (
        span.after.startswith(span.before + "\n") or span.before.startswith(span.after + "\n")
    ) and span.content.startswith("\n", start + len(span.after)):
        tail = "\n"
    before = deque((span.before + tail).splitlines(keepends=True))
    after = deque((span.after + tail).splitlines(keepends=True))
    while before and after and before[0] == after[0]:
        start += len(before.popleft())
        after.popleft()
    while before and after and before[-1] == after[-1]:
        before.pop()
        after.pop()
    left, right = "".join(before), "".join(after)
    end = start + len(left)
    # Inserting or deleting text at one edge also preserves a partial line.
    if left.startswith(right) or right.startswith(left):
        start += min(len(left), len(right))
    elif left.endswith(right) or right.endswith(left):
        end -= min(len(left), len(right))
    return start, end


@dataclass(frozen=True)
class _Interval:
    """A half-open source interval and its destination in the new file."""

    start: int
    end: int
    destination: int
    stop: int


@dataclass(frozen=True)
class Projection:
    """Retained lines in source order, alternating with stretches to replace."""

    span: Replacement
    retained: list[_Interval]
    consumed: list[_Interval]
    uncertain: list[tuple[int, int]]
    added_lines: set[str]


def project(span: Replacement) -> Projection:
    """Resolve line identity and order once, including partial-line context."""
    start, end = _affected(span)
    stop = end + len(span.after) - len(span.before)
    base = span.start - len(span.prefix)
    source = span.prefix + span.before + span.suffix
    replacement = span.prefix + span.after + span.suffix
    before = Counter(source.splitlines())
    after = Counter(replacement.splitlines())
    matches = {
        line[0]: line
        for line in re.finditer(r"[^\r\n]+", replacement)
        if before[line[0]] == after[line[0]] == 1
    }
    retained = []
    uncertain = []
    for line in re.finditer(r"[^\r\n]+", source):
        left, right = base + line.start(), base + line.end()
        match = matches.get(line[0])
        if match is not None:
            destination = base + match.start()
            finish = base + match.end()
            if start <= left and right <= end and start <= destination and finish <= stop:
                retained.append(_Interval(left, right, destination, finish))
                continue
            if right <= start or left >= end:
                continue
        # Ambiguous locator text and partial copies cannot prove retention.
        # Outside the excerpt the occurrence is known even on a changed line.
        a, b = max(left, span.start), min(right, span.start + len(span.before))
        if a < b and line[0].strip():
            uncertain.append((a, b))

    # A move permutes the retained lines. Match the stretches between
    # them by position, including empty stretches for gaps and insertions.
    consumed = []
    old = new = start
    for src, dst in zip(retained, sorted(retained, key=lambda r: r.destination), strict=True):
        consumed.append(_Interval(old, src.start, new, dst.destination))
        old, new = src.end, dst.stop
    consumed.append(_Interval(old, end, new, stop))
    return Projection(span, retained, consumed, uncertain, set(after - before))


@dataclass(frozen=True)
class _Segment:
    """One piece of the parent or an insertion. Gaps occupy no visible space."""

    text: str
    origin: int | None
    key: str | None = None
    gap: bool = False
    move: str | None = None
    order: tuple[int, int] | None = None


def _split(parts, at, *, include_gaps=False):
    """Partition at a visible offset, assigning boundary gaps to the edited side."""
    for i, piece in enumerate(parts):
        if at == 0 and not (include_gaps and piece.gap):
            return parts[:i], parts[i:]
        if piece.gap:
            continue
        if at < len(piece.text):
            origin = None if piece.origin is None else piece.origin + at
            left = replace(piece, text=piece.text[:at])
            right = replace(piece, text=piece.text[at:], origin=origin)
            return parts[:i] + [left], [right] + parts[i + 1 :]
        at -= len(piece.text)
    return parts, []


def _replace(parts, text, key):
    """Replace an unmatched stretch, restoring parent text only in its own gap."""
    if text == "".join(p.text for p in parts if not p.gap):
        return parts

    # Discard overwritten insertions. Temporarily count the original lengths
    # of the gaps so a partial restoration can split them at either boundary.
    original = [replace(p, gap=False) for p in parts if p.origin is not None]
    parent = "".join(p.text for p in original)
    start = parent.find(text)
    if start >= 0:
        left, rest = _split(original, start)
        restored, right = _split(rest, len(text))
        deletion = key if any(not p.gap for p in parts) else None
        return (
            [replace(p, gap=True, key=p.key or deletion) for p in left]
            + [replace(p, key=None) for p in restored]
            + [replace(p, gap=True, key=p.key or deletion) for p in right]
        )

    # Unchanged ends of a partial line remain editable even when included
    # in a larger locator. They may also restore an earlier deletion.
    prefix = len(os.path.commonprefix([parent, text]))
    suffix = len(os.path.commonprefix([parent[prefix:][::-1], text[prefix:][::-1]]))
    left, rest = _split(original, prefix)
    removed, right = _split(rest, len(parent) - prefix - suffix)
    inserted = text[prefix : len(text) - suffix]
    deletion = None if inserted else key
    return (
        [replace(p, key=None) for p in left]
        + [replace(p, gap=True, key=p.key or deletion) for p in removed]
        + ([_Segment(inserted, None, key)] if inserted else [])
        + [replace(p, key=None) for p in right]
    )


def _crossed(positions):
    """Identify both sides of order inversions using known occurrence positions."""
    high = accumulate(positions, max)
    low = reversed(list(accumulate(reversed(positions), min)))
    return {p for p, a, b in zip(positions, high, low, strict=True) if p < a or p > b}


def _apply(parts, projection):
    """Carry segment identities through the projection, restoring gaps in place."""
    span = projection.span
    start, end = projection.consumed[0].start, projection.consumed[-1].end
    left, rest = _split(parts, start)
    block, right = _split(rest, end - start, include_gaps=start == end)
    kept = {}
    chunks = []
    anchor = next((p.origin for p in reversed(left) if p.origin is not None), -1)
    for gap, line in zip(projection.consumed[:-1], projection.retained, strict=True):
        chunk, block = _split(block, gap.end - gap.start)
        # Deletions before a matched line belong to the preceding stretch,
        # where they can be restored. A rename's uncredited gap stays with it.
        while block and block[0].gap and block[0].key:
            chunk.append(block.pop(0))
        chunks.append(chunk)
        pieces, block = _split(block, line.end - line.start)
        # A renamed line keeps its parent position through the gap. Inserted
        # lines share the preceding anchor in their order before the first move.
        anchor = next((p.origin for p in pieces if p.origin is not None), anchor)
        order = next((p.order for p in pieces if p.order), (anchor, line.start))
        kept[line.destination] = pieces, order
    crossed = _crossed(list(kept))
    for old, gap in zip(chunks, projection.consumed[:-1], strict=True):
        left.extend(_replace(old, span.content[gap.destination : gap.stop], span.key))
        pieces, order = kept[gap.stop]
        if gap.stop in crossed:
            pieces = [replace(part, move=span.key, order=order) for part in pieces]
        left.extend(pieces)
    last = projection.consumed[-1]
    text = span.content[last.destination : last.stop]
    if right and right[0].gap:
        # A replacement may restore the gap just before its unchanged suffix.
        # Do not take a shared ending (e.g. the heading's newline) from the gap.
        gaps, tail = _split(right, 0, include_gaps=True)
        missing = "".join(p.text for p in gaps)
        restored = os.path.commonprefix([missing[::-1], text[::-1]])[::-1]
        if restored and not span.original[start:end].endswith(restored):
            text = text.removesuffix(restored)
            right = _replace(gaps, restored, span.key) + tail
    left.extend(_replace(block, text, span.key))
    return left + right


def net_changes(projections):
    """Project the inherited boundary or commit parent onto its surviving segments."""
    if not projections:
        return [], set(), set()
    first = projections[0].span
    parent = first.original or ""
    parts = [_Segment(parent, 0)] if parent else []
    for projection in projections:
        parts = _apply(parts, projection)

    # Reversing an earlier move re-establishes the original occurrence order.
    crossed = _crossed([p.order for p in parts if p.move and not p.gap])
    ranges = []
    keys = {first.key} if first.original is None else set()
    offset = 0
    for part in parts:
        if part.key:
            keys.add(part.key)
        if part.gap:
            continue
        if part.order in crossed:
            keys.add(part.move)
        if part.key or part.order in crossed:
            ranges.append((offset, offset + len(part.text)))
        offset += len(part.text)

    current = "".join(p.text for p in parts if not p.gap)
    deleted = Counter(parent.splitlines()) - Counter(current.splitlines())
    for part in parts:
        if part.gap and part.key:
            start = parent.rfind("\n", 0, part.origin) + 1
            end = parent.find("\n", part.origin + len(part.text) - 1)
            deleted.update(parent[start : None if end < 0 else end].splitlines())
    return ranges, {line for line in deleted if line.strip()}, keys


def _advance(ranges, projection):
    """Shift protected intervals, refusing ambiguous, lost or reordered text."""
    if any(a < right and b > left for left, right in projection.uncertain for a, b in ranges):
        return None
    start = projection.consumed[0].start
    last = projection.consumed[-1]
    delta = last.stop - last.end
    updated = [(a, min(b, start)) for a, b in ranges if a < start]
    cursor = start
    for line in projection.retained:
        for a, b in ranges:
            if a < line.end and b > line.start:
                if line.destination < cursor:
                    return None
                shift = line.destination - line.start
                updated.append((max(a, line.start) + shift, min(b, line.end) + shift))
                cursor = line.destination
    updated.extend((max(a, last.end) + delta, b + delta) for a, b in ranges if b > last.end)
    return updated


def retains_changes(projections, prior):
    """Protect the published diff while advancing through fresh proposals only."""
    protected = {}
    deleted = {}
    inherited = defaultdict(list)
    for projection in projections:
        span = projection.span
        path = span.path
        if path not in prior:
            continue
        if span.inherited:
            inherited[path].append(projection)
            continue
        if path not in protected:
            # The first new replacement starts at the byte-verified inherited boundary.
            if span.original != prior[path]:
                return False
            protected[path], deleted[path], _ = net_changes(inherited[path])
        if deleted[path].intersection(projection.added_lines):
            return False
        protected[path] = _advance(protected[path], projection)
        if protected[path] is None:
            return False
    return True
