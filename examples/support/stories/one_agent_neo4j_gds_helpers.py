"""Plumbing only `02-one-agent-neo4j-gds.ipynb` uses: emptying a Neo4j database, and drawing the
entity graph as a static picture. Neither makes a call the notebook teaches.

- `reset_neo4j(store)`: delete every node and drop every constraint and index (#505).
- `static_svg(graph)` and `show_static(graph)`: a neo4j-viz `VisualizationGraph` drawn as a plain
  SVG, for the viewers that cannot run its interactive widget (GitHub's notebook view among them).
"""

from __future__ import annotations

import math
from html import escape
from typing import Any

from IPython.display import SVG, display


async def reset_neo4j(store: Any) -> None:
    """Delete every node of the store's Neo4j database and drop every constraint and index, as the
    library's own test suite does before each test, so that `setup()` then creates the schema for
    this run's embedding model. There is no supported way to reset a store yet (#505). Use it only
    on a database you can lose."""
    await store.write("MATCH (n) DETACH DELETE n", {})
    for row in await store.read("SHOW CONSTRAINTS YIELD name RETURN name", {}):
        await store.write(f"DROP CONSTRAINT `{row['name']}`", {})
    for row in await store.read("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name", {}):
        await store.write(f"DROP INDEX `{row['name']}`", {})


def _hex(color: Any) -> str:
    if color is None:
        return "#bbbbbb"
    as_hex = getattr(color, "as_hex", None)
    return as_hex() if callable(as_hex) else str(color)


def _cut(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def static_svg(graph: Any, *, group: str = "community", sized_by: str = "salience", width: int = 1040,
               height: int = 680, labels: int = 12) -> str:
    """A neo4j-viz `VisualizationGraph` as SVG text. The nodes are grouped by their property `group`:
    the groups sit on one circle in the left 780 pixels, largest first, and each group's members on a
    small circle around its place. Each node has the colour and size neo4j-viz gave it, the
    relationships are thin grey lines, the `labels` largest nodes are named (each name outside its group's circle), and a legend on the right
    gives each group's colour and says what sets the size (`sized_by`). No script, no external font."""
    groups: dict[str, list[Any]] = {}
    for node in graph.nodes:
        groups.setdefault(str(node.properties.get(group)), []).append(node)
    order = sorted(groups, key=lambda key: (-len(groups[key]), key))
    cx, cy = 340.0, height / 2
    ring = min(680.0, float(height)) / 2 - 120
    place: dict[Any, tuple[float, float]] = {}
    outward: dict[Any, tuple[float, float]] = {}  # from the group's centre to the node, for its label
    for i, key in enumerate(order):
        angle = 2 * math.pi * i / max(1, len(order)) - math.pi / 2
        gx, gy = cx + ring * math.cos(angle), cy + ring * math.sin(angle)
        members = sorted(groups[key], key=lambda node: (-(node.size or 0), str(node.caption)))
        inner = 14 + 9 * len(members)
        for j, node in enumerate(members):
            a = 2 * math.pi * j / len(members)
            if len(members) == 1:
                place[node.id], outward[node.id] = (gx, gy), (0.0, -1.0)
            else:
                place[node.id] = (gx + inner * math.cos(a), gy + inner * math.sin(a))
                outward[node.id] = (math.cos(a), math.sin(a))

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="11">',
             f'<rect width="{width}" height="{height}" fill="white"/>']
    for rel in graph.relationships:
        if rel.source in place and rel.target in place:
            (x1, y1), (x2, y2) = place[rel.source], place[rel.target]
            parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                         'stroke="#999" stroke-width="1"/>')
    for node in graph.nodes:
        x, y = place[node.id]
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{(node.size or 8) * 0.6:.1f}" '
                     f'fill="{_hex(node.color)}" stroke="#333" stroke-width="0.5"/>')
    for node in sorted(graph.nodes, key=lambda node: (-(node.size or 0), str(node.caption)))[:labels]:
        (x, y), (dx, dy) = place[node.id], outward[node.id]
        r = (node.size or 8) * 0.6 + 3
        anchor = "start" if dx > 0.4 else "end" if dx < -0.4 else "middle"
        parts.append(f'<text x="{x + dx * r:.1f}" y="{y + dy * r + 4 + 4 * dy:.1f}" text-anchor="{anchor}" '
                     f'stroke="white" stroke-width="3" paint-order="stroke">{escape(str(node.caption or ""))}</text>')

    parts.append(f'<text x="800" y="40" font-weight="bold">{escape(group.capitalize())}</text>')
    for i, key in enumerate(order):
        y = 64 + 22 * i
        parts.append(f'<circle cx="808" cy="{y - 4}" r="6" fill="{_hex(groups[key][0].color)}" '
                     'stroke="#333" stroke-width="0.5"/>')
        parts.append(f'<text x="822" y="{y}">{escape(_cut(key, 34))} ({len(groups[key])})</text>')
    parts.append(f'<text x="800" y="{64 + 22 * len(order) + 16}" fill="#555">Size: {escape(sized_by)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def show_static(graph: Any, **options: Any) -> None:
    """Display `static_svg(graph, **options)` as an image output."""
    display(SVG(data=static_svg(graph, **options)))
