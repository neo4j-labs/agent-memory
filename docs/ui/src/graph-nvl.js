// The graph view of the documentation's components, drawn with Neo4j Visualization Library (NVL).
//
// This module is the only one that knows about NVL. It implements the small interface the
// components expect of a graph view, so another renderer can replace it by exporting the same
// function:
//
//   createGraphView(container, graph, { onSelect, nodeSize, layered }) -> view
//
//   graph.nodes:         [{ id, labels, caption, properties, color }]   (color optional)
//   graph.relationships: [{ id, type, from, to, properties }]
//   onSelect(item):      called with a node or relationship of the graph drawn when the reader
//                        clicks it, and with null when the click hits nothing.
//   nodeSize:            optional, the radius of a node at zoom 1 (default 40). NVL writes a
//                        node's caption only when the node is large enough on the screen, so a
//                        drawing whose captions matter (a schema) asks for larger nodes.
//   layered:             optional, true to lay the graph out in layers along its relationships
//                        rather than by forces (a schema, with few relationships, reads better).
//
//   view.setGraph(graph)   draws `graph` instead; nodes drawn before keep their positions
//   view.highlight(ids)    ids = { nodes, relationships }, iterables of ids: these are shown
//                          selected and the others greyed; null shows every element plainly
//   view.zoom(factor), view.fit(), view.destroy()
//
// The container gets `data-graph-view`, the NVL instance id, so the browser check can ask NVL
// what it holds. NVL's product analytics are switched off (disableTelemetry), so drawing sends
// nothing.
import { NVL } from '@neo4j-nvl/base'
import { colourOf, primaryLabel } from './palette.js'

let instances = 0

export function createGraphView (container, graph, { onSelect, nodeSize = 40, layered = false } = {}) {
  const instanceId = 'nam-graph-' + (++instances)
  container.setAttribute('data-graph-view', instanceId)
  let byId = new Map()
  let marked = null // { nodes: Set, relationships: Set } while a highlight is shown
  let current = { nodes: [], relationships: [] }
  let fitPending = true

  const nodeOf = (node) => ({
    id: node.id,
    caption: node.caption,
    color: node.color || colourOf(primaryLabel(node.labels)),
    size: nodeSize,
    selected: !!(marked && marked.nodes.has(node.id)),
    disabled: !!(marked && !marked.nodes.has(node.id)),
  })
  const relOf = (rel) => ({
    id: 'r' + rel.id,
    from: rel.from,
    to: rel.to,
    caption: rel.type,
    selected: !!(marked && marked.relationships.has(rel.id)),
    disabled: !!(marked && !marked.relationships.has(rel.id)),
  })
  const index = (g) => {
    byId = new Map()
    for (const node of g.nodes) byId.set('n' + node.id, node)
    for (const rel of g.relationships) byId.set('r' + rel.id, rel)
  }
  const allIds = () => current.nodes.map((n) => n.id)

  index(graph)
  current = graph
  const nvl = new NVL(container, graph.nodes.map(nodeOf), graph.relationships.map(relOf), {
    instanceId,
    layout: layered ? 'hierarchical' : 'forceDirected',
    renderer: 'canvas',
    disableTelemetry: true,
    initialZoom: 1,
    minZoom: 0.05,
    maxZoom: 4,
  }, {
    onLayoutDone: () => {
      if (fitPending && current.nodes.length) nvl.fit(allIds())
      fitPending = false
    },
  })

  const click = (event) => {
    if (!onSelect) return
    const { nvlTargets } = nvl.getHits(event, ['node', 'relationship'])
    const node = nvlTargets.nodes && nvlTargets.nodes[0]
    const rel = nvlTargets.relationships && nvlTargets.relationships[0]
    if (node) onSelect(byId.get('n' + node.data.id) || null)
    else if (rel) onSelect(byId.get(rel.data.id) || null)
    else onSelect(null)
  }
  container.addEventListener('click', click)
  const resize = new ResizeObserver(() => { if (current.nodes.length) nvl.fit(allIds()) })
  resize.observe(container)

  return {
    setGraph (next) {
      const keepNodes = new Set(next.nodes.map((n) => n.id))
      const keepRels = new Set(next.relationships.map((r) => r.id))
      const goneRels = current.relationships.filter((r) => !keepRels.has(r.id)).map((r) => 'r' + r.id)
      const goneNodes = current.nodes.filter((n) => !keepNodes.has(n.id)).map((n) => n.id)
      const had = new Set(current.nodes.map((n) => n.id))
      if (goneRels.length) nvl.removeRelationshipsWithIds(goneRels)
      if (goneNodes.length) nvl.removeNodesWithIds(goneNodes)
      index(next)
      current = next
      nvl.addAndUpdateElementsInGraph(next.nodes.map(nodeOf), next.relationships.map(relOf))
      if (next.nodes.some((n) => !had.has(n.id))) fitPending = true
    },
    highlight (ids) {
      marked = ids ? { nodes: new Set(ids.nodes || []), relationships: new Set(ids.relationships || []) } : null
      nvl.updateElementsInGraph(current.nodes.map(nodeOf), current.relationships.map(relOf))
    },
    zoom (factor) { nvl.setZoom(nvl.getScale() * factor) },
    fit () { if (current.nodes.length) nvl.fit(allIds()) },
    destroy () {
      resize.disconnect()
      container.removeEventListener('click', click)
      nvl.destroy()
    },
  }
}
