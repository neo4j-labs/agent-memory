// Schema diagrams: turns a `.schema-diagram` block into a drawing of the graph schema, each
// label a node and each relationship type an arrow between the labels it joins; a click (or
// the list beside the drawing, for the keyboard) shows its properties.
//
// The block as the build writes it holds the schema as tables, its fallback, and the schema as
// JSON (the shape is described in extensions/live-cypher/schema.js). The diagram needs no graph
// engine: it draws that JSON. Every value is put into the page as text.
import { addBaseStyle, addStyle, addZoom, blockData, colourKey, element, graphView } from './dom.js'
import { colourOf } from './palette.js'

const STYLE = `
.nam-schema .nam-schema-main{display:grid;grid-template-columns:minmax(0,1fr) 18rem;gap:.75rem}
@media (max-width:900px){.nam-schema .nam-schema-main{grid-template-columns:1fr}}
.nam-schema .nam-graph{height:420px}
.nam-schema .nam-side{border:1px solid #d5dde5;border-radius:4px;background:#fff;padding:.5rem;max-height:420px;overflow:auto}
.nam-schema .nam-side select{width:100%;margin-bottom:.5rem}
.schema-diagram details{margin:.5rem 0}
`

function toDiagram (schema, colours) {
  const nodes = schema.labels.map((label) => ({
    id: 'L' + label.name, labels: [label.name], caption: label.name, properties: {}, color: colourOf(label.name, colours), schema: label,
  }))
  const relationships = schema.relationships.map((rel, i) => ({
    id: String(i), type: rel.type, from: 'L' + rel.start, to: 'L' + rel.end, properties: {}, schema: rel,
  }))
  return { nodes, relationships }
}

function describe (target, item) {
  target.replaceChildren()
  if (!item) {
    target.append(element('dt', { class: 'nam-note' }, 'Click a label or a relationship type, or choose one above.'))
    return
  }
  const s = item.schema
  if (item.labels) {
    target.append(element('dt', {}, ':' + [...(s.extends || []), s.name].join(':')))
  } else {
    target.append(element('dt', {}, '(:' + s.start + ')-[:' + s.type + ']->(:' + s.end + ')'))
  }
  if (s.description) target.append(element('dd', {}, s.description))
  target.append(element('dt', {}, 'Properties'))
  if (!s.properties.length) target.append(element('dd', {}, '(none)'))
  for (const p of s.properties) {
    target.append(element('dd', {}, p.name + (p.type ? ': ' + p.type : '') + (p.description ? ' — ' + p.description : '')))
  }
}

async function enhance (block, index) {
  const data = blockData(block)
  if (!data || !data.schema || !data.schema.labels.length) return
  const diagram = toDiagram(data.schema, data.colours || {})
  const recorded = [...block.querySelectorAll('.schema-diagram-recorded')]
  const panel = element('div', { class: 'nam-panel nam-schema' })
  const main = element('div', { class: 'nam-schema-main' })
  const box = element('div', { class: 'nam-graph', role: 'img', 'aria-label': 'Schema diagram of ' + diagram.nodes.length + ' labels and ' + diagram.relationships.length + ' relationship types; the tables below list them' })
  const side = element('div', { class: 'nam-side' })
  const inspectId = 'nam-schema-' + index + '-inspect'
  const inspect = element('select', { id: inspectId })
  inspect.append(element('option', { value: '' }, 'Choose a label or relationship type…'))
  for (const node of diagram.nodes) inspect.append(element('option', { value: 'n' + node.id }, 'Label ' + node.caption))
  for (const rel of diagram.relationships) {
    inspect.append(element('option', { value: 'r' + rel.id }, rel.schema.start + ' -' + rel.type + '-> ' + rel.schema.end))
  }
  const props = element('dl', { class: 'nam-props', 'aria-live': 'polite' })
  side.append(element('label', { class: 'nam-label', for: inspectId }, 'Inspect'), inspect, props)
  main.append(box, side)
  const key = colourKey(data.schema.labels.map((l) => l.name), (name) => colourOf(name, data.colours || {}), 'Colours of the labels')
  panel.append(key, main, element('p', { class: 'nam-note' }, 'Source: ' + (data.schema.source || 'the graph schema') + '.'))
  const details = element('details')
  details.append(element('summary', {}, 'The schema as tables'))
  recorded[0].before(panel)
  recorded[0].before(details)
  recorded.forEach((node) => details.append(node))

  const byKey = new Map([...diagram.nodes.map((n) => ['n' + n.id, n]), ...diagram.relationships.map((r) => ['r' + r.id, r])])
  const select = (item) => {
    describe(props, item)
    inspect.value = item ? (item.labels ? 'n' : 'r') + item.id : ''
  }
  inspect.onchange = () => describe(props, byKey.get(inspect.value) || null)
  describe(props, null)
  try {
    const { createGraphView } = await graphView()
    const view = createGraphView(box, diagram, { onSelect: select, nodeSize: 60, layered: true })
    addZoom(box, view)
  } catch (error) {
    box.replaceWith(element('p', { class: 'nam-note' }, 'The diagram is unavailable here (' + error.message + '); the tables list the schema.'))
  }
}

function main () {
  const blocks = document.querySelectorAll('.schema-diagram')
  if (!blocks.length) return
  addBaseStyle()
  addStyle('schema', STYLE)
  // The drawing library is fetched when a diagram comes near the viewport, not with the page.
  const observer = 'IntersectionObserver' in window
    ? new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        observer.unobserve(entry.target)
        enhance(entry.target, [...blocks].indexOf(entry.target))
      }
    }, { rootMargin: '200px' })
    : null
  blocks.forEach((block, i) => { if (observer) observer.observe(block); else enhance(block, i) })
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', main)
else main()
