// Step-through blocks: turns a `.step-through` block into a drawing the reader advances one step
// at a time, seeing the nodes and relationships each step added appear, highlighted, with the
// step's caption.
//
// The block as the build writes it is a table of the steps and what each did to the graph,
// recorded at build time (extensions/live-cypher/steps.js), and the steps as JSON. This script
// runs the steps in the reader's browser, in a database of their own in the page's engine (so
// they never touch the sample graph other blocks query): on an empty graph, or on a copy of the
// sample graph. To show step k it opens that database afresh and runs steps 1 to k, so a stopped
// engine or a reloaded page never leaves it half-way. What is drawn: every node and relationship
// the steps so far created, those they returned, and the nodes at both ends of a drawn
// relationship. What is highlighted: what step k created or returned. Every value is put into
// the page as text.
import { toGraph } from './result.js'
import { canRun, engine } from './engine.js'
import { addBaseStyle, addStyle, addZoom, blockData, colourKey, element, graphView, renderProperties } from './dom.js'
import { colourOf, primaryLabel } from './palette.js'

const STYLE = `
.nam-steps .nam-steps-head{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center}
.nam-steps .nam-step-caption{font-weight:600;margin:.25rem 0}
.nam-steps .nam-steps-main{display:grid;grid-template-columns:minmax(0,1fr) 16rem;gap:.75rem}
@media (max-width:900px){.nam-steps .nam-steps-main{grid-template-columns:1fr}}
.nam-steps .nam-graph{height:380px}
.nam-steps .nam-side{border:1px solid #d5dde5;border-radius:4px;background:#fff;padding:.5rem;max-height:380px;overflow:auto}
.nam-steps .nam-side select{width:100%;margin-bottom:.5rem}
.nam-steps pre.nam-step-cypher{font-size:.8rem;background:#f2f5f8;padding:.5rem;border-radius:4px;white-space:pre-wrap;margin:.25rem 0}
.step-through details{margin:.5rem 0}
`

function phrase (counts, one, many) {
  const parts = Object.keys(counts).sort().map((k) => counts[k] + ' ' + k + ' ' + (counts[k] === 1 ? one : many))
  return parts.length < 2 ? parts.join('') : parts.slice(0, -1).join(', ') + ' and ' + parts[parts.length - 1]
}

function tally (items, key) {
  const counts = {}
  for (const item of items) counts[key(item)] = (counts[key(item)] || 0) + 1
  return counts
}

async function idsOf (db) {
  const nodes = await engine.run('MATCH (n) RETURN id(n) AS id', db)
  const rels = await engine.run('MATCH ()-[r]->() RETURN id(r) AS id', db)
  return { nodes: new Set(nodes.rows.map((r) => String(r.id))), relationships: new Set(rels.rows.map((r) => String(r.id))) }
}

async function runStep (step, db) {
  if (!step.cypher) return { nodes: [], relationships: [] }
  const envelopes = await engine.script(step.cypher, db)
  const failed = envelopes.find((e) => e.error)
  if (failed) throw new Error(failed.error)
  return toGraph({ rows: envelopes.flatMap((e) => e.rows || []) })
}

function enhance (block, index) {
  const data = blockData(block)
  if (!data || !data.steps || !data.steps.length) return
  const steps = data.steps
  const colours = data.colours || {}
  const db = 'steps-' + index
  const recorded = [...block.querySelectorAll('.step-through-recorded')]

  const panel = element('div', { class: 'nam-panel nam-steps' })
  const head = element('div', { class: 'nam-steps-head' })
  const back = element('button', { type: 'button' }, 'Previous')
  const next = element('button', { type: 'button', class: 'nam-primary' }, 'Next')
  const restart = element('button', { type: 'button' }, 'Back to the start')
  const counter = element('span', { class: 'nam-status' })
  head.append(back, next, restart, counter)
  const caption = element('p', { class: 'nam-step-caption', 'aria-live': 'polite' })
  const added = element('p', { class: 'nam-note', role: 'status', 'aria-live': 'polite' })
  const cypher = element('pre', { class: 'nam-step-cypher', hidden: true })
  const key = element('div')
  const main = element('div', { class: 'nam-steps-main' })
  const box = element('div', { class: 'nam-graph', role: 'img', 'aria-label': 'The graph after the steps so far; the table below lists what each step added' })
  const side = element('div', { class: 'nam-side' })
  const inspectId = 'nam-steps-' + index + '-inspect'
  const inspect = element('select', { id: inspectId })
  const props = element('dl', { class: 'nam-props', 'aria-live': 'polite' })
  side.append(element('label', { class: 'nam-label', for: inspectId }, 'Inspect a drawn node'), inspect, props)
  main.append(box, side)
  panel.append(head, caption, added, cypher, key, main)
  const details = element('details')
  details.append(element('summary', {}, 'Every step and what it did, as recorded when this page was built'))
  recorded[0].before(panel)
  recorded[0].before(details)
  recorded.forEach((node) => details.append(node))

  let at = 0
  let view = null
  let drawn = { nodes: [], relationships: [] }
  let busy = false
  const hint = 'Click a node or relationship, or choose a node above.'

  const fillInspect = () => {
    inspect.replaceChildren(element('option', { value: '' }, drawn.nodes.length ? 'Choose a node…' : 'Nothing is drawn yet'))
    for (const node of drawn.nodes) inspect.append(element('option', { value: node.id }, primaryLabel(node.labels) + ': ' + node.caption))
  }
  inspect.onchange = () => renderProperties(props, drawn.nodes.find((n) => n.id === inspect.value) || null, hint)

  const controls = () => {
    back.disabled = busy || at === 0
    next.disabled = busy || at === steps.length
    restart.disabled = busy || at === 0
    counter.textContent = at === 0 ? steps.length + ' steps' : 'Step ' + at + ' of ' + steps.length
  }

  const showStart = () => {
    caption.textContent = data.graph === 'sample'
      ? 'Before the first step: the sample graph, which is not drawn. Press Next.'
      : 'Before the first step: an empty graph. Press Next.'
    added.textContent = ''
    cypher.hidden = true
    drawn = { nodes: [], relationships: [] }
    if (view) view.setGraph(drawn)
    key.replaceChildren()
    box.dataset.step = '0'
    box.dataset.addedNodes = '0'
    box.dataset.addedRelationships = '0'
    box.dataset.drawnNodes = '0'
    fillInspect()
    renderProperties(props, null, hint)
  }

  const show = async (k) => {
    busy = true
    controls()
    added.textContent = engine.ready ? 'Running the steps…' : 'Loading the graph engine…'
    try {
      await engine.open(db, data.graph === 'sample' ? 'sample' : 'empty')
      const baseIds = data.graph === 'sample' ? await idsOf(db) : { nodes: new Set(), relationships: new Set() }
      const returned = { nodes: new Set(), relationships: new Set() }
      for (let j = 0; j < k - 1; j++) {
        const g = await runStep(steps[j], db)
        g.nodes.forEach((n) => returned.nodes.add(n.id))
        g.relationships.forEach((r) => returned.relationships.add(r.id))
      }
      const before = await idsOf(db)
      const own = await runStep(steps[k - 1], db)
      own.nodes.forEach((n) => returned.nodes.add(n.id))
      own.relationships.forEach((r) => returned.relationships.add(r.id))
      const nodes = await engine.run('MATCH (n) RETURN n', db)
      const rels = await engine.run('MATCH ()-[r]->() RETURN r', db)
      const whole = toGraph({ rows: [...nodes.rows, ...rels.rows] })
      const nodeById = new Map(whole.nodes.map((n) => [n.id, n]))
      const relIds = new Set(whole.relationships.filter((r) => !baseIds.relationships.has(r.id) || returned.relationships.has(r.id)).map((r) => r.id))
      const nodeIds = new Set(whole.nodes.filter((n) => !baseIds.nodes.has(n.id) || returned.nodes.has(n.id)).map((n) => n.id))
      for (const r of whole.relationships) if (relIds.has(r.id)) { nodeIds.add(r.from); nodeIds.add(r.to) }
      drawn = {
        nodes: [...nodeIds].filter((id) => nodeById.has(id)).map((id) => ({ ...nodeById.get(id), color: colourOf(primaryLabel(nodeById.get(id).labels), colours) })),
        relationships: whole.relationships.filter((r) => relIds.has(r.id)),
      }
      const createdNodes = whole.nodes.filter((n) => !before.nodes.has(n.id))
      const createdRels = whole.relationships.filter((r) => !before.relationships.has(r.id))
      const marked = {
        nodes: [...createdNodes.map((n) => n.id), ...own.nodes.map((n) => n.id)],
        relationships: [...createdRels.map((r) => r.id), ...own.relationships.map((r) => r.id)],
      }
      if (!view) {
        const { createGraphView } = await graphView()
        view = createGraphView(box, drawn, { onSelect: (item) => { renderProperties(props, item, hint); inspect.value = item && item.labels ? item.id : '' } })
        addZoom(box, view)
      } else {
        view.setGraph(drawn)
      }
      view.highlight(marked.nodes.length || marked.relationships.length ? marked : null)
      at = k
      const step = steps[k - 1]
      caption.textContent = 'Step ' + k + ': ' + step.caption
      const nodePhrase = phrase(tally(createdNodes, (n) => primaryLabel(n.labels)), 'node', 'nodes')
      const relPhrase = phrase(tally(createdRels, (r) => r.type), 'relationship', 'relationships')
      const parts = []
      if (nodePhrase || relPhrase) parts.push('This step added ' + [nodePhrase, relPhrase].filter(Boolean).join('; ') + ', highlighted.')
      if (own.nodes.length || own.relationships.length) parts.push('It returned ' + own.nodes.length + ' nodes and ' + own.relationships.length + ' relationships, highlighted.')
      added.textContent = parts.join(' ') || 'This step added nothing to the graph.'
      cypher.hidden = !step.show || !step.cypher
      cypher.textContent = step.show ? step.cypher : ''
      box.dataset.step = String(k)
      box.dataset.addedNodes = String(createdNodes.length)
      box.dataset.addedRelationships = String(createdRels.length)
      box.dataset.drawnNodes = String(drawn.nodes.length)
      box.setAttribute('aria-label', 'The graph after step ' + k + ': ' + drawn.nodes.length + ' nodes and ' + drawn.relationships.length + ' relationships drawn; the table below lists what each step added')
      const kinds = [...new Set(drawn.nodes.map((n) => primaryLabel(n.labels)))].sort()
      key.replaceChildren(colourKey(kinds, (kind) => colourOf(kind, colours)))
      fillInspect()
      renderProperties(props, null, hint)
    } catch (error) {
      added.textContent = 'The step could not be run: ' + error.message
    } finally {
      busy = false
      controls()
    }
  }

  next.onclick = () => show(at + 1)
  back.onclick = () => { if (at > 1) show(at - 1); else { at = 0; showStart(); controls() } }
  restart.onclick = () => { at = 0; showStart(); controls() }
  showStart()
  controls()
}

function main () {
  const blocks = document.querySelectorAll('.step-through')
  if (!blocks.length) return
  if (!canRun()) {
    blocks.forEach((block) => block.prepend(element('p', { class: 'nam-note' }, 'This browser cannot run the steps (it needs WebAssembly and Web Workers); below is what each step did when the page was built.')))
    return
  }
  addBaseStyle()
  addStyle('steps', STYLE)
  blocks.forEach(enhance)
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', main)
else main()
