// The memory graph explorer: turns a `.memory-explorer` block into a drawing of the whole
// sample graph, run in the reader's browser.
//
// The block as the build writes it is static: what the sample graph holds (its nodes by kind
// and by user, its relationships by pattern), recorded at build time. With this script the
// reader also gets:
//   - the graph drawn, nodes coloured by kind (their most specific label), with a legend that
//     names each kind and switches it on and off;
//   - a choice of view: everything, or the graph as one user's scope sees it, by the scope
//     properties the library writes (`userId`, and `conversationId` on what has no `userId`);
//   - the labels and properties of a clicked node or relationship in a side panel (and a list
//     of the drawn nodes, for the keyboard);
//   - a Cypher editor whose results are highlighted in the drawing; code blocks of the page
//     with the role `explorer-query` get a button that runs them here.
// The graph is read from the engine when the explorer first comes into view, so nothing about
// the sample graph's contents is built in: kinds, users and conversations are what it holds.
// Every value is put into the page as text.
import { toGraph } from './result.js'
import { canRun, engine } from './engine.js'
import { addBaseStyle, addStyle, addZoom, blockData, element, graphView, renderProperties, renderTable } from './dom.js'
import { colourOf, primaryLabel } from './palette.js'

const ALL = '*'
const NONE = ''
const MAX_ROWS = 200

const STYLE = `
.nam-explorer .nam-explorer-top{display:flex;flex-wrap:wrap;gap:.75rem;align-items:flex-end;margin-bottom:.5rem}
.nam-explorer .nam-legend{border:0;padding:0;margin:.25rem 0 .5rem;display:flex;flex-wrap:wrap;gap:.35rem;align-items:center}
.nam-explorer .nam-legend legend{font-size:.8rem;color:#535b66;padding:0;margin-bottom:.25rem;width:100%}
.nam-explorer .nam-legend button{font-size:.8rem;padding:.2rem .6rem}
.nam-explorer .nam-legend button[aria-pressed="false"]{opacity:.55;text-decoration:line-through}
.nam-explorer .nam-explorer-main{display:grid;grid-template-columns:minmax(0,1fr) 18rem;gap:.75rem}
@media (max-width:900px){.nam-explorer .nam-explorer-main{grid-template-columns:1fr}}
.nam-explorer .nam-graph{height:520px}
.nam-explorer .nam-side{border:1px solid #d5dde5;border-radius:4px;background:#fff;padding:.5rem;max-height:520px;overflow:auto}
.nam-explorer .nam-side h4{font-size:.85rem;margin:0 0 .25rem}
.nam-explorer .nam-side select{width:100%;margin-bottom:.5rem}
.nam-explorer .nam-query{margin-top:1rem}
.nam-explorer-run{font:inherit;font-size:.85rem;margin:.25rem 0 1rem;padding:.3rem .8rem;border-radius:4px;border:1px solid #018bff;background:#fff;color:#0b5cad;cursor:pointer}
.nam-explorer-run:focus-visible{outline:2px solid #018bff;outline-offset:2px}
.memory-explorer details{margin:.5rem 0}
`

function scopeOf (graph) {
  const users = new Set()
  const conversations = new Map() // conversationId -> userId, from the nodes that carry both
  let unscoped = false
  for (const node of graph.nodes) {
    const { userId, conversationId } = node.properties
    if (typeof userId === 'string' && userId) {
      users.add(userId)
      if (typeof conversationId === 'string') conversations.set(conversationId, userId)
    }
  }
  for (const node of graph.nodes) if (owner(node, conversations) === null) unscoped = true
  return { users: [...users].sort(), conversations, unscoped }
}

// The user a node belongs to by its scope properties: its own `userId`, or, when it has none,
// the user of the conversation its `conversationId` names. null when neither says.
function owner (node, conversations) {
  const { userId, conversationId } = node.properties
  if (typeof userId === 'string' && userId) return userId
  if (typeof conversationId === 'string' && conversations.has(conversationId)) return conversations.get(conversationId)
  return null
}

function describeView (view) {
  if (view === ALL) return 'Every node and relationship of the sample graph.'
  if (view === NONE) return 'Nodes that carry no userId and belong to no user\'s conversation: memory stored as shared, and records of the store itself.'
  return 'Nodes whose userId is "' + view + '", and nodes with no userId of their own whose conversationId names one of that user\'s conversations. Relationships are drawn when both of their nodes are.'
}

function enhance (block, index) {
  const data = blockData(block) || {}
  const colours = data.colours || {}
  const recorded = [...block.querySelectorAll('.memory-explorer-recorded')]
  const id = (name) => 'nam-explorer-' + index + '-' + name

  const panel = element('div', { class: 'nam-panel nam-explorer' })
  const top = element('div', { class: 'nam-explorer-top' })
  const viewWrap = element('div')
  const viewLabel = element('label', { class: 'nam-label', for: id('view') }, 'View')
  const viewSelect = element('select', { id: id('view'), 'aria-describedby': id('view-note'), disabled: true })
  viewSelect.append(element('option', { value: ALL }, 'Everything'))
  viewWrap.append(viewLabel, viewSelect)
  const viewNote = element('p', { class: 'nam-note', id: id('view-note') }, describeView(ALL))
  const status = element('span', { class: 'nam-status', role: 'status', 'aria-live': 'polite' }, 'The graph loads when the explorer comes into view.')
  top.append(viewWrap, status)
  const legend = element('fieldset', { class: 'nam-legend' })
  legend.append(element('legend', {}, 'Kinds of node (most specific label). Press one to hide or show it. Zoom in to read the nodes\' captions.'))
  const main = element('div', { class: 'nam-explorer-main' })
  const box = element('div', { class: 'nam-graph', role: 'img', 'aria-label': 'The sample graph; the tables below list what it holds' })
  const side = element('div', { class: 'nam-side' })
  const inspectLabel = element('label', { class: 'nam-label', for: id('inspect') }, 'Inspect a drawn node')
  const inspect = element('select', { id: id('inspect') })
  const props = element('dl', { class: 'nam-props', 'aria-live': 'polite' })
  side.append(element('h4', {}, 'Selected'), inspectLabel, inspect, props)
  main.append(box, side)

  const query = element('div', { class: 'nam-query' })
  const editorLabel = element('label', { class: 'nam-label', for: id('editor') }, 'Cypher, run in your browser on the sample graph; nothing is sent anywhere. Nodes and relationships in the result are highlighted in the drawing. Ctrl+Enter or ⌘+Enter runs it.')
  const editor = element('textarea', { id: id('editor'), class: 'nam-editor', rows: '5', spellcheck: 'false' })
  const starters = index === 0 ? [...document.querySelectorAll('.listingblock.explorer-query pre')] : []
  editor.value = starters.length ? starters[0].textContent.replace(/\s+$/, '') : 'MATCH (n)\nRETURN n\nLIMIT 25'
  const actions = element('div', { class: 'nam-actions' })
  const run = element('button', { type: 'button', class: 'nam-primary' }, 'Run')
  const clear = element('button', { type: 'button' }, 'Clear highlight')
  const reset = element('button', { type: 'button' }, 'Reset sample graph')
  const queryStatus = element('span', { class: 'nam-status', role: 'status', 'aria-live': 'polite' })
  actions.append(run, clear, reset, queryStatus)
  const result = element('div', { class: 'nam-result' })
  query.append(editorLabel, editor, actions, result)
  panel.append(top, viewNote, legend, main, query)

  // The recorded summary stays, folded, as the drawing's text alternative.
  const details = element('details')
  details.append(element('summary', {}, 'What the sample graph holds, as recorded when this page was built'))
  recorded[0].before(panel)
  recorded[0].before(details)
  recorded.forEach((node) => details.append(node))

  let full = { nodes: [], relationships: [] }
  let scope = { users: [], conversations: new Map(), unscoped: false }
  let hidden = new Set() // kinds switched off
  let view = null
  let loadedGeneration = 0
  let marked = null // the last result's { nodes, relationships } ids
  let loading = null
  let drawn = { nodes: [], relationships: [] }

  const visible = () => {
    const chosen = viewSelect.value
    const nodes = full.nodes.filter((node) => {
      if (hidden.has(primaryLabel(node.labels))) return false
      if (chosen === ALL) return true
      const who = owner(node, scope.conversations)
      return chosen === NONE ? who === null : who === chosen
    })
    const ids = new Set(nodes.map((n) => n.id))
    const relationships = full.relationships.filter((r) => ids.has(r.from) && ids.has(r.to))
    return { nodes, relationships }
  }

  const select = (item) => {
    renderProperties(props, item, 'Click a node or relationship, or choose a node above.')
    if (item && item.labels) inspect.value = item.id
    else inspect.value = ''
  }

  const fillInspect = () => {
    inspect.replaceChildren(element('option', { value: '' }, drawn.nodes.length ? 'Choose a node…' : 'Nothing is drawn'))
    const sorted = [...drawn.nodes].sort((a, b) => (primaryLabel(a.labels) + a.caption).localeCompare(primaryLabel(b.labels) + b.caption))
    for (const node of sorted) inspect.append(element('option', { value: node.id }, primaryLabel(node.labels) + ': ' + node.caption))
  }

  const describeHighlight = () => {
    if (!marked) return ''
    const shown = drawn.nodes.filter((n) => marked.nodes.has(n.id)).length + drawn.relationships.filter((r) => marked.relationships.has(r.id)).length
    const total = marked.nodes.size + marked.relationships.size
    return ' Highlighted: ' + shown + ' of the result\'s ' + total + ' nodes and relationships' + (shown < total ? ' (the others are hidden by the view or the legend).' : '.')
  }

  const draw = () => {
    drawn = visible()
    if (view) {
      view.setGraph(drawn)
      view.highlight(marked)
    }
    box.setAttribute('aria-label', 'The sample graph, drawn: ' + drawn.nodes.length + ' nodes and ' + drawn.relationships.length + ' relationships; the tables below list what it holds')
    box.dataset.drawnNodes = String(drawn.nodes.length)
    box.dataset.drawnRelationships = String(drawn.relationships.length)
    status.textContent = 'Showing ' + drawn.nodes.length + ' of ' + full.nodes.length + ' nodes and ' +
      drawn.relationships.length + ' of ' + full.relationships.length + ' relationships.' + describeHighlight()
    fillInspect()
  }

  const buildLegend = () => {
    const counts = new Map()
    for (const node of full.nodes) {
      const kind = primaryLabel(node.labels)
      counts.set(kind, (counts.get(kind) || 0) + 1)
    }
    legend.querySelectorAll('button').forEach((b) => b.remove())
    hidden = new Set([...hidden].filter((k) => counts.has(k)))
    for (const kind of [...counts.keys()].sort()) {
      const button = element('button', { type: 'button', 'aria-pressed': String(!hidden.has(kind)), 'data-kind': kind })
      button.append(element('span', { class: 'nam-swatch', style: 'background:' + colourOf(kind, colours), 'aria-hidden': 'true' }),
        document.createTextNode(kind + ' (' + counts.get(kind) + ')'))
      button.onclick = () => {
        if (hidden.has(kind)) hidden.delete(kind)
        else hidden.add(kind)
        button.setAttribute('aria-pressed', String(!hidden.has(kind)))
        draw()
      }
      legend.append(button)
    }
  }

  const buildViews = () => {
    const chosen = viewSelect.value
    viewSelect.replaceChildren(element('option', { value: ALL }, 'Everything'))
    for (const user of scope.users) viewSelect.append(element('option', { value: user }, 'As user "' + user + '" sees it (userId "' + user + '")'))
    if (scope.unscoped) viewSelect.append(element('option', { value: NONE }, 'No user: nodes with no userId'))
    viewSelect.value = [...viewSelect.options].some((o) => o.value === chosen) ? chosen : ALL
    viewSelect.disabled = false
  }

  // Reads the whole graph from the engine and draws it.
  const load = async () => {
    status.textContent = engine.ready ? 'Reading the graph…' : 'Loading the graph engine and the sample graph…'
    const nodes = await engine.run('MATCH (n) RETURN n')
    const rels = await engine.run('MATCH ()-[r]->() RETURN r')
    if (nodes.error || rels.error) throw new Error(nodes.error || rels.error)
    const graph = toGraph({ rows: [...nodes.rows, ...rels.rows] })
    graph.nodes.forEach((node) => { node.color = colourOf(primaryLabel(node.labels), colours) })
    full = graph
    loadedGeneration = engine.generation
    scope = scopeOf(full)
    buildLegend()
    buildViews()
    if (!view) {
      const { createGraphView } = await graphView()
      drawn = visible()
      view = createGraphView(box, drawn, { onSelect: select })
      addZoom(box, view)
    }
    draw()
  }

  const ensureLoaded = () => {
    if (!loading) {
      loading = load().catch((error) => {
        loading = null
        status.textContent = 'The graph could not be loaded: ' + error.message
      })
    }
    return loading
  }

  const execute = async () => {
    run.disabled = true
    queryStatus.textContent = engine.ready ? 'Running…' : 'Loading the graph engine…'
    try {
      await ensureLoaded()
      const envelope = await engine.run(editor.value)
      // The engine was restarted (a query was stopped, or the graph reset): read the graph again.
      const changed = Object.entries(envelope.stats || {}).some(([key, n]) => n && /created|deleted|set|added|removed/.test(key))
      if (changed || engine.generation !== loadedGeneration) await load()
      if (envelope.error) {
        result.replaceChildren(element('pre', { class: 'nam-error' }, envelope.error))
        queryStatus.textContent = 'The query failed.'
        return
      }
      const graph = toGraph(envelope)
      marked = graph.nodes.length || graph.relationships.length
        ? { nodes: new Set(graph.nodes.map((n) => n.id)), relationships: new Set(graph.relationships.map((r) => r.id)) }
        : null
      draw()
      const count = (envelope.rows || []).length
      queryStatus.textContent = count + (count === 1 ? ' row' : ' rows') + ' in ' + envelope.elapsed_ms.toFixed(1) + ' ms.' +
        (marked ? '' : ' The result holds no nodes or relationships to highlight.')
      if (marked) {
        const folded = element('details')
        folded.append(element('summary', {}, 'The result as a table'), renderTable(envelope, MAX_ROWS))
        result.replaceChildren(folded)
      } else {
        result.replaceChildren(renderTable(envelope, MAX_ROWS))
      }
    } catch (error) {
      result.replaceChildren(element('pre', { class: 'nam-error' }, error.message))
      queryStatus.textContent = ''
    } finally {
      run.disabled = false
    }
  }

  viewSelect.onchange = () => { viewNote.textContent = describeView(viewSelect.value); draw() }
  inspect.onchange = () => {
    const node = drawn.nodes.find((n) => n.id === inspect.value)
    renderProperties(props, node || null, 'Click a node or relationship, or choose a node above.')
  }
  run.onclick = execute
  editor.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); execute() }
  })
  clear.onclick = () => { marked = null; draw() }
  reset.onclick = async () => {
    queryStatus.textContent = 'Reloading the sample graph…'
    try {
      await engine.reset()
      marked = null
      await load()
      queryStatus.textContent = 'The sample graph is reloaded.'
    } catch (error) {
      queryStatus.textContent = error.message
    }
  }
  renderProperties(props, null, 'Click a node or relationship, or choose a node above.')

  // The page's explorer queries: each gets a button that runs it here.
  starters.forEach((code) => {
    const listing = code.closest('.listingblock')
    const button = element('button', { type: 'button', class: 'nam-explorer-run' }, 'Run in the explorer')
    button.onclick = () => {
      editor.value = code.textContent.replace(/\s+$/, '')
      panel.scrollIntoView({ behavior: 'smooth', block: 'start' })
      execute()
    }
    listing.after(button)
  })

  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { observer.disconnect(); ensureLoaded() }
    }, { rootMargin: '200px' })
    observer.observe(panel)
  } else {
    ensureLoaded()
  }
}

function main () {
  const blocks = document.querySelectorAll('.memory-explorer')
  if (!blocks.length) return
  if (!canRun()) {
    blocks.forEach((block) => block.prepend(element('p', { class: 'nam-note' }, 'This browser cannot run the explorer (it needs WebAssembly and Web Workers); below is what the sample graph held when the page was built.')))
    return
  }
  addBaseStyle()
  addStyle('explorer', STYLE)
  blocks.forEach(enhance)
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', main)
else main()
