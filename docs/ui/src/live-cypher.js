// Live Cypher blocks: turns each `.live-cypher` block of a page into an editor that runs
// Cypher over the documentation's sample graph, in the reader's browser.
//
// A block as the build writes it is static HTML: the query and the result the build
// recorded for it. This script, when it runs, adds an editor, a Run button, a table and,
// for results that hold nodes or relationships, a graph drawing. If the script does not
// run, or the browser has no WebAssembly or Web Workers, the static block is what the
// reader sees.
//
// Everything runs in the page. The engine (Relate compiled to WebAssembly) runs in a Web
// Worker shared by every component of the page (engine.js) and is fetched, with the sample
// graph, from the site only when the reader first focuses an editor or presses Run. A query is
// never sent anywhere. A statement that runs longer than the engine's time limit is stopped by
// terminating the worker; the next run starts a new one with the sample graph reloaded.
//
// The script depends on nothing in the page's theme, so the same pages work under any
// Antora UI.
import { toGraph } from './result.js'
import { canRun, engine } from './engine.js'
import { addBaseStyle, addStyle, addZoom, element, graphView, renderProperties, renderTable } from './dom.js'

const MAX_ROWS = 200

const STYLE = `
.lc-views{display:flex;gap:.25rem;margin:.25rem 0}
.lc-views[hidden]{display:none}
.lc-views button[aria-pressed="true"]{background:#e6f3ff;border-color:#018bff}
`

async function renderGraph (target, graph) {
  const { createGraphView } = await graphView()
  const box = element('div', { class: 'lc-graph nam-graph', role: 'img', 'aria-label': 'Graph of ' + graph.nodes.length + ' nodes and ' + graph.relationships.length + ' relationships; the table view lists them' })
  const props = element('dl', { class: 'lc-props nam-props' })
  target.append(box, props)
  const view = createGraphView(box, graph, { onSelect: (item) => renderProperties(props, item) })
  addZoom(box, view)
  return view
}

function enhance (block, index) {
  const listing = block.querySelector('.listingblock')
  const code = listing && listing.querySelector('pre')
  if (!code) return
  const original = code.textContent.replace(/\s+$/, '')
  const recorded = block.querySelectorAll('.live-cypher-recorded')

  const panel = element('div', { class: 'lc-panel nam-panel' })
  const id = 'lc-editor-' + index
  const label = element('label', { class: 'lc-label nam-label', for: id }, 'Cypher, editable. Runs in your browser on the sample graph; nothing is sent anywhere. Ctrl+Enter or ⌘+Enter runs it.')
  const editor = element('textarea', { id, class: 'lc-editor nam-editor', spellcheck: 'false', rows: String(Math.min(14, original.split('\n').length + 1)) })
  editor.value = original
  const actions = element('div', { class: 'lc-actions nam-actions' })
  const run = element('button', { type: 'button', class: 'lc-run nam-primary' }, 'Run')
  const restore = element('button', { type: 'button' }, 'Restore query')
  const reset = element('button', { type: 'button' }, 'Reset sample graph')
  const status = element('span', { class: 'lc-status nam-status', role: 'status', 'aria-live': 'polite' })
  actions.append(run, restore, reset, status)
  const views = element('div', { class: 'lc-views', hidden: '' })
  const graphButton = element('button', { type: 'button', 'aria-pressed': 'true' }, 'Graph')
  const tableButton = element('button', { type: 'button', 'aria-pressed': 'false' }, 'Table')
  views.append(graphButton, tableButton)
  const result = element('div', { class: 'lc-result' })
  panel.append(label, editor, actions, views, result)
  listing.replaceWith(panel)

  let view = null
  let last = null
  let showing = 'graph'

  const show = async () => {
    if (view) { view.destroy(); view = null }
    result.replaceChildren()
    const graph = toGraph(last)
    const drawable = graph.nodes.length > 0
    views.hidden = !drawable
    graphButton.setAttribute('aria-pressed', String(drawable && showing === 'graph'))
    tableButton.setAttribute('aria-pressed', String(!drawable || showing === 'table'))
    if (drawable && showing === 'graph') {
      try {
        view = await renderGraph(result, graph)
        if (graph.undrawn) result.append(element('p', { class: 'lc-note nam-note' }, graph.undrawn + ' relationships are not drawn: return both of their nodes to draw them.'))
        return
      } catch (error) {
        result.replaceChildren(element('p', { class: 'lc-note nam-note' }, 'The graph view is unavailable here (' + error.message + '); showing the table.'))
      }
    }
    result.append(renderTable(last, MAX_ROWS))
  }

  const execute = async () => {
    run.disabled = true
    status.textContent = engine.ready ? 'Running…' : 'Loading the graph engine…'
    try {
      const envelope = await engine.run(editor.value)
      recorded.forEach((node) => { node.hidden = true })
      if (envelope.error) {
        result.replaceChildren(element('pre', { class: 'lc-error nam-error' }, envelope.error))
        views.hidden = true
        status.textContent = 'The query failed.'
      } else {
        last = envelope
        const rows = (envelope.rows || []).length
        status.textContent = rows + (rows === 1 ? ' row' : ' rows') + ' in ' + envelope.elapsed_ms.toFixed(1) + ' ms'
        await show()
      }
    } catch (error) {
      result.replaceChildren(element('pre', { class: 'lc-error nam-error' }, error.message))
      status.textContent = ''
    } finally {
      run.disabled = false
    }
  }

  run.onclick = execute
  editor.addEventListener('focus', () => { engine.start().catch(() => {}) }, { once: true })
  editor.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); execute() }
  })
  restore.onclick = () => { editor.value = original; editor.focus() }
  reset.onclick = async () => {
    status.textContent = 'Reloading the sample graph…'
    try {
      await engine.reset()
      status.textContent = 'The sample graph is reloaded.'
    } catch (error) {
      status.textContent = error.message
    }
  }
  graphButton.onclick = () => { showing = 'graph'; if (last) show() }
  tableButton.onclick = () => { showing = 'table'; if (last) show() }
}

function main () {
  const blocks = document.querySelectorAll('.live-cypher')
  if (!blocks.length) return
  if (!canRun()) {
    blocks.forEach((block) => block.prepend(element('p', { class: 'lc-note nam-note' }, 'This browser cannot run the live query (it needs WebAssembly and Web Workers); the result below was recorded when the page was built.')))
    return
  }
  addBaseStyle()
  addStyle('live-cypher', STYLE)
  blocks.forEach(enhance)
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', main)
else main()
