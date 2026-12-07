// What the components share in the page: making elements, their styles, the property panel,
// the result table and the colour of a label. Every value from a query or from the graph is
// put into the page as text (textContent), never as HTML.
import { toTable } from './result.js'

export function element (tag, attrs, text) {
  const node = document.createElement(tag)
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value !== undefined && value !== null && value !== false) node.setAttribute(key, value === true ? '' : value)
  }
  if (text !== undefined) node.textContent = text
  return node
}

const BASE_STYLE = `
.nam-panel{margin:.5rem 0 1.25rem;border:1px solid #d5dde5;border-radius:6px;padding:.75rem;background:#fbfcfd}
.nam-label{display:block;font-size:.8rem;color:#535b66;margin-bottom:.25rem}
.nam-editor{box-sizing:border-box;width:100%;font-family:"Fira Code","Roboto Mono",ui-monospace,monospace;font-size:.85rem;line-height:1.45;padding:.5rem;border:1px solid #c3ccd6;border-radius:4px;background:#fff;color:#1a1f24;resize:vertical}
.nam-actions{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center;margin:.5rem 0}
.nam-panel button,.nam-panel select{font:inherit;font-size:.85rem;padding:.3rem .8rem;border-radius:4px;border:1px solid #c3ccd6;background:#fff;color:#1a1f24;cursor:pointer}
.nam-panel button.nam-primary{background:#018bff;border-color:#018bff;color:#fff}
.nam-panel button:disabled{opacity:.6;cursor:default}
.nam-panel button:focus-visible,.nam-panel select:focus-visible,.nam-editor:focus-visible{outline:2px solid #018bff;outline-offset:2px}
.nam-status{font-size:.8rem;color:#535b66}
.nam-graph{position:relative;height:360px;border:1px solid #d5dde5;border-radius:4px;background:#fff}
.nam-zoom{position:absolute;right:.5rem;top:.5rem;display:flex;gap:.25rem;z-index:1}
.nam-zoom button{padding:.1rem .5rem}
.nam-props{font-size:.8rem;margin:.5rem 0 0;color:#1a1f24}
.nam-props dt{font-weight:600;margin-top:.25rem}
.nam-props dd{margin:0 0 0 1rem;word-break:break-word;white-space:pre-wrap}
.nam-table-wrap{overflow-x:auto}
.nam-table{border-collapse:collapse;font-size:.8rem;width:100%}
.nam-table th,.nam-table td{border:1px solid #d5dde5;padding:.25rem .5rem;text-align:left;vertical-align:top;font-family:"Roboto Mono",ui-monospace,monospace;white-space:pre-wrap;word-break:break-word}
.nam-table th{background:#f2f5f8}
.nam-error{color:#b3261e;white-space:pre-wrap;font-size:.8rem;margin:.25rem 0}
.nam-note{font-size:.8rem;color:#535b66;margin:.25rem 0}
.nam-panel [hidden]{display:none!important}
.nam-key{list-style:none;margin:.25rem 0 .5rem;padding:0;display:flex;flex-wrap:wrap;gap:.25rem .9rem;font-size:.8rem}
.nam-key li{margin:0;list-style:none}
.nam-key li::before,.nam-key li::marker{content:none}
.nam-swatch{display:inline-block;width:.8rem;height:.8rem;border-radius:50%;border:1px solid rgba(0,0,0,.25);vertical-align:-1px;margin-right:.35rem}
`
const added = new Set()

export function addStyle (name, css) {
  if (added.has(name)) return
  added.add(name)
  document.head.append(element('style', { 'data-nam-style': name }, css))
}

export function addBaseStyle () {
  addStyle('base', BASE_STYLE)
}

// The data a block's build left for its script: the JSON in its <script type="application/json">.
export function blockData (block) {
  const holder = block.querySelector('script.nam-data[type="application/json"]')
  return holder ? JSON.parse(holder.textContent) : null
}

// The labels and properties of a node or relationship of a graph (result.js's toGraph), as a
// description list. `item` null empties the panel and shows `empty`.
export function renderProperties (target, item, empty) {
  target.replaceChildren()
  if (!item) {
    if (empty) target.append(element('dt', { class: 'nam-note' }, empty))
    return
  }
  const heading = item.labels ? item.labels.map((l) => ':' + l).join('') : '[:' + item.type + ']'
  target.append(element('dt', {}, heading))
  const keys = Object.keys(item.properties || {}).sort()
  if (!keys.length) target.append(element('dd', {}, '(no properties)'))
  for (const key of keys) {
    target.append(element('dt', {}, key))
    const value = item.properties[key]
    target.append(element('dd', {}, typeof value === 'string' ? value : JSON.stringify(value)))
  }
}

export function renderTable (envelope, maxRows) {
  const table = toTable(envelope, maxRows)
  const wrap = element('div', { class: 'nam-table-wrap' })
  if (!table.columns.length) {
    const stats = envelope.stats || {}
    const changes = Object.entries(stats).filter(([, n]) => n).map(([k, n]) => k.replace(/_/g, ' ') + ': ' + n)
    wrap.append(element('p', { class: 'nam-note' }, changes.length ? changes.join(', ') : '(no rows)'))
    return wrap
  }
  const t = element('table', { class: 'nam-table' })
  const head = t.createTHead().insertRow()
  for (const column of table.columns) head.append(element('th', { scope: 'col' }, column))
  const body = t.createTBody()
  for (const row of table.rows) {
    const tr = body.insertRow()
    for (const cell of row) tr.append(element('td', {}, cell))
  }
  wrap.append(t)
  if (table.total > table.rows.length) {
    wrap.append(element('p', { class: 'nam-note' }, 'Showing ' + table.rows.length + ' of ' + table.total + ' rows.'))
  }
  return wrap
}

// A key to the colours of a drawing: each kind named beside its colour, so that no information is
// carried by colour alone.
export function colourKey (kinds, colourOf, caption) {
  const list = element('ul', { class: 'nam-key', 'aria-label': caption || 'Colours of the kinds of node' })
  for (const kind of kinds) {
    const item = element('li')
    item.append(element('span', { class: 'nam-swatch', style: 'background:' + colourOf(kind), 'aria-hidden': 'true' }), document.createTextNode(kind))
    list.append(item)
  }
  return list
}

// Zoom and fit buttons over a graph view.
export function addZoom (box, view) {
  const zoom = element('div', { class: 'nam-zoom' })
  const zoomIn = element('button', { type: 'button', 'aria-label': 'Zoom in' }, '+')
  const zoomOut = element('button', { type: 'button', 'aria-label': 'Zoom out' }, '−')
  const fit = element('button', { type: 'button', 'aria-label': 'Fit the graph' }, 'Fit')
  zoomIn.onclick = () => view.zoom(1.25)
  zoomOut.onclick = () => view.zoom(0.8)
  fit.onclick = () => view.fit()
  zoom.append(zoomIn, zoomOut, fit)
  box.append(zoom)
}

const BASE = new URL('.', import.meta.url)
let graphModule = null

// The graph view module (graph-nvl.js), loaded on first use: the only module that knows NVL.
export async function graphView () {
  if (!graphModule) graphModule = await import(new URL('graph-nvl.js', BASE).href)
  return graphModule
}
