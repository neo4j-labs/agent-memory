'use strict'
// What the block macros of this extension share: running Cypher on the sample graph with the
// engine the browser uses, writing text into AsciiDoc so that nothing in it is interpreted,
// and handing data and a script to a block's browser side.

const { toGraph } = require('../../ui/src/result.js')
const { primaryLabel } = require('../../ui/src/palette.js')

// A table cell, or a run of text, that shows `text` as it is: no AsciiDoc markup in it is
// interpreted.
function cell (text) {
  text = String(text)
  // A trailing backslash would escape the macro's closing bracket: a space after it keeps it shown.
  const safe = text.endsWith('\\') ? text + ' ' : text
  return text ? `pass:c[${safe.replace(/\]/g, '\\]').replace(/\|/g, '\\|')}]` : ''
}

// Lines of a passthrough holding `data` as JSON for the block's script. `<`, `>`, `&` and the
// two line separators JavaScript treats as line ends are escaped, so no value can close the
// script element or be read as markup.
function dataLines (data) {
  const json = JSON.stringify(data)
    .replace(/</g, '\\u003c').replace(/>/g, '\\u003e').replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029')
  return ['++++', `<script type="application/json" class="nam-data">${json}</script>`, '++++', '']
}

// The <script> of a component, once per page.
function scriptLines (doc, file, published, name) {
  const attribute = `nam-script-${name}`
  const script = published && published.get(name)
  if (!script || doc.hasAttribute(attribute)) return []
  doc.setAttribute(attribute, '')
  return ['++++', `<script type="module" src="${file.out.rootPath}${script.pub.url}"></script>`, '++++', '']
}

// A new in-memory database: empty, or holding the sample graph.
function openDb (engine, seed) {
  const db = new engine.RelateDb()
  if (seed) {
    const failed = db.executeScript(seed, null).map((text) => JSON.parse(text)).find((e) => e.error)
    if (failed) {
      db.free()
      throw new Error(`the sample graph did not load: ${failed.error}`)
    }
  }
  return db
}

function rows (db, query) {
  const envelope = JSON.parse(db.execute(query, null))
  if (envelope.error) throw new Error(`${query}: ${envelope.error}`)
  return envelope.rows
}

// Every node and relationship of a database, as result.js's toGraph gives them.
function wholeGraph (db) {
  const nodes = JSON.parse(db.execute('MATCH (n) RETURN n', null))
  const rels = JSON.parse(db.execute('MATCH ()-[r]->() RETURN r', null))
  return toGraph({ rows: [...nodes.rows, ...rels.rows] })
}

// "1 Conversation node, 4 Message nodes and 1 PipelineMeta node"
function countPhrase (counts, one, many) {
  const parts = Object.keys(counts).sort().map((key) => `${counts[key]} ${key} ${counts[key] === 1 ? one : many}`)
  if (parts.length < 2) return parts.join('')
  return parts.slice(0, -1).join(', ') + ' and ' + parts[parts.length - 1]
}

function tally (items, key) {
  const counts = {}
  for (const item of items) {
    const name = key(item)
    counts[name] = (counts[name] || 0) + 1
  }
  return counts
}

module.exports = { cell, dataLines, scriptLines, openDb, rows, wholeGraph, countPhrase, tally, primaryLabel }
