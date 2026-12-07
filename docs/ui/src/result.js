'use strict'
// Turns a Relate result envelope (the JSON `execute` returns: columns, rows, error) into
// what a live Cypher block shows: a table of formatted cells, and the nodes and
// relationships for a graph drawing. Shared by the browser component and by the build,
// which records each block's result with the same formatting, so a recorded result and a
// live one look the same.

const MAX_STRING = 80
const MAX_LIST = 8
const CAPTION_KEYS = ['name', 'task', 'chosen', 'toolName', 'actionTaken', 'text', 'content', 'category', 'id']

function isNode (value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value) && value.kind === 'node' && Array.isArray(value.labels)
}

function isRelationship (value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value) && value.kind === 'relationship' && typeof value.type === 'string'
}

function clip (text, max) {
  return text.length > max ? text.slice(0, max - 1) + '…' : text
}

function formatProperties (properties) {
  const keys = Object.keys(properties || {}).sort()
  if (!keys.length) return ''
  return ' {' + keys.map((key) => key + ': ' + formatValue(properties[key], true)).join(', ') + '}'
}

// One value as text, close to Cypher's literal syntax. Top-level strings are shown
// without quotes; strings inside lists, maps, nodes and relationships are quoted.
function formatValue (value, nested) {
  if (value === null || value === undefined) return 'null'
  if (typeof value === 'string') {
    const text = clip(value.replace(/\r?\n/g, '\\n'), MAX_STRING)
    return nested ? JSON.stringify(text) : text
  }
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  if (isNode(value)) return '(' + value.labels.map((l) => ':' + l).join('') + formatProperties(value.properties) + ')'
  if (isRelationship(value)) return '[:' + value.type + formatProperties(value.properties) + ']'
  if (Array.isArray(value)) {
    if (value.length && value.every((item) => isNode(item) || isRelationship(item))) {
      return value.map((item) => formatValue(item, true)).join(isRelationship(value[0]) ? '' : '-')
    }
    const shown = value.slice(0, MAX_LIST).map((item) => formatValue(item, true))
    if (value.length > MAX_LIST) shown.push('… ' + (value.length - MAX_LIST) + ' more')
    return '[' + shown.join(', ') + ']'
  }
  if (typeof value === 'object') {
    return '{' + Object.keys(value).map((key) => key + ': ' + formatValue(value[key], true)).join(', ') + '}'
  }
  return String(value)
}

// A path comes back as a list alternating node, relationship, node; render it with arrows.
function formatCell (value) {
  if (Array.isArray(value) && value.length >= 3 && isNode(value[0]) && isRelationship(value[1])) {
    let text = formatValue(value[0], true)
    for (let i = 1; i + 1 < value.length; i += 2) {
      const rel = value[i]
      const forward = rel.start_node === value[i - 1].id
      text += (forward ? '-' : '<-') + formatValue(rel, true) + (forward ? '->' : '-') + formatValue(value[i + 1], true)
    }
    return text
  }
  return formatValue(value, false)
}

function toTable (envelope, maxRows) {
  const columns = envelope.columns || []
  const rows = envelope.rows || []
  const limit = maxRows || rows.length
  return {
    columns,
    rows: rows.slice(0, limit).map((row) => columns.map((column) => formatCell(row[column]))),
    total: rows.length,
  }
}

function caption (node) {
  const props = node.properties || {}
  for (const key of CAPTION_KEYS) {
    if (typeof props[key] === 'string' && props[key]) return clip(props[key], 24)
  }
  return node.labels[0] || String(node.id)
}

// Every node and relationship anywhere in the rows (inside lists, maps and paths), each
// once. A relationship whose two nodes are not both in the result is counted, not drawn.
function toGraph (envelope) {
  const nodes = new Map()
  const rels = new Map()
  const visit = (value) => {
    if (isNode(value)) {
      if (!nodes.has(value.id)) nodes.set(value.id, value)
    } else if (isRelationship(value)) {
      if (!rels.has(value.id)) rels.set(value.id, value)
    } else if (Array.isArray(value)) {
      value.forEach(visit)
    } else if (value !== null && typeof value === 'object') {
      Object.values(value).forEach(visit)
    }
  }
  for (const row of envelope.rows || []) Object.values(row).forEach(visit)
  const drawn = [...rels.values()].filter((r) => nodes.has(r.start_node) && nodes.has(r.end_node))
  return {
    nodes: [...nodes.values()].map((n) => ({
      id: String(n.id), labels: n.labels, caption: caption(n), properties: n.properties || {},
    })),
    relationships: drawn.map((r) => ({
      id: String(r.id), type: r.type, from: String(r.start_node), to: String(r.end_node), properties: r.properties || {},
    })),
    undrawn: rels.size - drawn.length,
  }
}

module.exports = { formatValue, formatCell, toTable, toGraph }
