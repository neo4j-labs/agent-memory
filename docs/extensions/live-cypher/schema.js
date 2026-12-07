'use strict'
// The graph schema that schema diagrams draw.
//
// Its one source is the schema reference that tools/generate_schema_reference.py writes from
// the library's code: modules/ROOT/attachments/graph-schema.json, the file the schema reference
// page publishes (its shape is described there and in the generator). The playbook's `schema`
// key names it; the build fails when it is missing, so a diagram never shows a schema the code
// does not describe. tests/test_docs_schema_reference.py checks the file against the code and
// a real store; the browser check checks that the Playground's diagram draws what it marks
// `writtenByDefault`.
//
// A diagram draws one of two selections of it:
//
//   default   the labels and relationship types the library writes with its default
//             configuration (`writtenByDefault`): what a program that calls the library's
//             methods, with no write stage, analysis step or learn() on, finds in its store
//   written   every label and relationship type the library writes (`writtenByLibrary`),
//             with the features that are off by default
//
// Labels and types the schema declares but this library never writes are never drawn. A
// relationship type is drawn between each pair of labels its ends name, when both are drawn.
// The relationship types between entities named on `long_term.allowed_relations` are drawn as
// one arrow, named as Cypher names alternatives (`KNOWS|LOCATED_IN|...`).
//
// What the diagram's page script receives (ui/src/schema-diagram.js):
//
//   { "source": "...",
//     "labels": [ { "name": "Fact", "extends": ["Statement"], "description": "...",
//                   "properties": [ { "name": "text", "type": "STRING", "description": "..." } ] } ],
//     "relationships": [ { "type": "HAS_MESSAGE", "start": "Conversation", "end": "Message",
//                          "description": "...", "properties": [ ... ] } ] }

const fs = require('node:fs')

const SELECTIONS = {
  default: { flag: 'writtenByDefault', source: 'the graph schema reference: what the library writes with its default configuration' },
  written: { flag: 'writtenByLibrary', source: 'the graph schema reference: everything the library writes, with the features that are off by default' },
}

// Inline code marks are for the reference page; the diagram puts every value in as text.
const plain = (text) => String(text || '').replace(/`/g, '')

function property (p) {
  const when = p.always ? '' : ` Present ${plain(p.present)}.`
  return { name: p.name, ...(p.type ? { type: p.type } : {}), description: plain(p.about) + when }
}

function check (reference, where) {
  const fail = (what) => { throw new Error(`schema ${where}: ${what}`) }
  if (!reference || !Array.isArray(reference.labels) || !Array.isArray(reference.relationshipTypes)) {
    fail('needs the "labels" and "relationshipTypes" of tools/generate_schema_reference.py')
  }
  for (const item of [...reference.labels, ...reference.relationshipTypes]) {
    if (typeof item.name !== 'string' || typeof item.writtenByDefault !== 'boolean' || typeof item.writtenByLibrary !== 'boolean') {
      fail(`${item.name || 'an item'}: needs "name", "writtenByLibrary" and "writtenByDefault"`)
    }
  }
}

// The reference, as a diagram draws it with the selection named.
function select (reference, selection = 'default') {
  const chosen = SELECTIONS[selection]
  if (!chosen) throw new Error(`schema-diagram: show must be ${Object.keys(SELECTIONS).join(' or ')}, not ${selection}`)
  const labels = reference.labels.filter((l) => l[chosen.flag]).map((l) => ({
    name: l.name,
    ...(l.extends ? { extends: [l.extends] } : {}),
    description: plain(l.about),
    properties: l.properties.map(property),
  }))
  const drawn = new Set(labels.map((l) => l.name))
  const relationships = []
  const allowed = new Map() // "start|end" -> the allowed relation types drawn between them
  for (const rel of reference.relationshipTypes.filter((r) => r[chosen.flag])) {
    for (const end of rel.ends) {
      for (const start of end.from) {
        for (const stop of end.to) {
          if (!drawn.has(start) || !drawn.has(stop)) continue
          if (rel.configurable) {
            const key = `${start}|${stop}`
            if (!allowed.has(key)) allowed.set(key, { start, end: stop, types: [], rel })
            allowed.get(key).types.push(rel.name)
            continue
          }
          relationships.push({ type: rel.name, start, end: stop, description: plain(rel.about), properties: rel.properties.map(property) })
        }
      }
    }
  }
  for (const { start, end, types, rel } of allowed.values()) {
    relationships.push({
      type: types.join('|'), start, end, description: plain(rel.about), properties: rel.properties.map(property),
    })
  }
  relationships.sort((x, y) => `${x.type}|${x.start}|${x.end}`.localeCompare(`${y.type}|${y.start}|${y.end}`))
  return { source: chosen.source, labels, relationships }
}

function load (file) {
  if (!file || !fs.existsSync(file)) {
    throw new Error(`live-cypher: no graph schema at ${file}; the playbook's schema key must name ` +
      'modules/ROOT/attachments/graph-schema.json (run `uv run python docs/tools/generate_schema_reference.py`)')
  }
  const reference = JSON.parse(fs.readFileSync(file, 'utf8'))
  check(reference, file)
  return reference
}

// Only the labels named (and the relationships between two of them); every label when none is.
function only (schema, names) {
  if (!names || !names.length) return schema
  const keep = new Set(names)
  return {
    source: schema.source,
    labels: schema.labels.filter((l) => keep.has(l.name)),
    relationships: schema.relationships.filter((r) => keep.has(r.start) && keep.has(r.end)),
  }
}

module.exports = { load, select, only, SELECTIONS }
