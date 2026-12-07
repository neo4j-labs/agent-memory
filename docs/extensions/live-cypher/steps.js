'use strict'
// Step-through blocks: a file of Cypher steps, each started by a marker line,
//
//   // step: Alice's budget becomes a fact
//   MATCH (e:Entity {name: 'Alice'}) CREATE (e)<-[:ABOUT]-(:Statement:Fact {text: '...'})
//
//   // step remember.py: remember() stores the conversation and its four messages
//   CREATE ...
//
// and what each step adds to the graph. A marker naming a script (`step remember.py:`) says the
// step's statements are recorded from that script, beside the step file, by
// docs/tools/record_steps.py; such statements are not shown to the reader, since they are not
// what the library ran, only what it left. A marker with no script holds Cypher written by hand,
// which the reader sees. Lines before the first marker are comments.
//
// The build runs the steps in order, on an empty database or (`graph=sample`) on the sample
// graph, and records for each what it created, deleted and returned: the block's fallback, and
// the counts the browser check holds the live block to.

const { countPhrase, openDb, tally, primaryLabel } = require('./common.js')
const { toGraph } = require('../../ui/src/result.js')

const MARKER = /^\/\/ step(?: ([A-Za-z0-9_./-]+\.py))?: (.+)$/

function parse (text) {
  const steps = []
  for (const line of text.split('\n')) {
    const match = MARKER.exec(line.trim())
    if (match) {
      steps.push({ script: match[1] || null, caption: match[2].trim(), lines: [] })
    } else if (steps.length) {
      steps[steps.length - 1].lines.push(line)
    }
  }
  if (!steps.length) throw new Error('no step: a step starts with a line `// step: <caption>`')
  const recorded = steps.filter((s) => s.script).length
  if (recorded && recorded !== steps.length) throw new Error('either every step names a script or none does')
  return steps.map((s) => ({ script: s.script, caption: s.caption, cypher: s.lines.join('\n').trim() }))
}

function ids (db) {
  const nodes = JSON.parse(db.execute('MATCH (n) RETURN id(n) AS id, labels(n) AS labels', null)).rows
  const rels = JSON.parse(db.execute('MATCH ()-[r]->() RETURN id(r) AS id, type(r) AS type', null)).rows
  return { nodes: new Map(nodes.map((r) => [r.id, r.labels])), rels: new Map(rels.map((r) => [r.id, r.type])) }
}

// Each step with what it did: { caption, cypher, show, error, added, removed, returned }.
function record (engine, steps, seed) {
  const db = openDb(engine, seed)
  try {
    return steps.map((step) => {
      const before = ids(db)
      const envelopes = step.cypher ? db.executeScript(step.cypher, null).map((t) => JSON.parse(t)) : []
      const failed = envelopes.find((e) => e.error)
      const after = ids(db)
      const created = [...after.nodes].filter(([id]) => !before.nodes.has(id))
      const createdRels = [...after.rels].filter(([id]) => !before.rels.has(id))
      const returned = toGraph({ rows: envelopes.flatMap((e) => e.rows || []) })
      return {
        caption: step.caption,
        cypher: step.cypher,
        show: !step.script,
        error: failed ? failed.error : null,
        added: {
          nodes: tally(created, ([, labels]) => primaryLabel(labels)),
          relationships: tally(createdRels, ([, type]) => type),
        },
        removed: {
          nodes: [...before.nodes.keys()].filter((id) => !after.nodes.has(id)).length,
          relationships: [...before.rels.keys()].filter((id) => !after.rels.has(id)).length,
        },
        returned: { nodes: returned.nodes.length, relationships: returned.relationships.length },
      }
    })
  } finally {
    db.free()
  }
}

// One sentence on what a recorded step did to the graph.
function summary (step) {
  const parts = []
  const nodes = countPhrase(step.added.nodes, 'node', 'nodes')
  const rels = countPhrase(step.added.relationships, 'relationship', 'relationships')
  if (nodes || rels) parts.push('added ' + [nodes, rels].filter(Boolean).join('; '))
  if (step.removed.nodes || step.removed.relationships) {
    parts.push(`removed ${step.removed.nodes} nodes and ${step.removed.relationships} relationships`)
  }
  if (step.returned.nodes || step.returned.relationships) {
    parts.push(`returned ${step.returned.nodes} nodes and ${step.returned.relationships} relationships`)
  }
  const text = parts.join('; ') || 'nothing added or removed'
  return text.charAt(0).toUpperCase() + text.slice(1) + '.'
}

module.exports = { parse, record, summary, MARKER }
