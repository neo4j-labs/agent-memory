'use strict'
// Antora extension: the documentation's graph components over its sample graph.
//
// Block macros, each on a line of its own in a page:
//
//   live-cypher::example$cypher/some-query.cypher[]
//       the query and its result, recorded at build time; with JavaScript, an editor that runs
//       Cypher on the sample graph in the reader's browser (ui/src/live-cypher.js)
//   memory-explorer::[]
//       the whole sample graph: what it holds, recorded at build time; with JavaScript, a drawing
//       of it with a legend of kinds, a user's view, a property panel and a Cypher editor whose
//       results are highlighted (ui/src/explorer.js). Code blocks with the role `explorer-query`
//       on the same page get a button that runs them in the explorer; their query must run on
//       the sample graph, or the build fails.
//   schema-diagram::[]          (optionally show=written, labels="Conversation,Message")
//       the graph schema as tables; with JavaScript, a diagram of labels and relationship types
//       (ui/src/schema-diagram.js). It draws the schema reference generated from the code:
//       by default what the library writes with its default configuration, with show=written
//       everything it writes (schema.js)
//   step-through::example$<group>/<file>.cypher[]          (optionally graph=sample)
//       ordered steps and what each added, recorded at build time; with JavaScript, the reader
//       steps through them and sees each step's nodes and relationships appear (steps.js,
//       ui/src/step-through.js)
//
// Every block's static content, built here with the same engine the browser uses
// (@relate/relate-wasm, here in Node), is its fallback; the browser side, published with the
// site and referenced from the block itself, enhances it. A query or step that fails on the
// sample graph is reported as an error, which fails a build run with --log-failure-level=warn.
//
// Playbook keys (paths relative to the playbook):
//   sample_graph   the sample graph as one Cypher script (tools/export_sample_graph.py)
//   component_dir  the built browser files (ui/build.mjs)
//   schema         the graph schema reference as JSON, modules/ROOT/attachments/graph-schema.json
//                  (written by tools/generate_schema_reference.py; required: schema.js)
//
// Everything the blocks need is added to the component as attachments under live-cypher/, so
// the pages depend on no script of the UI bundle and build the same under any Antora UI.

const fs = require('node:fs')
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { toTable } = require('../../ui/src/result.js')
const { colourMap } = require('../../ui/src/palette.js')
const { cell, dataLines, scriptLines, openDb, wholeGraph, tally, primaryLabel } = require('./common.js')
const schemas = require('./schema.js')
const steps = require('./steps.js')

// The page scripts, one per kind of block; the build writes them and what they load.
const SCRIPTS = { 'live-cypher': 'live-cypher.js', 'memory-explorer': 'explorer.js', 'schema-diagram': 'schema-diagram.js', 'step-through': 'step-through.js' }
const REQUIRED = [...Object.values(SCRIPTS), 'engine-worker.js', 'graph-nvl.js', 'HierarchicalLayout.worker.js', 'relate_bg.wasm', 'NOTICES.txt']
const MACROS = Object.keys(SCRIPTS).map((name) => name + '::')
const RECORDED_ROWS = 25

module.exports.register = function ({ config, playbook }) {
  const logger = this.getLogger('live-cypher')
  const base = playbook.dir || process.cwd()
  const samplePath = path.resolve(base, config.sampleGraph || 'build/generated/sample-graph.cypher')
  const componentDir = path.resolve(base, config.componentDir || 'build/live-cypher')
  const schemaPath = path.resolve(base, config.schema || 'modules/ROOT/attachments/graph-schema.json')
  let seed = null
  let engine = null
  let sample = null // the sample graph, loaded once, read-only for the recorded results
  let schema = null
  let colours = null
  let summary = null

  this.once('beforeProcess', async ({ siteAsciiDocConfig }) => {
    if (!fs.existsSync(samplePath)) {
      throw new Error(`live-cypher: no sample graph at ${samplePath}; run \`npm run build\` in docs/, which writes it first`)
    }
    for (const name of REQUIRED) {
      if (!fs.existsSync(path.join(componentDir, name))) {
        throw new Error(`live-cypher: ${name} is not in ${componentDir}; run \`npm run build\` in docs/, which builds it first`)
      }
    }
    seed = fs.readFileSync(samplePath, 'utf8')
    const pkg = path.dirname(require.resolve('@relate/relate-wasm/relate_bg.wasm'))
    engine = await import(pathToFileURL(path.join(pkg, 'relate.js')).href)
    await engine.default({ module_or_path: fs.readFileSync(path.join(pkg, 'relate_bg.wasm')) })
    sample = openDb(engine, seed)
    schema = schemas.load(schemaPath)
    const graph = wholeGraph(sample)
    colours = colourMap([...schemas.select(schema, 'written').labels.map((l) => l.name), ...graph.nodes.map((n) => primaryLabel(n.labels))])
    summary = summarise(graph)
    siteAsciiDocConfig.extensions = [...(siteAsciiDocConfig.extensions || []), { register: registerBlocks }]
  })

  // Publish the browser files with every component version that has a block.
  const published = new Map() // component version key -> Map(block name -> published page script)
  this.once('contentClassified', ({ contentCatalog }) => {
    const versions = new Map()
    for (const page of contentCatalog.getPages()) {
      const text = page.contents && page.contents.toString()
      if (text && MACROS.some((macro) => text.includes(macro))) {
        versions.set(`${page.src.version}@${page.src.component}`, page.src)
      }
    }
    const files = fs.readdirSync(componentDir).filter((name) => !name.startsWith('.') && !name.endsWith('.map'))
    for (const [key, src] of versions) {
      // Publish the same ontology that ships in the Python wheel.
      contentCatalog.addFile({
        contents: fs.readFileSync(path.resolve(base, '../src/neo4j_agent_memory/schema/graph-ontology.json')),
        src: { component: src.component, version: src.version, module: 'ROOT', family: 'attachment', relative: 'graph-ontology.json' },
      })
      const scripts = new Map()
      const add = (name, contents) => {
        const file = contentCatalog.addFile({
          contents,
          src: {
            component: src.component, version: src.version, module: 'ROOT', family: 'attachment',
            relative: `live-cypher/${name}`,
          },
        })
        for (const [block, script] of Object.entries(SCRIPTS)) if (script === name) scripts.set(block, file)
      }
      for (const name of files) add(name, fs.readFileSync(path.join(componentDir, name)))
      add('sample-graph.cypher', Buffer.from(seed))
      published.set(key, scripts)
    }
  })

  this.once('sitePublished', () => { if (sample) sample.free() })

  // A query's result on a fresh copy of the sample graph, so that no query sees another's writes.
  function record (query) {
    const db = openDb(engine, seed)
    try {
      return JSON.parse(db.execute(query, null))
    } finally {
      db.free()
    }
  }

  function registerBlocks (registry, context) {
    const file = context.file
    const contentCatalog = context.contentCatalog
    const where = { file: file && file.src && { path: file.src.path } }
    const scripts = () => published.get(`${file.src.version}@${file.src.component}`)
    const example = (target, macro) => {
      const resource = contentCatalog.resolveResource(target, file.src, 'example', ['example'])
      if (!resource) logger.error(where, `${macro}: no example file ${target}`)
      return resource
    }
    const block = (processor, parent, role, lines) => {
      const made = processor.createBlock(parent, 'open', [], { role })
      processor.parseContent(made, lines)
      return made
    }

    registry.blockMacro('live-cypher', function () {
      this.process((parent, target, attrs) => {
        const resource = example(target, 'live-cypher')
        if (!resource) return this.createBlock(parent, 'paragraph', `Missing live Cypher example: ${target}`)
        const query = resource.contents.toString().replace(/\s+$/, '')
        const envelope = record(query)
        if (envelope.error) logger.error(where, `live-cypher: ${target} fails on the sample graph: ${envelope.error}`)
        const lines = scriptLines(parent.getDocument(), file, scripts(), 'live-cypher')
        lines.push('[source,cypher]', '----', ...query.split('\n'), '----', '')
        lines.push(...recordedResult(envelope, attrs.title))
        return block(this, parent, 'live-cypher', lines)
      })
    })

    registry.blockMacro('memory-explorer', function () {
      this.process((parent) => {
        const lines = scriptLines(parent.getDocument(), file, scripts(), 'memory-explorer')
        lines.push(...dataLines({ colours }))
        lines.push(...explorerFallback(summary))
        return block(this, parent, 'memory-explorer', lines)
      })
    })

    registry.blockMacro('schema-diagram', function () {
      this.process((parent, target, attrs) => {
        const names = attrs.labels ? String(attrs.labels).split(',').map((s) => s.trim()).filter(Boolean) : null
        const show = attrs.show ? String(attrs.show) : 'default'
        if (!schemas.SELECTIONS[show]) {
          logger.error(where, `schema-diagram: show must be ${Object.keys(schemas.SELECTIONS).join(' or ')}, not ${show}`)
          return block(this, parent, 'schema-diagram', [])
        }
        const selected = schemas.select(schema, show)
        const shown = schemas.only(selected, names)
        for (const name of names || []) {
          if (!selected.labels.some((l) => l.name === name)) logger.error(where, `schema-diagram: no label ${name} in ${selected.source}`)
        }
        const lines = scriptLines(parent.getDocument(), file, scripts(), 'schema-diagram')
        lines.push(...dataLines({ colours, schema: shown }))
        lines.push(...schemaFallback(shown))
        return block(this, parent, 'schema-diagram', lines)
      })
    })

    registry.blockMacro('step-through', function () {
      this.process((parent, target, attrs) => {
        const resource = example(target, 'step-through')
        if (!resource) return this.createBlock(parent, 'paragraph', `Missing step-through file: ${target}`)
        const graph = attrs.graph === 'sample' ? 'sample' : 'empty'
        let recorded
        try {
          recorded = steps.record(engine, steps.parse(resource.contents.toString()), graph === 'sample' ? seed : null)
        } catch (error) {
          logger.error(where, `step-through: ${target}: ${error.message}`)
          return this.createBlock(parent, 'paragraph', `Step-through file ${target} cannot be read.`)
        }
        recorded.forEach((step, i) => {
          if (step.error) logger.error(where, `step-through: ${target}, step ${i + 1}, fails: ${step.error}`)
        })
        const lines = scriptLines(parent.getDocument(), file, scripts(), 'step-through')
        lines.push(...dataLines({ colours, graph, steps: recorded }))
        lines.push(...stepsFallback(recorded, graph))
        return block(this, parent, 'step-through', lines)
      })
    })

    // A code block marked as an explorer query must run on the sample graph.
    registry.treeProcessor(function () {
      this.process((doc) => {
        for (const listing of doc.findBy({ context: 'listing' })) {
          if (!listing.hasRole('explorer-query')) continue
          const envelope = record(listing.getSource())
          if (envelope.error) logger.error(where, `explorer-query: a query fails on the sample graph: ${envelope.error}`)
        }
        return doc
      })
    })
  }
}

// What the sample graph holds: nodes by kind and by user, relationships by pattern.
function summarise (graph) {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]))
  const kinds = tally(graph.nodes, (n) => primaryLabel(n.labels))
  const labelSets = {}
  for (const n of graph.nodes) labelSets[primaryLabel(n.labels)] = n.labels.map((l) => ':' + l).join('')
  const users = tally(graph.nodes, (n) => typeof n.properties.userId === 'string' ? n.properties.userId : '')
  const patterns = tally(graph.relationships, (r) =>
    `${primaryLabel(byId.get(r.from).labels)}|${r.type}|${primaryLabel(byId.get(r.to).labels)}`)
  return { nodes: graph.nodes.length, relationships: graph.relationships.length, kinds, labelSets, users, patterns }
}

function explorerFallback (s) {
  const lines = ['[.memory-explorer-recorded]',
    `The sample graph when this page was built: ${s.nodes} nodes and ${s.relationships} relationships. ` +
    'Its nodes by kind (most specific label), by the user whose `userId` they carry, and its relationships by pattern:', '']
  lines.push('[.memory-explorer-recorded%header,cols="2,3,1"]', '|===', '|Kind |Labels |Nodes')
  for (const kind of Object.keys(s.kinds).sort()) lines.push('', `|${cell(kind)}`, `|${cell(s.labelSets[kind])}`, `|${s.kinds[kind]}`)
  lines.push('|===', '')
  lines.push('[.memory-explorer-recorded%header,cols="3,1"]', '|===', '|`userId` |Nodes')
  for (const user of Object.keys(s.users).sort()) lines.push('', `|${user ? cell(user) : 'none'}`, `|${s.users[user]}`)
  lines.push('|===', '')
  lines.push('[.memory-explorer-recorded%header,cols="2,2,2,1"]', '|===', '|From |Relationship |To |Count')
  for (const key of Object.keys(s.patterns).sort()) {
    const [from, type, to] = key.split('|')
    lines.push('', `|${cell(from)}`, `|${cell(type)}`, `|${cell(to)}`, `|${s.patterns[key]}`)
  }
  lines.push('|===')
  return lines
}

function propertyList (props) {
  return props.map((p) => p.type ? `${p.name} (${p.type})` : p.name).join(', ')
}

function schemaFallback (schema) {
  const lines = ['[.schema-diagram-recorded%header,cols="1,1,3"]', `.Node labels (${schema.source})`, '|===', '|Label |Also labelled |Properties']
  for (const l of schema.labels) {
    lines.push('', `|${cell(l.name)}`, `|${cell((l.extends || []).join(', '))}`, `|${cell(propertyList(l.properties))}`)
  }
  lines.push('|===', '')
  if (!schema.relationships.length) return lines
  lines.push('[.schema-diagram-recorded%header,cols="1,1,1,2"]', '.Relationship types', '|===', '|From |Type |To |Properties')
  for (const r of schema.relationships) {
    lines.push('', `|${cell(r.start)}`, `|${cell(r.type)}`, `|${cell(r.end)}`, `|${cell(propertyList(r.properties))}`)
  }
  lines.push('|===')
  return lines
}

function stepsFallback (recorded, graph) {
  const start = graph === 'sample' ? 'on the sample graph' : 'on an empty graph'
  const lines = ['[.step-through-recorded%header,cols="1,4,4"]', `.The steps, run ${start} when this page was built`,
    '|===', '|Step |What happens |What it did to the graph']
  recorded.forEach((step, i) => {
    lines.push('', `|${i + 1}`, `|${cell(step.caption)}`, `|${cell(step.error ? 'Failed: ' + step.error : steps.summary(step))}`)
  })
  lines.push('|===')
  return lines
}

function recordedResult (envelope, title) {
  const lead = title ? `${title}: result` : 'Result'
  if (envelope.error) {
    return ['[.live-cypher-recorded]', `${lead} when this page was built: an error.`, '',
      '[.live-cypher-recorded]', '....', envelope.error, '....']
  }
  const table = toTable(envelope, RECORDED_ROWS)
  if (!table.columns.length || !table.rows.length) {
    return ['[.live-cypher-recorded]', `${lead} on the sample graph when this page was built: no rows.`]
  }
  const shown = table.total > table.rows.length ? ` (the first ${table.rows.length} of ${table.total} rows)` : ''
  const lines = ['[.live-cypher-recorded]', `${lead} on the sample graph when this page was built${shown}:`, '',
    `[.live-cypher-recorded%header,cols="${table.columns.length}*1m"]`, '|===',
    table.columns.map((c) => `|${cell(c)}`).join(' ')]
  for (const row of table.rows) lines.push('', ...row.map((c) => `|${cell(c)}`))
  lines.push('|===')
  return lines
}
