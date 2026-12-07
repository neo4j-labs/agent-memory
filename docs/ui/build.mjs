// Builds the browser side of the documentation's graph components into build/live-cypher/:
//
//   live-cypher.js      the page script of live Cypher blocks (editor, table, graph view switch)
//   explorer.js         the page script of the memory graph explorer
//   schema-diagram.js   the page script of schema diagrams
//   step-through.js     the page script of step-through blocks
//   chunk-*.js          code the page scripts share (above all engine.js, so that every
//                       component of a page uses one engine)
//   engine-worker.js    the Web Worker that runs the engine
//   graph-nvl.js        the graph view, drawn with NVL; loaded only when something is drawn
//   HierarchicalLayout.worker.js   a worker NVL starts beside graph-nvl.js
//   relate_bg.wasm      the engine, @relate/relate-wasm
//   NOTICES.txt         the licence of every package whose code is in the files above
//
// The Antora extension in extensions/live-cypher publishes every file here beside the pages
// and records each block's static content at build time; build/generated/sample-graph.cypher,
// written by tools/export_sample_graph.py, is published with them.
//
// NOTICES.txt is complete or the build fails. Every package with code in the bundles is found
// from esbuild's record of what it bundled, and, because NVL's distributed file has its own
// dependencies built in, every dependency of those, transitively, as installed. Each must be
// installed (a package missing from node_modules fails the build, since its licence cannot be
// read) and must carry a licence text: its own licence file; or a reviewed text kept in
// ui/licences/<name>@<version>.txt, for a package that ships none (the file says where the text
// comes from); or, for a package that declares Apache-2.0 or MIT and ships no file, that
// licence's standard text. Anything else fails the build, and so does a NOTICES.txt without
// NVL's licence.
import { build } from 'esbuild'
import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { dirname, join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const docs = dirname(dirname(fileURLToPath(import.meta.url)))
const out = join(docs, 'build', 'live-cypher')
const modules = join(docs, 'node_modules')
const reviewed = join(docs, 'ui', 'licences')
const src = (name) => join(docs, 'ui/src', name)

// Packages whose licence must be in the notices whatever esbuild reports.
const REQUIRED = ['@neo4j-nvl/base', '@neo4j-nvl/layout-workers', '@relate/relate-wasm']

await rm(out, { recursive: true, force: true })
await mkdir(out, { recursive: true })
const options = {
  metafile: true,
  bundle: true,
  format: 'esm',
  target: 'es2020',
  minify: true,
  legalComments: 'eof',
  // NVL declares the Neo4j driver as a peer for one helper this site does not use.
  external: ['neo4j-driver'],
  logLevel: 'warning',
  outdir: out,
}
// The page scripts share their chunks; the workers and the graph view are separate entries
// with stable names, since they are loaded by URL.
const pages = await build({
  ...options,
  splitting: true,
  chunkNames: 'chunk-[hash]',
  entryPoints: {
    'live-cypher': src('live-cypher.js'),
    explorer: src('explorer.js'),
    'schema-diagram': src('schema-diagram.js'),
    'step-through': src('step-through.js'),
  },
})
const loose = await build({
  ...options,
  entryPoints: {
    'engine-worker': src('engine-worker.js'),
    'graph-nvl': src('graph-nvl.js'),
    // NVL starts this worker beside its own module, for its hierarchical layout.
    'HierarchicalLayout.worker': join(modules, '@neo4j-nvl/layout-workers/lib/hierarchical-layout/HierarchicalLayout.worker.js'),
  },
})
await copyFile(join(modules, '@relate/relate-wasm/relate_bg.wasm'), join(out, 'relate_bg.wasm'))

const failures = []
const exists = (path) => stat(path).then(() => true, () => false)

// Where a package is installed, as Node would resolve it from `from` (a package directory).
async function locate (name, from) {
  for (let dir = from; ; dir = dirname(dir)) {
    const candidate = join(dir, 'node_modules', name)
    if (await exists(join(candidate, 'package.json'))) return candidate
    if (dir === docs || dirname(dir) === dir) return null
  }
}

const found = new Map() // package directory -> name
for (const input of [...Object.keys(pages.metafile.inputs), ...Object.keys(loose.metafile.inputs)]) {
  const parts = relative(modules, join(docs, input)).split(sep)
  if (parts[0] === '..' || parts.length < 2) continue
  // The innermost node_modules segment names the package (nested installs included).
  const at = parts.lastIndexOf('node_modules')
  const rest = at >= 0 ? parts.slice(at + 1) : parts
  const name = rest[0].startsWith('@') ? `${rest[0]}/${rest[1]}` : rest[0]
  const dir = join(modules, ...(at >= 0 ? parts.slice(0, at + 1) : []), ...name.split('/'))
  found.set(dir, name)
}
for (const name of REQUIRED) {
  const dir = await locate(name, docs)
  if (!dir) failures.push(`${name} is not installed: run \`npm ci\` in docs/`)
  else found.set(dir, name)
}
// Every dependency, transitively (a Map iterates the entries added while it runs).
for (const [dir, name] of found) {
  const pkg = JSON.parse(await readFile(join(dir, 'package.json'), 'utf8'))
  for (const dep of Object.keys(pkg.dependencies || {})) {
    const where = await locate(dep, dir)
    if (!where) failures.push(`${dep}, a dependency of ${name}, is not installed, so its licence cannot be read: run \`npm ci\` in docs/`)
    else if (!found.has(where)) found.set(where, dep)
  }
}

const MIT = `MIT License

Copyright (c) <holder>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.`
// The Apache License 2.0 text, from playwright-core (a dependency of this build), which ships it verbatim.
const apacheFile = join(modules, 'playwright-core', 'LICENSE')
const apache = (await exists(apacheFile)) ? await readFile(apacheFile, 'utf8') : null

const sections = new Map()
const ownFiles = new Set(await readdir(reviewed).catch(() => []))
const used = new Set()
for (const [dir, name] of found) {
  const pkg = JSON.parse(await readFile(join(dir, 'package.json'), 'utf8'))
  const key = `${name}@${pkg.version}`
  if (sections.has(key)) continue
  const file = (await readdir(dir)).find((f) => /^(licen[cs]e|copying)(\.|$)/i.test(f))
  const kept = `${name.replace('/', '__')}@${pkg.version}.txt`
  let text = null
  if (file) {
    text = await readFile(join(dir, file), 'utf8')
  } else if (ownFiles.has(kept)) {
    text = await readFile(join(reviewed, kept), 'utf8')
    used.add(kept)
  } else if (pkg.license === 'Apache-2.0' && apache) {
    text = `Licensed under Apache-2.0 (the package ships no licence file):\n\n${apache}`
  } else if (pkg.license === 'MIT') {
    const author = typeof pkg.author === 'string' ? pkg.author : (pkg.author && pkg.author.name) || `the authors of ${name}`
    text = `Licensed under MIT (the package ships no licence file):\n\n${MIT.replace('<holder>', author)}`
  }
  if (!text || !text.trim()) {
    failures.push(`${key} declares "${pkg.license || 'no licence'}" and ships no licence text: add a reviewed text as docs/ui/licences/${kept}, saying where it comes from, or drop the package`)
    continue
  }
  const head = `${key} (${pkg.license || 'see below'})`
  sections.set(key, `${head}\n${'-'.repeat(head.length)}\n${text.trim()}\n`)
}
for (const name of REQUIRED) {
  if (![...sections.keys()].some((key) => key.startsWith(name + '@'))) failures.push(`NOTICES.txt has no licence text for ${name}`)
}
for (const file of ownFiles) {
  if (file.endsWith('.txt') && !used.has(file)) console.warn(`live-cypher: docs/ui/licences/${file} is for no bundled package; remove it`)
}
if (failures.length) {
  console.error('live-cypher: the licence notices are incomplete:\n  ' + failures.join('\n  '))
  process.exit(1)
}

const keys = [...sections.keys()].sort()
await writeFile(join(out, 'NOTICES.txt'),
  `The graph components of this site contain code from the following ${keys.length} packages.\n\n` + keys.map((k) => sections.get(k)).join('\n'))

const files = (await readdir(out)).sort()
const sizes = []
for (const name of files) sizes.push(`${name} ${((await stat(join(out, name))).size / 1024).toFixed(1)} KiB`)
console.log(`live-cypher: built ${out} (${keys.length} packages in NOTICES.txt)\n  ${sizes.join('\n  ')}`)
