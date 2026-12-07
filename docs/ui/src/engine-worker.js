// The graph engine of a page, in a Web Worker: Relate compiled to WebAssembly, holding named
// in-memory databases (`sample`, the documentation's sample graph, and any a component opens).
// Nothing leaves the page: the worker fetches only the engine and the sample graph, from the
// site itself, and answers the page's messages. A statement cannot be interrupted inside the
// engine (the browser build has no statement timeout), so the page bounds a request by
// terminating this worker (engine.js).
import init, { RelateDb } from '@relate/relate-wasm'
import { isWasmTrap } from '@relate/relate-wasm/trap.js'

const databases = new Map()
let seed = null

function seeded () {
  const db = new RelateDb()
  const envelopes = db.executeScript(seed, null).map((text) => JSON.parse(text))
  const failed = envelopes.find((e) => e.error)
  if (failed) {
    db.free()
    throw new Error('the sample graph did not load: ' + failed.error)
  }
  return db
}

function database (name) {
  const db = databases.get(name)
  if (!db) throw new Error('no database ' + name + ' is open')
  return db
}

self.onmessage = async (event) => {
  const message = event.data
  try {
    if (message.type === 'init') {
      await init({ module_or_path: message.wasmUrl })
      const response = await fetch(message.graphUrl)
      if (!response.ok) throw new Error('the sample graph could not be fetched (HTTP ' + response.status + ')')
      seed = await response.text()
      databases.set('sample', seeded())
      self.postMessage({ type: 'ready' })
      return
    }
    self.postMessage({ type: 'started', id: message.id })
    let result
    if (message.type === 'run') {
      result = database(message.db).execute(message.query, null)
    } else if (message.type === 'script') {
      result = database(message.db).executeScript(message.script, null)
    } else if (message.type === 'open') {
      const old = databases.get(message.db)
      if (old) old.free()
      databases.delete(message.db)
      databases.set(message.db, message.seed === 'sample' ? seeded() : new RelateDb())
      result = true
    } else {
      throw new Error('unknown request ' + message.type)
    }
    self.postMessage({ type: 'result', id: message.id, result })
  } catch (error) {
    // A trap (a panic inside the engine) leaves the instance unusable; the page then
    // replaces this worker. Any other error is reported and the worker stays usable.
    self.postMessage({ type: 'error', id: message.id, trap: isWasmTrap(error), message: String((error && error.message) || error) })
  }
}
