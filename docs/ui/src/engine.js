// The graph engine of a page: one Web Worker running Relate compiled to WebAssembly, shared
// by every component on the page (live Cypher blocks, the memory graph explorer, step-through
// blocks). The worker holds named in-memory databases: `sample`, the documentation's sample
// graph, which it loads when it starts, and any other a component opens (a step-through block
// opens its own, so that its steps never touch the sample graph the other blocks query).
//
// Nothing leaves the page: the worker fetches only the engine and the sample graph, from the
// site itself. A statement cannot be interrupted inside the engine (the browser build has no
// statement timeout), so a statement running longer than TIMEOUT_MS is stopped by terminating
// the worker; the next request starts a new one with the sample graph reloaded. `generation`
// counts the starts, so a component that keeps state in a database can tell that it is gone.

const BASE = new URL('.', import.meta.url)
export const TIMEOUT_MS = 10000
const START_TIMEOUT_MS = 60000

class Engine {
  constructor () {
    this.worker = null
    this.ready = null // a promise of the started engine
    this.starting = null // { resolve, reject, timer } while the engine loads
    this.pending = new Map()
    this.seq = 0
    this.generation = 0
  }

  start () {
    if (this.ready) return this.ready
    const worker = new Worker(new URL('engine-worker.js', BASE), { type: 'module' })
    this.worker = worker
    this.generation++
    this.ready = new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.stop(new Error('The graph engine did not load within ' +
        START_TIMEOUT_MS / 1000 + ' seconds.')), START_TIMEOUT_MS)
      this.starting = { resolve, reject, timer }
    })
    this.ready.catch(() => {}) // every caller handles the rejection it awaits
    worker.onmessage = (event) => this.receive(event.data)
    worker.onerror = (event) => {
      event.preventDefault()
      this.stop(new Error('The graph engine could not start' + (event.message ? ': ' + event.message : '.')))
    }
    worker.postMessage({
      type: 'init',
      wasmUrl: new URL('relate_bg.wasm', BASE).href,
      graphUrl: new URL('sample-graph.cypher', BASE).href,
    })
    return this.ready
  }

  receive (message) {
    if (message.type === 'ready') {
      if (this.starting) {
        clearTimeout(this.starting.timer)
        this.starting.resolve(message)
        this.starting = null
      }
      return
    }
    const job = message.id !== undefined ? this.pending.get(message.id) : null
    if (message.type === 'started' && job) {
      // The worker runs one request at a time: the time limit counts from when it starts.
      job.timer = setTimeout(() => this.stop(new Error('Stopped: the query ran for more than ' +
        TIMEOUT_MS / 1000 + ' seconds. The sample graph is reloaded on the next run.')), TIMEOUT_MS)
    } else if (message.type === 'result' && job) {
      this.finish(message.id)
      job.resolve(message.result)
    } else if (message.type === 'error') {
      if (job) {
        this.finish(message.id)
        job.reject(new Error(message.message))
        if (message.trap) this.stop(new Error('the graph engine stopped'))
      } else {
        this.stop(new Error(message.message))
      }
    }
  }

  finish (id) {
    const job = this.pending.get(id)
    if (job) clearTimeout(job.timer)
    this.pending.delete(id)
  }

  async request (message) {
    await this.start()
    const id = ++this.seq
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, timer: null })
      this.worker.postMessage({ ...message, id })
    })
  }

  // One statement on database `db` (default: the sample graph): its result envelope.
  async run (query, db = 'sample') {
    return JSON.parse(await this.request({ type: 'run', db, query }))
  }

  // A script of statements separated by semicolons: one envelope per statement run, stopping
  // after the first error.
  async script (script, db = 'sample') {
    return (await this.request({ type: 'script', db, script })).map((text) => JSON.parse(text))
  }

  // Makes `db` a new database holding the sample graph (`seed` 'sample') or nothing ('empty').
  async open (db, seed = 'empty') {
    return this.request({ type: 'open', db, seed })
  }

  // Ends the engine: the loading engine and every queued or running request fail with `error`.
  stop (error) {
    const reason = error || new Error('the graph engine stopped')
    if (this.worker) this.worker.terminate()
    if (this.starting) {
      clearTimeout(this.starting.timer)
      this.starting.reject(reason)
      this.starting = null
    }
    for (const [id, job] of this.pending) {
      clearTimeout(job.timer)
      job.reject(reason)
      this.pending.delete(id)
    }
    this.worker = null
    this.ready = null
  }

  reset () {
    this.stop(new Error('Stopped: the sample graph was reloaded.'))
    return this.start()
  }
}

// One engine per page. Every component's script imports this module from the same URL, so they
// all share this instance.
export const engine = new Engine()

export function canRun () {
  return typeof WebAssembly === 'object' && typeof Worker === 'function'
}
