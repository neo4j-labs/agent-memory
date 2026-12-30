// Checks the built site in a real browser engine (headless Chrome through playwright-core,
// using the Chrome installed on the machine; GitHub's Ubuntu runners have one).
//
//   npm run build && npm run test:browser
//
// What it checks, on the pages as built (every page of the built site, found on disk):
//   1. every page loads with no script error, and, from the start of each navigation, requests
//      nothing from any host but the site and the hosts the UI bundle is known to use
//      (THIRD_PARTY, listed in docs/README.md); a new host fails the check;
//   2. the live Cypher blocks: every block's query runs in the browser and gives the result
//      the build recorded; an edited query runs; a graph result is drawn (NVL reports the
//      nodes it holds); a failing query shows its error; a query that runs too long is
//      stopped and the next run works on a reloaded sample graph; Run pressed and then
//      "Reset sample graph" pressed while the engine loads leaves the block usable;
//   3. after the page has loaded, nothing the live blocks do requests anything from
//      another origin;
//   4. with JavaScript off, each block still shows its query and its recorded result;
//      and on every other page, each live block's query run in the browser gives the result
//      the build recorded, and each graph component (explorer, schema diagram, step-through)
//      becomes a working panel;
//   5. the pip and uv tabs of the install page become tabs;
//   6. the memory graph explorer (the Playground page): it draws the whole sample graph (NVL holds
//      as many nodes as the build recorded); a legend toggle and a user's view change what is
//      drawn; a click on a node and the keyboard's node list show its properties; a starter query
//      highlights its result; a write is drawn and "Reset sample graph" undoes it; a runaway query
//      is stopped and the explorer works again after it; nothing is requested from another origin;
//   7. the schema diagram draws a node for each label of its table, and shows a label's properties;
//      the Playground's draws exactly the labels the generated schema reference
//      (modules/ROOT/attachments/graph-schema.json) marks as written by default;
//   8. the step-through block of the first-memory tutorial: each step adds the nodes and
//      relationships the build recorded for it, highlighted, and Previous and "Back to the start"
//      go back;
//   9. with JavaScript off, the explorer, the schema diagram and the step-through block show their
//      recorded tables and no controls.
//
// The server listens on a free port unless DOCS_CHECK_PORT names one, so checks run in parallel
// (several checkouts at once) do not collide.
import { readdirSync, readFileSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'
import * as playwright from 'playwright-core'
import { serve } from '../serve.mjs'

const server = await serve(Number(process.env.DOCS_CHECK_PORT || 0))
const PORT = server.address().port
const BASE = `http://127.0.0.1:${PORT}/neo4j-agent-memory/1.0/`
const DOCS = fileURLToPath(new URL('../..', import.meta.url))
const SITE = join(DOCS, 'build', 'site', 'neo4j-agent-memory', '1.0')
const PAGES = readdirSync(SITE, { recursive: true }).filter((f) => f.endsWith('.html') && !f.startsWith('_'))
  .map((f) => relative(SITE, join(SITE, f)).split('\\').join('/')).sort()
// The labels the schema reference marks as written by the default configuration: what the
// Playground's schema diagram must draw.
const DEFAULT_LABELS = JSON.parse(readFileSync(join(DOCS, 'modules', 'ROOT', 'attachments', 'graph-schema.json'), 'utf8'))
  .labels.filter((l) => l.writtenByDefault).map((l) => l.name).sort()
const HOWTO = BASE + 'how-to/query-with-cypher.html'
const PLAYGROUND = BASE + 'playground.html'
const TUTORIAL = BASE + 'tutorials/first-memory.html'
// What Neo4j's UI bundle makes every page load from elsewhere: its search script and styles,
// fonts and a logo. Nothing the documentation itself adds.
const THIRD_PARTY = new Set(['neo4j.com', 'dist.neo4j.com', 'fonts.googleapis.com', 'fonts.gstatic.com'])

let failures = 0
const check = (ok, what) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`)
  if (!ok) failures++
}

// DOCS_CHECK_ENGINE=firefox or webkit runs the same checks there (`npx playwright-core install firefox webkit` first).
const engine = process.env.DOCS_CHECK_ENGINE || 'chromium'
const browser = await playwright[engine].launch({ headless: true, ...(engine === 'chromium' && { channel: process.env.DOCS_CHECK_CHANNEL || 'chrome' }) })
try {
  // 1. Every page loads with no script error.
  {
    const context = await browser.newContext()
    const hosts = new Set()
    context.on('request', (request) => hosts.add(new URL(request.url()).hostname))
    const page = await context.newPage()
    const errors = []
    page.on('pageerror', (error) => errors.push(error.message))
    for (const path of PAGES) {
      const response = await page.goto(BASE + path, { waitUntil: 'networkidle' })
      check(response.ok(), `${path} loads`)
    }
    check(errors.length === 0, `no script errors on the pages${errors.length ? ': ' + errors.join('; ') : ''}`)
    const others = [...hosts].filter((host) => host !== '127.0.0.1')
    const unknown = others.filter((host) => !THIRD_PARTY.has(host))
    console.log('     hosts other than the site, from navigation start:', others.sort().join(', ') || 'none')
    check(unknown.length === 0, `the pages contact no host beyond the UI bundle's known ones${unknown.length ? ': ' + unknown.join(', ') : ''}`)
    await context.close()
  }

  // 2 and 3. The live blocks, and what they request.
  {
    const page = await browser.newPage()
    const errors = []
    page.on('pageerror', (error) => errors.push(error.message))
    await page.goto(HOWTO, { waitUntil: 'load' })
    const requests = []
    page.on('request', (request) => requests.push(request.url()))
    page.context().on('request', (request) => requests.push(request.url())) // worker requests too

    const blocks = page.locator('.live-cypher')
    const count = await blocks.count()
    check(count === 6, `six live blocks on the how-to page (found ${count})`)
    check(await page.locator('.lc-panel').count() === count, 'every block has an editor')

    // Every block: run its query; the live table equals the recorded one.
    const cells = (rows) => rows.map((row) => [...row.cells].map((cell) => cell.textContent.trim()))
    for (let n = 0; n < count; n++) {
      const block = blocks.nth(n)
      const recorded = await block.locator('table.live-cypher-recorded tbody tr').evaluateAll(cells)
      await block.locator('button.lc-run').click()
      await block.locator('.lc-status', { hasText: /rows? in/ }).waitFor({ timeout: 60000 })
      const table = block.locator('.lc-views button', { hasText: 'Table' })
      if (await table.isVisible()) await table.click()
      const live = await block.locator('.lc-result table tbody tr').evaluateAll(cells)
      check(live.length > 0 && JSON.stringify(live) === JSON.stringify(recorded),
        `block ${n + 1}'s live result equals its recorded result (${live.length} rows)`)
      check(await block.locator('table.live-cypher-recorded').isHidden(), `block ${n + 1}'s recorded result is hidden after a live run`)
    }
    const first = blocks.nth(0)

    // An edited query.
    await first.locator('textarea').fill("MATCH (e:Entity {userId: 'alice'}) RETURN e.name AS name ORDER BY name")
    await first.locator('button.lc-run').click()
    await first.locator('.lc-status', { hasText: '7 rows' }).waitFor({ timeout: 20000 })
    const names = await first.locator('.lc-result td').allTextContents()
    check(names.join(',') === 'Alice,Belém,Bob,Casa do Rio,Lisbon,Portugal,TAP Air Portugal', `an edited query runs: ${names.join(', ')}`)

    // A graph result: the entity block draws its nodes with NVL.
    const graphBlock = blocks.nth(2)
    await graphBlock.locator('.lc-views button', { hasText: 'Graph' }).click()
    await graphBlock.locator('.lc-graph canvas').first().waitFor({ timeout: 30000 })
    const drawn = await page.waitForFunction(() => {
      const dump = window.__Nvl_dumpNodes && window.__Nvl_dumpNodes('default')
      return dump && dump.length ? dump.length : false
    }, null, { timeout: 30000 }).then((handle) => handle.jsonValue()).catch(() => 0)
    check(drawn === 7, `the entity graph is drawn with its 7 nodes (NVL holds ${drawn})`)
    await graphBlock.locator('.lc-views button', { hasText: 'Table' }).click()
    check(await graphBlock.locator('.lc-result table tbody tr').count() === 6, 'the table view lists the 6 relationships')

    // A failing query shows its error.
    await first.locator('textarea').fill('MATCH (n RETURN n')
    await first.locator('button.lc-run').click()
    await first.locator('.lc-error').waitFor({ timeout: 20000 })
    check(/syntax error/i.test(await first.locator('.lc-error').textContent()), 'a failing query shows the engine\'s error')

    // A long query is stopped; the next run works on a reloaded sample graph.
    await first.locator('textarea').fill('CREATE (:Scratch)')
    await first.locator('button.lc-run').click()
    await first.locator('.lc-status', { hasText: /rows? in/ }).waitFor({ timeout: 20000 })
    await first.locator('textarea').fill('UNWIND range(1, 100000) AS a UNWIND range(1, 100000) AS b RETURN count(*) AS n')
    const started = Date.now()
    await first.locator('button.lc-run').click()
    await first.locator('.lc-error', { hasText: 'Stopped' }).waitFor({ timeout: 30000 })
    const stoppedAfter = (Date.now() - started) / 1000
    check(stoppedAfter >= 9 && stoppedAfter < 25, `a long query is stopped after ${stoppedAfter.toFixed(1)} s`)
    await first.locator('textarea').fill('MATCH (s:Scratch) RETURN count(s) AS scratch')
    await first.locator('button.lc-run').click()
    await first.locator('.lc-status', { hasText: '1 row' }).waitFor({ timeout: 60000 })
    check((await first.locator('.lc-result td').allTextContents()).join() === '0',
      'after the stop, the next run works on a reloaded sample graph')

    const origin = new URL(BASE).origin
    const foreign = [...new Set(requests.filter((url) => !url.startsWith(origin) && !url.startsWith('data:') && !url.startsWith('blob:')))]
    check(foreign.length === 0, `the live blocks request nothing from another origin${foreign.length ? ': ' + foreign.join(', ') : ''}`)
    const own = [...new Set(requests.filter((url) => url.startsWith(origin)).map((url) => url.replace(origin, '')))]
    console.log('     requested after load:', own.join(', '))
    check(errors.length === 0, `no script errors while running${errors.length ? ': ' + errors.join('; ') : ''}`)
    await page.close()
  }

  // Run, then "Reset sample graph" while the engine is still loading: the block stays usable.
  {
    const page = await browser.newPage()
    await page.goto(HOWTO, { waitUntil: 'load' })
    const block = page.locator('.live-cypher').nth(1)
    await block.locator('button.lc-run').click()
    await block.locator('button', { hasText: 'Reset sample graph' }).click()
    await block.locator('.lc-status', { hasText: 'reloaded' }).waitFor({ timeout: 60000 })
    const enabled = await block.locator('button.lc-run').isEnabled()
    await block.locator('button.lc-run').click()
    const ran = await block.locator('.lc-status', { hasText: /rows? in/ }).waitFor({ timeout: 60000 }).then(() => true, () => false)
    check(enabled && ran, 'Run then Reset while the engine loads: Run is enabled again and the next run works')
    await page.close()
  }

  // 4. With JavaScript off, the recorded results show.
  {
    const context = await browser.newContext({ javaScriptEnabled: false })
    const page = await context.newPage()
    await page.goto(HOWTO, { waitUntil: 'load' })
    const queries = await page.locator('.live-cypher .listingblock pre').count()
    const tables = await page.locator('.live-cypher table.live-cypher-recorded').count()
    check(queries === 6 && tables === 6, `with JavaScript off, 6 queries and 6 recorded results show (${queries}, ${tables})`)
    check(await page.locator('.lc-panel').count() === 0, 'with JavaScript off, no editor is added')
    await context.close()
  }

  // On every other page, each live block's query gives the result the build recorded.
  {
    const cells = (rows) => rows.map((row) => [...row.cells].map((cell) => cell.textContent.trim()))
    let pages = 0
    let total = 0
    let widgets = 0
    const wrong = []
    for (const path of PAGES.filter((p) => BASE + p !== HOWTO)) {
      const page = await browser.newPage()
      const errors = []
      page.on('pageerror', (error) => errors.push(error.message))
      await page.goto(BASE + path, { waitUntil: 'load' })
      const blocks = page.locator('.live-cypher')
      const count = await blocks.count()
      if (count) pages++
      for (let n = 0; n < count; n++) {
        const block = blocks.nth(n)
        const recorded = await block.locator('table.live-cypher-recorded tbody tr').evaluateAll(cells)
        await block.scrollIntoViewIfNeeded()
        await block.locator('button.lc-run').click()
        const ran = await block.locator('.lc-status', { hasText: /rows? in/ }).waitFor({ timeout: 60000 }).then(() => true, () => false)
        const table = block.locator('.lc-views button', { hasText: 'Table' })
        if (ran && await table.isVisible()) await table.click()
        const live = ran ? await block.locator('.lc-result table tbody tr').evaluateAll(cells) : null
        total++
        if (!ran || JSON.stringify(live) !== JSON.stringify(recorded)) wrong.push(`${path} block ${n + 1}`)
      }
      // Every graph component on the page becomes a working panel once it is in view.
      const components = page.locator('.memory-explorer, .schema-diagram, .step-through')
      const many = await components.count()
      for (let n = 0; n < many; n++) {
        const block = components.nth(n)
        await block.scrollIntoViewIfNeeded()
        const ready = await block.locator('.nam-panel').first().waitFor({ timeout: 30000 }).then(() => true, () => false)
        widgets++
        if (!ready) wrong.push(`${path} component ${n + 1} (${await block.getAttribute('class')}) was not enhanced`)
      }
      if (errors.length) wrong.push(`${path}: ${errors.join('; ')}`)
      await page.close()
    }
    check(wrong.length === 0, `on the ${pages} other pages with live blocks, all ${total} give their recorded results, and all ${widgets} graph components work${wrong.length ? ': ' + wrong.join(', ') : ''}`)
  }

  // 5. The install page's tabs (made by the UI bundle's script, which names them).
  {
    const page = await browser.newPage()
    await page.goto(BASE + 'install.html', { waitUntil: 'load' })
    const titles = await page.locator('.tabbed-container .tabbed-target').evaluateAll((nodes) => nodes.map((n) => n.getAttribute('data-title')))
    check(titles.map((t) => (t || '').toLowerCase()).join(',') === 'pip,uv' && (await page.locator('.tabbed-container').count()) === 1,
      `the install page has pip and uv tabs (${titles.join(', ') || 'none'})`)
    await page.close()
  }
  // 6. The memory graph explorer, on the Playground page.
  {
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } })
    const errors = []
    page.on('pageerror', (error) => errors.push(error.message))
    await page.goto(PLAYGROUND, { waitUntil: 'load' })
    const requests = []
    page.context().on('request', (request) => requests.push(request.url()))
    const explorer = page.locator('.nam-explorer')
    const summary = await page.locator('.memory-explorer .memory-explorer-recorded p').first().textContent()
    const total = Number(/(\d+) nodes and (\d+) relationships/.exec(summary)[1])
    await explorer.scrollIntoViewIfNeeded()
    const drawnSays = () => explorer.locator('.nam-graph').getAttribute('data-drawn-nodes').then(Number)
    const nvl = (what) => page.evaluate(({ sel, what }) => {
      const box = document.querySelector(sel + ' [data-graph-view]')
      if (!box || !window.__Nvl_dumpNodes) return -1
      const id = box.dataset.graphView
      if (what === 'nodes') return window.__Nvl_dumpNodes(id).length
      if (what === 'selected') return window.__Nvl_dumpNodes(id).filter((n) => n.selected).length
      if (what === 'selectedRels') return window.__Nvl_dumpRelationships(id).filter((r) => r.selected).length
      return window.__Nvl_dumpNodes(id).map((n) => ({ id: n.id, ...n.clientPosition }))
    }, { sel: '.nam-explorer', what })
    const nvlHolds = (n) => page.waitForFunction((n) => {
      const box = document.querySelector('.nam-explorer [data-graph-view]')
      return box && window.__Nvl_dumpNodes && window.__Nvl_dumpNodes(box.dataset.graphView).length === n
    }, n, { timeout: 30000 }).then(() => true, () => false)
    const queryStatus = explorer.locator('.nam-query .nam-status')
    const runQuery = async (text, expect = /rows? in/) => {
      await explorer.locator('textarea').fill(text)
      await explorer.locator('.nam-query button', { hasText: 'Run' }).first().click()
      await queryStatus.filter({ hasText: expect }).waitFor({ timeout: 60000 })
    }

    check(await nvlHolds(total) && await drawnSays() === total, `the explorer draws the whole sample graph: NVL holds ${await nvl('nodes')} of the ${total} nodes recorded`)

    // A legend toggle hides one kind and shows it again.
    const kindButton = explorer.locator('.nam-legend button').first()
    const kindText = await kindButton.textContent()
    const kindCount = Number(/\((\d+)\)$/.exec(kindText)[1])
    await kindButton.click()
    const hid = await nvlHolds(total - kindCount)
    const pressed = await kindButton.getAttribute('aria-pressed')
    await kindButton.click()
    check(hid && pressed === 'false' && await nvlHolds(total), `the legend hides and shows a kind: ${kindText.trim()}`)

    // A user's view draws what that user's scope holds, by the scope properties.
    const view = explorer.locator('select').first()
    const users = (await view.locator('option').evaluateAll((os) => os.map((o) => o.value))).filter((v) => v !== '*' && v !== '')
    check(users.length > 0, `the view offers each user in the graph (${users.join(', ')})`)
    const user = users[0]
    await view.selectOption(user)
    const userDrawn = await drawnSays()
    const userNvl = await nvlHolds(userDrawn)
    await runQuery(`MATCH (m) WHERE m.userId = '${user}' AND m.conversationId IS NOT NULL WITH collect(DISTINCT m.conversationId) AS cs ` +
      `MATCH (n) WHERE n.userId = '${user}' OR (n.userId IS NULL AND n.conversationId IN cs) RETURN count(n) AS n`)
    const expected = Number(await explorer.locator('.nam-result td').first().textContent())
    check(userNvl && userDrawn === expected && userDrawn < total,
      `the view as "${user}" draws the ${expected} nodes of that user's scope (NVL holds ${await nvl('nodes')})`)
    await view.selectOption('*')
    check(await nvlHolds(total), 'the view "Everything" draws the whole graph again')

    // A click on a node shows its labels and properties; so does the keyboard's node list.
    await page.waitForTimeout(2500) // let the layout settle
    await explorer.locator('.nam-graph').evaluate((graph) => graph.scrollIntoView({ block: 'center' })) // clear of the sticky header, which engines scroll it under differently
    const positions = await nvl('positions')
    const frame = await explorer.locator('.nam-graph').boundingBox()
    const target = positions.find((p) => p.x > 20 && p.y > 40 && p.x < frame.width - 20 && p.y < frame.height - 20) || positions[0]
    await page.mouse.click(frame.x + target.x, frame.y + target.y)
    const heading = await explorer.locator('.nam-props dt').first().textContent()
    const shown = await explorer.locator('.nam-props dt').count()
    check(heading.startsWith(':') && shown > 1, `a click on a node shows its labels and properties (${heading}, ${shown - 1} properties)`)
    await explorer.locator('.nam-side select').selectOption({ index: 1 })
    check((await explorer.locator('.nam-props dt').first().textContent()).startsWith(':'), 'choosing a node from the list shows its properties')

    // A starter query highlights its result.
    const starter = page.locator('button.nam-explorer-run')
    check(await starter.count() === await page.locator('.listingblock.explorer-query').count(), 'every starter query has a "Run in the explorer" button')
    await starter.first().click()
    await queryStatus.filter({ hasText: /rows? in/ }).waitFor({ timeout: 60000 })
    const said = /Highlighted: (\d+) of the result's (\d+)/.exec(await explorer.locator('.nam-explorer-top .nam-status').textContent())
    const lit = (await nvl('selected')) + (await nvl('selectedRels'))
    check(said && Number(said[2]) > 0 && Number(said[1]) === Number(said[2]) && lit === Number(said[2]),
      `a starter query's result is highlighted (${lit} nodes and relationships selected in NVL; the status says ${said && said[1]} of ${said && said[2]})`)

    // A write is drawn; a runaway query is stopped, and the explorer works again on a reloaded graph.
    await runQuery("CREATE (:Scratch {name: 'scratch'})")
    check(await nvlHolds(total + 1) && await explorer.locator('.nam-legend button', { hasText: 'Scratch (1)' }).count() === 1,
      'a node the reader creates is drawn, and its kind joins the legend')
    await explorer.locator('textarea').fill('UNWIND range(1, 100000) AS a UNWIND range(1, 100000) AS b RETURN count(*) AS n')
    const started = Date.now()
    await explorer.locator('.nam-query button', { hasText: 'Run' }).first().click()
    await explorer.locator('.nam-error', { hasText: 'Stopped' }).waitFor({ timeout: 30000 })
    const after = (Date.now() - started) / 1000
    check(after >= 9 && after < 25, `a runaway query in the explorer is stopped after ${after.toFixed(1)} s`)
    await starter.first().click()
    await queryStatus.filter({ hasText: /rows? in/ }).waitFor({ timeout: 60000 })
    check(await nvlHolds(total) && (await nvl('selected')) > 0, 'after the stop, the explorer runs again on a reloaded sample graph and highlights')
    await runQuery("CREATE (:Scratch {name: 'scratch'})")
    await explorer.locator('button', { hasText: 'Reset sample graph' }).click()
    await queryStatus.filter({ hasText: 'reloaded' }).waitFor({ timeout: 60000 })
    check(await nvlHolds(total), '"Reset sample graph" removes what the reader wrote')

    // 7. The schema diagram.
    const diagram = page.locator('.nam-schema')
    await page.locator('.schema-diagram').scrollIntoViewIfNeeded()
    await diagram.locator('[data-graph-view]').waitFor({ timeout: 30000 })
    const labels = await page.locator('.schema-diagram table.schema-diagram-recorded').first().locator('tbody tr').count()
    const drawnLabels = await page.waitForFunction((n) => {
      const box = document.querySelector('.nam-schema [data-graph-view]')
      const nodes = box && window.__Nvl_dumpNodes(box.dataset.graphView)
      return nodes && nodes.length === n ? n : false
    }, labels, { timeout: 30000 }).then((h) => h.jsonValue(), () => 0)
    check(labels > 0 && drawnLabels === labels, `the schema diagram draws its ${labels} labels`)
    const listed = (await page.locator('.schema-diagram table.schema-diagram-recorded').first().locator('tbody tr td:first-child').allTextContents())
      .map((t) => t.trim()).sort()
    check(JSON.stringify(listed) === JSON.stringify(DEFAULT_LABELS),
      `the Playground's schema diagram shows the ${DEFAULT_LABELS.length} labels the schema reference marks as written by default (${listed.join(', ')})`)
    await diagram.locator('select').selectOption({ index: 1 })
    const described = await diagram.locator('.nam-props').textContent()
    check(described.startsWith(':') && described.includes('Properties'), `the schema diagram shows a label's properties (${described.slice(0, 60)}…)`)

    const origin = new URL(BASE).origin
    const foreign = [...new Set(requests.filter((url) => !url.startsWith(origin) && !url.startsWith('data:') && !url.startsWith('blob:')))]
    check(foreign.length === 0, `the explorer and the schema diagram request nothing from another origin${foreign.length ? ': ' + foreign.join(', ') : ''}`)
    check(errors.length === 0, `no script errors on the Playground page${errors.length ? ': ' + errors.join('; ') : ''}`)
    await page.close()
  }

  // 8. The step-through block of the first-memory tutorial.
  {
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } })
    const errors = []
    page.on('pageerror', (error) => errors.push(error.message))
    await page.goto(TUTORIAL, { waitUntil: 'load' })
    const requests = []
    page.context().on('request', (request) => requests.push(request.url()))
    const data = await page.evaluate(() => JSON.parse(document.querySelector('.step-through script.nam-data').textContent))
    const block = page.locator('.nam-steps')
    const box = block.locator('.nam-graph')
    const sum = (counts) => Object.values(counts).reduce((a, b) => a + b, 0)
    const atStep = (k) => page.waitForFunction((k) => document.querySelector('.nam-steps .nam-graph').dataset.step === String(k), k, { timeout: 60000 })
    const nvl = (what) => page.evaluate((what) => {
      const b = document.querySelector('.nam-steps [data-graph-view]')
      if (!b) return 0
      const nodes = window.__Nvl_dumpNodes(b.dataset.graphView)
      return what === 'selected' ? nodes.filter((n) => n.selected).length : nodes.length
    }, what)
    let cumulative = 0
    for (let k = 1; k <= data.steps.length; k++) {
      await block.locator('button', { hasText: 'Next' }).click()
      await atStep(k)
      const step = data.steps[k - 1]
      const nodes = sum(step.added.nodes)
      const rels = sum(step.added.relationships)
      cumulative += nodes
      const addedNodes = Number(await box.getAttribute('data-added-nodes'))
      const addedRels = Number(await box.getAttribute('data-added-relationships'))
      const caption = await block.locator('.nam-step-caption').textContent()
      check(addedNodes === nodes && addedRels === rels && await nvl('nodes') === cumulative && await nvl('selected') === nodes &&
        caption.includes(step.caption),
      `step ${k} adds what the build recorded: ${addedNodes} nodes and ${addedRels} relationships, highlighted (${caption.slice(0, 50)}…)`)
    }
    check(await block.locator('button', { hasText: 'Next' }).isDisabled(), 'Next is disabled after the last step')
    await block.locator('button', { hasText: 'Previous' }).click()
    await atStep(data.steps.length - 1)
    await block.locator('button', { hasText: 'Back to the start' }).click()
    await atStep(0)
    check(await nvl('nodes') === 0, 'Previous goes back a step, and "Back to the start" clears the drawing')
    const origin = new URL(BASE).origin
    const foreign = [...new Set(requests.filter((url) => !url.startsWith(origin) && !url.startsWith('data:') && !url.startsWith('blob:')))]
    check(foreign.length === 0, `the step-through block requests nothing from another origin${foreign.length ? ': ' + foreign.join(', ') : ''}`)
    check(errors.length === 0, `no script errors on the tutorial page${errors.length ? ': ' + errors.join('; ') : ''}`)
    await page.close()
  }

  // 9. With JavaScript off, the components show their recorded tables and no controls.
  {
    const context = await browser.newContext({ javaScriptEnabled: false })
    const page = await context.newPage()
    await page.goto(PLAYGROUND, { waitUntil: 'load' })
    const explorerTables = await page.locator('.memory-explorer table.memory-explorer-recorded').count()
    const schemaTables = await page.locator('.schema-diagram table.schema-diagram-recorded').count()
    const starters = await page.locator('.listingblock.explorer-query pre').count()
    check(explorerTables === 3 && schemaTables === 2 && starters > 0 && await page.locator('.nam-panel').count() === 0,
      `with JavaScript off, the Playground shows the explorer's ${explorerTables} recorded tables, the schema's ${schemaTables} and the ${starters} starter queries, and no controls`)
    await page.goto(TUTORIAL, { waitUntil: 'load' })
    const rows = await page.locator('.step-through table.step-through-recorded tbody tr').count()
    check(rows === 3 && await page.locator('.nam-panel').count() === 0, `with JavaScript off, the step-through block lists its ${rows} steps and adds no controls`)
    await context.close()
  }
} finally {
  await browser.close()
  server.close()
}

console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed')
process.exit(failures ? 1 : 0)
