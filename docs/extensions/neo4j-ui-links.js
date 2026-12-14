'use strict'

// The shared header assumes it is served from neo4j.com. Resolve its site-wide
// links there when serving the Agent Memory docs on a different host.
module.exports.register = function () {
  this.once('uiLoaded', ({ uiCatalog }) => {
    for (const file of uiCatalog.findByType('partial')) {
      if (file.path !== 'partials/header-content.hbs' && file.path !== 'partials/navbar-end.hbs') continue
      const template = file.contents.toString()
      file.contents = Buffer.from(template
        .replace(/\bhref="\/(?![/{])/g, 'href="https://neo4j.com/')
        .replaceAll('href="{{#with (docs-driver-manual-url ', 'href="https://neo4j.com{{#with (docs-driver-manual-url '))
    }
  })
}
