'use strict'
// Antora extension: gives every page a canonical URL under this site's own address
// (playbook `site.url`). Antora sets none for a prerelease version, and Neo4j's UI bundle then
// falls back to an address on neo4j.com/docs; the bundle reads `page-custom-canonical` first.
module.exports.register = function ({ playbook }) {
  const siteUrl = (playbook.site && playbook.site.url) || ''
  if (!siteUrl || siteUrl.charAt() === '/') return
  this.once('documentsConverted', ({ contentCatalog }) => {
    for (const page of contentCatalog.getPages((page) => page.out)) {
      page.asciidoc.attributes['page-custom-canonical'] = siteUrl + page.pub.url
    }
  })
}
