// The site moved from benchmarks.hindsight.vectorize.io to benchmarks.hindsight.ai.
// Run: npm test
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'

const root = new URL('..', import.meta.url).pathname

test('the old host redirects permanently to the same path on the new one', () => {
  const { redirects } = JSON.parse(readFileSync(join(root, 'vercel.json'), 'utf8'))
  const has = [{ type: 'host', value: 'benchmarks.hindsight.vectorize.io' }]
  assert.deepEqual(redirects, [
    // '/:path*' does not match the bare homepage on Vercel, so '/' has its own rule.
    { source: '/', has, destination: 'https://benchmarks.hindsight.ai/', permanent: true },
    {
      source: '/:path*',
      has: [{ type: 'host', value: 'benchmarks.hindsight.vectorize.io' }],
      destination: 'https://benchmarks.hindsight.ai/:path*',
      permanent: true,
    },
  ])
})

test('the site URL (canonicals, sitemap, robots) is the new host', () => {
  assert.match(readFileSync(join(root, 'lib/site.ts'), 'utf8'), /SITE_URL = 'https:\/\/benchmarks\.hindsight\.ai'/)
  for (const f of ['app/layout.tsx', 'app/sitemap.ts', 'app/robots.ts']) {
    assert.match(readFileSync(join(root, f), 'utf8'), /SITE_URL/, f)
  }
})

test('no page links to the old vectorize.io addresses', () => {
  const offenders = []
  const walk = (dir) => {
    for (const name of readdirSync(dir)) {
      const p = join(dir, name)
      if (statSync(p).isDirectory()) walk(p)
      else if (/\.(tsx?|mjs|json)$/.test(name)) {
        const text = readFileSync(p, 'utf8')
        // Comments may still name the old address; code may not.
        const code = text.replace(/\/\/.*$/gm, '').replace(/\/\*[\s\S]*?\*\//g, '')
        if (/hindsight\.vectorize\.io|github\.com\/vectorize-io|api\.github\.com\/repos\/vectorize-io/.test(code)) offenders.push(p)
      }
    }
  }
  for (const d of ['app', 'components', 'lib']) walk(join(root, d))
  assert.deepEqual(offenders, [])
})
