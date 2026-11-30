import { FAMILIES } from '@/lib/models'
import type { MetadataRoute } from 'next'
import { SITE_URL } from '@/lib/site'
import { BOARDS, USE_CASES } from '@/lib/data'

export const dynamic = 'force-static'

const siteUrl = SITE_URL

export default function sitemap(): MetadataRoute.Sitemap {
  const pages = ['', '/benchmarks', '/leaderboards', '/models', ...FAMILIES.map((f) => `/models/${f.id}`), ...[...BOARDS, ...USE_CASES].map((b) => `/leaderboards/${b.id}`)]
  return pages.map((path) => ({
    url: `${siteUrl}${path}`,
    lastModified: new Date(),
    changeFrequency: 'weekly',
    priority: path === '' ? 1 : 0.8,
  }))
}
