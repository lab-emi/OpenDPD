/**
 * Executable invariants migrated from ADR-0003, UI-language specs, and frontend/README.md.
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join, relative, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { LANGUAGES } from './index'

const FRONTEND_ROOT = resolve(__dirname, '..', '..')
const SRC_ROOT = resolve(FRONTEND_ROOT, 'src')

function walkTs(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) {
      out.push(...walkTs(full))
    } else if (/\.tsx?$/.test(entry.name)) {
      out.push(full)
    }
  }
  return out
}

describe('frontend i18n and architecture invariants', () => {
  it('routes all locale formatting through src/i18n/index.ts (no raw toLocale*String)', () => {
    const offenders: string[] = []
    for (const file of walkTs(SRC_ROOT)) {
      const rel = relative(SRC_ROOT, file).replace(/\\/g, '/')
      if (rel === 'i18n/index.ts' || rel.startsWith('vendor/') || /\.test\.tsx?$/.test(rel)) continue
      const text = readFileSync(file, 'utf-8')
      if (/\.(?:toLocaleString|toLocaleDateString|toLocaleTimeString)\s*\(/.test(text)) {
        offenders.push(rel)
      }
    }
    expect(offenders).toEqual([])
  })

  it('finds every text that the source asks for in the English and in the Chinese catalogue', () => {
    const read = (path: string) => JSON.parse(readFileSync(path, 'utf-8')) as Record<string, string>
    const locales = resolve(FRONTEND_ROOT, '..', 'opendpd', 'studio', 'locales')
    const english = read(join(SRC_ROOT, 'i18n', 'en.json')), missing: string[] = []
    for (const code of ['en', 'zh']) {
      const ui = read(join(SRC_ROOT, 'i18n', `${code}.json`)), prose = read(join(locales, `${code}.json`))
      const spoken = new Set([...Object.keys(prose), ...Object.keys(ui).map((key) => english[key])])
      for (const file of walkTs(SRC_ROOT)) {
        const rel = relative(SRC_ROOT, file).replace(/\\/g, '/')
        if (rel.startsWith('vendor/') || /\.test\.tsx?$/.test(rel)) continue
        const text = readFileSync(file, 'utf-8')
        for (const [, key] of text.matchAll(/(?<![\w.])t\(\s*'([^'\n]+)'/g)) if (!ui[key!]) missing.push(`${code}: ${rel}: t(${key})`)
        for (const [, , source] of text.matchAll(/(?<![\w.])message\(\s*(['"])((?:(?!\1).)+)\1\s*\)/g)) if (!spoken.has(source)) missing.push(`${code}: ${rel}: message(${source})`)
      }
    }
    expect(missing).toEqual([])
  })

  it('uses bundled flag SVGs with license notice and zero Unicode emoji flags', () => {
    const flagsDir = join(SRC_ROOT, 'assets', 'flags')
    expect(existsSync(join(flagsDir, 'LICENSE-flag-icons.txt'))).toBe(true)
    expect(LANGUAGES.length).toBe(9)
    for (const lang of LANGUAGES) {
      expect(lang.flag).toBeTruthy()
    }
    const emojiFlag = /[\u{1F1E6}-\u{1F1FF}]/u
    const offenders: string[] = []
    for (const file of walkTs(SRC_ROOT)) {
      const rel = relative(SRC_ROOT, file).replace(/\\/g, '/')
      if (/\.test\.tsx?$/.test(rel)) continue
      if (emojiFlag.test(readFileSync(file, 'utf-8'))) offenders.push(rel)
    }
    expect(offenders).toEqual([])
  })

  it('confines raw fetch() calls to src/api/client.ts and src/api/events.ts', () => {
    const offenders: string[] = []
    for (const file of walkTs(SRC_ROOT)) {
      const rel = relative(SRC_ROOT, file).replace(/\\/g, '/')
      if (rel === 'api/client.ts' || rel === 'api/events.ts' || rel.startsWith('vendor/') || /\.test\.tsx?$/.test(rel)) continue
      if (/\bfetch\s*\(/.test(readFileSync(file, 'utf-8'))) offenders.push(rel)
    }
    expect(offenders).toEqual([])
  })

  it('invokes the TypeScript 7 native compiler for typecheck and build', () => {
    const pkg = JSON.parse(readFileSync(join(FRONTEND_ROOT, 'package.json'), 'utf-8')) as {
      scripts: Record<string, string>
    }
    expect(pkg.scripts.typecheck).toContain('@typescript/native/bin/tsc')
    expect(pkg.scripts.build).toContain('@typescript/native/bin/tsc')
  })

  it('does not cache t() inside useMemo/useCallback without tracking language', () => {
    // Prevents stale translations after a live language switch (migrated from UI-languages spec).
    const offenders: string[] = []
    const memoCall = /use(?:Memo|Callback)\s*\(\s*\(\)\s*=>\s*([\s\S]{0,600}?),\s*\[([^\]]*)\]\s*\)/g
    for (const file of walkTs(SRC_ROOT)) {
      const rel = relative(SRC_ROOT, file).replace(/\\/g, '/')
      if (/\.test\.tsx?$/.test(rel) || rel.startsWith('vendor/')) continue
      const text = readFileSync(file, 'utf-8')
      for (const m of text.matchAll(memoCall)) {
        const body = m[1] ?? ''
        const deps = m[2] ?? ''
        if (/\bt\s*\(/.test(body) && !/\b(?:lang|language)\b/.test(deps)) {
          offenders.push(`${rel}: [${deps.trim()}]`)
        }
      }
    }
    expect(offenders).toEqual([])
  })
})
