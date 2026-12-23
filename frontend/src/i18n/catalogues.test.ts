import { describe, expect, test } from 'vitest'
import type { Catalogue } from './index'
import de from './de.json'
import en from './en.json'
import es from './es.json'
import fr from './fr.json'
import ja from './ja.json'
import ko from './ko.json'
import zh from './zh.json'
import nl from './nl.json'
import it from './it.json'

// Compile-time completeness: a catalogue missing a key does not typecheck.
const typed: Catalogue[] = [nl, zh, fr, de, it, ja, ko, es]
const all: Record<string, Record<string, string>> = { nl, zh, fr, de, it, ja, ko, es }
const placeholders = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort()
const code = (s: string) => [...s.matchAll(/`[^`]+`/g)].map((m) => m[0]).sort()

const prose = import.meta.glob<Record<string, string>>('../../../opendpd/studio/locales/{en,zh}.json', { eager: true, import: 'default' })
const proseOf = (language: string) => prose[`../../../opendpd/studio/locales/${language}.json`]!

/** Product names, standards, symbols and units that Chinese text keeps. */
const SAME_IN_CHINESE = new Set([
  'app.title', 'evidence.mock', 'datasets.detail.doctor', 'diff.left', 'diff.right', 'results.detail.chain.rms', 'chart.am.title', 'chart.pm.title', 'robustness.matrix.noCell',
  'inspection.metric.papr', 'inspection.metric.evm', 'publication.amam', 'publication.ampm', 'generator.family.nr', 'generator.family.wifi6', 'generator.family.wifi7', 'generator.familyHint.wifi6',
  'generator.familyHint.wifi7', 'arena.title', 'arena.evm', 'arena.aclr', 'arena.budgetColumn', 'matlink.title', 'matlink.importTitle', 'matlink.source.generator', 'nrtm.convention.matlab', 'nrtm.nbiotRb',
  'ACLR', 'EVM',
])

test('no Chinese text is still the English one, and one term stands for the surrogate', () => {
  const pairs: Array<[Record<string, string>, Record<string, string>]> = [[en, zh], [proseOf('en'), proseOf('zh')]]
  const same = pairs.flatMap(([source, chinese]) => Object.keys(source).filter((key) => chinese[key] === source[key]))
  expect(same.filter((key) => !SAME_IN_CHINESE.has(key))).toEqual([])
  expect([...SAME_IN_CHINESE].filter((key) => !same.includes(key))).toEqual([])
  const text = pairs.flatMap(([, chinese]) => Object.values(chinese))
  expect(text.filter((value) => /替代模型|(?<!PA_)surrogate/i.test(value))).toEqual([])
  expect(proseOf('zh')['PA output (surrogate)']).toContain('代理模型')
})

describe.each(Object.entries(all))('catalogue %s', (_code, catalogue) => {
  test('has exactly the English keys', () => {
    expect(typed.length).toBe(8)
    expect(Object.keys(catalogue).sort()).toEqual(Object.keys(en).sort())
  })
  test('keeps every placeholder and inline code, and has no empty string', () => {
    for (const [key, value] of Object.entries(en)) {
      const translated = catalogue[key] ?? ''
      expect(placeholders(translated), key).toEqual(placeholders(value))
      expect(code(translated), key).toEqual(code(value))
      expect(translated.trim().length, key).toBeGreaterThan(0)
    }
  })
  test('keeps the markers that must never be translated', () => {
    expect(catalogue['evidence.mock']).toBe('MOCK')
    expect(catalogue['app.title']).toBe('OpenDPD Studio')
  })
})
