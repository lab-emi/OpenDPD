import { formatDuration, setLanguage } from '@/i18n'
import { reduceEvent, type StreamState } from './events'
import { remaining } from './timing'
import type { RunEvent } from './types'

const empty: StreamState = { connection: 'live', lastSeq: 0, lastUpdate: null, progress: null, metrics: [], statusEvents: [], heartbeats: 0, lastError: null }
const START = Date.parse('2026-12-01T10:00:00Z')
/** [seconds since the start, epoch counted from 0, phase, batch]; without a batch it is a stage or epoch event. */
type Step = [number, number, string, number?]
const replay = (steps: Step[], batches = 100, epochs = 4) => steps.map(([s, epoch, phase, batch], i): RunEvent => ({
  seq: i + 1, run_id: 'r', type: 'progress', ts: new Date(START + s * 1000).toISOString(),
  payload: { epoch, total_epochs: epochs, phase, ...phase === 'epoch_end' ? {} : { scope: 'live' }, ...batch ? { batch, total_batches: batches } : {} },
})).reduce(reduceEvent, empty)
const left = (state: StreamState, batches = 100, epochs = 4) => remaining(state.timing, state.lastUpdate, epochs, batches)

test('nothing is estimated before enough batches of this run are measured', () => {
  expect(left(replay([]))).toBeNull()
  expect(left(replay([[0, 0, 'train'], [5, 0, 'train', 1]]))).toBeNull()
  // nine batches, and later many batches within a second: the start-up of the first ones would dominate
  expect(left(replay([[0, 0, 'train'], [1, 0, 'train', 1], [20, 0, 'train', 10]]))).toBeNull()
  expect(left(replay([[0, 0, 'train'], [1, 0, 'train', 1], [2, 0, 'train', 90]]))).toBeNull()
})

test('the first epoch is estimated from its training batches, without the slow first batch', () => {
  // 10 s of start-up, then 2 batches per second: 79 batches left here and 300 in the other epochs
  const state = replay([[0, 0, 'train'], [10, 0, 'train', 1], [20, 0, 'train', 21]])
  expect(state.timing?.speed).toBe(2)
  expect(left(state)).toEqual({ seconds: 379 / 2, basis: 'batches' })
  expect(remaining(state.timing, state.lastUpdate, 4, undefined)).toBeNull()
})

test('complete epochs replace the batch estimate and include validation', () => {
  const steps: Step[] = [[0, 0, 'train'], [1, 0, 'train', 1], [41, 0, 'train', 100], [42, 0, 'val', 1], [60, 0, 'epoch_end'], [60, 1, 'train']]
  expect(left(replay(steps))).toEqual({ seconds: 180, basis: 'epochs' })
  expect(left(replay([...steps, [80, 1, 'train', 40]]))).toEqual({ seconds: 160, basis: 'epochs' })
  // an epoch that takes longer than usual does not eat into the next ones
  expect(left(replay([...steps, [200, 1, 'val', 1]]))).toEqual({ seconds: 120, basis: 'epochs' })
})

test('one slow epoch does not dominate, and only recent epochs count', () => {
  const ends = [100, 110, 120, 170, 180, 190, 200]
  const state = replay([[0, 0, 'train'], ...ends.map((s, i): Step => [s, i, 'epoch_end'])], 100, 10)
  expect(state.timing?.epochs).toEqual([10_000, 50_000, 10_000, 10_000, 10_000])
  expect(left(state, 100, 10)).toEqual({ seconds: 30, basis: 'epochs' })
})

test('epoch events alone are enough, and nothing remains after the last epoch', () => {
  const ends = (n: number) => replay(Array.from({ length: n }, (_, i): Step => [30 * (i + 1), i, 'epoch_end']))
  expect(left(ends(1))).toBeNull()
  expect(left(ends(2))).toEqual({ seconds: 60, basis: 'epochs' })
  expect(left(ends(4))).toBeNull()
})

test('a training that starts again is measured again', () => {
  const state = replay([[0, 0, 'train'], [10, 0, 'epoch_end'], [20, 1, 'epoch_end'], [500, 0, 'train']])
  expect(state.timing).toMatchObject({ epoch: 0, epochs: [], speed: null })
  expect(left(state)).toBeNull()
})

test('durations are rounded and follow the language', async () => {
  expect([0.2, 7.4, 48, 100, 61 * 60, 3 * 3600 + 1180].map(formatDuration)).toEqual(['1 sec', '7 sec', '50 sec', '2 min', '1 hr', '3 hr 20 min'])
  await setLanguage('zh')
  expect(formatDuration(720)).toBe('12分钟')
})
