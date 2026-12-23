/**
 * Training speed and remaining time, measured from the progress events of this run only. Event times come from the worker, so replaying a run
 * or a browser clock that is wrong does not change the result.
 */
import type { RunEvent } from './types'

interface Mark { batch: number; at: number }
export interface Timing {
  /** The epoch that is being timed, counted from 0 as in the events. */
  epoch: number
  startedAt: number
  /** Durations in ms of the last complete epochs: training, validation and test together. */
  epochs: number[]
  first: Mark | null
  last: Mark | null
  /** Training batches per second of the last epoch that had enough of them. */
  speed: number | null
}
export interface Remaining { seconds: number; basis: 'epochs' | 'batches' }

const RECENT_EPOCHS = 5
/** A rate from fewer batches or a shorter time is dominated by the start-up of the first batches. */
const MIN_BATCHES = 10, MIN_MS = 3000

const rate = (first: Mark | null, last: Mark | null) =>
  first && last && last.batch - first.batch >= MIN_BATCHES && last.at - first.at >= MIN_MS ? (last.batch - first.batch) / (last.at - first.at) * 1000 : null
const median = (values: number[]) => { const s = [...values].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2 }

export function measure(timing: Timing | undefined, event: RunEvent): Timing | undefined {
  const p = event.payload ?? {}, at = Date.parse(event.ts), number = (k: string) => typeof p[k] === 'number' ? p[k] : null
  const reported = number('epoch'), ended = p['phase'] === 'epoch_end'
  if (event.type !== 'progress' || reported === null || !(ended || p['phase'] === 'train')) return timing
  const epoch = ended ? reported + 1 : reported, batch = number('batch')
  const mark = batch === null ? null : { batch, at }
  if (!timing || epoch < timing.epoch || epoch > timing.epoch + 1) return { epoch, startedAt: at, epochs: [], first: mark, last: mark, speed: null }
  if (epoch === timing.epoch + 1) return { ...timing, epoch, startedAt: at, epochs: [...timing.epochs, at - timing.startedAt].slice(-RECENT_EPOCHS), first: mark, last: mark }
  if (!mark) return timing
  const first = timing.first ?? mark
  return { ...timing, first, last: mark, speed: rate(first, mark) ?? timing.speed }
}

/** Time until the last epoch ends, or null while this run has not measured enough. The final evaluation comes on top. */
export function remaining(timing: Timing | undefined, now: Date | null, totalEpochs: number, batchesPerEpoch: number | undefined): Remaining | null {
  if (!timing || !now || !totalEpochs || timing.epoch >= totalEpochs) return null
  if (timing.epochs.length) {
    const typical = median(timing.epochs), elapsed = Math.max(0, now.getTime() - timing.startedAt)
    return { seconds: (typical * (totalEpochs - timing.epoch) - Math.min(elapsed, typical)) / 1000, basis: 'epochs' }
  }
  if (!timing.speed || !timing.last || !batchesPerEpoch) return null
  return { seconds: (batchesPerEpoch * (totalEpochs - timing.epoch) - timing.last.batch) / timing.speed, basis: 'batches' }
}
