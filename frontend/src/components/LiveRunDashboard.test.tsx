import { screen } from '@testing-library/react'
import { vi } from 'vitest'
import runningMock from '@mocks/run_running.json'
import type { RunView } from '@/api/types'
import type { StreamState } from '@/api/events'
import { mockApi, renderWithProviders } from '@/test/utils'
import { LiveRunDashboard } from './LiveRunDashboard'

vi.mock('plotly.js-basic-dist-min', () => ({ default: { react: vi.fn(() => Promise.resolve()), purge: vi.fn() } }))
const run = runningMock.data as unknown as RunView
const stream = { connection: 'live', metrics: [], batchProgress: { phase: 'train', batch: 25, total_batches: 100, sequences: 8, sequence_samples: 50, sample_rate_hz: 800e6 } } as unknown as StreamState

test('stored preview scores from earlier releases are never shown as metric cards', async () => {
  mockApi({ [`GET /api/v1/runs/${run.run_id}/live`]: () => ({
    geometry: null,
    preview: { source: 'validation_probe', samples: 2560, metrics: { NMSE: -99 }, units: { NMSE: 'dB' },
      plots: {}, updated_at: '2026-09-18T11:00:00Z' },
  }) })
  renderWithProviders(<LiveRunDashboard run={run} stream={stream} metrics={[]} />)
  await screen.findByText(/Signal excerpt from/)
  expect(screen.queryByText('-99.00')).not.toBeInTheDocument()
})

test('displays actual last-batch geometry and preserves the worker metric units', async () => {
  mockApi({ [`GET /api/v1/runs/${run.run_id}/live`]: () => ({
    policy: { min_batches: 25, min_seconds: 2, overhead_target: .05 },
    geometry: { batch_size: 64, sequence_samples: 50, sample_rate_hz: 800e6, frame_stride: 16 },
    preview: { source: 'final_test', samples: 2560, metrics: { NMSE: -30, EVM: -24 }, units: { NMSE: 'dB', EVM: 'dB' }, plots: {}, updated_at: '2026-09-12T11:00:00Z' },
  }) })
  renderWithProviders(<LiveRunDashboard run={run} stream={stream} metrics={[]} />)
  await screen.findByText('-24.00')
  expect(screen.getAllByText('dB')).toHaveLength(2)
  expect(screen.getByText(/400 complex I\/Q samples per batch @ 800 MSa\/s/)).toBeInTheDocument()
  expect(screen.getByRole('progressbar', { name: 'Batch progress' })).toHaveAttribute('aria-valuenow', '25')
  expect(screen.getByRole('progressbar', { name: 'Epoch progress' })).toBeInTheDocument()
})

test('epoch completion stays stable when validation starts a new batch counter', () => {
  mockApi({})
  const record = { ...run, progress_epoch: 2, progress_total_epochs: 10 }
  const { rerender } = renderWithProviders(<LiveRunDashboard run={record} stream={{ ...stream, batchProgress: { phase: 'train', epoch: 2, batch: 100, total_batches: 100 } }} metrics={[]} />)
  expect(screen.getByRole('progressbar', { name: 'Epoch progress' })).toHaveAttribute('aria-valuenow', '20')
  expect(screen.getByRole('progressbar', { name: 'Batch progress' })).toHaveAttribute('aria-valuenow', '100')
  rerender(<LiveRunDashboard run={record} stream={{ ...stream, batchProgress: { phase: 'val', epoch: 2, batch: 1, total_batches: 10 } }} metrics={[]} />)
  expect(screen.getByRole('progressbar', { name: 'Epoch progress' })).toHaveAttribute('aria-valuenow', '20')
  expect(screen.getByRole('progressbar', { name: 'Batch progress' })).toHaveAttribute('aria-valuenow', '10')
})

test('remaining time and speed come from the measured epochs, and only while the run is followed live', async () => {
  mockApi({})
  const record = { ...run, progress_epoch: 2, progress_total_epochs: 10 }
  const at = new Date('2026-12-01T10:02:15Z')
  const timing = { epoch: 2, startedAt: Date.parse('2026-12-01T10:02:00Z'), epochs: [60_000, 60_000], first: null, last: null, speed: 12.345 }
  const measured = { ...stream, lastUpdate: at, timing, batchProgress: { phase: 'train', epoch: 2, batch: 25, total_batches: 100 } }
  const { rerender } = renderWithProviders(<LiveRunDashboard run={record} stream={measured} metrics={[]} />)
  // 8 epochs of a minute, less the 15 s that passed in this one
  expect(screen.getByTestId('time-remaining')).toHaveTextContent('About 8 min of training left · 60 sec per epoch · 12.3 batches/s')
  rerender(<LiveRunDashboard run={record} stream={{ ...measured, timing: { ...timing, epochs: [], speed: null } }} metrics={[]} />)
  expect(screen.getByTestId('time-remaining')).toHaveTextContent('The remaining time appears once this run has been measured for a few batches.')
  expect(screen.getByTestId('time-remaining')).not.toHaveTextContent(/\d/)
  rerender(<LiveRunDashboard run={record} stream={{ ...measured, timing: { ...timing, epoch: 0, epochs: [], speed: 5, last: { batch: 25, at: 0 } } }} metrics={[]} />)
  expect(screen.getByTestId('time-remaining')).toHaveTextContent('At least 3 min of training left. Validation time is added once the first epoch is complete. · 5 batches/s')
  for (const [status, connection] of [['running', 'disconnected'], ['cancel_requested', 'live'], ['succeeded', 'ended']] as const) {
    rerender(<LiveRunDashboard run={{ ...record, status }} stream={{ ...measured, connection }} metrics={[]} />)
    expect(screen.queryByTestId('time-remaining')).not.toBeInTheDocument()
  }
})

test('completion events do not replace the last saved batch with an empty counter', async () => {
  mockApi({ [`GET /api/v1/runs/${run.run_id}/live`]: () => ({
    geometry: null, preview: null, last_batch: { phase: 'evaluate', batch: 6, total_batches: 6, sequences: 6, sequence_samples: 2560 },
  }) })
  renderWithProviders(<LiveRunDashboard run={{ ...run, status: 'succeeded' }} stream={{ ...stream, batchProgress: { phase: 'completed' } }} metrics={[]} />)
  expect(await screen.findByText(/Batch 6 \/ 6/)).toBeInTheDocument()
  expect(screen.queryByText(/Batch 0 \/ —/)).not.toBeInTheDocument()
  expect(screen.getByRole('progressbar', { name: 'Batch progress' })).toHaveAttribute('aria-valuenow', '100')
})

test('a spectral-profile DPD test shows its own metrics without an epoch curve', async () => {
  mockApi({ [`GET /api/v1/runs/${run.run_id}/live`]: () => ({
    policy: { min_batches: 25, min_seconds: 2, overhead_target: .05 }, geometry: null,
    preview: { source: 'final_test', metric_profile: 'general-spectral-v1', samples: 2560,
      metrics: { NMSE: -30, IBE: -28, ACPR_L: -40, ACPR_R: -39 }, units: { NMSE: 'dB', IBE: 'dB', ACPR_L: 'dBc', ACPR_R: 'dBc' }, plots: {}, updated_at: '2026-09-12T11:00:00Z' },
  }) })
  renderWithProviders(<LiveRunDashboard run={{ ...run, task: 'run_dpd', status: 'succeeded' }} stream={stream} metrics={[{ epoch: 1, split: 'test_probe', values: { ACLR_AVG: -37 } }]} />)
  expect(await screen.findByText('ACPR_L')).toBeInTheDocument()
  expect(screen.getByText('IBE')).toBeInTheDocument()
  expect(screen.queryByText(/per epoch/)).not.toBeInTheDocument()
  expect(screen.queryByText(/batches and/)).not.toBeInTheDocument()
})
