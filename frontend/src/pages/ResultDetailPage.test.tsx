import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { vi } from 'vitest'
import generalProfile from '@mocks/metric_profile_general.json'
import legacyProfile from '@mocks/metric_profile_legacy.json'
import ofdmProfile from '@mocks/metric_profile_ofdm_evm.json'
import resultMock from '@mocks/result_pa_modeling_mock.json'
import dpdMock from '@mocks/result_dpd_surrogate_mock.json'
import measuredMock from '@mocks/result_dpd_measured_mock.json'
import streamingMock from '@mocks/result_pa_streaming_mock.json'
import deploymentMock from '@mocks/deployment_manifest_mock.json'
import { mockApi, renderWithProviders } from '@/test/utils'
import { ResultDetailPage } from './ResultDetailPage'

vi.mock('plotly.js-basic-dist-min', () => ({ default: { react: vi.fn(() => Promise.resolve()), purge: vi.fn() } }))

const legacy = resultMock.data
const general = {
  ...legacy,
  result_id: 'res-pa-0001-general-spectral-v1',
  metric_profile_id: 'general-spectral-v1',
  models: legacy.models.map((m) => ({ ...m, training_path: 'least_squares' })),
  metrics: [
    { name: 'NMSE', value: -22.5, unit: 'dB', better: 'lower', status: 'ok', reason: null },
    { name: 'IBE', value: -23.1, unit: 'dB', better: 'lower', status: 'ok', reason: null },
    { name: 'ACPR_L', value: null, unit: 'dBc', better: 'lower', status: 'not_applicable', reason: 'adjacent channel band [100.0, 300.0] MHz exceeds the captured range' },
    { name: 'ACPR_R', value: -31.0, unit: 'dBc', better: 'lower', status: 'ok', reason: null },
  ],
}

test('result links preserve their released profile and refuse pending profiles in the GUI', async () => {
  const requested: Array<string | null> = []
  mockApi({
    'GET /api/v1/results/run-pa-0001': url => { requested.push(url.searchParams.get('profile')); return general },
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1', 'general-spectral-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data, generalProfile.data, ofdmProfile.data],
  })
  const view = renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001?profile=general-spectral-v1', path: '/results/:runId' })
  await screen.findByRole('heading', { name: 'NMSE (pooled)', level: 3 })
  expect(requested).toEqual(['general-spectral-v1'])
  view.unmount()
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001?profile=ofdm-lte20-evm-v1', path: '/results/:runId' })
  expect(await screen.findByRole('alert')).toHaveTextContent('not available in the GUI')
  expect(requested).toEqual(['general-spectral-v1'])
})

test('shows the profile behind every score, its definitions, and switches to another stored profile', async () => {
  const { calls } = mockApi({
    'GET /api/v1/results/run-pa-0001': (url) => (url.searchParams.get('profile') === 'general-spectral-v1' ? general : legacy),
    // the service stored a third result under a profile that is still pending cross-validation
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1', 'general-spectral-v1', 'ofdm-lte20-evm-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data, generalProfile.data, ofdmProfile.data],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001', path: '/results/:runId' })
  await screen.findAllByText('OpenDPD legacy · segment-averaged scores')
  expect(screen.getByRole('heading', { level: 3, name: 'NMSE (mean of segment dB)' })).toBeInTheDocument()
  await userEvent.click(screen.getByRole('button', { name: 'Definition of EVM' }))
  await screen.findByText(/Not a demodulated constellation EVM/)
  expect(screen.getByRole('button', { name: 'Metric definitions' })).toBeInTheDocument()

  await userEvent.click(screen.getByRole('button', { name: 'Metric definitions' }))
  await userEvent.click(screen.getByLabelText('Metric calculation'))
  expect(screen.getAllByRole('option').map((o) => o.textContent)).toEqual(['OpenDPD legacy · segment-averaged scores', 'General baseband · pooled error & leakage'])   // pending one hidden
  await userEvent.click(await screen.findByRole('option', { name: 'General baseband · pooled error & leakage' }))
  await screen.findByRole('heading', { level: 3, name: 'NMSE (pooled)' })
  expect(screen.getByText('-22.50 dB')).toBeInTheDocument()
  const acprL = screen.getByRole('region', { name: 'ACPR_L' })
  expect(within(acprL).getByText('not applicable')).toBeInTheDocument()
  expect(within(acprL).getByText(/exceeds the captured range/)).toBeInTheDocument()
  expect(calls.some((c) => c.path === '/api/v1/results/run-pa-0001' && c.method === 'GET')).toBe(true)
  expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('res-pa-0001-general-spectral-v1')
  expect(screen.getByText(/least squares/)).toBeInTheDocument()       // the training path is part of the evidence
})

test('a DPD result shows the x/u/y chain, baselines under one reference, coverage and the uncalibrated note', async () => {
  mockApi({
    'GET /api/v1/results/run-dpd-0001': () => dpdMock.data,
    'GET /api/v1/results/run-dpd-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
    'GET /api/v1/artifacts/run-dpd-0001/plot-spectrum': () => ({ version: 'plots-v1', axis: 'hz', sample_rate_hz: 800e6, nperseg: 4, n_samples: 16, frequency: [-400e6, -200e6, 0, 200e6], traces: [{ name: 'with DPD', role: 'primary', psd_db: [-80, -60, -60, -80] }], bands: { main: [-100e6, 100e6], adjacent: [] }, estimator: 'welch' }),
    'GET /api/v1/artifacts/run-dpd-0001/plot-time': () => ({ version: 'plots-v1', start: 0, n: 4, n_samples: 16, traces: [{ name: 'x', role: 'input', i: [0, 1, 0, -1], q: [1, 0, -1, 0] }] }),
    'GET /api/v1/artifacts/run-dpd-0001/plot-amam': () => ({ version: 'plots-v1', stride: 1, n_points: 4, n_samples: 4, amp_in: [0.1, 0.2, 0.3, 0.4], traces: [{ name: 'with DPD', role: 'primary', amp_out: [0.2, 0.4, 0.6, 0.8], phase_deg: [0, 0, 1, 2] }], note: '' }),
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-dpd-0001', path: '/results/:runId' })
  const chain = await screen.findByRole('region', { name: 'Signal chain' })
  const rows = within(chain).getAllByRole('row').slice(1)
  expect(rows.map((r) => r.getAttribute('data-stage'))).toEqual(['x', 'u', 'y'])
  expect(within(rows[2]!).getByText('simulated')).toBeInTheDocument()
  expect(within(rows[1]!).getByText(/u = DPD\(x\)/)).toBeInTheDocument()
  const baselines = screen.getByRole('region', { name: 'Baselines under the same reference' })
  expect(within(baselines).getByText('Surrogate without DPD')).toBeInTheDocument()
  expect(within(baselines).getByText('Measured PA without DPD')).toBeInTheDocument()
  expect(within(baselines).getByText('-26.82 dBc')).toBeInTheDocument()
  expect(within(baselines).getByText('-19.39 dBc')).toBeInTheDocument()
  expect(screen.getByTestId('surrogate-coverage')).toHaveTextContent('0.31% of the pre-distorted samples above the fitted peak')
  expect(screen.getByTestId('scaling')).toHaveTextContent('No physical calibration')
  const charts = screen.getByRole('region', { name: 'Charts' })
  await within(charts).findByTestId('spectrum-plot')
  expect(within(charts).getByTestId('output-waveform-i')).toBeInTheDocument()
  expect(within(charts).getByTestId('output-waveform-q')).toBeInTheDocument()
  expect(within(charts).getByTestId('am-am-plot')).toBeInTheDocument()
  expect(within(charts).getByTestId('am-pm-plot')).toBeInTheDocument()
})

test.each([[-5.7, '-5.70 dB', true], [-0.2, '-0.20 dB', false], [1.25, '+1.25 dB', false], [undefined, '', false]])('an output power change of %s dB is shown under the baselines and a drop is explained', async (change, shown, drop) => {
  mockApi({
    'GET /api/v1/results/run-dpd-0001': () => ({ ...dpdMock.data, output_power_change_db: change }),
    'GET /api/v1/results/run-dpd-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-dpd-0001', path: '/results/:runId' })
  const baselines = await screen.findByRole('region', { name: 'Baselines under the same reference' })
  const line = within(baselines).queryByTestId('output-power-change')
  if (change === undefined) return expect(line).toBeNull()      // stored before the change was recorded
  expect(line).toHaveTextContent(`relative to the same surrogate without DPD: ${shown}.`)
  expect(line!.textContent!.includes('may be power back-off rather than linearization')).toBe(drop)
})

test('the selected epoch counts from 1 and a synthetic dataset is never called measured', async () => {
  // stored before the reference text named the origin; only the dataset record tells
  mockApi({
    'GET /api/v1/results/run-dpd-0001': () => ({ ...dpdMock.data, selected_epoch: 0 }),
    'GET /api/v1/results/run-dpd-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
    'GET /api/v1/datasets': () => [{ dataset_id: dpdMock.data.dataset.dataset_id, display_name: 'Synthetic pair', origin: 'synthetic', source: { kind: 'upload' }, signal: {} }],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-dpd-0001', path: '/results/:runId' })
  expect(await screen.findByText(/selected epoch 1 ·/)).toBeInTheDocument()
  const baselines = screen.getByRole('region', { name: 'Baselines under the same reference' })
  expect(await within(baselines).findByText('Synthetic PA without DPD')).toBeInTheDocument()
  expect(within(baselines).queryByText(/Measured/)).not.toBeInTheDocument()
})

test.each([['synthetic', /^Dataset output · synthetic — synthetic PA output of the test split$/], ['measured', /^Measured output — measured PA output of the test split$/]])('the reference of a PA result on %s data names its origin', async (origin, expected) => {
  mockApi({
    'GET /api/v1/results/run-pa-0001': () => legacy,
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
    'GET /api/v1/datasets': () => [{ dataset_id: legacy.dataset.dataset_id, display_name: 'Synthetic pair', origin, source: { kind: 'upload' }, signal: {} }],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001', path: '/results/:runId' })
  await waitFor(() => expect(screen.getByRole('heading', { name: 'Reference' }).parentElement!.lastElementChild).toHaveTextContent(expected))
})

test('a result without plot artifacts says so instead of drawing anything', async () => {
  mockApi({
    'GET /api/v1/results/run-pa-0001': () => legacy,
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001', path: '/results/:runId' })
  const charts = await screen.findByRole('region', { name: 'Charts' })
  await within(charts).findByText(/No derived plot data/)
  expect(within(charts).queryByTestId('spectrum-plot')).not.toBeInTheDocument()
})

test('exporting a share package shows what was left out and a download link; reports link to the server', async () => {
  const manifest = {
    schema_version: 1,
    package_version: 1,
    kind: 'share',
    created_at: '2026-09-06T08:00:00Z',
    opendpd_version: '2.2.0.dev0',
    software: { opendpd_version: '2.2.0.dev0', python_version: '3.13', platform: 'linux' },
    run_id: 'run-pa-0001',
    task: 'train_pa',
    config_sha256: 'a'.repeat(64),
    seed: 0,
    dataset: { dataset_id: 'capture', raw_sha256: 'b'.repeat(64), preprocessing_version: 'raw-v1', split_version: 'contiguous-v1', source_kind: 'upload', included: false, how_to_obtain: 'ask the author for the capture with raw sha256 bbbb…' },
    references: [],
    files: [],
    reproduction: {},
    redaction: ['worker logs are not included', 'machine paths rewritten to <workspace>'],
    missing: ['dataset capture (raw sha256 bbbb…)'],
    retraining_note: 'Re-training is a new experiment, not a reproduction of the stored result.',
  }
  const { calls } = mockApi({
    'GET /api/v1/results/run-pa-0001': () => ({ ...legacy, is_mock: false }),
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
    'POST /api/v1/exports': () => ({ status: 201, body: { export_id: 'run-pa-0001-share-20260906T080000', filename: 'run-pa-0001-share-20260906T080000.zip', size_bytes: 2_621_440, download_url: '/api/v1/exports/run-pa-0001-share-20260906T080000', manifest } }),
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001', path: '/results/:runId' })
  const panel = await screen.findByRole('region', { name: 'Export and report' })
  expect(within(panel).getByRole('link', { name: 'Report (HTML)' })).toHaveAttribute('href', '/api/v1/results/run-pa-0001/report?format=html')
  expect(within(panel).getByRole('link', { name: 'Report (Markdown)' })).toHaveAttribute('href', '/api/v1/results/run-pa-0001/report?format=md')
  await userEvent.click(within(panel).getByRole('button', { name: 'Export share package' }))
  const ready = await screen.findByTestId('export-ready')
  expect(ready).toHaveTextContent('Package ready: run-pa-0001-share-20260906T080000.zip (2.5 MB)')
  expect(within(ready).getByRole('link', { name: 'Download package' })).toHaveAttribute('href', '/api/v1/exports/run-pa-0001-share-20260906T080000')
  expect(within(ready).getByText('machine paths rewritten to <workspace>')).toBeInTheDocument()
  expect(within(ready).getByText('dataset capture (raw sha256 bbbb…)')).toBeInTheDocument()
  expect(ready).toHaveTextContent('Re-training is a new experiment')
  const post = calls.find((c) => c.method === 'POST' && c.path === '/api/v1/exports')
  expect(post?.body).toEqual({ run_id: 'run-pa-0001', kind: 'share' })
})

test('the export panel is not offered for a mock result', async () => {
  mockApi({
    'GET /api/v1/results/run-pa-0001': () => legacy,
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001', path: '/results/:runId' })
  await screen.findAllByText('OpenDPD legacy · segment-averaged scores')
  expect(screen.queryByRole('region', { name: 'Export and report' })).not.toBeInTheDocument()
})

test('a measured result shows the attestation, the declared conditions, every capture with its hash and alignment, and the level difference', async () => {
  const measured = measuredMock.data
  mockApi({
    'GET /api/v1/results/run-meas-0001': () => measured,
    'GET /api/v1/results/run-meas-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-meas-0001', path: '/results/:runId' })
  await screen.findAllByText('OpenDPD legacy · segment-averaged scores')
  expect(screen.getByText('MOCK · DPD · measured')).toBeInTheDocument()
  const panel = screen.getByRole('region', { name: 'Measurement' })
  expect(within(panel).getByTestId('attestation')).toHaveTextContent('mock instrument adapter')
  expect(within(panel).getByText('example GaN Doherty PA, unit 2')).toBeInTheDocument()
  expect(within(panel).getByText('SMW200A -> PA -> 30 dB pad -> FSW (I/Q analyser)')).toBeInTheDocument()
  expect(within(panel).getByText('800 MS/s')).toBeInTheDocument()
  const withRow = panel.querySelector('[data-capture="with_dpd"]')!
  expect(within(withRow as HTMLElement).getByRole('link', { name: 'capture-with-dpd' })).toHaveAttribute('href', expect.stringContaining('/artifacts/run-meas-0001/capture-with-dpd'))
  expect(withRow).toHaveTextContent('bbbbbbbbbbbb')       // raw file hash, first 12 hex digits
  expect(withRow).toHaveTextContent('123')                // delay in samples
  expect(withRow).toHaveTextContent('7.28 dB')
  expect(withRow).toHaveTextContent('30 dBm')
  expect(panel.querySelector('[data-capture="without_dpd"]')).toHaveTextContent('9.16 dB')
  expect(screen.getByTestId('level-difference')).toHaveTextContent('-1.85 dB')
  expect(screen.getByTestId('level-difference')).toHaveTextContent('not attributable to the DPD alone')
  // the chain marks nothing as simulated, and the y stage links the capture
  const chain = screen.getByRole('region', { name: 'Signal chain' })
  expect(within(chain).queryByText('simulated')).not.toBeInTheDocument()
  expect(within(chain).getByText(/mock instrument adapter/)).toBeInTheDocument()
  const files = within(chain).getAllByRole('link').map(link => link.textContent)
  expect(files).toEqual(['Download played-signal', 'Download capture-with-dpd'])
  expect(screen.getByRole('region', { name: 'Baselines under the same reference' })).toHaveTextContent('Measured PA without DPD')
})

test('a streaming result shows how the signal was consumed: chunk consistency, look-ahead as samples and time, warm-up', async () => {
  const streaming = streamingMock.data
  mockApi({
    [`GET /api/v1/results/${streaming.run_id}`]: () => streaming,
    [`GET /api/v1/results/${streaming.run_id}/profiles`]: () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
  })
  renderWithProviders(<ResultDetailPage />, { route: `/results/${streaming.run_id}`, path: '/results/:runId' })
  const panel = await screen.findByTestId('execution')
  expect(within(panel).getByTestId('chunk-consistency')).toHaveTextContent('chunks of 1024 samples, the outputs match the full-sequence run of the same variant within 1e-4')
  expect(within(panel).getByText('streaming_stateful · recurrent state carried across chunks')).toBeInTheDocument()
  expect(within(panel).getByText('0 samples · 0 µs')).toBeInTheDocument()
  expect(within(panel).getByText('612 samples')).toBeInTheDocument()
  expect(within(panel).getByText(/not the measured latency of an implementation/)).toBeInTheDocument()
  expect(screen.getByText(/not comparable with offline_segmented results of gru/)).toBeInTheDocument()
  expect(screen.getByText(/gru_stream .* streaming_stateful/)).toBeInTheDocument()
})

const gruModel = { key: 'gru', display_name: 'GRU', family: 'recurrent', legacy_backbone: 'gru', training_method: 'gradient', roles: ['pa', 'dpd'], params: [], status: 'supported', devices_tested: ['cpu'], lookahead_samples: 0, lookahead_note: 'causal', execution_semantics: 'offline_segmented', weights_from: null, export_formats: ['fixed-point-v1'], constraints: null, reference: null, evidence: null }

test('a supported model exports a deployment package and the panel shows the verdict and the labelled numbers', async () => {
  const { calls } = mockApi({
    'GET /api/v1/results/run-pa-0001': () => legacy,
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
    'GET /api/v1/models': () => [gruModel],
    'POST /api/v1/deploy/exports': () => ({ status: 201, body: { export_id: 'run-pa-0001-deploy-1', filename: 'run-pa-0001-deploy-1.zip', size_bytes: 40960, download_url: '/api/v1/exports/run-pa-0001-deploy-1', manifest: deploymentMock.data } }),
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001', path: '/results/:runId' })
  await userEvent.click(await screen.findByRole('button', { name: 'Export deployment package (fixed-point-v1)' }))
  const ready = await screen.findByTestId('deploy-ready')
  expect(calls.find((c) => c.method === 'POST' && c.path === '/api/v1/deploy/exports')!.body).toEqual({ run_id: 'run-pa-0001' })
  expect(within(ready).getByTestId('deploy-verification')).toHaveTextContent('Bit-exact: c99 reference verified on 6 golden vectors.')
  expect(within(ready).getByRole('link', { name: 'Download run-pa-0001-deploy-1.zip' })).toHaveAttribute('href', '/api/v1/exports/run-pa-0001-deploy-1')
  const loss = within(ready).getByRole('table', { name: 'Float to fixed: quality loss' })
  expect(within(loss).getByRole('row', { name: /NMSE/ })).toHaveTextContent('-36.71-36.42+0.29')
  const resources = within(ready).getByTestId('deploy-resources')
  expect(resources).toHaveTextContent('1771 MAC per sample')
  expect(resources).toHaveTextContent('not available: nothing was synthesised')
  expect(resources).toHaveTextContent('energy is never inferred from MAC or parameter counts')
  expect(resources).toHaveTextContent('samples/s')
})

test('a model without the format gets the reason instead of a button', async () => {
  mockApi({
    'GET /api/v1/results/run-pa-0001': () => ({ ...legacy, models: legacy.models.map((m) => ({ ...m, model: { ...m.model, key: 'lstm' } })) }),
    'GET /api/v1/results/run-pa-0001/profiles': () => ['legacy-opendpd-v1'],
    'GET /api/v1/metrics/profiles': () => [legacyProfile.data],
    'GET /api/v1/models': () => [gruModel, { ...gruModel, key: 'lstm', display_name: 'LSTM', export_formats: [] }],
  })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-pa-0001', path: '/results/:runId' })
  expect(await screen.findByTestId('deploy-unsupported')).toHaveTextContent('No fixed-point specification for lstm. fixed-point-v1 covers gru')
  expect(screen.queryByRole('button', { name: 'Export deployment package (fixed-point-v1)' })).not.toBeInTheDocument()
})
