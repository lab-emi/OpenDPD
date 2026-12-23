import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import datasetMock from '@mocks/dataset_builtin.json'
import { mockApi, renderWithProviders } from '@/test/utils'
import { DatasetDetailPage } from './DatasetDetailPage'
import { StudioWorkflowProvider, useStudioWorkflow } from '@/workflow/StudioWorkflow'

const plotMock = vi.hoisted(() => vi.fn(() => Promise.resolve()))
vi.mock('plotly.js-basic-dist-min', () => ({ default: { react: plotMock, purge: vi.fn() } }))

const rawVersion = { version: 'raw-v1', base_version: null, created_at: '2026-09-06T08:00:00Z', params: null, code_version: null, fit_range: null, record: {}, n_samples: 20000, split: datasetMock.data.split, files: [], sha256: null }
const dataset = { ...datasetMock.data, dataset_id: 'mine', versions: [rawVersion] }
const report = {
  report_id: 'doc-20260906-abcd1234',
  dataset_id: 'mine',
  doctor_version: 'dataset-doctor-v1',
  generated_at: '2026-09-06T08:00:00Z',
  evaluation_blocked: false,
  schema_version: 1,
  dataset_raw_sha256: null,
  items: [
    { code: 'time_misalignment', severity: 'warning', title: 'Time misalignment', message: 'Output lags input by 6.0 samples', evidence: { delay_samples: 6, confidence: 0.98 }, suggestion: 'Apply delay correction', confidence: 0.98, blocking: false },
    { code: 'linear_gain_phase', severity: 'info', title: 'Linear gain and phase', message: 'gain 2.9 dB, phase 25.1 deg', evidence: { gain_db: 2.9, phase_deg: 25.1 }, blocking: false },
  ],
}

const inspection = {
  version: 'dataset-inspection-v1', dataset_id: 'mine', data_version: 'raw-v1', total_samples: 20000,
  sample_range: [0, 20000], metadata_complete: true, inspection_ready: true,
  diagnostics: { ...report, items: [] }, measurements: [], notes: [], spectrum: null, time: null, iq: null, am: null,
}

test('run doctor → accept estimates → preview → create a traceable version', async () => {
  let latest: unknown = null
  const { calls } = mockApi({
    'GET /api/v1/datasets/mine': () => dataset,
    'GET /api/v1/datasets/mine/analysis': () => ({ ...inspection, diagnostics: latest ?? inspection.diagnostics }),
    'POST /api/v1/datasets/mine/diagnostics': () => {
      latest = report
      return report
    },
    'POST /api/v1/datasets/mine/preprocess/preview': () => ({ n_samples_before: 20000, n_samples_after: 19994, record: {}, report_after: { ...report, items: [{ code: 'alignment_ok', severity: 'info', title: 'Aligned', message: 'residual 0.01 samples', evidence: { delay_samples: 0.01 }, blocking: false }] } }),
    'POST /api/v1/datasets/mine/preprocess': (_url, init) => ({ status: 201, body: { ...rawVersion, version: (JSON.parse(String(init.body)) as { version: string }).version, base_version: 'raw-v1', n_samples: 19994 } }),
  })
  renderWithProviders(<DatasetDetailPage />, { route: '/datasets/mine', path: '/datasets/:datasetId' })
  await userEvent.click(await screen.findByRole('tab', { name: /Dataset Doctor/ }))
  await userEvent.click(await screen.findByRole('button', { name: 'Run again' }))
  await screen.findByRole('article', { name: 'Time misalignment' })
  expect(screen.getByText('No blocking problems.')).toBeInTheDocument()

  await userEvent.click(screen.getByRole('button', { name: 'Preprocess…' }))
  const dialog = await screen.findByRole('dialog')
  await userEvent.click(within(dialog).getByRole('button', { name: 'Use doctor estimates' }))
  expect(within(dialog).getByLabelText('Delay correction (samples)')).toHaveValue('6')
  expect(within(dialog).getByLabelText('Gain correction (dB)')).toHaveValue('2.9')
  await userEvent.click(within(dialog).getByRole('button', { name: 'Preview' }))
  await within(dialog).findByRole('article', { name: 'Aligned' })
  expect(within(dialog).getByText(/19.994 samples; doctor after preprocessing/)).toBeInTheDocument()
  await userEvent.type(within(dialog).getByLabelText('New version name'), 'aligned-v1')
  await userEvent.click(within(dialog).getByRole('button', { name: 'Create version' }))
  await screen.findByText('Version aligned-v1 created.')
  const create = calls.find((c) => c.method === 'POST' && c.path === '/api/v1/datasets/mine/preprocess')
  expect(create?.body).toMatchObject({ version: 'aligned-v1', base_version: 'raw-v1', params: { delay_samples: 6, gain_db: 2.9, phase_deg: 25.1, normalize: 'none', remove_outliers: false } })
})

test('metadata editor sends the whole signal spec, carrying over fields it does not show', async () => {
  const { calls } = mockApi({
    'GET /api/v1/datasets/mine': () => dataset,
    'GET /api/v1/datasets/mine/analysis': () => inspection,
    'POST /api/v1/datasets/mine/manifest': (_url, init) => ({ ...dataset, ...(JSON.parse(String(init.body)) as object) }),
  })
  renderWithProviders(<DatasetDetailPage />, { route: '/datasets/mine', path: '/datasets/:datasetId' })
  await userEvent.click(await screen.findByRole('button', { name: 'Edit metadata' }))
  const dialog = await screen.findByRole('dialog')
  const nperseg = within(dialog).getByLabelText('PSD segment length (nperseg)')
  await userEvent.clear(nperseg)
  await userEvent.type(nperseg, '1280')
  await userEvent.click(within(dialog).getByRole('button', { name: 'Save metadata' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  const call = calls.find((c) => c.path === '/api/v1/datasets/mine/manifest')
  expect(call?.body).toMatchObject({ display_name: dataset.display_name, origin: 'measured', signal: { nperseg: 1280, modulation: '64QAM', sample_rate_hz: 800000000 } })
})

test('missing metadata names the fields, says what is off, and opens the editor at the first gap', async () => {
  let signal = { ...dataset.signal, sample_rate_hz: null as number | null, nperseg: null as number | null }
  const gaps = { code: 'metadata_missing', severity: 'error', title: 'Metadata required for evaluation is missing', message: '', evidence: {}, blocking: true }
  const ready = () => signal.sample_rate_hz !== null && signal.nperseg !== null
  mockApi({
    'GET /api/v1/datasets/mine': () => ({ ...dataset, signal }),
    'GET /api/v1/datasets/mine/analysis': () => ({ ...inspection, metadata_complete: ready(), inspection_ready: ready(), diagnostics: { ...report, evaluation_blocked: !ready(), items: ready() ? [] : [gaps] } }),
    'POST /api/v1/datasets/mine/manifest': (_url, init) => { signal = (JSON.parse(String(init.body)) as { signal: typeof signal }).signal; return { ...dataset, signal } },
  })
  renderWithProviders(<DatasetDetailPage />, { route: '/datasets/mine', path: '/datasets/:datasetId' })
  const train = await screen.findByRole('link', { name: 'Train PA & DPD Models' })
  expect(train).toHaveAttribute('aria-disabled', 'true')
  expect(train).toHaveAccessibleDescription(/no value for: Sample rate \(Hz\), PSD segment length \(nperseg\)\. Until they are filled in, training PA and DPD models and formal evaluation/)
  await userEvent.click(screen.getByRole('button', { name: 'Complete metadata' }))
  const dialog = await screen.findByRole('dialog')
  const rate = within(dialog).getByLabelText('Sample rate (Hz)')
  expect(rate).toHaveFocus()
  expect(rate).toHaveAccessibleDescription('Needed for training and evaluation')
  expect(within(dialog).getByLabelText('Signal bandwidth (Hz)')).not.toHaveAccessibleDescription()
  await userEvent.type(rate, '800e6')
  await userEvent.type(within(dialog).getByLabelText('PSD segment length (nperseg)'), '2560')
  await userEvent.click(within(dialog).getByRole('button', { name: 'Save metadata' }))
  await waitFor(() => expect(screen.getByRole('link', { name: 'Train PA & DPD Models' })).not.toHaveAttribute('aria-disabled'))
  expect(screen.queryByRole('button', { name: 'Complete metadata' })).not.toBeInTheDocument()
})

test('a problem other than metadata that switches training off is named and leads to the Doctor', async () => {
  const item = { code: 'non_finite', severity: 'error', title: 'NaN or Inf samples', message: '3 samples', evidence: {}, blocking: true }
  mockApi({
    'GET /api/v1/datasets/mine': () => dataset,
    'GET /api/v1/datasets/mine/analysis': () => ({ ...inspection, inspection_ready: false, diagnostics: { ...report, evaluation_blocked: true, items: [item] } }),
  })
  renderWithProviders(<DatasetDetailPage />, { route: '/datasets/mine', path: '/datasets/:datasetId' })
  expect(await screen.findByText(/off because Dataset Doctor found: NaN or Inf samples\./)).toBeVisible()
  await userEvent.click(screen.getByRole('button', { name: 'Open Dataset Doctor' }))
  expect(await screen.findByRole('article', { name: 'NaN or Inf samples' })).toBeVisible()
})

test('known dataset defaults to demodulated symbols and can switch back to raw samples', async () => {
  const rawTrace = { name: 'Input', role: 'input', i: [.01, .02], q: [.03, .04] }
  const symbols = [
    { name: 'Input', role: 'input', i: [-1, 1], q: [1, -1], n_symbols: 2, stride: 1, equalized: false },
    { name: 'PA output (equalized)', role: 'primary', i: [-.9, .95], q: [1.1, -1.05], n_symbols: 2, stride: 1, equalized: true },
  ]
  mockApi({
    'GET /api/v1/datasets/mine': () => dataset,
    'GET /api/v1/datasets/mine/analysis': () => ({ ...inspection,
      iq: { version: 'plots-v1', kind: 'iq', mode: 'samples', stride: 1, n_samples: 2, traces: [rawTrace] },
      constellation: { status: 'ok', dataset_name: 'DPA_200MHz', modulation: '64QAM', demodulator: 'datasets.DPA_200MHz.demod', sample_range: [0, 38400], source_sample_range: [0, 38400], traces: symbols, note: 'Dataset-specific equalization.' },
    }),
  })
  renderWithProviders(<DatasetDetailPage />, { route: '/datasets/mine', path: '/datasets/:datasetId' })
  await screen.findByRole('heading', { name: '64QAM · Constellation' })
  expect(screen.getByRole('button', { name: 'Symbols' })).toHaveAttribute('aria-pressed', 'true')
  await waitFor(() => expect(plotMock).toHaveBeenLastCalledWith(expect.anything(), expect.arrayContaining([
    expect.objectContaining({ x: symbols[0]!.i }), expect.objectContaining({ name: 'PA output (equalized)' }),
  ]), expect.anything(), expect.anything()))
  await userEvent.click(screen.getByRole('button', { name: 'Raw I/Q' }))
  expect(screen.getByRole('heading', { name: 'Raw I/Q' })).toBeInTheDocument()
  await waitFor(() => expect(plotMock).toHaveBeenLastCalledWith(expect.anything(), [expect.objectContaining({ x: rawTrace.i })], expect.anything(), expect.anything()))
})

test('a QAM label without a bound demodulator stays a raw I/Q plot with a reason', async () => {
  mockApi({
    'GET /api/v1/datasets/mine': () => dataset,
    'GET /api/v1/datasets/mine/analysis': () => ({ ...inspection,
      iq: { version: 'plots-v1', kind: 'iq', mode: 'samples', stride: 1, n_samples: 2, traces: [] },
      constellation: { status: 'unavailable', reason: 'No dataset-specific demodulator is bound.', traces: [], note: '' },
    }),
  })
  renderWithProviders(<DatasetDetailPage />, { route: '/datasets/mine', path: '/datasets/:datasetId' })
  await screen.findByRole('heading', { name: 'Raw I/Q' })
  expect(screen.queryByRole('button', { name: 'Symbols' })).not.toBeInTheDocument()
  expect(screen.getByTitle(/No dataset-specific demodulator is bound/)).toBeInTheDocument()
})

test('subdataset selection changes charts, metadata and training to its own sample rate', async () => {
  const captures = [
    { dataset_id: 'mine', preset_id: 'nr-20', label: 'NR · 20 MHz', n_samples: 20000, sample_rate_hz: 122.88e6, bandwidth_hz: 20e6 },
    { dataset_id: 'second', preset_id: 'wifi7-80', label: 'Wi-Fi 7 · 80 MHz', n_samples: 32768, sample_rate_hz: 320e6, bandwidth_hz: 80e6 },
  ]
  const { calls } = mockApi({
    'GET /api/v1/datasets/mine': () => ({ ...dataset, captures }),
    'GET /api/v1/datasets/mine/analysis': () => inspection,
    'GET /api/v1/datasets/second': () => ({ ...dataset, dataset_id: 'second', display_name: 'Wi-Fi capture', parent_dataset_id: 'mine', n_samples: 32768, signal: { ...dataset.signal, sample_rate_hz: 320e6, bandwidth_hz: 80e6 } }),
    'GET /api/v1/datasets/second/analysis': () => ({ ...inspection, dataset_id: 'second', total_samples: 32768 }),
  })
  renderWithProviders(<DatasetDetailPage />, { route: '/datasets/mine', path: '/datasets/:datasetId' })
  expect(await screen.findByRole('button', { name: 'Download all · ZIP' })).toBeVisible()
  expect(screen.getByRole('button', { name: 'Download CSV' })).toBeVisible()
  await userEvent.click(screen.getByRole('combobox', { name: 'Visualize subdataset' }))
  await userEvent.click(screen.getByRole('option', { name: /Wi-Fi 7 · 80 MHz/ }))
  await screen.findByRole('heading', { name: 'Wi-Fi capture' })
  expect(screen.getByText('320 MS/s')).toBeVisible()
  await waitFor(() => expect(calls.some(c => c.path === '/api/v1/datasets/second/analysis')).toBe(true))
  expect(screen.getByRole('link', { name: 'Train PA & DPD Models' })).toHaveAttribute('href', '/experiments/new?dataset=second&version=raw-v1')
})

test('opening another dataset clears the previous dataset training progress', async () => {
  const key = 'opendpd-workflow-v1:dataset-context-test'
  localStorage.setItem(key, JSON.stringify({ version: 1, origin: 'existing', datasetId: 'previous', datasetVersion: 'raw-v1', parameters: {}, paRunId: 'old-pa', dpdRunId: 'old-dpd' }))
  function Context() { const { state } = useStudioWorkflow(); return <output data-testid="dataset-workflow">{JSON.stringify(state)}</output> }
  mockApi({
    'GET /api/v1/system/capabilities': () => ({ workspace: 'dataset-context-test' }),
    'GET /api/v1/datasets/mine': () => dataset,
    'GET /api/v1/datasets/mine/analysis': () => inspection,
  })
  try {
    renderWithProviders(<StudioWorkflowProvider><DatasetDetailPage /><Context /></StudioWorkflowProvider>, { route: '/datasets/mine', path: '/datasets/:datasetId' })
    await waitFor(() => expect(JSON.parse(screen.getByTestId('dataset-workflow').textContent!)).toMatchObject({ datasetId: 'mine', datasetVersion: 'raw-v1', paRunId: null, dpdRunId: null }))
  } finally { localStorage.removeItem(key) }
})
