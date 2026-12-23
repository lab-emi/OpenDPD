import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { vi } from 'vitest'
import { Route, Routes, useLocation } from 'react-router'
import fixture from '@mocks/generator_presets.json'
import { fixtureCatalog, nrTmRoutes } from '@/test/nrTestModelFixtures'
import { mockApi, renderWithProviders } from '@/test/utils'
import { SignalGeneratorPage } from './SignalGeneratorPage'
import { StudioWorkflowProvider } from '@/workflow/StudioWorkflow'
import { RouteContent } from '@/components/RouteContent'

vi.mock('@/components/PlotlyChart', () => ({ PlotlyChart: ({ title }: { title: string }) => <div>{title}</div> }))
beforeEach(() => vi.spyOn(window, 'scrollTo').mockImplementation(() => undefined))

const fixturePresets = fixture.data
const nrDefault = fixtureCatalog().default_config.preset_id
const config = fixturePresets[0]!.config
const result = {
  signal_id: `sg-${'a'.repeat(64)}`, iq_sha256: 'b'.repeat(64), config, coverage: 'numerology',
  download_url: `/api/v1/signal-generator/signals/sg-${'a'.repeat(64)}/download`,
  analysis: { sample_count: 131072, duration_ms: 1.0666, sample_rate_hz: 122.88e6, subcarrier_spacing_hz: 30000, useful_symbol_us: 33.3333, cp_lengths_samples: [352, 288], complete_symbols: 29, trailing_samples: 100, active_carriers: 612, data_carriers: 560, pilot_carriers: 52, rms: .2, peak: .8, papr_db: 12.04, mean_power_dbfs: -13.98, occupied_bandwidth_99_hz: 18.36e6, dc_magnitude: .001, evm_percent: .000002, evm_symbols: 16, time_us: [0, 1], time_i: [.1, .2], time_q: [.2, .1], time_envelope: [.22, .22], frequency_mhz: [-10, 10], psd_dbfs_hz: [-70, -70], constellation_i: [-1, 1], constellation_q: [1, -1], reference_i: [-1, 1], reference_q: [1, -1], ccdf_db: [0, 10], ccdf_probability: [.5, .01], allocation: [{ channel: 1, subcarriers: [-1, 1], pilots: [1], modulation_order: 64, power_db: 0 }], notes: ['SYNTHETIC'] },
}

/** `catalog: false` leaves the test-model endpoints unanswered (404), as on a server that predates them. */
function setup({ catalog = true }: { catalog?: boolean } = {}, extraRoutes: Parameters<typeof mockApi>[0] = {}) {
  const signals: Record<string, typeof result> = {}
  const routes: Parameters<typeof mockApi>[0] = {
    'GET /api/v1/signal-generator/presets': () => fixturePresets,
    'GET /api/v1/system/capabilities': () => ({ custom_dataset_imports: true }),
    'POST /api/v1/signal-generator/batches': (_url, init) => {
      const configs = JSON.parse(String(init.body)).configs as typeof config[]
      return configs.map((c, i) => {
        const id = 'sg-' + (i === 0 ? 'a' : 'b').repeat(64)
        signals[id] = { ...result, signal_id: id, config: c }
        return { signal_id: id, name: c.preset_id, dataset_id: 'sds-' + 'd'.repeat(64), dataset_name: JSON.parse(String(init.body)).dataset_name }
      })
    },
    'POST /api/v1/signal-generator/validate': (_url, init) => JSON.parse(String(init.body)),
    ...(catalog ? nrTmRoutes() : {}),
  }
  for (const letter of ['a', 'b']) {
    const id = 'sg-' + letter.repeat(64)
    routes['GET /api/v1/signal-generator/signals/' + id] = () => signals[id]
  }
  return mockApi({ ...routes, ...extraRoutes })
}

function Probe() { const location = useLocation(); return <output data-testid="location">{location.pathname}{location.search}</output> }

test('Jeffrey’s Test Signals loads the selected capture and passes it to Virtual PA', async () => {
  const endpoint = '/api/v1/signal-generator/pa-standard-signals'
  const datasetId = 'sds-' + 'e'.repeat(64)
  const qam = 'qam16-rrc035-10k-avg'
  const repository = 'https://github.com/noyades/PA-standard-sig'
  const { calls } = setup({}, {
    ['GET ' + endpoint]: () => ({ repository_url: repository, paper_url: 'https://doi.org/10.1109/MSSC.2026.3724620',
      dataset_url: 'https://doi.org/10.5281/zenodo.24826973', signals: [
        { signal_id: 'nr-dl-20mhz', label: '5G NR downlink', family: 'nr', n_samples: 524288, sample_rate_hz: 61.44e6,
          bandwidth_hz: 20e6, samples_per_symbol: null, rolloff: null, published_papr_db: 11.61 },
        { signal_id: qam, label: '16-QAM · Average PAPR', family: 'qam', n_samples: 40000, sample_rate_hz: null,
          bandwidth_hz: null, samples_per_symbol: 4, rolloff: .35, published_papr_db: 5.86 },
      ] }),
    ['POST ' + endpoint]: () => ({ signal_id: result.signal_id, dataset_id: datasetId, dataset_name: 'usr_pa_in_jeffrey_qam16_n1' }),
    ['GET /api/v1/signal-generator/datasets/' + datasetId]: () => ({
      dataset_id: datasetId, name: 'usr_pa_in_jeffrey_qam16_n1', kind: 'pa_input',
      signals: [{ origin: 'reference', label: '16-QAM · Average PAPR', source: { kind: 'generated', source_id: result.signal_id } }],
    }),
    ['GET /api/v1/signal-generator/signals/' + result.signal_id]: () => ({
      ...result, origin: 'reference', coverage: 'published_reference',
      config: { waveform: 'imported', preset_id: qam, sample_rate_hz: 40e6, bandwidth_hz: 13.5e6 },
      analysis: { ...result.analysis, allocation: [], evm_percent: null, notes: [] },
    }),
  })
  const initial = renderWithProviders(<><SignalGeneratorPage /><Probe /></>, { route: '/signal-generator' })
  await userEvent.click(await screen.findByRole('button', { name: /Jeffrey’s Test Signals/ }))
  const waveform = await screen.findByRole('combobox', { name: 'PA benchmark waveform' })
  expect(screen.getByRole('link', { name: 'PA Standard Signal Library' })).toHaveAttribute('href', repository)
  expect(screen.getByText(/61.44 MS\/s · 20 MHz/)).toBeVisible()
  expect(screen.queryByRole('spinbutton', { name: 'Symbol rate (MBd)' })).not.toBeInTheDocument()
  await userEvent.click(waveform)
  await userEvent.click(screen.getByRole('option', { name: '16-QAM · Average PAPR' }))
  fireEvent.change(screen.getByRole('spinbutton', { name: 'Symbol rate (MBd)' }), { target: { value: '10' } })
  expect(screen.getByText(/40 MS\/s · 13.5 MHz/)).toBeVisible()
  await userEvent.click(screen.getByRole('button', { name: 'Load & preview' }))
  expect(await screen.findByText('Published reference')).toBeVisible()
  const query = '?family=pa-standard&dataset=' + datasetId
  const previewRoute = '/signal-generator/preview' + query
  expect(screen.getByTestId('location')).toHaveTextContent(previewRoute)
  expect(screen.getByRole('link', { name: 'Edit signal setup' })).toHaveAttribute('href', '/signal-generator' + query)
  expect(calls.find(c => c.method === 'POST' && c.path === endpoint)?.body).toEqual({ signal_id: qam, symbol_rate_hz: 10e6 })
  expect(screen.getByRole('link', { name: 'Choose Virtual PA' })).toHaveAttribute('href', expect.stringContaining('dataset=' + datasetId))
  expect(screen.getByRole('button', { name: 'Download dataset' })).toBeEnabled()
  initial.unmount()
  renderWithProviders(<SignalGeneratorPage />, { route: previewRoute })
  expect(await screen.findByText('Published reference')).toBeVisible()
  expect(calls.filter(c => c.method === 'POST' && c.path === endpoint)).toHaveLength(1)
  await userEvent.click(screen.getByRole('link', { name: 'Edit signal setup' }))
  expect(await screen.findByRole('spinbutton', { name: 'Symbol rate (MBd)' })).toHaveValue(10)
})

test('editable dataset name survives setup edits, validates its prefix, and is saved with the batch', async () => {
  const { calls } = setup()
  renderWithProviders(<SignalGeneratorPage />, { route: '/signal-generator' })
  const field = await screen.findByRole('textbox', { name: 'PA input dataset name' })
  // The NR family opens on the standard test models: TM1.1 with 20 MHz and 30 kHz, QPSK; bandwidth_hz = 612 x 30 kHz + 30 kHz = 18.39 MHz.
  expect(field).toHaveValue('syn_pa_in_nrtm1p1_bw18p39M_q4_c1_n1')
  fireEvent.change(field, { target: { value: 'syn_pa_in_bench_n2' } })
  await userEvent.click(screen.getByRole('button', { name: /02 ·.*Wi-Fi 6/ }))
  await userEvent.click(screen.getByTestId('preset-wifi6-20'))
  expect(field).toHaveValue('syn_pa_in_bench_n2')
  await userEvent.click(screen.getByRole('button', { name: 'Use automatic name' }))
  // The NR default was never chosen by the user, so it left with its card and is not part of the dataset.
  expect(field).toHaveValue('syn_pa_in_w6_bw20M_q1024_c1_n1')
  fireEvent.change(field, { target: { value: 'wrong-prefix' } })
  expect(screen.getByRole('button', { name: 'Generate & preview' })).toBeDisabled()
  fireEvent.change(field, { target: { value: 'syn_pa_in_bench_n2' } })
  await userEvent.click(screen.getByRole('button', { name: 'Generate & preview' }))
  await screen.findByTestId('signal-generator-results')
  expect(calls.find(c => c.path.endsWith('/batches'))?.body).toMatchObject({ dataset_name: 'syn_pa_in_bench_n2' })
  expect(within(screen.getByTestId('generator-preview-actions')).getByRole('heading', { name: 'Use this Signal: syn_pa_in_bench_n2' })).toBeVisible()
  expect(screen.getByRole('button', { name: 'Download dataset' })).toBeEnabled()
  expect(screen.getByRole('link', { name: 'Open in Signal Analyzer' })).toHaveAttribute('href', expect.stringContaining('dataset=sds-'))
})

test('opening another family card drops the untouched default, and Generate waits for a signal of that family', async () => {
  const { calls } = setup()
  renderWithProviders(<SignalGeneratorPage />, { route: '/signal-generator' })
  const generate = await screen.findByRole('button', { name: 'Generate & preview' })
  await waitFor(() => expect(generate).toBeEnabled())
  await userEvent.click(screen.getByRole('button', { name: /02 ·.*Wi-Fi 6/ }))
  expect(screen.queryByTestId('selected-preset-' + nrDefault)).not.toBeInTheDocument()
  expect(generate).toBeDisabled()
  expect(generate).toHaveAccessibleDescription('Select at least one Wi-Fi 6 signal below to generate it.')
  expect(screen.getByText(/Synthetic engineering stimuli with NR \/ WLAN numerology/)).toBeVisible()
  expect(screen.queryByText(/3GPP TS 38\.141-1 test-model definition/)).not.toBeInTheDocument()
  // Going back restores the default; leaving it again and choosing a preset generates that preset alone.
  await userEvent.click(screen.getByRole('button', { name: /01 ·.*5G NR/ }))
  expect(screen.getByTestId('selected-preset-' + nrDefault)).toBeVisible()
  await waitFor(() => expect(generate).toBeEnabled())
  await userEvent.click(screen.getByRole('button', { name: /02 ·.*Wi-Fi 6/ }))
  await userEvent.click(screen.getByTestId('preset-wifi6-20'))
  await userEvent.click(generate)
  await screen.findByTestId('signal-generator-results')
  const sent = calls.find(c => c.path.endsWith('/batches'))?.body as { configs: Array<{ preset_id: string }> }
  expect(sent.configs.map(c => c.preset_id)).toEqual(['wifi6-20'])
})

test('a signal the user chose stays selected under another card, which says why Generate is off', async () => {
  setup()
  renderWithProviders(<SignalGeneratorPage />, { route: '/signal-generator' })
  await userEvent.click(await screen.findByRole('button', { name: /02 ·.*Wi-Fi 6/ }))
  await userEvent.click(screen.getByTestId('preset-wifi6-20'))
  const generate = screen.getByRole('button', { name: 'Generate & preview' })
  expect(generate).toBeEnabled()
  await userEvent.click(screen.getByRole('button', { name: /03 ·.*Wi-Fi 7/ }))
  expect(screen.getByTestId('selected-preset-wifi6-20')).toBeVisible()
  expect(generate).toBeDisabled()
  expect(generate).toHaveAccessibleDescription(/^No Wi-Fi 7 signal is selected.*already selected: .*20 MHz/)
  await userEvent.click(screen.getByTestId('preset-wifi7-20'))
  expect(generate).toBeEnabled()
  expect(screen.getByText('2 / 16 presets selected')).toBeVisible()
})

test('matrix selection keeps different preset lengths and disables stale exports (server without test-model endpoints)', async () => {
  const { calls } = setup({ catalog: false })
  renderWithProviders(<Routes><Route element={<RouteContent />}><Route path="signal-generator/*" element={<SignalGeneratorPage />} /></Route></Routes>, { route: '/signal-generator' })
  expect(calls.filter(c => c.method === 'POST')).toHaveLength(0)
  await screen.findByRole('heading', { name: 'Signal setup' })
  expect(screen.queryByRole('combobox', { name: 'Preset' })).not.toBeInTheDocument()
  expect(screen.queryByRole('button', { name: /Wi-Fi 8/ })).not.toBeInTheDocument()
  expect(screen.getByRole('checkbox', { name: 'Ideal PA-input filter (recommended)' })).toBeChecked()
  await userEvent.click(screen.getByRole('button', { name: 'Generate & preview' }))
  await screen.findByTestId('signal-generator-results')
  expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeEnabled()
  await userEvent.click(screen.getByRole('link', { name: 'Edit signal setup' }))
  await userEvent.click(screen.getByRole('button', { name: /02 ·.*Wi-Fi 6/ }))
  await userEvent.click(screen.getByTestId('preset-wifi6-20'))
  expect(screen.queryByRole('button', { name: 'Download PA input CSV' })).not.toBeInTheDocument()
  await userEvent.click(screen.getByRole('button', { name: 'Elapsed time' }))
  fireEvent.change(screen.getByLabelText('Equivalent duration (ms)'), { target: { value: '.25' } })
  expect(screen.getByTestId('generator-length')).toHaveTextContent('20,000 I/Q')
  await userEvent.click(screen.getByRole('link', { name: 'Open Preview' }))
  expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeDisabled()
  await userEvent.click(screen.getByRole('link', { name: 'Edit signal setup' }))
  expect(screen.getByLabelText('Equivalent duration (ms)')).toHaveValue(.25)
  await userEvent.click(screen.getByRole('button', { name: 'Generate & preview' }))
  await waitFor(() => expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeEnabled())
  expect(calls.filter(c => c.path === '/api/v1/signal-generator/batches').at(-1)?.body).toMatchObject({ configs: [
    { preset_id: 'nr-20', n_samples: 30720, filter_enabled: true },
    { preset_id: 'wifi6-20', length_mode: 'duration', duration_ms: .25, filter_enabled: true },
  ] })
  await userEvent.click(screen.getByRole('combobox', { name: 'Visualize a Signal in the Generated Dataset' }))
  expect(screen.getAllByRole('option')).toHaveLength(2)
  await userEvent.keyboard('{Escape}')
  await userEvent.click(screen.getByRole('link', { name: 'Edit signal setup' }))
  await userEvent.click(screen.getByTestId('remove-preset-nr-20'))
  await userEvent.click(screen.getByRole('link', { name: 'Open Preview' }))
  expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeDisabled()
  await userEvent.click(screen.getByRole('link', { name: 'Edit signal setup' }))
  await userEvent.click(screen.getByRole('button', { name: 'Generate & preview' }))
  await waitFor(() => expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeEnabled())
  expect(calls.filter(c => c.path === '/api/v1/signal-generator/batches').at(-1)?.body).toEqual({ configs: [expect.objectContaining({ preset_id: 'wifi6-20' })], dataset_name: 'syn_pa_in_w6_bw20M_q1024_c1_n1' })
  await userEvent.click(screen.getByRole('link', { name: 'Edit signal setup' }))
  fireEvent.keyUp(screen.getByTestId('selected-preset-wifi6-20'), { key: 'Delete' })
  expect(screen.getByRole('button', { name: 'Generate & preview' })).toBeDisabled()
  await userEvent.click(screen.getByRole('link', { name: 'Open Preview' }))
  expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeDisabled()
// This journey generates three times and crosses Generate/Preview repeatedly;
// allow the slower CI jsdom runner to finish all interactions and assertions.
}, 15000)

test('advanced OFDMA channels and pilots reach the generator request', async () => {
  const { calls } = setup()
  renderWithProviders(<SignalGeneratorPage />)
  // OFDMA channels belong to the generic matrix; the standard test models define their own allocation.
  await userEvent.click(await screen.findByRole('button', { name: 'Generic numerology matrix…' }))
  await userEvent.click(screen.getByTestId('preset-nr-20'))
  await userEvent.click(screen.getByTestId('remove-preset-' + nrDefault))
  await userEvent.click(screen.getByRole('button', { name: 'Generate & preview' }))
  await screen.findByTestId('signal-generator-results')
  await userEvent.click(screen.getByRole('link', { name: 'Edit signal setup' }))
  await userEvent.click(screen.getByRole('button', { name: 'Advanced parameters' }))
  await userEvent.click(screen.getByRole('checkbox', { name: 'Use the same settings for all channels' }))
  await userEvent.click(screen.getByRole('button', { name: 'Add OFDMA channel' }))
  expect(screen.getAllByLabelText('Subcarriers including pilots')).toHaveLength(2)
  fireEvent.change(screen.getAllByLabelText('Subcarriers including pilots')[1]!, { target: { value: '52' } })
  await userEvent.click(screen.getByRole('combobox', { name: 'Pilot allocation' }))
  await userEvent.click(screen.getByRole('option', { name: 'Explicit signed bin indices' }))
  fireEvent.change(screen.getByLabelText('Pilot carrier indices'), { target: { value: '-39, 39' } })
  await userEvent.click(screen.getByRole('button', { name: 'Apply & regenerate' }))
  await waitFor(() => expect(calls.filter(c => c.path === '/api/v1/signal-generator/batches')).toHaveLength(2))
  expect(calls.filter(c => c.path === '/api/v1/signal-generator/batches').at(-1)?.body).toMatchObject({ configs: [{ channel_subcarriers: [612, 52], channel_modulations: [64, 64], channel_power_db: [0, 0], pilot_mode: 'explicit', pilot_indices: [-39, 39] }] })
})

test('generated signal is input-only, with separate exports and an explicit Virtual PA step', async () => {
  const { calls } = setup()
  renderWithProviders(<><SignalGeneratorPage /><Probe /></>)
  await screen.findByRole('heading', { name: 'Signal setup' })
  const setupPanel = screen.getByTestId('generator-setup')
  expect(within(setupPanel).getByRole('button', { name: 'Generate & preview' }).compareDocumentPosition(within(setupPanel).getByRole('heading', { name: 'Signal setup' })) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(screen.queryByTestId('signal-generator-results')).not.toBeInTheDocument()
  await userEvent.click(await screen.findByRole('button', { name: 'Generate & preview' }))
  await screen.findByTestId('signal-generator-results')
  expect(screen.getByTestId('location')).toHaveTextContent('/signal-generator/preview')
  expect(screen.queryByRole('heading', { name: 'Signal setup' })).not.toBeInTheDocument()
  const actions = screen.getByTestId('generator-preview-actions')
  expect(within(actions).getByRole('link', { name: 'Choose Virtual PA' })).toBeVisible()
  expect(actions.compareDocumentPosition(screen.getByTestId('signal-generator-results')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'PA Input Dataset' })).toBeVisible()
  expect(screen.getByText(/one input\/output CSV per preset/)).toBeVisible()
  expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeEnabled()
  expect(screen.getByRole('button', { name: 'Download input metadata JSON' })).toBeEnabled()
  await userEvent.click(screen.getByRole('link', { name: 'Choose Virtual PA' }))
  await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent('/pa-library?input=' + result.signal_id))
  expect(calls.some(c => c.path.includes('publication'))).toBe(false)
  expect(calls.some(c => c.path.endsWith('/dataset'))).toBe(false)
})

test('returning to Signal Generator restores the selected input without generating again', async () => {
  const key = 'opendpd-workflow-v1:generator-restore-test'
  localStorage.setItem(key, JSON.stringify({ version: 1, origin: 'generated', inputId: result.signal_id, inputName: 'Saved input', parameters: {} }))
  try {
    const { calls } = mockApi({
      'GET /api/v1/system/capabilities': () => ({ workspace: 'generator-restore-test', custom_dataset_imports: true }),
      'GET /api/v1/signal-generator/presets': () => fixturePresets,
      ['GET /api/v1/signal-generator/signals/' + result.signal_id]: () => result,
    })
    renderWithProviders(<StudioWorkflowProvider><SignalGeneratorPage /></StudioWorkflowProvider>)
    await screen.findByRole('heading', { name: 'Signal setup' })
    expect(screen.queryByTestId('signal-generator-results')).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('link', { name: 'Open Preview' }))
    await screen.findByTestId('signal-generator-results')
    expect(screen.getByRole('link', { name: 'Choose Virtual PA' })).toHaveAttribute('href', '/pa-library?input=' + result.signal_id)
    expect(calls.some(call => call.method === 'POST')).toBe(false)
  } finally { localStorage.removeItem(key) }
})

test('opening Preview before generation does not create a signal and offers a return to setup', async () => {
  const { calls } = setup()
  renderWithProviders(<><SignalGeneratorPage /><Probe /></>, { route: '/signal-generator/preview' })
  await screen.findByRole('heading', { name: 'Signal Generator · Preview' })
  expect(screen.getByRole('button', { name: 'Download PA input CSV' })).toBeDisabled()
  expect(screen.queryByTestId('signal-generator-results')).not.toBeInTheDocument()
  await userEvent.click(screen.getAllByRole('link', { name: 'Edit signal setup' })[0]!)
  expect(screen.getByTestId('location').textContent).toBe('/signal-generator')
  // Only the resolution of the default test model may be asked of the server; nothing is generated.
  expect(calls.filter(c => c.method === 'POST' && !c.path.endsWith('/nr-test-models/resolve'))).toHaveLength(0)
})

test('a configuration that cannot be loaded shows why where the user is looking', async () => {
  setup({}, { 'POST /api/v1/signal-generator/validate': () => ({ status: 422, body: { error: { code: 'invalid_signal', message: 'Invalid test signal configuration' } } }) })
  renderWithProviders(<SignalGeneratorPage />, { route: '/signal-generator' })
  const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
  await userEvent.upload(await screen.findByTestId('generator-config-upload'), new File(['{}'], 'signal-config.json', { type: 'application/json' }))
  const alert = await screen.findByText(/Invalid test signal configuration/)
  await waitFor(() => expect(document.activeElement).toContainElement(alert))
  expect(document.activeElement).not.toBe(document.body)
  expect(scroll).toHaveBeenCalledTimes(1)
})

test('a failed generation keeps the setup and does not navigate to Preview', async () => {
  mockApi({
    'GET /api/v1/signal-generator/presets': () => fixturePresets,
    'POST /api/v1/signal-generator/batches': () => ({ status: 422, body: { error: { code: 'invalid_signal', message: 'Invalid test signal configuration' } } }),
  })
  renderWithProviders(<><SignalGeneratorPage /><Probe /></>, { route: '/signal-generator' })
  await userEvent.click(await screen.findByRole('button', { name: 'Generate & preview' }))
  expect(await screen.findByRole('alert')).toHaveTextContent('Invalid test signal configuration')
  expect(screen.getByTestId('location').textContent).toBe('/signal-generator')
  expect(screen.getByRole('heading', { name: 'Signal setup' })).toBeVisible()
})
