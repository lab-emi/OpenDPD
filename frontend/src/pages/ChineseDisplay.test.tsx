import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { vi } from 'vitest'
import comparisonMock from '@mocks/comparison_report_mock.json'
import dataset from '@mocks/dataset_builtin.json'
import general from '@mocks/metric_profile_general.json'
import measuredMock from '@mocks/result_dpd_measured_mock.json'
import reportMock from '@mocks/adaptation_report_mock.json'
import type { EvaluationResult } from '@/api/types'
import { taskLabel } from '@/components/ExperimentTasks'
import { MatlinkResults } from '@/components/MatlinkResults'
import { MeasurementSessions } from '@/components/MeasurementSessions'
import { RFFactsPanel } from '@/components/RFFactsPanel'
import { SignalGeneratorPlots } from '@/components/SignalGeneratorPlots'
import { SpectrumReview } from '@/components/SpectrumReview'
import { loadCatalogue, resetLanguage, setLanguage } from '@/i18n'
import { fixtureSignal } from '@/test/nrTestModelFixtures'
import { mockApi, renderWithProviders } from '@/test/utils'
import { ComparePage } from './ComparePage'
import { DatasetDetailPage } from './DatasetDetailPage'
import { HardwareCostsPage } from './HardwareCostsPage'
import { ResultDetailPage } from './ResultDetailPage'
import { RobustnessPage } from './RobustnessPage'
import { SweepBoardPage } from './SweepBoardPage'

vi.mock('@/components/PlotlyChart', () => ({ seriesSymbol: () => 'circle', PlotlyChart: () => null }))

// The service answers in English with fixed words and sentences; the pages translate them.
beforeAll(() => loadCatalogue('zh'))
beforeEach(() => setLanguage('zh'))
afterEach(() => resetLanguage())

test('an experiment matrix shows its state, tasks, reasons and warnings in Chinese', async () => {
  const cell = { cell_id: 'c1', entry_id: 'method-1', condition_id: 'b', seed: 0, epochs: 1, train_samples: 100, attempts: [] }
  mockApi({
    'GET /api/v1/sweeps': () => [{
      sweep_id: 's1', status: 'needs_attention', reason: 'service restarted; resume unfinished cells', elapsed_seconds: 3,
      preview: { draft: { title: 'M', max_wall_clock_seconds: 60 }, plan_sha256: 'a'.repeat(64), training_runs: 1, evaluation_runs: 0, errors: ['matrix needs 9 runs; declared limit is 4'],
        warnings: ['Fewer than three training seeds: this is a smoke/rehearsal matrix; seed spread is not established.'] },
      cells: [{ ...cell, task: 'zero_update', status: 'blocked', reason: 'run record missing' }, { ...cell, cell_id: 'c2', task: 'train_pa', status: 'cancel_requested' }],
    }],
  })
  renderWithProviders(<SweepBoardPage />, { route: '/sweeps', path: '/sweeps/*' })
  const matrix = await screen.findByRole('table', { name: '实验矩阵' })
  expect(matrix).toHaveTextContent('零更新')
  expect(matrix).toHaveTextContent('PA 模型训练')
  expect(document.body.textContent).not.toMatch(/needs_attention|service restarted|declared limit|Fewer than|zero_update|train_pa|blocked|cancel_requested|run record/)
  expect(screen.getByText('矩阵需要 9 次实验；声明的上限为 4')).toBeVisible()
})

test('an adaptation report is Chinese except for the names in it', async () => {
  const report = reportMock.data, sha = report.plan_sha256.slice(0, 12)
  mockApi({ 'GET /api/v1/adaptation/reports': () => [], 'GET /api/v1/datasets': () => [], [`GET /api/v1/adaptation/reports/${sha}`]: () => report })
  renderWithProviders(<RobustnessPage />, { route: `/robustness/${sha}`, path: '/robustness/:planSha' })
  const limits = await screen.findByTestId('limitations')
  expect(limits.textContent).not.toMatch(/nothing here|below the S17|training seed|have no number/)
  expect(limits).toHaveTextContent('不能推广到其他器件')
  expect(screen.getByTestId('adaptation-report')).not.toHaveTextContent('capture batches')
})

test('hardware costs translate the automatic entry and the notes', async () => {
  mockApi({
    'GET /api/v1/runs': () => [{ run_id: 'run-a', status: 'succeeded', result_id: 'res-a' }],
    'GET /api/v1/metrics/profiles': () => [general.data],
    'GET /api/v1/hardware/costs': () => ({
      missing: { 'run-b': 'The cost source checkpoint is unavailable.' },
      notes: ['Energy axes require a supplied power/energy report with a declared implementation boundary. No energy model is inferred.'],
      entries: [{ entry_id: 'cost-a', run_id: 'run-a', profile_id: 'general-spectral-v1', title: 'gru: stored tensors / affine operation count', source_kind: 'operation_count', source_type: 'checkpoint_shapes', source_file: { sha256: 'a' }, result_sha256: 'b', weights_sha256: 'c',
        values: { constant_bytes: 2048 }, precision: [{ module: 'checkpoint tensors', format: 'float32' }], metrics: [], metric_basis: 'stored result under its original execution semantics', rf_evidence_type: 'dpd_surrogate', execution_semantics: 'offline_segmented', synthetic: true,
        activity: 'dense affine execution; other operators not counted', limitations: ['No dynamic skipping is assumed or measured. Missing operator counts remain unavailable.'], target: 'PyTorch reference / shape-based operation estimate', boundary: 'model constants and recurrent state only; excludes RF chain, host runtime allocation and transport buffers', stale: false }],
    }),
  })
  renderWithProviders(<HardwareCostsPage />, { route: '/hardware?runs=run-a' })
  expect(await screen.findByText(/gru：已存储张量/)).toBeVisible()
  expect(document.body.textContent).not.toMatch(/stored|dense affine|unavailable|SYNTHETIC|Weights|Energy axes|excludes|No dynamic|offline_segmented|训练样本/)
})

test('a measurement session names roles, states and the power check in Chinese', async () => {
  const result = measuredMock.data as unknown as EvaluationResult
  const capture = { capture_id: 'capture-1', acquisition_id: 'bench-1', run_id: result.run_id, role: 'with_dpd', acquired_at: '2026-12-01T00:00:00Z' }
  const session = { session_id: 'ms-1', spec: { title: 'S', source: 'mock', dut: 'PA', profile_id: 'general-spectral-v1', captures: [capture], instruments: [{ instrument_id: 'g1', role: 'generator', model: 'X' }] }, result_hashes: {},
    captures: [{ capture, status: 'excluded', reason: null }], power_matching: 'Declared output-power span 0.1 dB; protocol tolerance 0.2 dB: matched.', warnings: [],
    repeats: [{ role: 'without_dpd', metric: 'ACPR_L', unit: 'dBc', n_independent_captures: 2, method: 'arithmetic statistics of stored capture metric values (including dB); sample SD with ddof=1; repeatability only, not total measurement uncertainty' }] }
  mockApi({ 'GET /api/v1/measurement-sessions': () => [session], 'GET /api/v1/measurement-sessions/ms-1': () => session })
  renderWithProviders(<MeasurementSessions result={result} />)
  expect(await screen.findByText('声明的输出功率跨度为 0.1 dB；协议容差 0.2 dB：匹配。')).toBeVisible()
  expect(screen.getByRole('table')).toHaveTextContent('无 DPD')
  expect(document.body.textContent).not.toMatch(/with_dpd|without_dpd|excluded|generator|arithmetic|Declared/)
})

test('the comparison names the differing settings in Chinese', async () => {
  mockApi({
    'GET /api/v1/results/compare': () => ({ ...comparisonMock.data, comparable: false, note: 'results differ in protocol; they are shown side by side with the differences and must not be ranked',
      pairs: [{ a: 'run-pa-0001', b: 'run-dpd-0001', incompatibilities: ['evidence type: pa_modeling vs dpd_surrogate', 'carrier frequency hz: 3500000000.0 vs not provided', 'run-pa-0001: output power not declared; physical power matching is unverified'] }] }),
  })
  renderWithProviders(<ComparePage />, { route: '/results/compare?runs=run-pa-0001&runs=run-dpd-0001', path: '/results/compare' })
  const verdict = await screen.findByTestId('compare-verdict')
  expect(verdict).toHaveTextContent('载波频率 (Hz): 3500000000.0 / 未提供')
  expect(verdict.textContent).not.toMatch(/evidence type|pa_modeling|results differ|not declared| vs /)
})

test('a generated signal explains its notes and warnings in Chinese', async () => {
  const signal = structuredClone(fixtureSignal('tm1p1-15k10m-plus-30k20m').signal)
  signal.analysis.nr_test_model!.warnings = ['Capture length of 1 ms is shorter than the standard 10 ms.']
  renderWithProviders(<SignalGeneratorPlots result={signal} stale={false} />)
  expect(screen.getByTestId('nrtm-result-warning')).toHaveTextContent('信号长度 1 ms 短于标准的 10 ms。')
  await userEvent.click(screen.getByRole('tab', { name: '指标与溯源' }))
  expect(screen.getByText(/^合成的复基带信号/)).toBeVisible()
})

test('dataset metadata has Chinese labels and values', async () => {
  const id = dataset.data.dataset_id
  mockApi({ [`GET /api/v1/datasets/${id}`]: () => dataset.data })
  renderWithProviders(<DatasetDetailPage />, { route: `/datasets/${id}?tab=metadata`, path: '/datasets/:datasetId' })
  const panel = await screen.findByRole('tabpanel')
  await waitFor(() => expect(within(panel).getByText('划分方法')).toBeVisible())
  expect(within(panel).getByText('采样率（Hz）')).toBeVisible()
  expect(within(panel).getByText('幅度单位')).toBeVisible()
  const terms = [...panel.querySelectorAll('dt')].map((term) => term.textContent ?? '')
  expect(terms.filter((term) => /_/.test(term) && !/\.(csv|json)$/.test(term))).toEqual([])
})

test('the traces, the recorded facts and the task of a measured result are Chinese', async () => {
  const result = measuredMock.data as unknown as EvaluationResult
  const trace = (name: string, role: string, source: string) => ({ name, role, source, psd_db: [-70, -60, -70] })
  mockApi({
    [`GET /api/v1/artifacts/${result.run_id}/plot-spectrum`]: () => ({ axis: 'hz', frequency: [-20e6, 0, 20e6], estimator: 'stored Welch display', traces: [
      trace('target input x', 'input', 'played signal'), trace('u = DPD(x) as played', 'predistorted', 'played signal'), trace('linear target g*x', 'reference', 'linear target'),
      trace('measured PA output with DPD', 'primary', 'measured capture'), trace('measured PA output', 'reference', 'synthetic dataset'),
    ] }),
    'GET /api/v1/figures': () => [],
    [`GET /api/v1/results/${result.run_id}/review`]: () => ({ facts: [
      { key: 'dataset_origin', label: 'Dataset origin', value: 'measured', unit: null, source: 'not recorded' },
      { key: 'dut', label: 'PA / DUT', value: 'normalized', unit: null, source: 'not recorded' },
    ], bands: [], revisions: [], profile: { description: '' }, provenance: {} }),
  })
  renderWithProviders(<><SpectrumReview results={[result]} referenceRunId={result.run_id!} /><RFFactsPanel result={result} /></>)
  await userEvent.type(await screen.findByLabelText('频率游标 (MHz)'), '9')
  await waitFor(() => expect(screen.getByTestId('rf-facts')).toHaveTextContent('实测'))
  expect(document.body.textContent).not.toMatch(/target input|linear target|measured|synthetic|played|capture|reference|predistorted/)
  expect(document.body).toHaveTextContent('合成 PA 输出')
  expect(screen.getByTestId('rf-facts')).toHaveTextContent('normalized')  // what a user typed stays
  expect(taskLabel('evaluate_measured')).toBe('实测评分')
})

test('the reference of a measured result explains its gain in Chinese', async () => {
  mockApi({ 'GET /api/v1/results/run-meas-0001': () => measuredMock.data, 'GET /api/v1/results/run-meas-0001/profiles': () => [], 'GET /api/v1/metrics/profiles': () => [] })
  renderWithProviders(<ResultDetailPage />, { route: '/results/run-meas-0001', path: '/results/:runId' })
  const reference = (await screen.findByRole('heading', { name: '参考' })).parentElement!
  expect(reference).toHaveTextContent('复数最小二乘增益 = 2.31')
  expect(reference).not.toHaveTextContent('complex gain')
})

test('MATLINK names a built-in dataset like the other pages', async () => {
  const run = { run_id: 'run-a', name: 'A', task: 'train_pa', status: 'succeeded', model_key: 'gru', dataset_id: dataset.data.dataset_id, created_at: '2026-12-23T07:00:00Z' }
  mockApi({ 'GET /api/v1/runs': () => [run], 'GET /api/v1/runs/count': () => ({ total: 1 }), 'GET /api/v1/runs/run-a': () => run, 'GET /api/v1/datasets': () => [dataset.data] })
  renderWithProviders(<MatlinkResults connected={false} transfers={[]} busy={false} send={() => undefined} />)
  expect(await screen.findByText(/（内置实测数据）$/)).toBeVisible()
})
