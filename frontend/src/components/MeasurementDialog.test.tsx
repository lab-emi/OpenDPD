import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import datasetMock from '@mocks/dataset_builtin.json'
import runningMock from '@mocks/run_running.json'
import type { RunView } from '@/api/types'
import { mockApi, renderWithProviders } from '@/test/utils'
import { MeasurementDialog } from './MeasurementDialog'

const run = { ...(runningMock.data as unknown as RunView), task: 'run_dpd', status: 'succeeded' } as RunView
const capture = () => new File(['I,Q\n0.1,0.2\n'], 'with.csv', { type: 'text/csv' })

/** `recognised` is the source that the service finds for the uploaded samples. */
async function open(recognised: 'manual' | 'mock_adapter') {
  const api = mockApi({
    [`GET /api/v1/datasets/${run.dataset_id}`]: () => datasetMock.data,
    'POST /api/v1/datasets/upload': () => ({ status: 201, body: { root_id: 'imports', path: 'uploads/a.csv', size_bytes: 12 } }),
    'POST /api/v1/experiments/validate': () => ({ ok: true, errors: [], warnings: [], resolved: { measurement: { source: recognised } } }),
    'POST /api/v1/runs': () => ({ status: 201, body: { ...run, run_id: 'run-new', task: 'evaluate_measured' } }),
  })
  renderWithProviders(<MeasurementDialog run={run} onClose={() => {}} />)
  await waitFor(() => expect(screen.getByLabelText(/Capture sample rate/)).not.toHaveValue(null))
  await userEvent.upload(screen.getByLabelText('Capture with DPD'), capture())
  await userEvent.type(screen.getByLabelText(/Device under test/), 'PA')
  await userEvent.type(screen.getByLabelText(/^Drive/), '0 dBm')
  await userEvent.type(screen.getByLabelText(/Capture chain/), 'cable')
  const sources = () => api.calls.filter((c) => c.method === 'POST' && c.path === '/api/v1/runs').map((c) => (c.body as { config: { measurement: { source: string } } }).config.measurement.source)
  return { ...api, sources }
}

test('captures of a dry run are named before anything is submitted', async () => {
  const { calls, sources } = await open('mock_adapter')
  await userEvent.click(screen.getByRole('button', { name: 'Align and score' }))
  expect(await screen.findByText(/from a dry run with the mock adapter in this workspace, not from a PA/)).toBeVisible()
  expect(sources()).toEqual([])
  await userEvent.click(screen.getByRole('button', { name: 'Score and mark as MOCK' }))
  await waitFor(() => expect(sources()).toHaveLength(1))
  expect(calls.filter((c) => c.path === '/api/v1/datasets/upload')).toHaveLength(1)
})

test('an edit withdraws the notice, and the changed form is checked again', async () => {
  const { calls, sources } = await open('mock_adapter')
  await userEvent.click(screen.getByRole('button', { name: 'Align and score' }))
  await screen.findByText(/from a dry run with the mock adapter/)
  await userEvent.type(screen.getByLabelText(/Operator/), 'me')
  expect(screen.queryByText(/from a dry run with the mock adapter/)).not.toBeInTheDocument()
  await userEvent.click(screen.getByRole('button', { name: 'Align and score' }))
  await screen.findByText(/from a dry run with the mock adapter/)
  expect(calls.filter((c) => c.path === '/api/v1/experiments/validate')).toHaveLength(2)
  expect(sources()).toEqual([])
})

test('a capture of a PA is submitted at once, and the user can declare a dry run', async () => {
  const { sources } = await open('manual')
  await userEvent.click(screen.getByRole('button', { name: 'Align and score' }))
  await waitFor(() => expect(sources()).toEqual(['manual']))
  await userEvent.click(screen.getByRole('combobox', { name: /Source of the captures/ }))
  await userEvent.click(await screen.findByRole('option', { name: /mock adapter/ }))
  await userEvent.click(screen.getByRole('button', { name: 'Score and mark as MOCK' }))
  await waitFor(() => expect(sources()).toEqual(['manual', 'mock_adapter']))
})
