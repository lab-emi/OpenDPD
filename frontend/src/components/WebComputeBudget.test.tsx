import { screen, waitFor } from '@testing-library/react'
import { mockApi, renderWithProviders } from '@/test/utils'
import { WebComputeBudget } from './WebComputeBudget'

test.each([14400, 0, undefined])('shows the server allowance and handles legacy sessions (%s)', async seconds => {
  const compute_budget = seconds === undefined ? undefined : { remaining_runs: 36, run_seconds: 3600, remaining_seconds: seconds }
  mockApi({ 'GET /api/v1/session': () => ({ authenticated: true, mode: 'web', compute_budget }) })
  const { client } = renderWithProviders(<WebComputeBudget />)
  await waitFor(() => expect(client.getQueryState(['session'])?.status).toBe('success'))
  if (seconds === undefined) {
    expect(screen.queryByRole('alert')).toBeNull()
  } else {
    expect(await screen.findByRole('alert')).toHaveTextContent(seconds ? /4 hr.*36.*1 hr/ : /Compute time used up/)
  }
})

test('shows no remaining runs even if compute time remains', async () => {
  mockApi({ 'GET /api/v1/session': () => ({ authenticated: true, mode: 'web',
    compute_budget: { remaining_runs: 0, run_seconds: 3600, remaining_seconds: 14400 } }) })
  renderWithProviders(<WebComputeBudget />)
  expect(await screen.findByRole('alert')).toHaveTextContent('Run limit reached')
  expect(screen.queryByText(/4 hr/)).toBeNull()
})
