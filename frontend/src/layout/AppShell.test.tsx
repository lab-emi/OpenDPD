import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { Route, Routes, useLocation } from 'react-router'
import runMock from '@mocks/run_running.json'
import { mockApi, renderWithProviders } from '@/test/utils'
import { AppShell } from './AppShell'

function Page() {
  const location = useLocation()
  const [draft, setDraft] = useState('')
  return <><output data-testid="location">{location.pathname}{location.search}{location.hash}</output><label>Draft<input value={draft} onChange={(event) => setDraft(event.target.value)} /></label></>
}

function setup(route: string, task = 'train_pa') {
  vi.spyOn(window, 'scrollTo').mockImplementation(() => undefined)
  const { calls } = mockApi({
    'GET /api/v1/system/capabilities': () => ({ workspace: '/reset-test', version: 'test' }),
    'GET /api/v1/runs': () => [{ ...runMock.data, task, run_id: 'selected-run' }],
    'GET /api/v1/runs/selected-run': () => ({ ...runMock.data, task, run_id: 'selected-run' }),
    'GET /api/v1/runs/selected-run/logs': () => ({ lines: ['Actual saved log'], next_offset: 16, eof: true, size: 16 }),
  })
  renderWithProviders(<Routes><Route element={<AppShell />}><Route path="*" element={<Page />} /></Route></Routes>, { route })
  return calls
}

async function confirmReset() {
  await userEvent.click(screen.getByRole('button', { name: 'Reset page' }))
  await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Continue' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
}

test.each([
  ['/datasets/picked?tab=doctor&version=processed#chart', '/datasets'],
  ['/results/selected-run?profile=custom', '/results'],
  ['/results/compare?runs=one&runs=two', '/results'],
  ['/experiments?status=failed&q=search&page=3&size=25', '/experiments'],
  ['/experiments/new?task=train_dpd&dataset=picked&from=old#review', '/experiments/new?task=train_dpd'],
  ['/?panel=recent#bottom', '/'],
  ['/settings#devices', '/settings'],
  ['/about#contributors', '/about'],
  ['/signal-generator/preview?signal=old', '/signal-generator'],
])('reset returns %s to %s with draft and scroll position cleared', async (route, destination) => {
  const calls = setup(route)
  await userEvent.type(screen.getByLabelText('Draft'), 'Discard this progress')
  await confirmReset()
  expect(screen.getByTestId('location')).toHaveTextContent(destination)
  expect(screen.getByTestId('location').textContent).toBe(destination)
  expect(screen.getByLabelText('Draft')).toHaveValue('')
  expect(window.scrollTo).toHaveBeenCalledWith({ top: 0, left: 0, behavior: 'instant' })
  expect(screen.getByRole('alert')).toHaveTextContent('Reset complete.')
  expect(calls.every((call) => call.method === 'GET')).toBe(true)
})

test.each(['train_pa', 'evaluate_pa', 'train_dpd', 'run_dpd'])('a %s run restarts at setup without reusing the old progress URL', async (task) => {
  const calls = setup('/runs/selected-run?tab=logs', task)
  await waitFor(() => expect(calls.some((call) => call.path === '/api/v1/runs/selected-run')).toBe(true))
  await userEvent.click(await screen.findByRole('button', { name: /Terminal.*Running/ }))
  await screen.findByRole('log')
  await confirmReset()
  expect(screen.getByTestId('location').textContent).toBe(`/experiments/new?task=${task}`)
  expect(screen.getByRole('button', { name: /Terminal.*Running/ })).toHaveAttribute('aria-expanded', 'false')
  expect(calls.every((call) => call.method === 'GET')).toBe(true)
})

test('same-task reset clears the independent terminal tab and collapses it', async () => {
  setup('/experiments/new?task=train_pa')
  await userEvent.click(await screen.findByRole('button', { name: /Terminal.*Running/ }))
  await userEvent.click(within(screen.getByRole('tablist', { name: 'Terminal steps' })).getByRole('tab', { name: 'DPD Model Training' }))
  await confirmReset()
  const terminal = screen.getByRole('button', { name: /Terminal.*Running/ })
  expect(terminal).toHaveAttribute('aria-expanded', 'false')
  await userEvent.click(terminal)
  expect(within(screen.getByRole('tablist', { name: 'Terminal steps' })).getByRole('tab', { name: 'PA Model Training' })).toHaveAttribute('aria-selected', 'true')
})

test('the top bar keeps showing a run until its worker has stopped', async () => {
  const { calls } = mockApi({
    'GET /api/v1/system/capabilities': () => ({ workspace: '/reset-test', version: 'test' }),
    'GET /api/v1/runs': (url) => url.searchParams.get('status') === 'cancel_requested' ? [{ ...runMock.data, run_id: 'stopping-run', status: 'cancel_requested' }] : [],
  })
  renderWithProviders(<Routes><Route element={<AppShell />}><Route path="*" element={<Page />} /></Route></Routes>, { route: '/settings' })
  await waitFor(() => expect(screen.getByTestId('now-running')).toHaveTextContent('1 stopping'))
  expect(calls.filter((c) => c.path === '/api/v1/runs')).toHaveLength(2)
})

test('the top bar counts running and stopping runs separately and a run seen in both states once', async () => {
  const active = (id: string, status: string) => ({ ...runMock.data, run_id: id, status })
  mockApi({
    'GET /api/v1/system/capabilities': () => ({ workspace: '/reset-test', version: 'test' }),
    'GET /api/v1/runs': (url) => url.searchParams.get('status') === 'running' ? [active('a', 'running'), active('b', 'running')]
      : url.searchParams.get('status') === 'cancel_requested' ? [active('b', 'cancel_requested')] : [],
  })
  renderWithProviders(<Routes><Route element={<AppShell />}><Route path="*" element={<Page />} /></Route></Routes>, { route: '/settings' })
  await waitFor(() => expect(screen.getByTestId('now-running')).toHaveTextContent(/^1 running · 1 stopping$/))
})

test('the top bar does not repeat old counts while Studio does not answer', async () => {
  mockApi({
    'GET /api/v1/system/capabilities': () => ({ workspace: '/reset-test', version: 'test' }),
    'GET /api/v1/runs': () => { throw new TypeError('Failed to fetch') },
  })
  renderWithProviders(<Routes><Route element={<AppShell />}><Route path="*" element={<Page />} /></Route></Routes>, { route: '/settings' })
  await waitFor(() => expect(screen.getByTestId('now-running')).toHaveTextContent('Studio does not answer'))
})

test.each(['queued', 'running'])('the top bar shows a %s Arena evaluation', async (status) => {
  mockApi({
    'GET /api/v1/system/capabilities': () => ({ workspace: '/reset-test', version: 'test' }),
    'GET /api/v1/runs': (url) => url.searchParams.get('status') === 'running' ? [{ ...runMock.data, run_id: 'a', status: 'running' }] : [],
    'GET /api/v1/arena/submissions': () => [{ submission_id: 'arena-1', status }, { submission_id: 'arena-0', status: 'succeeded' }],
  })
  renderWithProviders(<Routes><Route element={<AppShell />}><Route path="*" element={<Page />} /></Route></Routes>, { route: '/settings' })
  await waitFor(() => expect(screen.getByTestId('now-running')).toHaveTextContent(/^1 running · 1 Arena evaluation$/))
})

test('the sidebar opens the robustness and hardware cost pages', async () => {
  setup('/')
  const nav = screen.getByRole('navigation', { name: 'Main navigation' })
  await userEvent.click(within(nav).getByRole('link', { name: 'Robustness' }))
  expect(screen.getByTestId('location').textContent).toBe('/robustness')
  await userEvent.click(within(nav).getByRole('link', { name: 'Hardware costs' }))
  expect(screen.getByTestId('location').textContent).toBe('/hardware')
  expect(within(nav).getByRole('link', { name: 'Hardware costs' })).toHaveAttribute('aria-current', 'page')
})

test('a malformed run URL leaves navigation and the page mounted', async () => {
  const calls = setup('/runs/%zz')
  expect(await screen.findByLabelText('Draft')).toBeVisible()
  expect(screen.getByRole('button', { name: 'Reset page' })).toBeVisible()
  expect(calls.some(c => c.path.includes('%zz'))).toBe(false)
})

test('Signal Generator expands only its active submenu and defaults to Generate', async () => {
  setup('/')
  const nav = screen.getByRole('navigation', { name: 'Main navigation' })
  const generator = within(nav).getByRole('link', { name: 'Signal Generator' })
  expect(generator).toHaveAttribute('aria-expanded', 'false')
  expect(within(nav).queryByRole('link', { name: 'Generate' })).not.toBeInTheDocument()
  await userEvent.click(generator)
  expect(generator).toHaveAttribute('aria-expanded', 'true')
  expect(within(nav).getByRole('link', { name: 'Generate' })).toHaveAttribute('aria-current', 'page')
  await userEvent.click(within(nav).getByRole('link', { name: 'Preview' }))
  expect(screen.getByTestId('location').textContent).toBe('/signal-generator/preview')
  expect(within(nav).getByRole('link', { name: 'Preview' })).toHaveAttribute('aria-current', 'page')
  expect(within(nav).getByRole('link', { name: 'Generate' })).not.toHaveAttribute('aria-current')
  await userEvent.click(within(nav).getByRole('link', { name: 'Home' }))
  expect(within(nav).queryByRole('link', { name: 'Preview' })).not.toBeInTheDocument()
  await userEvent.click(generator)
  expect(screen.getByTestId('location').textContent).toBe('/signal-generator')
})

test('Arena expands Rank, Submit and Rules in the main navigation', async () => {
  setup('/')
  const nav = screen.getByRole('navigation', { name: 'Main navigation' })
  const arena = within(nav).getByRole('link', { name: 'DPD Arena' })
  expect(arena).toHaveAttribute('aria-expanded', 'false')
  await userEvent.click(arena)
  expect(arena).toHaveAttribute('aria-expanded', 'true')
  expect(within(nav).getByRole('link', { name: 'Rank' })).toHaveAttribute('aria-current', 'page')
  await userEvent.click(within(nav).getByRole('link', { name: 'Submit' }))
  expect(screen.getByTestId('location')).toHaveTextContent('/arena/submit')
  expect(within(nav).getByRole('link', { name: 'Submit' })).toHaveAttribute('aria-current', 'page')
  await userEvent.click(within(nav).getByRole('link', { name: 'Rules' }))
  expect(screen.getByTestId('location')).toHaveTextContent('/arena/rules')
  expect(within(nav).getByRole('link', { name: 'Rules' })).toHaveAttribute('aria-current', 'page')
  await userEvent.click(within(nav).getByRole('link', { name: 'Signal Generator' }))
  expect(within(nav).queryByRole('link', { name: 'Rank' })).not.toBeInTheDocument()
})

test('Arena subtabs retain the selected benchmark board', async () => {
  setup('/arena?board=dpa-200mhz')
  const nav = screen.getByRole('navigation', { name: 'Main navigation' })
  await userEvent.click(within(nav).getByRole('link', { name: 'Submit' }))
  expect(screen.getByTestId('location').textContent).toBe('/arena/submit?board=dpa-200mhz')
  await userEvent.click(within(nav).getByRole('link', { name: 'Rules' }))
  expect(screen.getByTestId('location').textContent).toBe('/arena/rules?board=dpa-200mhz')
})
