import { screen, within } from '@testing-library/react'
import { Route, Routes } from 'react-router'
import { mockApi, renderWithProviders } from '@/test/utils'
import { AppShell } from './AppShell'

vi.mock('@/api/client', async importOriginal => ({ ...await importOriginal<typeof import('@/api/client')>(), WEB_MODE: true }))

test('the hosted sidebar offers robustness but not the local-only hardware ledger', () => {
  vi.spyOn(window, 'scrollTo').mockImplementation(() => undefined)
  mockApi({ 'GET /api/v1/runs': () => [] })
  renderWithProviders(<Routes><Route element={<AppShell />}><Route path="*" element={<p>page</p>} /></Route></Routes>, { route: '/settings' })
  const nav = screen.getByRole('navigation', { name: 'Main navigation' })
  expect(within(nav).getByRole('link', { name: 'Robustness' })).toBeVisible()
  expect(within(nav).queryByRole('link', { name: 'Hardware costs' })).not.toBeInTheDocument()
})
