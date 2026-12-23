import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { expect, test } from 'vitest'
import { mockApi } from '@/test/utils'
import { useSubmitRun } from './hooks'
import type { ExperimentConfigInput } from './types'

test('a repeated submission keeps its idempotency key and an edited configuration gets a new one', async () => {
  const { calls } = mockApi({ 'POST /api/v1/runs': () => ({ status: 502, body: { error: { code: 'bad_gateway', message: 'lost', details: [], hint: null } } }) })
  const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } })
  const { result } = renderHook(() => useSubmitRun(), { wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> })
  const send = (seed: number) => act(async () => {
    const config = { task: 'train_pa', dataset: { id: 'mine' }, training: { seed } } as unknown as ExperimentConfigInput
    await result.current.mutateAsync({ config, idempotency_key: 'form-key' }).catch(() => undefined)
  })
  for (const seed of [0, 0, 1, 1, 0]) await send(seed)          // the answer was lost; the service may hold the run
  const keys = calls.map((c) => (c.body as { idempotency_key: string }).idempotency_key)
  expect(keys[0]).toBe('form-key')
  expect(keys[1]).toBe('form-key')
  expect(keys[2]).not.toBe('form-key')
  expect(keys[3]).toBe(keys[2])
  expect(keys[4]).toBe('form-key')
})
