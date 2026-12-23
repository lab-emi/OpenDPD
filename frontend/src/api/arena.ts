import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, getQuery } from './client'
import type { Schemas } from './types'

export type ArenaCatalog = Schemas['ArenaCatalog']
export type ArenaBoard = Schemas['ArenaBoard']
export type ArenaLeaderboard = Schemas['ArenaLeaderboard']
export type ArenaRow = Schemas['ArenaRow']
export type ArenaBudget = Schemas['ArenaBudgetResult']
export type ArenaRanking = Schemas['ArenaRanking']
export type ArenaSubmission = Schemas['ArenaSubmission']
export type ArenaSubmissionRequest = Schemas['ArenaSubmissionRequest']

const active = (status: string) => status === 'queued' || status === 'running'
export const useArena = () => useQuery({ queryKey: ['arena', 'catalog'], queryFn: getQuery<ArenaCatalog>('/arena') })
export const useArenaBoard = (id: string) => useQuery({
  queryKey: ['arena', 'boards', id], queryFn: getQuery<ArenaLeaderboard>(`/arena/boards/${encodeURIComponent(id)}`), enabled: !!id,
  // A board carries every case of every sweep; the small submission list below reports live progress.
  refetchInterval: query => query.state.data?.rows.some(row => active(row.status)) ? 15000 : false,
})
export const useArenaSubmissions = () => useQuery({
  queryKey: ['arena', 'submissions'], queryFn: getQuery<ArenaSubmission[]>('/arena/submissions'),
  refetchInterval: query => query.state.data?.some(row => active(row.status)) ? 2500 : false,
})
/** Queued and running evaluations of this workspace, for the top bar; it shares the list above and asks less often. */
export const useActiveArena = () => useQuery({
  queryKey: ['arena', 'submissions'], queryFn: getQuery<ArenaSubmission[]>('/arena/submissions'),
  select: rows => rows.filter(row => active(row.status)).length,
  refetchInterval: query => query.state.data?.some(row => active(row.status)) ? 10_000 : false,
})
export function useSubmitArena() {
  const qc = useQueryClient()
  return useMutation({ mutationFn: (request: ArenaSubmissionRequest) => api.post<ArenaSubmission>('/arena/submissions', request),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ['arena'] }) },
  })
}
export function useCancelArena() {
  const qc = useQueryClient()
  return useMutation({ mutationFn: (id: string) => api.post<ArenaSubmission>(`/arena/submissions/${encodeURIComponent(id)}/cancel`, {}),
    onSettled: () => { void qc.invalidateQueries({ queryKey: ['arena'] }) },
  })
}

export interface ArenaMark { epoch: number; at: number }
/** Where a submission stands in its sequence of equally long trainings: budgets, then seeds. The progress record names both but does not count
 * them; without a complete sweep the order is unknown and the answer is null. */
export function arenaPosition(submission: ArenaSubmission, protocol: ArenaCatalog['protocol']): { training: number; trainings: number; epoch: number; epochs: number } | null {
  const p = submission.progress, label = /≤(\d+) parameters · seed (\d+) · epoch/.exec(p?.message ?? '')
  const trainings = protocol.budgets.length * protocol.seeds.length
  if (submission.status !== 'running' || p?.phase !== 'training' || !p.epochs || !label || p.expected_cases !== trainings) return null
  const budget = protocol.budgets.indexOf(Number(label[1])), seed = protocol.seeds.indexOf(Number(label[2]))
  return budget < 0 || seed < 0 ? null : { training: budget * protocol.seeds.length + seed, trainings, epoch: p.epoch ?? 0, epochs: p.epochs }
}

/** Seconds of training left at the pace seen since `first`; null before two epochs and ten seconds have passed. */
export function arenaRemaining(first: ArenaMark, now: ArenaMark, total: number): number | null {
  const epochs = now.epoch - first.epoch, ms = now.at - first.at
  return epochs < 2 || ms < 10_000 ? null : (total - now.epoch) * ms / epochs / 1000
}
