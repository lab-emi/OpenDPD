import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from './client'
import type { Schemas } from './types'

/** The server omits `nr_test_model` for configurations without a test model (and 2.4.0 never sent it): treat undefined and null alike. */
export type GeneratorConfig = Required<Omit<Schemas['GeneratorConfig'], 'nr_test_model'>> & { nr_test_model?: Schemas['NrTestModelConfig'] | null }
export type GeneratorPreset = Schemas['GeneratorPreset']
export type GeneratedSignal = Schemas['GeneratedSignal']
export type PAInputConfig = GeneratorConfig | Required<Schemas['ImportedSignalConfig']>
export const isGeneratorConfig = (config: PAInputConfig): config is GeneratorConfig => config.waveform !== 'imported'
export const useGeneratorPresets = () => useQuery({ queryKey: ['signal-generator-presets'],
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<GeneratorPreset[]>('/signal-generator/presets', signal), staleTime: Infinity })
const paStandardPath = '/signal-generator/pa-standard-signals'
export const usePAStandardCatalog = () => useQuery({ queryKey: ['pa-standard-signals'],
  queryFn: ({ signal }) => api.get<Schemas['PAStandardCatalog']>(paStandardPath, signal), staleTime: Infinity, retry: false })
export const useSignalDataset = (id: string | null) => useQuery({ queryKey: ['signal-dataset', id], enabled: !!id, retry: false,
  queryFn: ({ signal }) => api.get<Schemas['SignalDataset']>('/signal-generator/datasets/' + encodeURIComponent(id!), signal) })
export function useLoadPAStandardSignal() {
  const qc = useQueryClient()
  return useMutation({ mutationFn: (request: Schemas['PAStandardLoad']) => api.post<Schemas['PAInputDataset']>(paStandardPath, request),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ['pa-inputs'] }); void qc.invalidateQueries({ queryKey: ['analyzer-datasets'] }); void qc.invalidateQueries({ queryKey: ['analyzer-sources'] }) } })
}
export const useGeneratedSignal = (id: string | null) => useQuery({ queryKey: ['generated-signal', id],
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<GeneratedSignal>('/signal-generator/signals/' + encodeURIComponent(id!), signal), enabled: !!id, retry: false })
export const useGeneratedSignals = (ids: string[]) => useQueries({ queries: ids.map(id => ({ queryKey: ['generated-signal', id],
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<GeneratedSignal>('/signal-generator/signals/' + encodeURIComponent(id), signal), retry: false })) })
export function useGenerateSignal() {
  const qc = useQueryClient()
  return useMutation({ mutationFn: (config: GeneratorConfig) => api.post<GeneratedSignal>('/signal-generator/signals', config),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['pa-inputs'] }) })
}

export function useGenerateBatch() {
  const qc = useQueryClient()
  return useMutation({ mutationFn: (request: Schemas['GeneratorBatchRequest']) => api.post<Schemas['PAInputDataset'][]>('/signal-generator/batches', request),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ['pa-inputs'] }); void qc.invalidateQueries({ queryKey: ['analyzer-datasets'] }) } })
}

export function useImportSignal() {
  const qc = useQueryClient()
  return useMutation({ mutationFn: (request: Schemas['ImportSignalRequest']) => api.post<Schemas['PAInputDataset']>('/signal-generator/import', request),
    onSuccess: async () => { await Promise.all([qc.invalidateQueries({ queryKey: ['pa-inputs'] }), qc.invalidateQueries({ queryKey: ['analyzer-datasets'] }), qc.invalidateQueries({ queryKey: ['analyzer-sources'] })]) } })
}
