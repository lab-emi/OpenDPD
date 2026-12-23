import type { ExperimentConfigInput, Schemas } from './types'

type DeviceInfo = Schemas['DeviceInfo']

/** Expand accelerator families into selectable devices; older/hosted APIs may only supply a count. */
export function deviceOptions(devices: DeviceInfo[]) {
  return devices.flatMap(d => d.device === 'cuda' && d.detected
    ? Array.from({ length: d.count }, (_, index) => ({
      ...d,
      value: `cuda:${index}`,
      label: `GPU ${index} (cuda:${index})`,
      name: d.instances?.find(instance => instance.index === index)?.name ?? (d.count === 1 ? d.name : null),
    }))
    : [{ ...d, value: d.device, label: d.device }])
}

/** The first detected device of cuda, mps, cpu that suits every model of a run; a DPD trains through its PA. A service that
 * sends no recommendation leaves every detected accelerator suitable. The Apple GPU is slow for quantised recurrent models. */
export function recommendedDevice(devices: ReturnType<typeof deviceOptions>, models: Array<string | null | undefined>, quantized = false): string {
  const suits = (d: DeviceInfo) => !(d.device === 'mps' && quantized) && models.every(m => !m || !d.recommended_models || d.recommended_models.includes(m))
  return ['cuda', 'mps'].map(kind => devices.find(d => d.device === kind && d.detected && suits(d))?.value).find(Boolean) ?? 'cpu'
}

export function executionDevice(value: string): NonNullable<ExperimentConfigInput['execution']> {
  return value.startsWith('cuda:')
    ? { device: 'cuda', device_index: Number(value.slice(5)) }
    : { device: value as 'cpu' | 'cuda' | 'mps' }
}

export function deviceSpec(execution: ExperimentConfigInput['execution']): string {
  return execution?.device === 'cuda' ? `cuda:${execution.device_index ?? 0}` : execution?.device ?? 'cpu'
}
