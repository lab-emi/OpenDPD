import { deviceOptions, recommendedDevice } from './devices'

const cpu = { device: 'cpu' as const, detected: true, count: 1, tested_models: [], instances: [] }
const mps = { ...cpu, device: 'mps' as const, recommended_models: ['gru', 'tcn'] }
const cuda = { ...cpu, device: 'cuda' as const, count: 2, recommended_models: ['gru', 'pgjanet'] }

test.each([
  [[cpu, mps], ['gru'], false, 'mps'],
  [[cpu, mps], ['gru', 'pgjanet'], false, 'cpu'],                  // the PA of a DPD run counts too
  [[cpu, mps], ['gru', undefined], false, 'mps'],                  // no PA chosen yet
  [[cpu, mps], ['gru'], true, 'cpu'],
  [[cpu, mps, cuda], ['gru'], true, 'cuda:0'],
  [[cpu, mps, { ...cuda, detected: false, count: 0 }], ['pgjanet'], false, 'cpu'],
  [[cpu, { ...cuda, recommended_models: undefined }], ['anything'], false, 'cuda:0'],     // a service without the field
  [[], ['gru'], false, 'cpu'],
])('recommends a detected device that suits the whole run (%#)', (devices, models, quantized, expected) => {
  expect(recommendedDevice(deviceOptions(devices), models, quantized)).toBe(expected)
})
