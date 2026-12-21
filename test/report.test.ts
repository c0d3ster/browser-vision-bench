import { describe, expect, it } from 'vitest'
import { MODELS } from '../src/models'
import { type Report, toJson } from '../src/report'

describe('toJson', () => {
  it('leaves out mask pixels and keeps everything measured', () => {
    const detections = [{ box: [1, 2, 3, 4] as [number, number, number, number], score: 0.9, classId: 1, query: 0 }]
    const pass = { detections, mask: { data: new Uint8Array(100), width: 10, height: 10 }, preprocessMs: 1, modelMs: 2, decodeMs: 3, totalMs: 6 }
    const speed = { ms: 6, p95: 7, modelMs: 2, preprocessMs: 1, decodeMs: 3, sessionMs: [6, 6, 6], pass }
    const model = MODELS.find(({ id }) => id === 'seg-nano')!
    const report: Report = {
      machine: 'test', settings: { warmup: 1, runs: 1, sessions: 3 }, wasHidden: false,
      rows: [{ model, precision: 'fp16', backend: 'webgpu', speed }],
    }

    const { mask, ...kept } = pass
    expect(mask.data).toHaveLength(100)
    expect(JSON.parse(toJson(report)).rows[0].speed).toEqual({ ...speed, pass: kept })
  })
})
