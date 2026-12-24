import { describe, expect, it } from 'vitest'
import { PERSON } from '../src/lib/categories'
import { maskFromBoxes } from '../src/lib/masks'
import { createPacer } from '../src/lib/pace'
import { DEFAULT_LIMITS } from '../src/lib/smooth'
import { type LiveRow, lagByLoad, liveTestName } from '../src/live/report'
import type { LoadLevel } from '../src/live/load'
import { MODELS, type Model, targetLabel, targetsFor } from '../src/models'
import { formatSize } from '../src/report'
import { resultName } from '../src/ui'

describe('GPU load pace', () => {
  const drawsIn10Seconds = (refreshRate: number): number => {
    const isDue = createPacer()
    return Array.from({ length: refreshRate * 10 }, (_, i) => isDue((i * 1000) / refreshRate)).filter(Boolean).length
  }

  it.each([60, 120, 144, 165, 240])('draws 60 times a second on a %i Hz screen', (refreshRate) => {
    expect(Math.abs(drawsIn10Seconds(refreshRate) - 600)).toBeLessThanOrEqual(6)
  })

  it('does not rush to catch up after a stall', () => {
    const isDue = createPacer()
    expect([0, 1000, 1004, 1017].map(isDue)).toEqual([true, true, false, true])
  })
})

describe('boxes as a mask', () => {
  it('fills the box and stops at the edge of the frame', () => {
    const { data, width, height } = maskFromBoxes([{ box: [-50, -50, 640, 360], score: 1, classId: PERSON }], 1280, 720)
    expect([width, height]).toEqual([320, 180])
    expect(data.filter(Boolean).length).toBe(160 * 90)
    expect(data[0]).toBe(255)
  })
})

describe('mask limit', () => {
  it('averages out to the rate asked for, even when it does not divide the frame rate', () => {
    const isDue = createPacer(5, () => 1000 / 15)
    const frames = Array.from({ length: 200 }, (_, i) => i * 50)
    expect(frames.filter((at) => isDue(at)).length / 10).toBeCloseTo(15, 0)
  })
})

describe('lag table', () => {
  const row = (load: LoadLevel, lagMs: number): LiveRow => ({
    model: MODELS[0], precision: 'fp16', backend: 'webgpu', load,
    summary: { lagMs, lagP95: 0, workerMs: 0, modelMs: 0, resultsPerSecond: 0, possiblePerSecond: 0, drawsPerSecond: 0, loadPerSecond: 0, timings: [{ from: 0, to: 100, frameMs: 33, shown: [[0, -lagMs]] }] },
  })

  it('puts each load in its own column, with its cost', () => {
    expect(lagByLoad([row('off', 40), row('heavy', 120)], { loads: [{ level: 'heavy', ms: 8, perSecond: 60 }], limits: DEFAULT_LIMITS })).toEqual([
      ['Total lag and real time, by GPU load', 'Off', 'Heavy (8.0 ms)'],
      ['RF-DETR Nano, FP16', '40.0 ms, 60%', '120 ms, 0%'],
    ])
  })

  it('is left out when there is nothing to compare', () => {
    expect(lagByLoad([row('off', 40)], { loads: [], limits: DEFAULT_LIMITS })).toEqual([])
  })
})

describe('result file names', () => {
  it('names each precision, so a second video run does not replace the first', () => {
    const rows = (...precisions: LiveRow['precision'][]): LiveRow[] => precisions.map((precision) => ({ model: MODELS[0], precision, backend: 'webgpu', load: 'off' }))
    expect(liveTestName(rows('fp16', 'fp16', 'own'), false)).toBe('video-test-fp16')
    expect(liveTestName(rows('fp32', 'own'), false)).toBe('video-test-fp32')
    expect(liveTestName(rows('own'), false)).toBe('video-test')
    expect(liveTestName(rows('fp16'), true)).toBe('close-up-test-fp16')
  })

  it('follow the results folder naming', () => {
    const chrome = 'Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.8154.113 Safari/537.36'
    expect(resultName('ROG Flow X16, RTX 4070 Laptop', 'video-test', new Date(2026, 11, 21), chrome)).toBe('2026-12-21-rog-flow-x16-rtx-4070-laptop-chrome159-video-test')
    expect(resultName('', 'photo-test', new Date(2026, 0, 2), chrome)).toBe('2026-01-02-unnamed-chrome159-photo-test')
  })
})

describe('INT8', () => {
  const find = (id: string): Model => MODELS.find((model) => model.id === id) as Model

  it('is offered for RF-DETR models only', () => {
    expect(targetsFor(find('seg-nano'), 'webgpu', ['fp16', 'int8']).map(({ precision }) => precision)).toEqual(['fp16', 'int8'])
    expect(targetsFor(find('yolo26n'), 'webgpu', ['fp16', 'int8']).map(({ precision }) => precision)).toEqual(['fp16'])
  })

  it('runs on the CPU, where FP16 does not', () => {
    expect(targetsFor(find('nano'), 'wasm', ['fp16', 'fp32', 'int8']).map(({ precision }) => precision)).toEqual(['fp32', 'int8'])
  })

  it('reads as INT8 in the results', () => {
    expect(targetLabel({ model: find('nano'), precision: 'int8', backend: 'webgpu' })).toBe('RF-DETR Nano, INT8')
    expect(formatSize(33_887_089)).toBe('33.9 MB')
  })
})
