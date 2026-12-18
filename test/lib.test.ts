import { describe, expect, it } from 'vitest'
import { type Truth, scoreCoco } from '../src/lib/coco'
import { decode } from '../src/lib/decode'
import { preprocess } from '../src/lib/preprocess'
import { median, percentile } from '../src/lib/stats'

const truth = (imageId: number, crowd = false): Truth => ({ imageId, classId: 1, box: [10, 10, 20, 20], crowd })
const hit = { box: [10, 10, 30, 30] as [number, number, number, number], score: 0.9, classId: 1 }
const miss = { box: [60, 60, 80, 80] as [number, number, number, number], score: 0.8, classId: 1 }

describe('stats', () => {
  it('interpolates between values', () => {
    expect(median([1, 2, 3, 4])).toBe(2.5)
    expect(percentile([0, 10], 0.95)).toBeCloseTo(9.5)
  })
})

describe('preprocess', () => {
  it('normalizes a flat image to one value per channel', () => {
    const data = new Uint8ClampedArray(4 * 4 * 4).fill(255)
    const out = preprocess({ data, width: 4, height: 4 }, 2)
    expect(out).toHaveLength(12)
    expect(out[0]).toBeCloseTo((1 - 0.485) / 0.229, 5)
    expect(out[11]).toBeCloseTo((1 - 0.406) / 0.225, 5)
  })

  it('samples at half-pixel centers without antialiasing', () => {
    const data = new Uint8ClampedArray([0, 0, 0, 255, 100, 100, 100, 255, 200, 200, 200, 255, 250, 250, 250, 255])
    const red = preprocess({ data, width: 4, height: 1 }, 2)[0] * 0.229 + 0.485
    expect(red * 255).toBeCloseTo(50, 3)
  })
})

describe('decode', () => {
  it('turns boxes into pixel corners and keeps several classes from one query', () => {
    const found = decode({
      boxes: new Float32Array([0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1]),
      logits: new Float32Array([2, 3, -9, -9, -9, -9]),
      width: 100,
      height: 200,
      threshold: 0.5,
    })
    expect(found.map(({ classId }) => classId)).toEqual([1, 0])
    expect(found[0].box).toEqual([25, 50, 75, 150])
  })
})

describe('scoreCoco', () => {
  it('gives a perfect score for perfect boxes', () => {
    expect(scoreCoco([{ imageId: 1, detections: [hit] }], [truth(1)]).map).toBeCloseTo(100)
  })

  it('counts a missed object and ignores a hit on a crowd region', () => {
    const half = scoreCoco([{ imageId: 1, detections: [hit] }, { imageId: 2, detections: [] }], [truth(1), truth(2)])
    expect(half.map).toBeCloseTo((51 / 101) * 100)
    const crowd = scoreCoco([{ imageId: 1, detections: [hit] }, { imageId: 2, detections: [hit] }], [truth(1), truth(2, true)])
    expect(crowd.map).toBeCloseTo(100)
  })

  it('lowers precision for a wrong box that outranks nothing but still counts', () => {
    const score = scoreCoco([{ imageId: 1, detections: [{ ...miss, score: 0.95 }, hit] }], [truth(1)])
    expect(score.map).toBeCloseTo(50)
  })
})
