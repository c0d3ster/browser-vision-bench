import { describe, expect, it } from 'vitest'
import { PERSON } from '../src/lib/categories'
import type { Detection } from '../src/lib/decode'
import { maskFromGrids, maskFromProbabilities, maskFromPrototypes, toGrid } from '../src/lib/masks'
import { type ClipTruth, type Result, matchPeople, scorePeople } from '../src/lib/people'
import { letterbox, preprocessLetterboxed } from '../src/lib/preprocess'
import { decodeSparrow, decodeYolo } from '../src/lib/rows'
import { onScreen, videoStart } from '../src/lib/timeline'

const person = (box: Detection['box'], score = 0.9): Detection => ({ box, score, classId: PERSON, query: 0 })

const outlineClip = (people: ClipTruth['people'], ignored?: number[][]): ClipTruth => ({
  id: 'test', label: 'Test', outlines: true, practice: false, fps: 10, width: 40, height: 40, stills: [], grid: [4, 4], people, ignored,
})

/** A 4x4 mask with the first rows filled. */
const rowsMarked = (rows: number): Result => ({
  detections: [],
  mask: { data: new Uint8Array(16).map((_, i) => (i < rows * 4 ? 255 : 0)), width: 4, height: 4 },
})

describe('letterbox', () => {
  it('centers a wide frame and fills the bars with gray', () => {
    expect(letterbox(1280, 720, 640)).toEqual({ left: 0, top: 140, width: 640, height: 360 })
    const out = preprocessLetterboxed({ data: new Uint8ClampedArray(8 * 4 * 4).fill(255), width: 8, height: 4 }, 4)
    expect([...out.subarray(0, 16)].map((value) => Number(value.toFixed(2)))).toEqual([0.45, 0.45, 0.45, 0.45, 1, 1, 1, 1, 1, 1, 1, 1, 0.45, 0.45, 0.45, 0.45])
  })
})

describe('row decoders', () => {
  const place = letterbox(1280, 720, 640)
  const frame = { place, width: 1280, height: 720 }

  it('moves YOLO boxes back to frame pixels and maps classes to COCO ids', () => {
    const rows = new Float32Array([100, 190, 200, 290, 0.9, 0, 0, 0, 10, 10, 0.1, 11])
    const found = decodeYolo({ rows, columns: 6, threshold: 0.05, ...frame })
    expect(found[0]).toMatchObject({ box: [200, 100, 400, 300], classId: 1, query: 0 })
    expect(found[1].classId).toBe(13)
  })

  it('keeps one Sparrow box per object and leaves other classes alone', () => {
    const rows = new Float32Array([100, 190, 200, 290, 0.9, 0, 101, 191, 201, 291, 0.8, 0, 100, 190, 200, 290, 0.7, 16])
    const { detections, coefficients } = decodeSparrow({ rows, threshold: 0.3, coefficients: new Float32Array([1, 1, 5]), coefficientCount: 1, ...frame })
    expect(detections.map(({ classId }) => classId)).toEqual([1, 18])
    expect(detections[0].box[0]).toBeGreaterThan(200)
    expect(detections[0].box[0]).toBeLessThan(202)
    expect([...(coefficients ?? [])]).toEqual([1, 5])
  })
})

describe('masks', () => {
  it('joins everyone into one mask', () => {
    const logits = new Float32Array([8, -8, -8, -8, -8, -8, -8, 8])
    const { data } = maskFromGrids([{ ...person([0, 0, 1, 1]), query: 0 }, { ...person([0, 0, 1, 1]), query: 1 }], logits, 2, 2)
    expect([...data]).toEqual([255, 1, 1, 255])
  })

  it('cuts prototype masks at the box and drops the letterbox bars', () => {
    const { data, width, height } = maskFromPrototypes({
      people: [person([0, 0, 640, 720])], coefficients: new Float32Array([1]), offset: 0, stride: 1, prototypes: new Float32Array(64).fill(8), shape: [1, 8, 8],
      place: { left: 0, top: 160, width: 640, height: 320 }, inputSize: 640, frame: { width: 1280, height: 720 },
    })
    expect([width, height]).toEqual([8, 4])
    expect([...data.subarray(0, 8)]).toEqual([255, 255, 255, 255, 0, 0, 0, 0])
  })

  it('puts the cutoff at the edge value', () => {
    const { data } = maskFromProbabilities(new Float32Array([0.29, 0.3, 1]), 3, 1, 0.3)
    expect(data[0]).toBeLessThan(128)
    expect(data[1]).toBe(128)
    expect(data[2]).toBe(255)
  })

  it('scales up with a sharp edge halfway', () => {
    expect([...toGrid({ data: new Uint8Array([255, 0]), width: 2, height: 1 }, 4, 1)]).toEqual([1, 1, 0, 0])
  })
})

describe('outline score', () => {
  const people = [[{ box: [0, 0, 40, 20] as [number, number, number, number], runs: [0, 8, 8] }]]

  it('is 100 for a perfect mask and the overlap otherwise', () => {
    expect(scorePeople([{ frame: 0, result: rowsMarked(2) }], outlineClip(people), 0.5)).toEqual({ score: 100, found: 100 })
    expect(scorePeople([{ frame: 0, result: rowsMarked(4) }], outlineClip(people), 0.5).score).toBe(50)
    expect(scorePeople([{ frame: 0, result: null }], outlineClip(people), 0.5)).toEqual({ score: 0, found: 0 })
  })

  it('skips unlabeled groups', () => {
    expect(scorePeople([{ frame: 0, result: rowsMarked(4) }], outlineClip(people, [[8, 8]]), 0.5).score).toBe(100)
  })
})

describe('box matching', () => {
  it('gives each person one box', () => {
    const boxes = [person([0, 0, 10, 10]), person([0, 0, 10, 10], 0.8), person([50, 50, 60, 60], 0.2)]
    expect(matchPeople(boxes, [{ box: [0, 0, 10, 10] }, { box: [50, 50, 10, 10] }], 0.5)).toEqual({ hits: 1, shown: 2 })
  })
})

describe('timeline', () => {
  it('judges each frame on what was on screen when it arrived', () => {
    const shown = [{ at: 1150, result: 'first' }, { at: 1250, result: 'second' }]
    expect(onScreen(shown, [0, 1, 2, 3], 10, 1000).map(({ result }) => result)).toEqual([null, null, 'first', 'second'])
  })

  it('ignores late frame callbacks when finding the start', () => {
    const seen = Array.from({ length: 20 }, (_, i) => ({ at: 1000 + i * 100 + (i % 3 ? 0 : 40), mediaTime: i / 10 }))
    expect(videoStart(seen)).toBeCloseTo(1000)
  })
})
