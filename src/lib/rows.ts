import { categoryAt } from './categories'
import type { Detection } from './decode'
import type { Placement } from './preprocess'

type RowsInput = {
  /** One row per find: left, top, right, bottom in input pixels, then score and class. Extra columns are ignored. */
  rows: Float32Array
  columns: number
  place: Placement
  width: number
  height: number
  threshold: number
}

const MAX_DETECTIONS = 100

/** Turns boxes in the model's letterboxed input back into frame pixels. */
const toFrame = (box: readonly number[], { place, width, height }: Pick<RowsInput, 'place' | 'width' | 'height'>): Detection['box'] => {
  const x = (value: number): number => Math.min(width, Math.max(0, ((value - place.left) / place.width) * width))
  const y = (value: number): number => Math.min(height, Math.max(0, ((value - place.top) / place.height) * height))
  return [x(box[0]), y(box[1]), x(box[2]), y(box[3])]
}

/** YOLO26 returns finished rows, best first, with no repeats to clean up. */
export const decodeYolo = ({ rows, columns, threshold, ...frame }: RowsInput): Detection[] => {
  const found: Detection[] = []
  for (let query = 0; query * columns < rows.length; query++) {
    const at = query * columns
    if (rows[at + 4] < threshold) continue
    found.push({ box: toFrame(rows.subarray(at, at + 4) as unknown as number[], frame), score: rows[at + 4], classId: categoryAt(Math.round(rows[at + 5])), query })
  }
  return found.sort((a, b) => b.score - a.score).slice(0, MAX_DETECTIONS)
}

const overlap = (rows: Float32Array, a: number, b: number): number => {
  const w = Math.min(rows[a + 2], rows[b + 2]) - Math.max(rows[a], rows[b])
  const h = Math.min(rows[a + 3], rows[b + 3]) - Math.max(rows[a + 1], rows[b + 1])
  if (w <= 0 || h <= 0) return 0
  const area = (at: number): number => Math.max(0, rows[at + 2] - rows[at]) * Math.max(0, rows[at + 3] - rows[at + 1])
  return (w * h) / Math.max(1e-6, area(a) + area(b) - w * h)
}

const SAME_OBJECT = 0.65
const CANDIDATE_FLOOR = 0.05
const COLUMNS = 6

type SparrowInput = Omit<RowsInput, 'columns'> & { coefficients?: Float32Array; coefficientCount?: number }
export type SparrowResult = { detections: Detection[]; coefficients: Float32Array | null }

/**
 * Sparrow's own cleanup: keep the best of each group of overlapping boxes, then average the group, weighted by score
 * and overlap. `query` points into the returned, averaged coefficients.
 */
export const decodeSparrow = ({ rows, threshold, coefficients, coefficientCount = 0, ...frame }: SparrowInput): SparrowResult => {
  const score = (at: number): number => rows[at + 4]
  const classOf = (at: number): number => Math.round(rows[at + 5])
  const candidates: number[] = []
  for (let at = 0; at < rows.length; at += COLUMNS) if (score(at) >= Math.min(threshold, CANDIDATE_FLOOR)) candidates.push(at)
  candidates.sort((a, b) => score(b) - score(a) || a - b)
  const dropped = new Set<number>()
  const kept: number[] = []
  for (const at of candidates) {
    if (score(at) < threshold || kept.length >= MAX_DETECTIONS) break
    if (dropped.has(at)) continue
    kept.push(at)
    for (const other of candidates) {
      if (other === at || dropped.has(other) || kept.includes(other) || classOf(other) !== classOf(at)) continue
      if (overlap(rows, at, other) > SAME_OBJECT) dropped.add(other)
    }
  }
  const voted = coefficients ? new Float32Array(kept.length * coefficientCount) : null
  const detections = kept.map((at, query): Detection => {
    const box = [0, 0, 0, 0]
    let boxWeight = 0
    let maskWeight = 0
    for (const other of candidates) {
      if (classOf(other) !== classOf(at)) continue
      const iou = overlap(rows, at, other)
      const share = score(other) / Math.max(1e-12, score(at))
      if (iou >= 0.65) {
        const weight = share ** 4 * iou ** 4
        boxWeight += weight
        for (let i = 0; i < 4; i++) box[i] += rows[other + i] * weight
      }
      if (coefficients && voted && iou >= 0.75) {
        const weight = share ** 6
        maskWeight += weight
        const from = (other / COLUMNS) * coefficientCount
        for (let i = 0; i < coefficientCount; i++) voted[query * coefficientCount + i] += coefficients[from + i] * weight
      }
    }
    if (voted && maskWeight) for (let i = 0; i < coefficientCount; i++) voted[query * coefficientCount + i] /= maskWeight
    const final = boxWeight ? box.map((value) => value / boxWeight) : [...rows.subarray(at, at + 4)]
    return { box: toFrame(final, frame), score: score(at), classId: categoryAt(classOf(at)), query }
  })
  return { detections, coefficients: voted }
}
