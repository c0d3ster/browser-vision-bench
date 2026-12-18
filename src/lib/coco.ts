import type { Detection } from './decode'

/** [x, y, width, height] in pixels, as COCO stores it. */
export type CocoBox = [number, number, number, number]
export type Truth = { imageId: number; classId: number; box: CocoBox; crowd: boolean }
export type ImageDetections = { imageId: number; detections: Detection[] }

const IOU_THRESHOLDS = Array.from({ length: 10 }, (_, i) => 0.5 + i * 0.05)
const RECALL_POINTS = Array.from({ length: 101 }, (_, i) => i / 100)
const MAX_DETECTIONS = 100

type Candidate = { box: CocoBox; score: number }
/** For each IoU threshold: 1 a hit, 0 a miss, -1 not counted (it landed on a crowd region). */
type Scored = { score: number; outcome: Int8Array }

const overlap = (found: CocoBox, truth: CocoBox, crowd: boolean): number => {
  const w = Math.min(found[0] + found[2], truth[0] + truth[2]) - Math.max(found[0], truth[0])
  const h = Math.min(found[1] + found[3], truth[1] + truth[3]) - Math.max(found[1], truth[1])
  if (w <= 0 || h <= 0) return 0
  const shared = w * h
  const foundArea = found[2] * found[3]
  return shared / (crowd ? foundArea : foundArea + truth[2] * truth[3] - shared)
}

/** Matches one image's detections of one class, best score first, the way pycocotools does. */
const matchImage = (candidates: Candidate[], truths: Truth[]): Scored[] => {
  const found = [...candidates].sort((a, b) => b.score - a.score).slice(0, MAX_DETECTIONS)
  const ordered = [...truths].sort((a, b) => Number(a.crowd) - Number(b.crowd))
  const ious = found.map(({ box }) => ordered.map((truth) => overlap(box, truth.box, truth.crowd)))
  const scored = found.map(({ score }) => ({ score, outcome: new Int8Array(IOU_THRESHOLDS.length) }))
  IOU_THRESHOLDS.forEach((threshold, t) => {
    const taken = new Uint8Array(ordered.length)
    found.forEach((_, d) => {
      let best = Math.min(threshold, 1 - 1e-10)
      let match = -1
      for (let g = 0; g < ordered.length; g++) {
        if (taken[g] && !ordered[g].crowd) continue
        // Real objects come first, so once one matched, crowd regions are not considered.
        if (match > -1 && !ordered[match].crowd && ordered[g].crowd) break
        if (ious[d][g] < best) continue
        best = ious[d][g]
        match = g
      }
      if (match === -1) return
      taken[match] = 1
      scored[d].outcome[t] = ordered[match].crowd ? -1 : 1
    })
  })
  return scored
}

const averagePrecision = (scored: readonly Scored[], threshold: number, positives: number): number => {
  const recall: number[] = []
  const precision: number[] = []
  let hits = 0
  let misses = 0
  scored.forEach(({ outcome }) => {
    if (outcome[threshold] === 1) hits++
    else if (outcome[threshold] === 0) misses++
    recall.push(hits / positives)
    precision.push(hits / Math.max(hits + misses, Number.EPSILON))
  })
  for (let i = precision.length - 1; i > 0; i--) precision[i - 1] = Math.max(precision[i - 1], precision[i])
  let at = 0
  let sum = 0
  RECALL_POINTS.forEach((point) => {
    while (at < recall.length && recall[at] < point) at++
    sum += at < precision.length ? precision[at] : 0
  })
  return sum / RECALL_POINTS.length
}

const groupBy = <T>(items: readonly T[], key: (item: T) => string): Map<string, T[]> => {
  const groups = new Map<string, T[]>()
  items.forEach((item) => {
    const id = key(item)
    const group = groups.get(id)
    if (group) group.push(item)
    else groups.set(id, [item])
  })
  return groups
}

export type CocoScore = { map: number; map50: number }

/** COCO box mAP (0 to 100) over every class that has at least one real object in `truths`. */
export const scoreCoco = (results: readonly ImageDetections[], truths: readonly Truth[]): CocoScore => {
  const truthsByKey = groupBy(truths, ({ imageId, classId }) => `${classId}/${imageId}`)
  const classIds = [...new Set(truths.filter(({ crowd }) => !crowd).map(({ classId }) => classId))]
  // pycocotools walks images in id order, which decides ties between equal scores.
  const ordered = [...results].sort((a, b) => a.imageId - b.imageId)
  const perClass = classIds.map((classId) => {
    const positives = truths.filter((truth) => truth.classId === classId && !truth.crowd).length
    const scored = ordered
      .flatMap(({ imageId, detections }) => {
        const candidates = detections
          .filter((detection) => detection.classId === classId)
          .map(({ box: [left, top, right, bottom], score }): Candidate => ({ box: [left, top, right - left, bottom - top], score }))
        return matchImage(candidates, truthsByKey.get(`${classId}/${imageId}`) ?? [])
      })
      .sort((a, b) => b.score - a.score)
    return IOU_THRESHOLDS.map((_, t) => averagePrecision(scored, t, positives))
  })
  const mean = (values: readonly number[]): number => values.reduce((sum, value) => sum + value, 0) / values.length
  return { map: mean(perClass.map(mean)) * 100, map50: mean(perClass.map((byThreshold) => byThreshold[0])) * 100 }
}
