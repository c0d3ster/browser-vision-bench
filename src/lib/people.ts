import { PERSON } from './categories'
import { type ImageDetections, type Truth, scoreCoco } from './coco'
import type { Detection } from './decode'
import { type Mask, eachRun, toGrid } from './masks'

export type Person = { box: [left: number, top: number, width: number, height: number]; runs?: number[] }
export type Result = { detections: Detection[]; mask: Mask | null }

/** A test video's correct answers, one entry per frame. */
export type ClipTruth = {
  id: string
  label: string
  outlines: boolean
  practice: boolean
  fps: number
  width: number
  height: number
  stills: number[]
  people: Person[][]
  grid?: [width: number, height: number]
  ignored?: number[][]
}

export type PeopleScore = {
  /** 0 to 100. Outlines: average overlap with the correct mask. Boxes: COCO mAP for people. */
  score: number
  /** Share of people found, 0 to 100. */
  found: number
}

/** A frame and what was on screen, or null when nothing was yet. */
export type Scored = { frame: number; result: Result | null }

const FOUND = 0.5

const mean = (values: readonly number[]): number => (values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0)

const scoreOutlines = (items: readonly Scored[], { people, ignored, grid }: ClipTruth): PeopleScore => {
  if (!grid) throw new Error('This clip has no correct outlines')
  const size = grid[0] * grid[1]
  const overlaps: number[] = []
  let found = 0
  let total = 0
  items.forEach(({ frame, result }) => {
    const marked = result?.mask ? toGrid(result.mask, grid[0], grid[1]) : new Uint8Array(size)
    const correct = new Uint8Array(size)
    people[frame].forEach(({ runs = [] }) => {
      let covered = 0
      let area = 0
      eachRun(runs, (start, end) => {
        area += end - start
        for (let i = start; i < end; i++) {
          correct[i] = 1
          covered += marked[i]
        }
      })
      total++
      if (covered >= area * FOUND) found++
    })
    // MOTS leaves some far away groups unlabeled. Marking them is neither right nor wrong.
    const skip = new Uint8Array(size)
    eachRun(ignored?.[frame] ?? [], (start, end) => skip.fill(1, start, end))
    let shared = 0
    let either = 0
    for (let i = 0; i < size; i++) {
      if (skip[i] && !correct[i]) continue
      shared += marked[i] & correct[i]
      either += marked[i] | correct[i]
    }
    overlaps.push(either ? shared / either : 1)
  })
  return { score: mean(overlaps) * 100, found: total ? (found / total) * 100 : 0 }
}

const boxOverlap = ([left, top, right, bottom]: Detection['box'], [x, y, w, h]: Person['box']): number => {
  const width = Math.min(right, x + w) - Math.max(left, x)
  const height = Math.min(bottom, y + h) - Math.max(top, y)
  if (width <= 0 || height <= 0) return 0
  return (width * height) / ((right - left) * (bottom - top) + w * h - width * height)
}

/** Pairs finds with people, best score first. Returns how many people were found and how many finds were shown. */
export const matchPeople = (detections: readonly Detection[], people: readonly Person[], cutoff: number): { hits: number; shown: number } => {
  const shown = detections.filter(({ classId, score }) => classId === PERSON && score >= cutoff)
  const taken = new Set<number>()
  ;[...shown].sort((a, b) => b.score - a.score).forEach(({ box }) => {
    let best = FOUND
    let match = -1
    people.forEach((person, i) => {
      const iou = taken.has(i) ? 0 : boxOverlap(box, person.box)
      if (iou < best) return
      best = iou
      match = i
    })
    if (match >= 0) taken.add(match)
  })
  return { hits: taken.size, shown: shown.length }
}

const scoreBoxes = (items: readonly Scored[], { people }: ClipTruth, cutoff: number): PeopleScore => {
  const truths = items.flatMap(({ frame }, imageId): Truth[] => people[frame].map(({ box }) => ({ imageId, classId: PERSON, box, crowd: false })))
  const results = items.map(({ result }, imageId): ImageDetections => ({
    imageId,
    detections: result?.detections.filter(({ classId }) => classId === PERSON) ?? [],
  }))
  const hits = items.reduce((sum, { frame, result }) => sum + matchPeople(result?.detections ?? [], people[frame], cutoff).hits, 0)
  return { score: truths.length ? scoreCoco(results, truths).map : 0, found: truths.length ? (hits / truths.length) * 100 : 0 }
}

export const scorePeople = (items: readonly Scored[], truth: ClipTruth, cutoff: number): PeopleScore =>
  truth.outlines ? scoreOutlines(items, truth) : scoreBoxes(items, truth, cutoff)

export const averageScores = (scores: readonly PeopleScore[]): PeopleScore | undefined =>
  scores.length ? { score: mean(scores.map(({ score }) => score)), found: mean(scores.map(({ found }) => found)) } : undefined
