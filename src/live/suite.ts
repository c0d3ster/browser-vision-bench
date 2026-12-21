import { type ClipTruth, type PeopleScore, type Scored, averageScores, matchPeople, scorePeople } from '../lib/people'
import { markedShare } from '../lib/masks'
import { PERSON } from '../lib/categories'
import type { Timing } from '../lib/smooth'
import { median } from '../lib/stats'
import { onScreen, videoStart } from '../lib/timeline'
import type { Output, Target } from '../models'
import { Detector } from './detector'
import { type LiveTimes, type Playback, SETTLE_SECONDS, play } from './play'
import type { Stage } from './stage'
import { LOAD_STEPS, type LoadLevel } from './load'

const CLIPS_URL = '/data/clips'

export type ClipEntry = { id: string; label: string; outlines: boolean; practice: boolean; closeUp?: boolean }

/** What plays: a test clip with correct answers, or your own video or camera without them. */
export type Footage = { id: string; label: string; video: HTMLVideoElement; truth: ClipTruth | null; isEmptyRoom: boolean }

/** One pass over one clip, kept so it can be replayed in the side by side view. */
export type Recording = { footage: Footage; target: Target; load: LoadLevel; playback: Playback; start: number }

export type LiveSummary = LiveTimes & {
  drawsPerSecond: number
  loadPerSecond: number
  /** One per clip. */
  timings: Timing[]
  live?: PeopleScore
  /** Average share of the picture marked as people, for a clip with nobody in it. */
  falseShare?: number
}

export type Progress = (text: string, share: number) => void

const loadJson = async <T>(url: string): Promise<T> => {
  const response = await fetch(url)
  if (!response.ok || !response.headers.get('content-type')?.includes('json')) throw new Error('Test videos not found. Run: python scripts/setup.py')
  return response.json()
}

export const listClips = (): Promise<ClipEntry[]> => loadJson(`${CLIPS_URL}/index.json`)

export const openVideo = async (source: string | MediaStream): Promise<HTMLVideoElement> => {
  const video = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto' })
  const loaded = new Promise<void>((resolve, reject) => {
    video.addEventListener('loadeddata', () => resolve(), { once: true })
    video.addEventListener('error', () => reject(new Error('This video cannot be played here')), { once: true })
  })
  if (typeof source === 'string') video.src = source
  else {
    video.srcObject = source
    await video.play()
  }
  await loaded
  return video
}

const CAMERA = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } }

export const openCamera = async (): Promise<HTMLVideoElement> => {
  try {
    return await openVideo(await navigator.mediaDevices.getUserMedia({ video: CAMERA }))
  } catch (error) {
    const name = error instanceof DOMException ? error.name : ''
    if (name === 'NotAllowedError') throw new Error('Camera access was blocked. Allow it from the address bar and try again.')
    if (name === 'NotFoundError') throw new Error('No camera was found.')
    throw error
  }
}

export const closeVideo = (video: HTMLVideoElement): void => {
  video.pause()
  if (video.srcObject instanceof MediaStream) video.srcObject.getTracks().forEach((track) => track.stop())
  if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src)
}

export const loadClip = async ({ id, label }: ClipEntry): Promise<Footage> => {
  const truth = await loadJson<ClipTruth>(`${CLIPS_URL}/${id}.json`)
  return { id, label, video: await openVideo(`${CLIPS_URL}/${id}.mp4`), truth, isEmptyRoom: false }
}

/** Accuracy with no time limit: every fifth frame, one at a time. */
export const scoreStills = async (detector: Detector, { model }: Target, truth: ClipTruth, signal: AbortSignal, onProgress: Progress, cutoff = model.cutoff): Promise<PeopleScore> => {
  const scored: Scored[] = []
  for (const frame of truth.stills) {
    signal.throwIfAborted()
    const response = await fetch(`${CLIPS_URL}/stills/${truth.id}/${frame}.jpg`)
    const bitmap = await createImageBitmap(await response.blob())
    const { detections, mask } = await detector.detect(bitmap, truth.width, truth.height, cutoff)
    scored.push({ frame, result: { detections, mask } })
    onProgress(`accuracy, ${truth.label}`, scored.length / truth.stills.length)
  }
  return scorePeople(scored, truth, cutoff)
}

const scoreLive = ({ footage: { truth }, target, playback, start }: Recording): PeopleScore | undefined => {
  if (!truth) return undefined
  const frames = truth.people.map((_, frame) => frame).filter((frame) => frame >= SETTLE_SECONDS * truth.fps)
  return scorePeople(onScreen(playback.shown, frames, truth.fps, start), truth, target.model.cutoff)
}

const falseShare = ({ footage, target, playback }: Recording): number | undefined => {
  if (!footage.isEmptyRoom || !playback.shown.length) return undefined
  const { videoWidth, videoHeight } = footage.video
  const shares = playback.shown.map(({ result: { mask, detections } }) => {
    if (mask) return markedShare(mask)
    const area = detections
      .filter(({ classId, score }) => classId === PERSON && score >= target.model.cutoff)
      .reduce((sum, { box: [left, top, right, bottom] }) => sum + (right - left) * (bottom - top), 0)
    return Math.min(1, area / (videoWidth * videoHeight))
  })
  return (shares.reduce((sum, share) => sum + share, 0) / shares.length) * 100
}

type LiveOptions = { target: Target; detector: Detector; footage: readonly Footage[]; stage: Stage; load: LoadLevel; seconds: number; signal: AbortSignal; onProgress: Progress }

export const measureLive = async (options: LiveOptions): Promise<{ summary: LiveSummary; recordings: Recording[] }> => {
  const { target, detector, footage, stage, load, seconds, signal, onProgress } = options
  const recordings: Recording[] = []
  for (const item of footage) {
    onProgress(`live, GPU load ${load}, ${item.label}`, recordings.length / footage.length)
    stage.reset(item.video.videoWidth, item.video.videoHeight, LOAD_STEPS[load], target.model.cutoff)
    const playback = await play({ video: item.video, stage, detector, seconds, signal })
    recordings.push({ footage: item, target, load, playback, start: videoStart(playback.seen) })
  }
  const times = recordings.flatMap(({ playback }) => playback.times ?? [])
  if (!times.length) throw new Error('Too slow to finish one result per clip')
  const middle = (name: keyof LiveTimes): number => median(times.map((time) => time[name]))
  const scores = recordings.flatMap((recording) => scoreLive(recording) ?? [])
  const falseShares = recordings.flatMap((recording) => falseShare(recording) ?? [])
  return {
    recordings,
    summary: {
      resultsPerSecond: middle('resultsPerSecond'),
      possiblePerSecond: middle('possiblePerSecond'),
      lagMs: middle('lagMs'),
      lagP95: middle('lagP95'),
      workerMs: middle('workerMs'),
      modelMs: middle('modelMs'),
      drawsPerSecond: median(recordings.map(({ playback }) => playback.drawsPerSecond)),
      loadPerSecond: median(recordings.map(({ playback }) => playback.loadPerSecond)),
      timings: recordings.map(({ footage: { truth }, playback: { timing } }) => (truth ? { ...timing, frameMs: 1000 / truth.fps } : timing)),
      live: averageScores(scores),
      falseShare: falseShares.length ? median(falseShares) : undefined,
    },
  }
}

export type LoadCost = {
  level: LoadLevel
  /** GPU time per frame on this machine, with nothing else running. */
  ms: number
  /** Frames per second it reaches over the video without a model. */
  perSecond: number
}

export const measureLoadCost = async (item: Footage, stage: Stage, level: LoadLevel, seconds: number, signal: AbortSignal): Promise<LoadCost> => {
  const steps = LOAD_STEPS[level]
  const ms = stage.measureLoad(steps)
  stage.reset(item.video.videoWidth, item.video.videoHeight, steps, 0)
  const { loadPerSecond } = await play({ video: item.video, stage, detector: null, seconds, signal })
  return { level, ms, perSecond: loadPerSecond }
}

const CUTOFFS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
const PRACTICE_STILLS = 20
/** In points. Near the top the scores barely differ, and a stricter cutoff marks fewer things that are not people. */
const CLOSE_ENOUGH = 1

/**
 * Finds the strictest cutoff that is within a point of the best on a practice clip. Outlines use the mask overlap.
 * Boxes use F1, the balance between finding everyone and not marking things that are not people.
 */
export const findCutoff = async (target: Target, signal: AbortSignal, onProgress: Progress): Promise<{ cutoff: number; scores: Record<string, number> }> => {
  const wanted: Output = target.model.output
  const entry = (await listClips()).find(({ practice, outlines }) => practice && outlines === (wanted === 'outlines'))
  if (!entry) throw new Error('No practice clip')
  const full = await loadJson<ClipTruth>(`${CLIPS_URL}/${entry.id}.json`)
  const step = Math.ceil(full.stills.length / PRACTICE_STILLS)
  const truth = { ...full, stills: full.stills.filter((_, i) => i % step === 0) }
  const detector = new Detector(target)
  const scores: Record<string, number> = {}
  try {
    await detector.open()
    if (wanted === 'outlines') {
      for (const cutoff of CUTOFFS) scores[cutoff] = (await scoreStills(detector, target, truth, signal, onProgress, cutoff)).score
    } else {
      const totals = CUTOFFS.map(() => ({ hits: 0, shown: 0 }))
      let people = 0
      for (const frame of truth.stills) {
        signal.throwIfAborted()
        const response = await fetch(`${CLIPS_URL}/stills/${truth.id}/${frame}.jpg`)
        const { detections } = await detector.detect(await createImageBitmap(await response.blob()), truth.width, truth.height)
        people += truth.people[frame].length
        CUTOFFS.forEach((cutoff, i) => {
          const { hits, shown } = matchPeople(detections, truth.people[frame], cutoff)
          totals[i].hits += hits
          totals[i].shown += shown
        })
      }
      CUTOFFS.forEach((cutoff, i) => {
        scores[cutoff] = (200 * totals[i].hits) / (totals[i].shown + people)
      })
    }
  } finally {
    detector.close()
  }
  const best = Math.max(...Object.values(scores))
  return { cutoff: CUTOFFS.findLast((value) => scores[value] >= best - CLOSE_ENOUGH) ?? 0.5, scores }
}
