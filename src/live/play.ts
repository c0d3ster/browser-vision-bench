import type { Result } from '../lib/people'
import { median, percentile } from '../lib/stats'
import { type Appearance, type Timing, frameTime } from '../lib/smooth'
import type { Shown } from '../lib/timeline'
import type { Detector } from './detector'
import type { Stage } from './stage'

const WARMUP_RUNS = 20
/** The start is left out of every number, while the video and the GPU settle. */
export const SETTLE_SECONDS = 1

export type LiveTimes = {
  /** Results drawn per second. Cannot pass the video's own frame rate. */
  resultsPerSecond: number
  /** Results per second it could keep up with, if frames never ran out. */
  possiblePerSecond: number
  /** Frame reaching the page until its result is on screen. */
  lagMs: number
  lagP95: number
  /** Inside the worker: resize, model and decode. */
  workerMs: number
  modelMs: number
}

export type Playback = {
  times: LiveTimes | null
  /** Screen updates per second while playing. */
  drawsPerSecond: number
  /** Frames per second the GPU load reached. */
  loadPerSecond: number
  shown: Shown<Result>[]
  seen: Frame[]
  timing: Timing
}

type Frame = { at: number; mediaTime: number }
export type Finished = { result: Result; arrivedAt: number; round: number; worker: number; model: number }

type LoopOptions = {
  video: HTMLVideoElement
  stage: Stage
  /** Null runs the GPU load on its own. */
  detector: Detector | null
  signal: AbortSignal
  /** Holds every result back by this much, to find out how much lag people notice. */
  extraDelay?: () => number
  /** Asked for every frame, so it can change while playing. The model's own cutoff if left out. */
  cutoff?: () => number
  isDone?: (now: number) => boolean
  onFrame?: (frame: Frame) => void
  /** Called once a result is on screen. */
  onShown?: (finished: Finished, at: number) => void
  onDraw?: (at: number, drewLoad: boolean) => void
}

const nextFrame = (): Promise<number> => new Promise((resolve) => requestAnimationFrame(resolve))

export const warmUp = async (detector: Detector, video: HTMLVideoElement, signal: AbortSignal): Promise<void> => {
  for (let i = 0; i < WARMUP_RUNS; i++) {
    signal.throwIfAborted()
    await detector.detect(new VideoFrame(video, { timestamp: 0 }), video.videoWidth, video.videoHeight)
  }
}

/**
 * Plays the video in real time and runs the model on the newest frame whenever it is free, as with a camera. Frames
 * that arrive while it is busy are skipped.
 */
export const runLoop = async ({ video, stage, detector, signal, extraDelay, cutoff, isDone, onFrame, onShown, onDraw }: LoopOptions): Promise<void> => {
  const state: { newest: Frame | null; used: Frame | null; isBusy: boolean; hasNewFrame: boolean; ready: (Finished & { finishedAt: number })[]; failure: unknown; isOver: boolean; inFlight: Promise<void> } =
    { newest: null, used: null, isBusy: false, hasNewFrame: false, ready: [], failure: null, isOver: false, inFlight: Promise.resolve() }

  const detectNewest = async (): Promise<void> => {
    const { newest } = state
    if (!detector || state.isBusy || state.isOver || !newest || newest === state.used) return
    state.isBusy = true
    state.used = newest
    const start = performance.now()
    try {
      const { detections, mask, totalMs, modelMs } = await detector.detect(new VideoFrame(video), video.videoWidth, video.videoHeight, cutoff?.())
      const finishedAt = performance.now()
      state.ready.push({ result: { detections, mask }, arrivedAt: newest.at, finishedAt, round: finishedAt - start, worker: totalMs, model: modelMs })
    } catch (error) {
      state.failure = error
    }
    state.isBusy = false
    if (!state.failure) startDetecting()
  }

  const startDetecting = (): void => {
    // Only a run that really starts replaces the one being waited for.
    if (!state.isBusy) state.inFlight = detectNewest()
  }

  const onVideoFrame = (_: number, { mediaTime, presentationTime }: VideoFrameCallbackMetadata): void => {
    if (state.isOver) return
    // When the browser handed the frame over. On a busy GPU this callback can run well after that.
    state.newest = { at: Math.min(presentationTime, performance.now()), mediaTime }
    onFrame?.(state.newest)
    state.hasNewFrame = true
    startDetecting()
    video.requestVideoFrameCallback(onVideoFrame)
  }

  if (video.srcObject === null) video.currentTime = 0
  video.requestVideoFrameCallback(onVideoFrame)
  let drawn: Finished | null = null
  try {
    await video.play()
    for (;;) {
      const now = await nextFrame()
      signal.throwIfAborted()
      if (state.failure) throw state.failure
      // This screen update started right after the last one was handed over, which is as close as a page can get to
      // seeing it appear.
      if (drawn) onShown?.(drawn, now)
      drawn = null
      if (isDone?.(now)) break
      if (state.hasNewFrame) stage.showFrame(video)
      state.hasNewFrame = false
      const dueBy = performance.now() - (extraDelay?.() ?? 0)
      const due = state.ready.filter(({ finishedAt }) => finishedAt <= dueBy).at(-1)
      if (due) {
        stage.showResult(due.result)
        drawn = due
        state.ready = state.ready.filter(({ finishedAt }) => finishedAt > dueBy)
      }
      onDraw?.(now, stage.draw(now))
    }
  } finally {
    state.isOver = true
    video.pause()
    // A late answer must not be taken for the next clip's first one.
    await state.inFlight
  }
}

type PlayOptions = Pick<LoopOptions, 'video' | 'stage' | 'detector' | 'signal'> & {
  /** A camera never ends, so it stops after this. Videos play to the end. */
  seconds: number
}

/** Plays one clip and times everything. */
export const play = async ({ video, stage, detector, seconds, signal }: PlayOptions): Promise<Playback> => {
  stage.showFrame(video)
  stage.draw(0)
  if (detector) await warmUp(detector, video, signal)

  const seen: Frame[] = []
  const shown: Shown<Result>[] = []
  const samples: (Omit<Finished, 'result' | 'arrivedAt'> & { at: number; lag: number })[] = []
  const draws: { at: number; drewLoad: boolean }[] = []
  const appearances: Appearance[] = []
  const isCamera = video.srcObject !== null
  const start = performance.now()
  await runLoop({
    video,
    stage,
    detector,
    signal,
    isDone: (now) => (isCamera ? now - start > seconds * 1000 : video.ended),
    onFrame: (frame) => seen.push(frame),
    onShown: ({ result, arrivedAt, ...times }, at) => {
      appearances.push([at, arrivedAt])
      shown.push({ at, result })
      samples.push({ ...times, at, lag: at - arrivedAt })
    },
    onDraw: (at, drewLoad) => draws.push({ at, drewLoad }),
  })
  const settled = start + SETTLE_SECONDS * 1000
  const counted = samples.filter(({ at }) => at >= settled)
  const countedDraws = draws.filter(({ at }) => at >= settled)
  const end = draws.at(-1)?.at ?? settled
  const length = (end - settled) / 1000
  const perSecond = (count: number): number => (length > 0 ? count / length : 0)
  const part = (name: 'lag' | 'round' | 'worker' | 'model'): number[] => counted.map((sample) => sample[name])
  return {
    times: counted.length
      ? {
          resultsPerSecond: perSecond(counted.length),
          possiblePerSecond: 1000 / median(part('round')),
          lagMs: median(part('lag')),
          lagP95: percentile(part('lag'), 0.95),
          workerMs: median(part('worker')),
          modelMs: median(part('model')),
        }
      : null,
    drawsPerSecond: perSecond(countedDraws.length),
    loadPerSecond: perSecond(countedDraws.filter(({ drewLoad }) => drewLoad).length),
    shown,
    seen,
    timing: { from: settled, to: end, frameMs: frameTime(seen.map(({ mediaTime }) => mediaTime)), shown: appearances },
  }
}
