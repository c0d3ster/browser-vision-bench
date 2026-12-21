export type Limits = {
  /** Older than this on screen, and a mask no longer counts as real time. */
  realTimeMs: number
  /** Going longer than this without a new mask counts as a jump. */
  jumpMs: number
}

/** Starting points. 60 ms is just under two frames of 30 fps video. */
export const DEFAULT_LIMITS: Limits = { realTimeMs: 100, jumpMs: 60 }

/** A result on screen: when it appeared, and when the frame it came from arrived. In ms, on one clock. */
export type Appearance = readonly [at: number, arrivedAt: number]

/** Everything needed to work both numbers out again with other limits. */
export type Timing = {
  from: number
  to: number
  /** Time between the video's own frames. */
  frameMs: number
  shown: readonly Appearance[]
}

export type Smoothness = {
  /** Share of the time the mask was fresh enough, 0 to 100. */
  realTime: number
  jumpsPerMinute: number
}

/** A slow clip has long gaps of its own, so a jump there means the model missed a frame. */
const MISSED_FRAME = 1.5

/**
 * A mask keeps getting older until the next one replaces it, so this follows its age the whole time it is on screen
 * instead of only when it appears.
 */
const freshTime = ({ from, to, shown }: Timing, limit: number): number =>
  shown.reduce((sum, [at, arrivedAt], i) => {
    const start = Math.max(from, at)
    const end = Math.min(to, shown[i + 1]?.[0] ?? to, arrivedAt + limit)
    return sum + Math.max(0, end - start)
  }, 0)

const countJumps = ({ from, to, frameMs, shown }: Timing, limit: number): number => {
  const allowed = Math.max(limit, frameMs * MISSED_FRAME)
  // The end counts too, so a mask that froze for good is not missed.
  const times = [...shown.map(([at]) => at), to]
  return times.filter((at, i) => i > 0 && at > from && at - times[i - 1] > allowed).length
}

/** Pools several clips, so longer ones count for more. */
export const measureSmoothness = (timings: readonly Timing[], { realTimeMs, jumpMs }: Limits): Smoothness | undefined => {
  const total = timings.reduce((sum, { from, to }) => sum + to - from, 0)
  if (total <= 0) return undefined
  const fresh = timings.reduce((sum, timing) => sum + freshTime(timing, realTimeMs), 0)
  const jumps = timings.reduce((sum, timing) => sum + countJumps(timing, jumpMs), 0)
  return { realTime: (fresh / total) * 100, jumpsPerMinute: (jumps / total) * 60_000 }
}

/** The video's own frame time. Frames skipped on a busy GPU only make gaps longer, so a short one is the true one. */
export const frameTime = (mediaTimes: readonly number[]): number => {
  const gaps = mediaTimes.slice(1).map((time, i) => (time - mediaTimes[i]) * 1000).filter((gap) => gap > 0).sort((a, b) => a - b)
  return gaps[Math.floor(gaps.length * 0.1)] ?? 0
}
