/** A result reaching the screen. Times are in ms on the page's clock. */
export type Shown<T> = { at: number; result: T }

/** When each video frame was due on screen, worked out from the frames the browser reported. */
export const videoStart = (seen: readonly { at: number; mediaTime: number }[]): number => {
  // A late callback only ever makes a frame look later than it was, so the earliest estimate is the closest one.
  // The 10th percentile keeps a single early outlier from deciding it.
  const starts = seen.map(({ at, mediaTime }) => at - mediaTime * 1000).sort((a, b) => a - b)
  return starts[Math.floor(starts.length * 0.1)]
}

/**
 * What was on screen when each frame arrived. This is how live tests are scored (arXiv 2005.10420): a slow model is
 * judged on its old answer, because the people have moved on.
 */
export const onScreen = <T>(shown: readonly Shown<T>[], frames: readonly number[], fps: number, start: number): { frame: number; result: T | null }[] =>
  frames.map((frame) => {
    const due = start + (frame / fps) * 1000
    const latest = shown.findLast(({ at }) => at <= due)
    return { frame, result: latest?.result ?? null }
  })
