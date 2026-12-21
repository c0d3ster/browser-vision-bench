/** How often the GPU load draws, on every machine. Without this, a 165 Hz screen would do more work than a 60 Hz one. */
export const LOAD_FPS = 60

const INTERVAL = 1000 / LOAD_FPS
/** Screen updates land a little early or late, and an early one still counts. */
const SLACK = 1

/** Says whether something is due at each update, so it averages out to one every `getInterval()` ms. That is `LOAD_FPS` unless told otherwise. */
export const createPacer = (slack = SLACK, getInterval = (): number => INTERVAL): ((now: number) => boolean) => {
  let due = Number.NEGATIVE_INFINITY
  return (now) => {
    if (now < due - slack) return false
    const interval = getInterval()
    // After a stall it carries on from now, instead of rushing to catch up.
    due = now - due > interval ? now + interval : due + interval
    return true
  }
}
