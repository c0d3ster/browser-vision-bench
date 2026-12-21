/** How often the GPU load draws, on every machine. Without this, a 165 Hz screen would do more work than a 60 Hz one. */
export const LOAD_FPS = 60

const INTERVAL = 1000 / LOAD_FPS
/** Screen updates land a little early or late, and an early one still counts. */
const SLACK = 1

/** Says whether the load is due at each screen update, so it averages out to `LOAD_FPS`. */
export const createPacer = (): ((now: number) => boolean) => {
  let due = Number.NEGATIVE_INFINITY
  return (now) => {
    if (now < due - SLACK) return false
    // After a stall it carries on from now, instead of rushing to catch up.
    due = now - due > INTERVAL ? now + INTERVAL : due + INTERVAL
    return true
  }
}
