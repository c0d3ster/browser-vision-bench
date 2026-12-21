import { describe, expect, it } from 'vitest'
import { type Appearance, DEFAULT_LIMITS, type Timing, frameTime, measureSmoothness } from '../src/lib/smooth'

/** Results every `gap` ms for 6 seconds, each `lag` ms old when it appears. */
const steady = (gap: number, lag: number, frameMs = 1000 / 30): Timing => ({
  from: 0,
  to: 6000,
  frameMs,
  shown: Array.from({ length: Math.ceil(6000 / gap) }, (_, i): Appearance => [i * gap, i * gap - lag]),
})

const measure = (...timings: Timing[]): { realTime?: number; jumpsPerMinute?: number } => measureSmoothness(timings, DEFAULT_LIMITS) ?? {}

describe('real time', () => {
  it('is 100 for a fast model and 0 for one that is always too late', () => {
    expect(measure(steady(33, 40)).realTime).toBeCloseTo(100)
    expect(measure(steady(33, 150)).realTime).toBe(0)
  })

  it('counts a mask getting old while it waits to be replaced', () => {
    // Fresh enough when it appears at 60 ms old, but it stays for 100 ms and passes the limit after 40.
    expect(measure(steady(100, 60)).realTime).toBeCloseTo(40)
  })

  it('changes with the limit', () => {
    expect(measureSmoothness([steady(100, 60)], { realTimeMs: 160, jumpMs: 60 })?.realTime).toBeCloseTo(100)
  })

  it('does not count the time before the first result', () => {
    expect(measure({ from: 0, to: 1000, frameMs: 33, shown: [[950, 900]] }).realTime).toBeCloseTo(5)
  })
})

describe('jumps', () => {
  it('counts each gap over the limit', () => {
    expect(measure(steady(33, 40)).jumpsPerMinute).toBe(0)
    const oneFreeze: Timing = { ...steady(50, 40), shown: steady(50, 40).shown.filter(([at]) => at <= 1000 || at >= 1500) }
    expect(measure(oneFreeze).jumpsPerMinute).toBeCloseTo(10)
  })

  it('only counts a missed frame on a slow clip', () => {
    const slowClip = 1000 / 14
    expect(measure(steady(slowClip, 40, slowClip)).jumpsPerMinute).toBe(0)
    expect(measure(steady(slowClip * 2, 40, slowClip)).jumpsPerMinute).toBeGreaterThan(400)
  })

  it('notices a mask that froze until the end', () => {
    expect(measure({ from: 0, to: 6000, frameMs: 33, shown: [[0, -40]] }).jumpsPerMinute).toBeCloseTo(10)
  })
})

describe('several clips', () => {
  it('lets longer clips count for more', () => {
    expect(measure(steady(33, 40), { ...steady(33, 150), to: 2000 }).realTime).toBeCloseTo(75)
  })

  it('has no answer without any time', () => {
    expect(measureSmoothness([], DEFAULT_LIMITS)).toBeUndefined()
  })
})

describe('frame time', () => {
  it('ignores skipped frames and a video starting over', () => {
    expect(frameTime([0, 0.04, 0.08, 0.2, 0.24, 0, 0.04])).toBeCloseTo(40)
  })
})
