import { describe, expect, it } from 'vitest'
import { type Trial, lastComfortable, planTrials, summarizeTrials } from '../src/lib/trials'

const LEVELS = [0, 50, 100, 200]

/** Answers for one level: true means it bothered the person. */
const judged = (level: number, ...answers: boolean[]): Trial[] => answers.map((isBothered) => ({ level, isBothered, lagMs: level + 25, perSecond: 30 }))

describe('blind test plan', () => {
  it('shows every level the same number of times', () => {
    const plan = planTrials(LEVELS, 3)
    expect(plan).toHaveLength(12)
    LEVELS.forEach((level) => expect(plan.filter((value) => value === level)).toHaveLength(3))
  })

  it('does not go in order', () => {
    expect(planTrials(LEVELS, 1, () => 0)).not.toEqual(LEVELS)
  })
})

describe('blind test result', () => {
  it('stops before the first level that bothers people more often than not', () => {
    const trials = [...judged(0, false, false, false), ...judged(50, false, true, false), ...judged(100, true, true, false), ...judged(200, false, false, false)]
    const results = summarizeTrials(trials, LEVELS)
    expect(results.map(({ bothered }) => bothered)).toEqual([0, 1, 2, 0])
    expect(lastComfortable(results)).toMatchObject({ level: 50, lagMs: 75 })
  })

  it('takes the hardest level when nothing bothers, and none when everything does', () => {
    expect(lastComfortable(summarizeTrials(LEVELS.flatMap((level) => judged(level, false)), LEVELS))?.level).toBe(200)
    expect(lastComfortable(summarizeTrials(LEVELS.flatMap((level) => judged(level, true)), LEVELS))).toBeUndefined()
  })
})
