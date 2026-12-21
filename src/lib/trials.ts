import { median } from './stats'

/** One setting that was shown, and what the person said about it. */
export type Trial = { level: number; isBothered: boolean; lagMs: number; perSecond: number }

export type LevelResult = { level: number; shown: number; bothered: number; lagMs: number; perSecond: number }

/** Every level several times in a random order, so nobody can tell which one is on. */
export const planTrials = (levels: readonly number[], repeats: number, random: () => number = Math.random): number[] => {
  const plan = Array.from({ length: repeats }, () => levels).flat()
  for (let i = plan.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1))
    ;[plan[i], plan[j]] = [plan[j], plan[i]]
  }
  return plan
}

/** One row per level, in the order given. Levels nobody judged are left out. */
export const summarizeTrials = (trials: readonly Trial[], levels: readonly number[]): LevelResult[] =>
  levels.flatMap((level) => {
    const matching = trials.filter((trial) => trial.level === level)
    if (!matching.length) return []
    return [{
      level,
      shown: matching.length,
      bothered: matching.filter(({ isBothered }) => isBothered).length,
      lagMs: median(matching.map(({ lagMs }) => lagMs)),
      perSecond: median(matching.map(({ perSecond }) => perSecond)),
    }]
  })

/** The hardest level before the first one that bothered people more often than not. Expects the easiest level first. */
export const lastComfortable = (results: readonly LevelResult[]): LevelResult | undefined => {
  const first = results.findIndex(({ shown, bothered }) => bothered * 2 > shown)
  return first < 0 ? results.at(-1) : results[first - 1]
}
