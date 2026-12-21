import { type LevelResult, type Trial, lastComfortable, planTrials, summarizeTrials } from '../lib/trials'
import { cell, element } from '../ui'

/** What the picture does during a test. A rate of 0 has no limit. */
export type Handling = { delayMs: number; perSecond: number; isHeld: boolean }
export type Measured = { lagMs: number; perSecond: number }

type TestId = 'trailing' | 'rate' | 'held' | 'heldRate'
type Test = { label: string; levels: readonly number[]; unit: string; handling: (level: number) => Handling }

/** Added to the model's own lag. */
const DELAYS = [0, 25, 50, 75, 100, 150, 200]
const RATES = [30, 20, 15, 10, 6]
/** Finer steps, because an outline that always fits may hide a low rate. */
const HELD_RATES = [20, 15, 12, 10, 8, 6]
const REPEATS = 3
/** Long enough to move around, and for the measured lag to cover this setting only. */
const LOOK_MS = 2500

/** Levels go from easiest to hardest. */
const TESTS: Record<TestId, Test> = {
  trailing: { label: 'Outline falls behind', levels: DELAYS, unit: 'ms added', handling: (delayMs) => ({ delayMs, perSecond: 0, isHeld: false }) },
  rate: { label: 'Fewer masks a second', levels: RATES, unit: 'a second at most', handling: (perSecond) => ({ delayMs: 0, perSecond, isHeld: false }) },
  held: { label: 'Whole camera picture is late', levels: DELAYS, unit: 'ms added', handling: (delayMs) => ({ delayMs, perSecond: 0, isHeld: true }) },
  heldRate: { label: 'Fewer masks a second, picture held', levels: HELD_RATES, unit: 'a second at most', handling: (perSecond) => ({ delayMs: 0, perSecond, isHeld: true }) },
}

const isTestId = (value: string): value is TestId => value in TESTS

export type BlindResult = { test: string; model: string; results: LevelResult[] }

/** Shows settings in a random order with every number hidden, and asks after each one whether it bothers you. */
export class BlindTest {
  /** One entry per finished test. */
  readonly finished: BlindResult[] = []
  private readonly select = element<HTMLSelectElement>('blind-test')
  private readonly fine = element<HTMLButtonElement>('blind-fine')
  private readonly bothers = element<HTMLButtonElement>('blind-bothers')
  private readonly begin = element<HTMLButtonElement>('blind-start')
  private readonly note = element('blind-note')
  private readonly table = element<HTMLTableElement>('blind-table')
  private plan: number[] = []
  private trials: Trial[] = []
  private test: Test | null = null
  private timer = 0

  constructor(private readonly measure: () => Measured | null, private readonly modelName: () => string, private readonly onChange: (isRunning: boolean) => void) {
    this.select.append(...Object.entries(TESTS).map(([id, { label }]) => new Option(label, id)))
    this.begin.addEventListener('click', () => (this.test ? this.cancel() : this.start()))
    this.fine.addEventListener('click', () => this.answer(false))
    this.bothers.addEventListener('click', () => this.answer(true))
    document.addEventListener('keydown', ({ key, repeat }) => {
      if (!this.test || repeat) return
      if (key.toLowerCase() === 'f') this.fine.click()
      if (key.toLowerCase() === 'b') this.bothers.click()
    })
  }

  /** The current setting, or null when no test is running. */
  get handling(): Handling | null {
    return this.test?.handling(this.plan[this.trials.length]) ?? null
  }

  setAvailable = (isAvailable: boolean): void => {
    this.begin.disabled = !isAvailable
    if (!isAvailable) this.cancel()
  }

  cancel = (): void => {
    if (!this.test) return
    this.end('Stopped. Nothing from this test was kept.')
  }

  private start = (): void => {
    if (!isTestId(this.select.value)) return
    this.test = TESTS[this.select.value]
    this.plan = planTrials(this.test.levels, REPEATS)
    this.trials = []
    this.table.hidden = true
    this.begin.textContent = 'Stop the test'
    this.select.disabled = true
    this.fine.hidden = this.bothers.hidden = false
    this.onChange(true)
    this.showNext()
  }

  private showNext = (): void => {
    this.fine.disabled = this.bothers.disabled = true
    this.note.textContent = `Setting ${this.trials.length + 1} of ${this.plan.length}. Move around, then answer.`
    this.timer = window.setTimeout(() => {
      this.fine.disabled = this.bothers.disabled = false
    }, LOOK_MS)
  }

  private answer = (isBothered: boolean): void => {
    const measured = this.measure()
    if (!this.test || !measured) return
    this.trials.push({ level: this.plan[this.trials.length], isBothered, ...measured })
    if (this.trials.length < this.plan.length) return this.showNext()
    const { label, levels, unit } = this.test
    const results = summarizeTrials(this.trials, levels)
    this.finished.push({ test: label, model: this.modelName(), results })
    this.render(results, unit)
    const limit = lastComfortable(results)
    this.end(limit ? `Fine up to ${limit.level} ${unit}: ${limit.lagMs.toFixed(0)} ms of total lag, ${limit.perSecond.toFixed(0)} masks a second.` : 'Even the easiest setting bothered you.')
  }

  private end = (message: string): void => {
    clearTimeout(this.timer)
    this.test = null
    this.begin.textContent = 'Start blind test'
    this.select.disabled = false
    this.fine.hidden = this.bothers.hidden = true
    this.note.textContent = message
    this.onChange(false)
  }

  private render = (results: readonly LevelResult[], unit: string): void => {
    const [body] = this.table.tBodies
    body.replaceChildren(...results.map(({ level, shown, bothered, lagMs, perSecond }) => {
      const row = document.createElement('tr')
      row.append(cell(`${level} ${unit}`), cell(`${lagMs.toFixed(0)} ms`), cell(perSecond.toFixed(0)), cell(`${bothered} of ${shown}`))
      return row
    }))
    this.table.hidden = false
  }
}

export const blindMarkdown = (finished: readonly BlindResult[]): string =>
  finished.flatMap(({ test, model, results }) => [
    `**${test}** (${model})`,
    '',
    '| Setting | Total lag | Masks a second | Bothered |',
    '| --- | --- | --- | --- |',
    ...results.map(({ level, shown, bothered, lagMs, perSecond }) => `| ${level} | ${lagMs.toFixed(0)} ms | ${perSecond.toFixed(0)} | ${bothered} of ${shown} |`),
    '',
  ]).join('\n')
