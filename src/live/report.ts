import type { PeopleScore } from '../lib/people'
import { type Target, targetLabel } from '../models'
import { RUNTIMES, formatMs, gpuName, gpuNames } from '../report'
import type { GpuInfo } from '../worker/messages'
import { SETTLE_SECONDS } from './play'
import type { LiveSummary, LoadCost } from './suite'
import { LOAD_LEVELS, type LoadLevel } from './load'
import { LOAD_FPS } from '../lib/pace'
import { type Limits, type Timing, measureSmoothness } from '../lib/smooth'

export type LiveRow = Target & {
  load: LoadLevel
  summary?: LiveSummary
  accuracy?: PeopleScore
  error?: string
  /** The GPU this model's runtime opened. */
  gpu?: GpuInfo
}

export type LiveReport = {
  machine: string
  screenGpu: GpuInfo | null
  source: string
  isCloseUp: boolean
  /** What each GPU load level costs on this machine. */
  loads: LoadCost[]
  limits: Limits
  rows: LiveRow[]
  wasHidden: boolean
}

const score = (value: number | undefined): string => (value === undefined ? '' : value.toFixed(1))

export const COLUMNS = [
  'Model', 'GPU load', 'Could do', 'Total lag', 'Real time', 'Jumps a minute', 'Frame to result', 'Model only', 'Live score', 'Accuracy', 'People found', 'Load drew',
] as const

type Context = Pick<LiveReport, 'loads' | 'limits'>

const percent = (value: number | undefined): string => (value === undefined ? '' : `${value.toFixed(0)}%`)

export const cellsFor = (row: LiveRow, { loads, limits }: Context): string[] => {
  const { summary, accuracy, load, error } = row
  const smooth = summary && measureSmoothness(summary.timings, limits)
  const alone = loads.find(({ level }) => level === load)
  const drew = summary && load !== 'off' ? `${summary.loadPerSecond.toFixed(0)}/s${alone ? ` of ${alone.perSecond.toFixed(0)}` : ''}` : ''
  return [
    targetLabel(row),
    load,
    error ? `failed: ${error}` : summary ? `${summary.possiblePerSecond.toFixed(0)}/s` : '',
    formatMs(summary?.lagMs),
    percent(smooth?.realTime),
    smooth ? smooth.jumpsPerMinute.toFixed(0) : '',
    formatMs(summary?.workerMs),
    formatMs(summary?.modelMs),
    summary?.falseShare === undefined ? score(summary?.live?.score) : `${score(summary.falseShare)}% marked wrongly`,
    score(accuracy?.score),
    percent(accuracy?.found),
    drew,
  ]
}

/** One line per model with its lag and real time share at each GPU load, so the growth is easy to see. Empty with fewer than two levels. */
export const lagByLoad = (rows: readonly LiveRow[], { loads, limits }: Context): string[][] => {
  const levels = LOAD_LEVELS.filter((level) => rows.some(({ load }) => load === level))
  if (levels.length < 2) return []
  const heading = (level: LoadLevel): string => {
    const cost = loads.find((item) => item.level === level)
    const name = level[0].toUpperCase() + level.slice(1)
    return cost ? `${name} (${formatMs(cost.ms)})` : name
  }
  const lag = (label: string, level: LoadLevel): string => {
    const summary = rows.find((row) => targetLabel(row) === label && row.load === level)?.summary
    return summary ? `${formatMs(summary.lagMs)}, ${percent(measureSmoothness(summary.timings, limits)?.realTime)}` : ''
  }
  const labels = [...new Set(rows.map(targetLabel))]
  return [
    ['Total lag and real time, by GPU load', ...levels.map(heading)],
    ...labels.map((label) => [label, ...levels.map((level) => lag(label, level))]),
  ]
}

const table = ([head, ...body]: readonly (readonly string[])[]): string[] =>
  [head, head.map(() => '---'), ...body].map((cells) => `| ${cells.join(' | ')} |`)

export const liveMarkdown = ({ machine, screenGpu, source, rows, loads, limits, wasHidden }: LiveReport): string => {
  const context = { loads, limits }
  const group = (output: 'boxes' | 'outlines', title: string): string[] => {
    const matching = rows.filter(({ model }) => model.output === output)
    if (!matching.length) return []
    const growth = lagByLoad(matching, context)
    return [`**${title}**`, '', ...(growth.length ? [...table(growth), ''] : []), ...table([COLUMNS, ...matching.map((row) => cellsFor(row, context))]), '']
  }
  return [
    ...group('boxes', 'Boxes'),
    ...group('outlines', 'Outlines'),
    `Machine: ${machine || 'not named'}. Model GPU: ${gpuNames(rows)}. Screen GPU: ${gpuName(screenGpu)}. Browser: ${navigator.userAgent}. ${RUNTIMES}.`,
    `Video: ${source}, played in real time. The first ${SETTLE_SECONDS} second of each clip is not counted.`,
    'Total lag runs from the frame reaching the page until its result is on screen. It leaves out the camera and the monitor.',
    `Real time is the share of the time the mask on screen was under ${limits.realTimeMs} ms old. A jump is more than ${limits.jumpMs} ms without a new one, or a missed frame on clips too slow for that.`,
    'Live score compares what was on screen with where people were at that moment. Accuracy gives the model unlimited time.',
    ...(loads.length ? [`GPU load is a fractal drawn at 1080p up to ${LOAD_FPS} times a second on the same GPU. Times in brackets are its cost per frame on this machine.`] : []),
    ...(wasHidden ? ['The tab was hidden during this run, so the speeds may be too slow.'] : []),
  ].join('\n')
}

/** Names the clips and the precision, because each run has only one of each and the next would replace its file. */
export const liveTestName = (rows: readonly LiveRow[], isCloseUp: boolean): string =>
  [isCloseUp ? 'close-up-test' : 'video-test', ...new Set(rows.flatMap(({ precision }) => (precision === 'own' ? [] : [precision])))].join('-')

/** One short line per clip instead of thousands: when each result appeared, and how old it was. */
const compactTimings = (timings: readonly Timing[]): object[] =>
  timings.map(({ from, to, frameMs, shown }) => ({
    lengthMs: Math.round(to - from),
    frameMs: Math.round(frameMs),
    shownAtAndAge: shown.map(([at, arrivedAt]) => `${Math.round(at - from)}:${Math.round(at - arrivedAt)}`).join(' '),
  }))

export const liveJson = (report: LiveReport): string =>
  JSON.stringify(
    { ...report, userAgent: navigator.userAgent, runtime: RUNTIMES, date: new Date().toISOString() },
    (key, value) => (key === 'timings' ? compactTimings(value) : value),
    2,
  )
