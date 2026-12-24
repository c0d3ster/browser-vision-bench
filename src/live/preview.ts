import '../style.css'
import { LOAD_FPS } from '../lib/pace'
import { type Appearance, frameTime, measureSmoothness } from '../lib/smooth'
import { median, percentile } from '../lib/stats'
import { connectLimits, readLimits } from '../limits'
import { MODELS, type Precision, type Target, isReady, targetLabel, targetsFor } from '../models'
import { formatMs } from '../report'
import { connectExport, element, isStopped, rememberMachine, showGpu, warn } from '../ui'
import { BlindTest, type Measured, blindMarkdown } from './blind'
import { Detector } from './detector'
import { LOAD_LEVELS, LOAD_STEPS, MAX_STEPS } from './load'
import { runLoop, warmUp } from './play'
import { Stage, type View } from './stage'
import { closeVideo, listClips, loadClip, openCamera, openVideo } from './suite'

/** The numbers on screen cover this long, and change this often. */
const WINDOW_MS = 2000
/** Jumps are rare, so they are counted over longer. */
const JUMP_WINDOW_MS = 10_000
const REFRESH_MS = 250
const LIMIT_STEP_MS = 5

type Seen = { shown: Appearance[]; ages: { at: number; age: number }[]; loads: number[]; mediaTimes: number[] }

const ui = {
  model: element<HTMLSelectElement>('model'),
  precision: element<HTMLSelectElement>('precision'),
  source: element<HTMLSelectElement>('source'),
  file: element<HTMLInputElement>('file'),
  fileRow: element('file-row'),
  view: element<HTMLSelectElement>('view'),
  steps: element<HTMLInputElement>('steps'),
  stepsLabel: element('steps-label'),
  levels: element('levels'),
  delay: element<HTMLInputElement>('delay'),
  delayLabel: element('delay-label'),
  cutoff: element<HTMLInputElement>('cutoff'),
  cutoffLabel: element('cutoff-label'),
  opacity: element<HTMLInputElement>('opacity'),
  opacityLabel: element('opacity-label'),
  rate: element<HTMLInputElement>('rate'),
  rateLabel: element('rate-label'),
  hold: element<HTMLInputElement>('hold'),
  controls: element('controls'),
  stats: element('stats'),
  copy: element<HTMLButtonElement>('copy'),
  save: element<HTMLButtonElement>('save'),
  useLimit: element<HTMLButtonElement>('use-limit'),
  start: element<HTMLButtonElement>('start'),
  stop: element<HTMLButtonElement>('stop'),
  status: element('status'),
  lag: element('lag'),
  realTime: element('real-time'),
  jumps: element('jumps'),
  results: element('results'),
  loadRate: element('load-rate'),
  canvas: element<HTMLCanvasElement>('stage'),
}

let stage: Stage | null = null
let msPerStep = 0
let session: { controller: AbortController; finished: Promise<void> } | null = null
let attempts = 0
let limits = readLimits()
/** How old the mask gets between updates, apart from rare spikes. */
let typicalWorstAge = 0
let measured: Measured | null = null

const steps = (): number => Number(ui.steps.value)
const extraDelay = (): number => blind.handling?.delayMs ?? Number(ui.delay.value)
/** The slider's right end means no limit. */
const maxPerSecond = (): number => blind.handling?.perSecond ?? (ui.rate.value === ui.rate.max ? 0 : Number(ui.rate.value))
const isHeld = (): boolean => blind.handling?.isHeld ?? ui.hold.checked
const cutoff = (): number => Number(ui.cutoff.value)

const target = (): Target => {
  const model = MODELS.find(({ id }) => id === ui.model.value) ?? MODELS[0]
  // Only RF-DETR has INT8, so other models fall back to FP16.
  return targetsFor(model, 'webgpu', [ui.precision.value as Precision])[0] ?? targetsFor(model, 'webgpu', ['fp16'])[0]
}

const showSteps = (): void => {
  const level = LOAD_LEVELS.find((name) => LOAD_STEPS[name] === steps())
  const cost = msPerStep && steps() ? `about ${formatMs(msPerStep * steps())} per frame` : ''
  ui.stepsLabel.textContent = [level ? level[0].toUpperCase() + level.slice(1) : `${steps()} steps`, cost].filter(Boolean).join(', ')
}

const showCutoff = (): void => {
  ui.cutoffLabel.textContent = `${cutoff().toFixed(2)}${cutoff() === target().model.cutoff ? ', default' : ''}`
}

const resetCutoff = (): void => {
  ui.cutoff.value = String(target().model.cutoff)
  showCutoff()
}

const applyPicture = (): void => {
  showSteps()
  showCutoff()
  if (!stage) return
  stage.view = ui.view.value as View
  stage.opacity = Number(ui.opacity.value) / 100
  stage.steps = steps()
  stage.cutoff = cutoff()
}

const openSource = async (): Promise<HTMLVideoElement> => {
  if (ui.source.value === 'camera') return openCamera()
  if (ui.source.value === 'file') {
    const file = ui.file.files?.[0]
    if (!file) throw new Error('Choose a video file first.')
    return openVideo(URL.createObjectURL(file))
  }
  const clip = (await listClips()).find(({ id }) => id === ui.source.value)
  if (!clip) throw new Error('This clip is not set up.')
  return (await loadClip(clip)).video
}

const showNumbers = (at: number, start: number, seen: Seen): void => {
  const since = (length: number): number => Math.max(start, at - length)
  const recent = seen.shown.filter(([shownAt]) => shownAt >= since(WINDOW_MS))
  const seconds = (at - since(WINDOW_MS)) / 1000
  const timing = { to: at, frameMs: frameTime(seen.mediaTimes), shown: seen.shown }
  const smooth = measureSmoothness([{ ...timing, from: since(WINDOW_MS) }], limits)
  const jumps = measureSmoothness([{ ...timing, from: since(JUMP_WINDOW_MS) }], limits)
  const ages = seen.ages.filter((age) => age.at >= since(WINDOW_MS)).map(({ age }) => age)
  typicalWorstAge = ages.length ? percentile(ages, 0.95) : 0
  ui.useLimit.disabled = !typicalWorstAge
  measured = recent.length ? { lagMs: median(recent.map(([shownAt, arrivedAt]) => shownAt - arrivedAt)), perSecond: recent.length / seconds } : null
  ui.lag.textContent = recent.length ? formatMs(median(recent.map(([shownAt, arrivedAt]) => shownAt - arrivedAt))) : '-'
  ui.realTime.textContent = smooth ? `${smooth.realTime.toFixed(0)}%` : '-'
  ui.jumps.textContent = jumps ? (jumps.jumpsPerMinute * ((at - since(JUMP_WINDOW_MS)) / 60_000)).toFixed(0) : '-'
  ui.results.textContent = `${(recent.length / seconds).toFixed(0)}/s`
  ui.loadRate.textContent = steps() ? `${(seen.loads.filter((time) => time >= since(WINDOW_MS)).length / seconds).toFixed(0)}/s of ${LOAD_FPS}` : 'off'
}

/** Shows only the last few seconds, so a change to the load or the delay shows up right away. */
const trackNumbers = (): Pick<Parameters<typeof runLoop>[0], 'onFrame' | 'onShown' | 'onDraw'> => {
  const seen: Seen = { shown: [], ages: [], loads: [], mediaTimes: [] }
  const start = performance.now()
  let refreshed = start
  return {
    onFrame: ({ mediaTime }) => {
      seen.mediaTimes = [...seen.mediaTimes.slice(-60), mediaTime]
    },
    onShown: ({ arrivedAt }, at) => void seen.shown.push([at, arrivedAt]),
    onDraw: (at, drewLoad) => {
      const current = seen.shown.at(-1)
      if (current) seen.ages.push({ at, age: at - current[1] })
      if (drewLoad) seen.loads.push(at)
      if (at - refreshed < REFRESH_MS) return
      refreshed = at
      const isRecent = (time: number): boolean => at - time < JUMP_WINDOW_MS
      // The one before the window is still needed, because it was on screen when the window began.
      const first = seen.shown.findIndex(([shownAt]) => isRecent(shownAt))
      seen.shown = first < 0 ? seen.shown.slice(-1) : seen.shown.slice(Math.max(0, first - 1))
      seen.ages = seen.ages.filter((age) => isRecent(age.at))
      seen.loads = seen.loads.filter(isRecent)
      showNumbers(at, start, seen)
    },
  }
}

const runSession = async (chosen: Target, signal: AbortSignal): Promise<void> => {
  let video: HTMLVideoElement | null = null
  const detector = new Detector(chosen)
  const close = (): void => detector.close()
  signal.addEventListener('abort', close)
  try {
    if (!(await isReady(chosen))) throw new Error(`${chosen.model.label} is not set up. See the README.`)
    ui.status.textContent = 'Opening the video'
    video = await openSource()
    signal.throwIfAborted()
    stage ??= new Stage(ui.canvas)
    msPerStep ||= stage.measureLoad(LOAD_STEPS.medium) / LOAD_STEPS.medium
    ui.status.textContent = `${targetLabel(chosen)}: loading`
    await detector.open()
    if (detector.gpu) showGpu(detector.gpu)
    await warmUp(detector, video, signal)
    stage.reset(video.videoWidth, video.videoHeight, steps(), cutoff())
    applyPicture()
    ui.canvas.hidden = false
    // People expect a camera to act like a mirror.
    ui.canvas.classList.toggle('mirrored', video.srcObject !== null)
    video.loop = true
    ui.status.textContent = `${targetLabel(chosen)}: running`
    blind.setAvailable(true)
    await runLoop({ video, stage, detector, signal, extraDelay, cutoff, maxPerSecond, isHeld, ...trackNumbers() })
  } catch (error) {
    if (!isStopped(error)) warn(error instanceof Error ? error.message : String(error))
  } finally {
    signal.removeEventListener('abort', close)
    blind.setAvailable(false)
    measured = null
    detector.close()
    if (video) closeVideo(video)
  }
}

const stop = async (): Promise<void> => {
  session?.controller.abort(new DOMException('Stopped', 'AbortError'))
  await session?.finished
}

const start = async (): Promise<void> => {
  const attempt = ++attempts
  await stop()
  // Another change arrived while this one waited, and it takes over.
  if (attempt !== attempts) return
  warn('')
  const controller = new AbortController()
  const current = { controller, finished: runSession(target(), controller.signal) }
  session = current
  ui.start.hidden = true
  ui.stop.hidden = false
  await current.finished
  if (session !== current) return
  session = null
  ui.start.hidden = false
  ui.stop.hidden = true
  ui.useLimit.disabled = true
  ui.status.textContent = 'Stopped'
}

/** A new model or video needs a fresh start. The view and the load change while it runs. */
const restart = (): void => {
  ui.fileRow.hidden = ui.source.value !== 'file'
  const isWaitingForFile = ui.source.value === 'file' && !ui.file.files?.length
  if (session && !isWaitingForFile) void start()
}

const addClips = async (): Promise<void> => {
  try {
    ui.source.append(...(await listClips()).map(({ id, label }) => new Option(label, id)))
  } catch {
    // The camera works without the test clips.
  }
  ui.source.append(new Option('My video', 'file'))
}

const addModels = (): void => {
  const groups = (['outlines', 'boxes'] as const).map((output) => {
    const group = Object.assign(document.createElement('optgroup'), { label: output === 'outlines' ? 'Outlines' : 'Boxes' })
    group.append(...MODELS.filter((model) => model.output === output).map(({ id, label }) => new Option(label, id)))
    return group
  })
  ui.model.append(...groups)
}

const blind = new BlindTest(() => measured, () => targetLabel(target()), (isRunning) => {
  // Seeing the numbers or touching the sliders would give the setting away.
  ui.controls.inert = isRunning
  ui.stats.hidden = isRunning
  ui.copy.disabled = ui.save.disabled = !blind.finished.length
})
const machine = rememberMachine()
connectExport(() => ({
  machine: machine.value.trim(),
  test: 'delay-test',
  markdown: blindMarkdown(blind.finished),
  json: JSON.stringify({ machine: machine.value.trim(), tests: blind.finished, userAgent: navigator.userAgent, date: new Date().toISOString() }, null, 2),
}))

addModels()
void addClips()
ui.levels.append(...LOAD_LEVELS.map((level) => new Option(level, String(LOAD_STEPS[level]))))
ui.steps.max = String(MAX_STEPS)
ui.steps.value = String(LOAD_STEPS.medium)
showSteps()
resetCutoff()
// Runs before the restart below, so the new model starts with its own cutoff.
ui.model.addEventListener('change', resetCutoff)
ui.cutoff.addEventListener('input', applyPicture)
;[ui.model, ui.precision, ui.source, ui.file].forEach((input) => input.addEventListener('change', restart))
ui.view.addEventListener('change', applyPicture)
ui.delay.addEventListener('input', () => {
  ui.delayLabel.textContent = extraDelay() ? `${extraDelay()} ms` : 'None'
})
ui.opacity.addEventListener('input', () => {
  ui.opacityLabel.textContent = `${ui.opacity.value}%`
  applyPicture()
})
ui.rate.addEventListener('input', () => {
  ui.rateLabel.textContent = maxPerSecond() ? `${maxPerSecond()}` : 'No limit'
})
const setLimits = connectLimits((changed) => {
  limits = changed
})
ui.useLimit.addEventListener('click', () => setLimits({ ...limits, realTimeMs: Math.ceil(typicalWorstAge / LIMIT_STEP_MS) * LIMIT_STEP_MS }))
ui.steps.addEventListener('input', applyPicture)
ui.start.addEventListener('click', () => void start())
ui.stop.addEventListener('click', () => void stop())
if (!navigator.gpu) warn('This browser has no WebGPU. Use a current version of Chrome or Edge, on localhost or https.')
