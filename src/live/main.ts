import '../style.css'
import { type PeopleScore, averageScores } from '../lib/people'
import { MODELS, type ModelId, type Precision, type Target, isReady, targetLabel, targetsFor } from '../models'
import { connectLimits, readLimits } from '../limits'
import { addChoice, cell, chosen, connectExport, element, isStopped, rememberMachine, showGpu, warn } from '../ui'
import { Comparison } from './compare'
import { Detector } from './detector'
import { LOAD_LEVELS, type LoadLevel } from './load'
import { COLUMNS, type LiveReport, type LiveRow, cellsFor, lagByLoad, liveJson, liveMarkdown, liveTestName } from './report'
import { Stage, type View } from './stage'
import { type Footage, type Recording, closeVideo, findCutoff, listClips, loadClip, measureLive, measureLoadCost, openCamera, openVideo, scoreStills } from './suite'

type SourceKind = 'clips' | 'close-up' | 'file' | 'camera'

const CAMERA_SECONDS = 10

const ui = {
  models: element('models'),
  outlineModels: element('outline-models'),
  precision: element<HTMLSelectElement>('precision'),
  source: element<HTMLSelectElement>('source'),
  file: element<HTMLInputElement>('file'),
  fileRow: element('file-row'),
  empty: element<HTMLInputElement>('empty'),
  emptyRow: element('empty-row'),
  loads: element('loads'),
  view: element<HTMLSelectElement>('view'),
  accuracy: element<HTMLInputElement>('accuracy'),
  quick: element<HTMLButtonElement>('quick'),
  run: element<HTMLButtonElement>('run'),
  stop: element<HTMLButtonElement>('stop'),
  practice: element<HTMLButtonElement>('practice'),
  progress: element('progress'),
  status: element('status'),
  bar: element<HTMLProgressElement>('bar'),
  canvas: element<HTMLCanvasElement>('stage'),
  boxTable: element('box-table'),
  outlineTable: element('outline-table'),
  copy: element<HTMLButtonElement>('copy'),
  save: element<HTMLButtonElement>('save'),
  practiceResults: element('practice-results'),
}

const machine = rememberMachine()
const picks: { clip: string; winner: string }[] = []
const comparison = new Comparison((clip, winner) => picks.push({ clip, winner }))
let report: LiveReport = { machine: '', screenGpu: null, source: '', isCloseUp: false, loads: [], limits: readLimits(), rows: [], wasHidden: false }
let running: AbortController | null = null
let stage: Stage | null = null
let opened: Footage[] = []

const getStage = (): Stage => {
  stage ??= new Stage(ui.canvas)
  return stage
}

const createTable = (heading: readonly string[]): HTMLTableElement => {
  const table = document.createElement('table')
  const head = table.createTHead().insertRow()
  heading.forEach((name) => head.append(Object.assign(document.createElement('th'), { textContent: name })))
  table.createTBody()
  return table
}

const renderTable = (parent: HTMLElement, rows: readonly LiveRow[]): void => {
  const table = createTable(COLUMNS)
  rows.forEach((row) => {
    const line = table.tBodies[0].insertRow()
    const cells = cellsFor(row, report)
    if (row.error) {
      const message = cell(row.error, 'bad')
      message.colSpan = COLUMNS.length - 2
      return line.append(cell(cells[0]), cell(cells[1]), message)
    }
    line.append(...cells.map((text) => cell(text)))
  })
  const [heading, ...lags] = lagByLoad(rows, report)
  const growth = heading ? [createTable(heading)] : []
  lags.forEach((cells) => growth[0].tBodies[0].insertRow().append(...cells.map((text) => cell(text))))
  parent.querySelector('.scroll')?.replaceChildren(...growth, table)
  parent.hidden = !rows.length
}

const render = (): void => {
  renderTable(ui.boxTable, report.rows.filter(({ model }) => model.output === 'boxes'))
  renderTable(ui.outlineTable, report.rows.filter(({ model }) => model.output === 'outlines'))
  const hasResults = report.rows.some(({ summary, accuracy }) => summary || accuracy)
  ui.copy.disabled = !hasResults
  ui.save.disabled = !hasResults
}

const closeFootage = (): void => {
  opened.forEach(({ video }) => closeVideo(video))
  opened = []
}

const openFootage = async (kind: SourceKind, isQuick: boolean): Promise<Footage[]> => {
  const isEmptyRoom = ui.empty.checked
  if (kind === 'camera') {
    return [{ id: 'camera', label: 'Camera', video: await openCamera(), truth: null, isEmptyRoom }]
  }
  if (kind === 'file') {
    const file = ui.file.files?.[0]
    if (!file) throw new Error('Choose a video file first.')
    return [{ id: 'file', label: file.name, video: await openVideo(URL.createObjectURL(file)), truth: null, isEmptyRoom }]
  }
  const isCloseUp = kind === 'close-up'
  const scored = (await listClips()).filter(({ practice, closeUp = false }) => !practice && closeUp === isCloseUp)
  if (!scored.length) throw new Error('These clips are not set up. Run: python scripts/setup.py')
  const wanted = isQuick ? [true, false].flatMap((outlines) => scored.find((clip) => clip.outlines === outlines) ?? []) : scored
  return Promise.all(wanted.map(loadClip))
}

/** Outline models play the clips with correct outlines, box models the ones with correct boxes. */
const footageFor = ({ model }: Target, footage: readonly Footage[]): Footage[] =>
  footage.filter(({ truth }) => !truth || truth.outlines === (model.output === 'outlines'))

const selectedTargets = (): Target[] => {
  const ids = [...chosen(ui.models), ...chosen(ui.outlineModels)] as ModelId[]
  return MODELS.filter(({ id }) => ids.includes(id)).flatMap((model) => targetsFor(model, 'webgpu', [ui.precision.value as Precision]))
}

const setRunning = (isRunning: boolean): void => {
  ui.run.disabled = ui.quick.disabled = ui.practice.disabled = isRunning
  ui.stop.hidden = !isRunning
  if (isRunning) ui.progress.hidden = false
}

const runTarget = async (target: Target, rows: LiveRow[], footage: Footage[], isQuick: boolean, signal: AbortSignal, onProgress: (text: string, share: number) => void): Promise<Recording[]> => {
  const recordings: Recording[] = []
  const detector = new Detector(target)
  const stopDetector = (): void => detector.close()
  signal.addEventListener('abort', stopDetector)
  try {
    if (!(await isReady(target))) throw new Error('Not set up. See the README.')
    onProgress('loading', 0)
    await detector.open()
    const { gpu } = detector
    if (gpu) showGpu(gpu)
    for (const row of rows) {
      row.gpu = gpu ?? undefined
      const { summary, recordings: recorded } = await measureLive({ target, detector, footage, stage: getStage(), load: row.load, seconds: CAMERA_SECONDS, signal, onProgress })
      row.summary = summary
      recordings.push(...recorded)
      render()
    }
    if (ui.accuracy.checked && !isQuick) {
      const scores: PeopleScore[] = []
      for (const { truth } of footage) if (truth) scores.push(await scoreStills(detector, target, truth, signal, onProgress))
      rows.forEach((row) => {
        row.accuracy = averageScores(scores)
      })
    }
  } finally {
    signal.removeEventListener('abort', stopDetector)
    detector.close()
  }
  return recordings
}

const sourceName = (kind: SourceKind, isQuick: boolean): string => {
  const share = isQuick ? 'first' : 'all'
  if (kind === 'clips') return `${share} DanceTrack and MOTS20 test clips`
  if (kind === 'close-up') return `${share} close up test clips from FaceSeg and DAVIS`
  return kind === 'file' ? 'own video' : 'live camera'
}

const run = async (isQuick: boolean): Promise<void> => {
  const targets = selectedTargets()
  // A quick check only has to show that everything runs on the right GPU.
  const loads: LoadLevel[] = isQuick ? ['off'] : (chosen(ui.loads) as LoadLevel[])
  if (!targets.length || !loads.length) return warn('Pick at least one model and one GPU load.')
  const kind = ui.source.value as SourceKind
  if (kind === 'close-up' && targets.some(({ model }) => model.output === 'boxes')) return warn('The close up clips only have correct outlines. Clear the box models.')
  warn('')
  running = new AbortController()
  const { signal } = running
  comparison.load([])
  closeFootage()
  setRunning(true)
  report = {
    machine: machine.value.trim(), screenGpu: null, loads: [], limits: readLimits(), rows: [], wasHidden: document.hidden,
    source: sourceName(kind, isQuick), isCloseUp: kind === 'close-up',
  }
  render()
  const recordings: Recording[] = []
  try {
    ui.status.textContent = 'Opening the video'
    opened = await openFootage(kind, isQuick)
    ui.canvas.hidden = false
    report.screenGpu = getStage().gpu
    getStage().view = ui.view.value as View
    for (const level of loads) {
      if (level === 'off') continue
      ui.status.textContent = `Measuring the ${level} GPU load on its own`
      report.loads.push(await measureLoadCost(opened[0], getStage(), level, CAMERA_SECONDS, signal))
    }
    for (const [i, target] of targets.entries()) {
      const rows = loads.map((load): LiveRow => ({ ...target, load }))
      report.rows.push(...rows)
      const onProgress = (text: string, share: number): void => {
        ui.status.textContent = `${targetLabel(target)}: ${text}`
        ui.bar.value = (i + share) / targets.length
      }
      try {
        recordings.push(...(await runTarget(target, rows, footageFor(target, opened), isQuick, signal, onProgress)))
      } catch (error) {
        if (isStopped(error)) {
          report.rows = report.rows.filter(({ summary }) => summary)
          throw error
        }
        rows.filter(({ summary }) => !summary).forEach((row) => {
          row.error = error instanceof Error ? error.message : String(error)
        })
      }
      render()
    }
    ui.status.textContent = 'Finished'
    ui.bar.value = 1
  } catch (error) {
    ui.status.textContent = 'Stopped'
    if (!isStopped(error)) warn(error instanceof Error ? error.message : String(error))
  } finally {
    running = null
    setRunning(false)
    render()
    comparison.load(recordings)
    if (!recordings.length) closeFootage()
    if (report.wasHidden) warn('The tab was hidden during this run, so the speeds may be too slow. Keep it in front and run again.')
  }
}

const runPractice = async (): Promise<void> => {
  running = new AbortController()
  const { signal } = running
  setRunning(true)
  ui.practiceResults.textContent = ''
  try {
    for (const target of selectedTargets()) {
      if (!(await isReady(target))) continue
      const { cutoff, scores } = await findCutoff(target, signal, (text) => {
        ui.status.textContent = `${targetLabel(target)}: ${text}`
      })
      const line = Object.entries(scores).map(([key, value]) => `${key}: ${value.toFixed(1)}`).join(', ')
      ui.practiceResults.textContent += `${targetLabel(target)}: ${cutoff}, now ${target.model.cutoff} (${line})\n`
    }
    ui.status.textContent = 'Finished'
  } catch (error) {
    ui.status.textContent = 'Stopped'
    if (!isStopped(error)) warn(error instanceof Error ? error.message : String(error))
  } finally {
    running = null
    setRunning(false)
  }
}

const showSourceOptions = (): void => {
  ui.fileRow.hidden = ui.source.value !== 'file'
  ui.emptyRow.hidden = ui.source.value === 'clips' || ui.source.value === 'close-up'
}

MODELS.forEach(({ id, label, output }) => addChoice(output === 'boxes' ? ui.models : ui.outlineModels, id, label))
LOAD_LEVELS.forEach((level) => addChoice(ui.loads, level, level[0].toUpperCase() + level.slice(1)))
ui.view.addEventListener('change', () => {
  if (stage) stage.view = ui.view.value as View
})
connectLimits((limits) => {
  report.limits = limits
  render()
})
ui.source.addEventListener('change', showSourceOptions)
ui.run.addEventListener('click', () => void run(false))
ui.quick.addEventListener('click', () => void run(true))
ui.practice.addEventListener('click', () => void runPractice())
ui.stop.addEventListener('click', () => running?.abort(new DOMException('Stopped', 'AbortError')))
connectExport(() => {
  const current = { ...report, machine: machine.value.trim() }
  const chosenBest = picks.map(({ clip, winner }) => `- ${clip}: ${winner}`)
  return {
    machine: current.machine,
    test: liveTestName(current.rows, current.isCloseUp),
    markdown: [liveMarkdown(current), ...(chosenBest.length ? ['', '**Picked with the names hidden**', '', ...chosenBest] : [])].join('\n'),
    json: liveJson(current),
  }
})
document.addEventListener('visibilitychange', () => {
  if (running && document.hidden) report.wasHidden = true
})
if (!navigator.gpu) warn('This browser has no WebGPU. Use a current version of Chrome or Edge, on localhost or https.')
showSourceOptions()
