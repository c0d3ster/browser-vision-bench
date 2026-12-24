import './style.css'
import { categoryName } from './lib/categories'
import type { Detection } from './lib/decode'
import { drawMask } from './lib/draw'
import type { Mask } from './lib/masks'
import { MODELS, type ModelId, PRECISIONS, type Precision, downloadSize, hasBoxes, targetLabel, targetsFor } from './models'
import { type Report, type Row, accuracyMatches, formatMs, formatSize, publishedFor, publishedMap, toJson, toMarkdown } from './report'
import { PUBLISHED_SETTINGS, SAMPLE_URL, type SpeedSettings, measureAccuracy, measureSpeed } from './runner'
import { addChoice, cell, chosen, connectExport, element, isStopped, rememberMachine, showGpu, warn } from './ui'
import type { GpuInfo } from './worker/messages'

const QUICK_SETTINGS: SpeedSettings = { warmup: 10, runs: 30, sessions: 1 }

const ui = {
  models: element('models'),
  outlineModels: element('outline-models'),
  precisions: element('precisions'),
  speed: element<HTMLInputElement>('speed'),
  accuracy: element<HTMLInputElement>('accuracy'),
  cpu: element<HTMLInputElement>('cpu'),
  quick: element<HTMLButtonElement>('quick'),
  run: element<HTMLButtonElement>('run'),
  stop: element<HTMLButtonElement>('stop'),
  progress: element('progress'),
  status: element('status'),
  bar: element<HTMLProgressElement>('bar'),
  rows: element('rows'),
  copy: element<HTMLButtonElement>('copy'),
  save: element<HTMLButtonElement>('save'),
  preview: element('preview'),
  canvas: element<HTMLCanvasElement>('canvas'),
}

const machine = rememberMachine()
let report: Report = { machine: '', settings: PUBLISHED_SETTINGS, rows: [], wasHidden: false }
let running: AbortController | null = null

const noteGpu = (row: Row, gpu: GpuInfo | null): void => {
  if (!gpu) return
  row.gpu = gpu
  showGpu(gpu)
}

const renderRows = (): void => {
  ui.rows.replaceChildren(
    ...report.rows.map((row) => {
      const line = document.createElement('tr')
      if (row.error) {
        const message = cell(row.error, 'bad')
        message.colSpan = 8
        line.append(cell(targetLabel(row)), message)
        return line
      }
      const published = publishedFor(row)
      const matches = accuracyMatches(row)
      line.append(
        cell(targetLabel(row)),
        cell(formatSize(row.bytes)),
        cell(formatMs(row.speed?.ms)),
        cell(published ? `${published.ms} ms` : ''),
        cell(formatMs(row.speed?.p95)),
        cell(formatMs(row.speed?.modelMs)),
        cell(row.accuracy?.map.toFixed(2) ?? ''),
        cell(row.accuracy ? (publishedMap(row)?.toFixed(2) ?? '') : ''),
        cell(matches === null ? '' : matches ? 'Yes' : 'No', matches === null ? '' : matches ? 'good' : 'bad'),
      )
      return line
    }),
  )
  const hasResults = report.rows.some(({ speed, accuracy }) => speed || accuracy)
  ui.copy.disabled = !hasResults
  ui.save.disabled = !hasResults
}

const drawPreview = async (detections: Detection[], mask: Mask | null): Promise<void> => {
  const image = new Image()
  image.src = SAMPLE_URL
  await image.decode()
  ui.canvas.width = image.naturalWidth
  ui.canvas.height = image.naturalHeight
  const context = ui.canvas.getContext('2d')
  if (!context) return
  context.drawImage(image, 0, 0)
  if (mask) drawMask(context, mask, ui.canvas.width, ui.canvas.height)
  context.strokeStyle = '#8f7bff'
  context.lineWidth = 5
  context.font = '26px system-ui'
  detections.forEach(({ box: [left, top, right, bottom], score, classId }) => {
    context.strokeRect(left, top, right - left, bottom - top)
    const label = `${categoryName(classId)}, ${Math.round(score * 100)}%`
    context.fillStyle = '#8f7bff'
    context.fillRect(left, top, context.measureText(label).width + 16, 38)
    context.fillStyle = '#141416'
    context.fillText(label, left + 8, top + 28)
  })
  ui.preview.hidden = false
}

const run = async (settings: SpeedSettings, withAccuracy: boolean): Promise<void> => {
  const modelIds = [...chosen(ui.models), ...chosen(ui.outlineModels)] as ModelId[]
  const precisions = chosen(ui.precisions) as Precision[]
  const models = MODELS.filter(({ id }) => modelIds.includes(id))
  const targets = models.flatMap((model) => [...targetsFor(model, 'webgpu', precisions), ...(ui.cpu.checked ? targetsFor(model, 'wasm', precisions) : [])])
  const tests = [...(ui.speed.checked ? ['speed'] : []), ...(withAccuracy ? ['accuracy'] : [])]
  if (!targets.length || !tests.length) return warn('Pick at least one model, precision and test.')
  warn('')
  running = new AbortController()
  const { signal } = running
  report = { machine: machine.value.trim(), settings, rows: [], wasHidden: document.hidden }
  ui.run.disabled = ui.quick.disabled = true
  ui.stop.hidden = ui.progress.hidden = false
  const steps = targets.length * tests.length
  let done = 0
  const onProgress = (label: string) => (text: string, share: number): void => {
    ui.status.textContent = `${label}: ${text}`
    ui.bar.value = (done + share) / steps
  }
  try {
    for (const target of targets) {
      const row: Row = { ...target }
      report.rows.push(row)
      const progress = onProgress(targetLabel(row))
      progress('loading', 0)
      try {
        const bytes = await downloadSize(target)
        if (bytes === null) throw new Error('Not set up. See the README.')
        row.bytes = bytes
        if (ui.speed.checked) {
          const { speed, gpu } = await measureSpeed(target, settings, signal, progress)
          row.speed = speed
          noteGpu(row, gpu)
          renderRows()
          await drawPreview(speed.pass.detections, speed.pass.mask)
          done++
        }
        if (withAccuracy && hasBoxes(target.model)) {
          const { score, gpu } = await measureAccuracy(target, signal, progress)
          row.accuracy = score
          noteGpu(row, gpu)
          done++
        }
      } catch (error) {
        if (isStopped(error)) {
          if (!row.speed) report.rows.pop()
          throw error
        }
        row.error = error instanceof Error ? error.message : String(error)
      }
      done = report.rows.length * tests.length
      renderRows()
    }
    ui.status.textContent = 'Finished'
    ui.bar.value = 1
  } catch (error) {
    if (!isStopped(error)) throw error
    ui.status.textContent = 'Stopped'
  } finally {
    running = null
    renderRows()
    ui.run.disabled = ui.quick.disabled = false
    ui.stop.hidden = true
    if (report.wasHidden) warn('The tab was hidden during this run, so the speeds may be too slow. Keep it in front and run again.')
  }
}

const currentReport = (): Report => ({ ...report, machine: machine.value.trim() })

MODELS.forEach(({ id, label, output }) => addChoice(output === 'boxes' ? ui.models : ui.outlineModels, id, label))
// INT8 needs `setup.py --int8`, so it starts unticked.
PRECISIONS.forEach((precision) => addChoice(ui.precisions, precision, precision.toUpperCase(), precision !== 'int8'))
ui.run.addEventListener('click', () => void run(PUBLISHED_SETTINGS, ui.accuracy.checked))
ui.quick.addEventListener('click', () => void run(QUICK_SETTINGS, false))
ui.stop.addEventListener('click', () => running?.abort())
connectExport(() => ({ machine: machine.value.trim(), test: 'photo-test', markdown: toMarkdown(currentReport()), json: toJson(currentReport()) }))
document.addEventListener('visibilitychange', () => {
  if (running && document.hidden) report.wasHidden = true
})
if (!navigator.gpu) warn('This browser has no WebGPU. Use a current version of Chrome or Edge, on localhost or https.')
renderRows()
