import './style.css'
import type { Detection } from './lib/decode'
import { type Backend, MODELS, type ModelId, PRECISIONS, PUBLISHED, type Precision } from './models'
import { type Report, type Row, accuracyMatches, formatMs, gpuName, publishedFor, rowLabel, toJson, toMarkdown } from './report'
import { PUBLISHED_SETTINGS, SAMPLE_URL, type SpeedSettings, measureAccuracy, measureSpeed } from './runner'
import type { GpuInfo } from './worker/messages'

const QUICK_SETTINGS: SpeedSettings = { warmup: 10, runs: 30, sessions: 1 }
const MACHINE_KEY = 'machine'

const element = <T extends HTMLElement>(id: string): T => {
  const found = document.getElementById(id)
  if (!found) throw new Error(`Missing #${id}`)
  return found as T
}

const ui = {
  gpu: element('gpu'),
  machine: element<HTMLInputElement>('machine'),
  warning: element('warning'),
  models: element('models'),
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
  download: element<HTMLButtonElement>('download'),
  preview: element('preview'),
  canvas: element<HTMLCanvasElement>('canvas'),
}

let report: Report = { machine: '', gpu: null, settings: PUBLISHED_SETTINGS, rows: [], wasHidden: false }
let running: AbortController | null = null

const addChoice = (parent: HTMLElement, value: string, label: string): void => {
  const wrapper = document.createElement('label')
  const input = Object.assign(document.createElement('input'), { type: 'checkbox', value, checked: true })
  wrapper.append(input, ` ${label}`)
  parent.append(wrapper)
}

const chosen = (parent: HTMLElement): string[] =>
  [...parent.querySelectorAll<HTMLInputElement>('input:checked')].map(({ value }) => value)

const warn = (message: string): void => {
  ui.warning.textContent = message
  ui.warning.hidden = !message
}

const showGpu = (gpu: GpuInfo | null): void => {
  if (!gpu) return
  report.gpu = gpu
  ui.gpu.textContent = gpuName(gpu)
  if (gpu.isFallback) return warn('The browser used a software GPU. Speeds from this run mean nothing.')
  // Laptops with an NVIDIA card also have built-in Intel graphics, and Windows may hand Chrome the slower one.
  if (gpu.vendor === 'intel') {
    warn('This ran on Intel graphics. If the laptop also has an NVIDIA GPU, open Windows Settings > System > Display > Graphics, set this browser to High performance, restart it and run again.')
  }
}

const cell = (content: string, className = ''): HTMLTableCellElement =>
  Object.assign(document.createElement('td'), { textContent: content, className })

const renderRows = (): void => {
  ui.rows.replaceChildren(
    ...report.rows.map((row) => {
      const line = document.createElement('tr')
      if (row.error) {
        const message = cell(row.error, 'bad')
        message.colSpan = 7
        line.append(cell(rowLabel(row)), message)
        return line
      }
      const published = publishedFor(row)
      const matches = accuracyMatches(row)
      line.append(
        cell(rowLabel(row)),
        cell(formatMs(row.speed?.ms)),
        cell(published ? `${published.ms} ms` : ''),
        cell(formatMs(row.speed?.p95)),
        cell(formatMs(row.speed?.modelMs)),
        cell(row.accuracy?.map.toFixed(2) ?? ''),
        cell(row.accuracy ? PUBLISHED[row.model.id][row.precision].map.toFixed(2) : ''),
        cell(matches === null ? '' : matches ? 'Yes' : 'No', matches === null ? '' : matches ? 'good' : 'bad'),
      )
      return line
    }),
  )
  const hasResults = report.rows.some(({ speed, accuracy }) => speed || accuracy)
  ui.copy.disabled = !hasResults
  ui.download.disabled = !hasResults
}

const drawPreview = async (detections: Detection[]): Promise<void> => {
  const image = new Image()
  image.src = SAMPLE_URL
  await image.decode()
  ui.canvas.width = image.naturalWidth
  ui.canvas.height = image.naturalHeight
  const context = ui.canvas.getContext('2d')
  if (!context) return
  context.drawImage(image, 0, 0)
  context.strokeStyle = '#8f7bff'
  context.lineWidth = 5
  context.font = '26px system-ui'
  detections.forEach(({ box: [left, top, right, bottom], score, classId }) => {
    context.strokeRect(left, top, right - left, bottom - top)
    const label = `class ${classId}, ${Math.round(score * 100)}%`
    context.fillStyle = '#8f7bff'
    context.fillRect(left, top, context.measureText(label).width + 16, 38)
    context.fillStyle = '#141416'
    context.fillText(label, left + 8, top + 28)
  })
  ui.preview.hidden = false
}

const isStopped = (error: unknown): boolean => error instanceof DOMException && error.name === 'AbortError'

const run = async (settings: SpeedSettings, withAccuracy: boolean): Promise<void> => {
  const backends: Backend[] = ui.cpu.checked ? ['webgpu', 'wasm'] : ['webgpu']
  const modelIds = chosen(ui.models) as ModelId[]
  const precisions = chosen(ui.precisions) as Precision[]
  const targets = backends.flatMap((backend) =>
    MODELS.filter(({ id }) => modelIds.includes(id)).flatMap((model) =>
      // FP16 gains nothing on the CPU, and the published CPU test used FP32 only.
      precisions.filter((precision) => backend === 'webgpu' || precision === 'fp32').map((precision) => ({ model, precision, backend })),
    ),
  )
  const tests = [...(ui.speed.checked ? ['speed'] : []), ...(withAccuracy ? ['accuracy'] : [])]
  if (!targets.length || !tests.length) return warn('Pick at least one model, precision and test.')
  warn('')
  running = new AbortController()
  const { signal } = running
  report = { machine: ui.machine.value.trim(), gpu: null, settings, rows: [], wasHidden: document.hidden }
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
      const progress = onProgress(rowLabel(row))
      progress('loading', 0)
      try {
        if (ui.speed.checked) {
          const { speed, gpu } = await measureSpeed(target, settings, signal, progress)
          row.speed = speed
          showGpu(gpu)
          renderRows()
          if (ui.preview.hidden) await drawPreview(speed.detections)
          done++
        }
        if (withAccuracy) {
          const { score, gpu } = await measureAccuracy(target, signal, progress)
          row.accuracy = score
          showGpu(gpu)
          done++
        }
      } catch (error) {
        if (isStopped(error)) {
          if (!row.speed) report.rows.pop()
          throw error
        }
        row.error = error instanceof Error ? error.message : String(error)
        done = report.rows.length * tests.length
      }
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

const currentReport = (): Report => ({ ...report, machine: ui.machine.value.trim() })

MODELS.forEach(({ id, label }) => addChoice(ui.models, id, label))
PRECISIONS.forEach((precision) => addChoice(ui.precisions, precision, precision.toUpperCase()))
ui.machine.value = localStorage.getItem(MACHINE_KEY) ?? ''
ui.machine.addEventListener('input', () => localStorage.setItem(MACHINE_KEY, ui.machine.value))
ui.run.addEventListener('click', () => void run(PUBLISHED_SETTINGS, ui.accuracy.checked))
ui.quick.addEventListener('click', () => void run(QUICK_SETTINGS, false))
ui.stop.addEventListener('click', () => running?.abort())
ui.copy.addEventListener('click', async () => {
  await navigator.clipboard.writeText(toMarkdown(currentReport()))
  ui.copy.textContent = 'Copied'
  setTimeout(() => {
    ui.copy.textContent = 'Copy as Markdown'
  }, 1500)
})
ui.download.addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([toJson(currentReport())], { type: 'application/json' }))
  const name = (ui.machine.value.trim() || 'results').replace(/[^a-z0-9]+/gi, '-').toLowerCase()
  Object.assign(document.createElement('a'), { href: url, download: `${name}-box-test.json` }).click()
  URL.revokeObjectURL(url)
})
document.addEventListener('visibilitychange', () => {
  if (running && document.hidden) report.wasHidden = true
})
if (!navigator.gpu) warn('This browser has no WebGPU. Use a current version of Chrome or Edge, on localhost or https.')
renderRows()
