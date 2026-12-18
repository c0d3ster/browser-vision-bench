import type { CocoScore } from './lib/coco'
import { type Backend, MAP_TOLERANCE, type Model, PUBLISHED, type Precision, type Published } from './models'
import type { SpeedSettings, SpeedSummary } from './runner'
import type { GpuInfo } from './worker/messages'

export type Row = {
  model: Model
  precision: Precision
  backend: Backend
  speed?: SpeedSummary
  accuracy?: CocoScore
  error?: string
}

export type Report = {
  machine: string
  gpu: GpuInfo | null
  settings: SpeedSettings
  rows: Row[]
  /** The tab was hidden during the run, which lets the browser slow it down. */
  wasHidden: boolean
}

/** The published numbers are WebGPU only. */
export const publishedFor = ({ model, precision, backend }: Row): Published | null =>
  backend === 'webgpu' ? PUBLISHED[model.id][precision] : null

export const accuracyMatches = (row: Row): boolean | null => {
  if (!row.accuracy) return null
  return Math.abs(row.accuracy.map - PUBLISHED[row.model.id][row.precision].map) <= MAP_TOLERANCE
}

export const rowLabel = ({ model, precision, backend }: Row): string =>
  `${model.label}, ${precision.toUpperCase()}${backend === 'wasm' ? ', CPU' : ''}`

export const formatMs = (value: number | undefined): string => (value === undefined ? '' : `${value < 100 ? value.toFixed(1) : value.toFixed(0)} ms`)

export const gpuName = (gpu: GpuInfo | null): string => {
  if (!gpu) return 'None (CPU only)'
  const name = gpu.description || [gpu.vendor, gpu.architecture, gpu.device].filter(Boolean).join(' ')
  return name || 'Unknown'
}

const matchLabel = (row: Row): string => {
  const matches = accuracyMatches(row)
  if (matches === null) return ''
  return matches ? 'yes' : 'no'
}

export const toMarkdown = ({ machine, gpu, settings, rows, wasHidden }: Report): string => {
  const header = [
    '| Model | Speed | Published (base M3) | 95th percentile | Model only | mAP@50:95 | Published | Match |',
    '| --- | --- | --- | --- | --- | --- | --- | --- |',
  ]
  const lines = rows.map((row) => {
    const published = publishedFor(row)
    const cells = [
      rowLabel(row),
      row.error ? `failed: ${row.error}` : formatMs(row.speed?.ms),
      published ? `${published.ms} ms` : '',
      formatMs(row.speed?.p95),
      formatMs(row.speed?.modelMs),
      row.accuracy?.map.toFixed(2) ?? '',
      row.accuracy ? PUBLISHED[row.model.id][row.precision].map.toFixed(2) : '',
      matchLabel(row),
    ]
    return `| ${cells.join(' | ')} |`
  })
  const { warmup, runs, sessions } = settings
  return [
    ...header,
    ...lines,
    '',
    `Machine: ${machine || 'not named'}. GPU: ${gpuName(gpu)}. Browser: ${navigator.userAgent}. onnxruntime-web 1.31.1.`,
    `Speed: median of ${sessions} fresh session${sessions === 1 ? '' : 's'}, ${warmup} warmup and ${runs} timed runs each, from decoded 720x1280 photo to finished boxes.`,
    ...(wasHidden ? ['The tab was hidden during this run, so the speeds may be too slow.'] : []),
  ].join('\n')
}

export const toJson = (report: Report): string =>
  JSON.stringify({ ...report, userAgent: navigator.userAgent, runtime: 'onnxruntime-web 1.31.1', date: new Date().toISOString() }, null, 2)
