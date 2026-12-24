import type { CocoScore } from './lib/coco'
import { MAP_TOLERANCE, PUBLISHED, type Published, type Target, targetLabel } from './models'
import type { SpeedSettings, SpeedSummary } from './runner'
import type { GpuInfo } from './worker/messages'

export const RUNTIMES = 'onnxruntime-web 1.31.1, MediaPipe tasks-vision 1.5.0'

export type Row = Target & {
  speed?: SpeedSummary
  accuracy?: CocoScore
  error?: string
  /** The GPU this model's runtime opened. */
  gpu?: GpuInfo
  /** Size of the model file, uncompressed. */
  bytes?: number
}

export type Report = {
  machine: string
  settings: SpeedSettings
  rows: Row[]
  /** The tab was hidden during the run, which lets the browser slow it down. */
  wasHidden: boolean
}

/** The published speeds are WebGPU only. */
export const publishedFor = ({ model, precision, backend }: Row): Published | null =>
  backend === 'webgpu' ? (PUBLISHED[model.id]?.[precision] ?? null) : null

/** Accuracy does not depend on what ran the model. */
export const publishedMap = ({ model, precision }: Row): number | undefined => PUBLISHED[model.id]?.[precision]?.map

export const accuracyMatches = (row: Row): boolean | null => {
  const published = publishedMap(row)
  if (!row.accuracy || published === undefined) return null
  return Math.abs(row.accuracy.map - published) <= MAP_TOLERANCE
}

export const formatMs = (value: number | undefined): string => (value === undefined ? '' : `${value < 100 ? value.toFixed(1) : value.toFixed(0)} ms`)

export const formatSize = (bytes: number | undefined): string => (bytes ? `${(bytes / 1e6).toFixed(1)} MB` : '')

export const gpuName = (gpu: GpuInfo | null): string => {
  if (!gpu) return 'None (CPU only)'
  const name = gpu.description || [gpu.vendor, gpu.architecture, gpu.device].filter(Boolean).join(' ')
  return name || 'Unknown'
}

/** Every GPU that ran, since ONNX Runtime and MediaPipe could open different ones. */
export const gpuNames = (rows: readonly { gpu?: GpuInfo }[]): string => [...new Set(rows.flatMap(({ gpu }) => (gpu ? [gpuName(gpu)] : [])))].join(' and ') || gpuName(null)

const matchLabel = (row: Row): string => {
  const matches = accuracyMatches(row)
  if (matches === null) return ''
  return matches ? 'yes' : 'no'
}

export const toMarkdown = ({ machine, settings, rows, wasHidden }: Report): string => {
  const header = [
    '| Model | Download | Speed | Published (base M3) | 95th percentile | Model only | mAP@50:95 | Published | Match |',
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
  ]
  const lines = rows.map((row) => {
    const published = publishedFor(row)
    const cells = [
      targetLabel(row),
      formatSize(row.bytes),
      row.error ? `failed: ${row.error}` : formatMs(row.speed?.ms),
      published ? `${published.ms} ms` : '',
      formatMs(row.speed?.p95),
      formatMs(row.speed?.modelMs),
      row.accuracy?.map.toFixed(2) ?? '',
      row.accuracy ? (publishedMap(row)?.toFixed(2) ?? '') : '',
      matchLabel(row),
    ]
    return `| ${cells.join(' | ')} |`
  })
  const { warmup, runs, sessions } = settings
  return [
    ...header,
    ...lines,
    '',
    `Machine: ${machine || 'not named'}. GPU: ${gpuNames(rows)}. Browser: ${navigator.userAgent}. ${RUNTIMES}.`,
    `Speed: median of ${sessions} fresh session${sessions === 1 ? '' : 's'}, ${warmup} warmup and ${runs} timed runs each, from decoded 720x1280 photo to finished boxes or outlines. Model only leaves out resizing and decoding, except for MediaPipe, which resizes inside its own call. Download is the uncompressed model file.`,
    ...(wasHidden ? ['The tab was hidden during this run, so the speeds may be too slow.'] : []),
  ].join('\n')
}

/** Leaves out the outline models' masks. They are only for the preview, and saving every pixel made the file about 80 times bigger. */
export const toJson = (report: Report): string =>
  JSON.stringify(
    { ...report, userAgent: navigator.userAgent, runtime: RUNTIMES, date: new Date().toISOString() },
    (key, value) => (key === 'mask' ? undefined : value),
    2,
  )
