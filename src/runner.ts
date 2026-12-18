import type { Truth } from './lib/coco'
import type { Detection } from './lib/decode'
import { median, percentile } from './lib/stats'
import { type Backend, type Model, type Precision, modelUrl } from './models'
import type { AccuracyResult, GpuInfo, SpeedResult, WorkerRequest, WorkerResponse, WorkerResult } from './worker/messages'

export const SAMPLE_URL = '/data/sample.jpg'
const COCO_URL = '/data/coco500'

export type SpeedSettings = { warmup: number; runs: number; sessions: number }
/** The published test's method. */
export const PUBLISHED_SETTINGS: SpeedSettings = { warmup: 20, runs: 100, sessions: 3 }

export type SpeedSummary = {
  /** Median of the sessions' medians, like the published numbers. */
  ms: number
  p95: number
  modelMs: number
  preprocessMs: number
  decodeMs: number
  sessionMs: number[]
  detections: Detection[]
}

export type Progress = (text: string, share: number) => void

type Target = { model: Model; precision: Precision; backend: Backend }

/** Runs one job in a new worker, so nothing (compiled shaders, GPU memory) carries over from the last one. */
const runInWorker = (request: WorkerRequest, signal: AbortSignal, onProgress: (done: number, total: number, stage: string) => void): Promise<WorkerResult> =>
  new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./worker/bench.worker.ts', import.meta.url), { type: 'module' })
    const stop = (): void => {
      worker.terminate()
      signal.removeEventListener('abort', abort)
    }
    const abort = (): void => {
      stop()
      reject(new DOMException('Stopped', 'AbortError'))
    }
    if (signal.aborted) return abort()
    signal.addEventListener('abort', abort)
    worker.onmessage = ({ data }: MessageEvent<WorkerResponse>): void => {
      if (data.type === 'progress') return onProgress(data.done, data.total, data.stage)
      stop()
      if (data.type === 'error') return reject(new Error(data.message))
      resolve(data.result)
    }
    worker.onerror = (event): void => {
      stop()
      reject(new Error(event.message || 'The benchmark worker failed to load'))
    }
    worker.postMessage(request)
  })

const jobFor = ({ model, precision, backend }: Target): { modelUrl: string; inputSize: number; precision: Precision; backend: Backend } => ({
  modelUrl: modelUrl(model.id, precision),
  inputSize: model.inputSize,
  precision,
  backend,
})

export const measureSpeed = async (
  target: Target,
  { warmup, runs, sessions }: SpeedSettings,
  signal: AbortSignal,
  onProgress: Progress,
): Promise<{ speed: SpeedSummary; gpu: GpuInfo | null }> => {
  const results: SpeedResult[] = []
  for (let session = 0; session < sessions; session++) {
    const result = await runInWorker(
      { kind: 'speed', ...jobFor(target), imageUrl: SAMPLE_URL, warmup, runs },
      signal,
      (done, total, stage) => onProgress(`session ${session + 1} of ${sessions}, ${stage}`, (session + done / total) / sessions),
    )
    if (result.kind === 'speed') results.push(result)
  }
  const sessionMs = results.map(({ timings }) => median(timings.total))
  const part = (name: 'preprocess' | 'model' | 'decode'): number => median(results.map(({ timings }) => median(timings[name])))
  return {
    speed: {
      ms: median(sessionMs),
      p95: median(results.map(({ timings }) => percentile(timings.total, 0.95))),
      modelMs: part('model'),
      preprocessMs: part('preprocess'),
      decodeMs: part('decode'),
      sessionMs,
      detections: results[0].detections,
    },
    gpu: results[0].gpu,
  }
}

type CocoFile = { images: { id: number; file: string }[]; truths: Truth[] }

const loadCoco = async (): Promise<CocoFile> => {
  const response = await fetch(`${COCO_URL}/truth.json`)
  if (!response.ok || !response.headers.get('content-type')?.includes('json')) {
    throw new Error('Accuracy images not found. Run: python scripts/setup.py')
  }
  return response.json()
}

export const measureAccuracy = async (target: Target, signal: AbortSignal, onProgress: Progress): Promise<AccuracyResult> => {
  const { images, truths } = await loadCoco()
  const result = await runInWorker(
    {
      kind: 'accuracy',
      ...jobFor(target),
      images: images.map(({ id, file }) => ({ id, url: `${COCO_URL}/images/${file}` })),
      truths,
    },
    signal,
    (done, total) => onProgress(`scoring image ${done} of ${total}`, done / total),
  )
  if (result.kind !== 'accuracy') throw new Error('Unexpected result from the benchmark worker')
  return result
}
